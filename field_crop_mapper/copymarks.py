"""Carry crop marks from one flight to the other flights of the same field in the same season.
Map coordinates give a first placing; flights without ground control sit metres apart, so the two images are then
matched (SIFT features) and the marks are moved with that match."""
import os, json, datetime
import numpy as np, cv2, rasterio
from rasterio.warp import transform as warp
from affine import Affine
from . import core, flights as fl_

def season(date):
    if not date:
        return None                       # undated flights are never copied to or from
    d = datetime.date.fromisoformat(date)
    if d.month >= 11:
        return 'rabi %d' % d.year
    if d.month <= 4:
        return 'rabi %d' % (d.year - 1)
    if d.month == 5:
        return 'summer %d' % d.year                  # winter crops are harvested by now
    return 'kharif %d' % d.year

def geometry(path):
    """Where the 10 cm working image of a mosaic sits, from the file header only."""
    with rasterio.open(path) as s:
        if not (s.crs and s.crs.is_projected):
            return None
        k = abs(s.transform.a) / core.RES
        w, h = max(1, round(s.width * k)), max(1, round(s.height * k))
        return dict(w=w, h=h, crs=s.crs, t=s.transform * s.transform.scale(s.width / w, s.height / h))

def project(pts, a, b):
    """Pixel points of image a as pixel points of image b, by map coordinates."""
    xy = [a['t'] * (float(x), float(y)) for x, y in pts]
    X, Y = warp(a['crs'], b['crs'], [p[0] for p in xy], [p[1] for p in xy])
    return np.array([~b['t'] * (x, y) for x, y in zip(X, Y)], np.float32)

def align_paths(moved, dst):
    """Shift (and small turn) that lays the paths and bunds of one image on those of the other. Crops change between
    dates, the layout of bare strips much less. Returns (2x3 matrix or None, score, how far ahead of the next best place)."""
    k = min(1.0, 1400 / max(dst.shape[:2]))
    def lines(x):
        g = cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2LAB), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ok = cv2.erode((g[..., 0] > 12).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0     # not the picture's own edge
        a = g[..., 1].astype(np.float32)                     # green against bare soil
        a = cv2.GaussianBlur(a, (0, 0), 1.2) - cv2.GaussianBlur(a, (0, 0), 10)
        return np.where(ok, np.clip(a, -25, 25), 0).astype(np.float32)
    a, b = lines(moved), lines(dst)
    pad = int(350 * k)                                       # the map position is within about 35 m
    b = cv2.copyMakeBorder(b, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    h, w = a.shape
    best = (-1, 0, None, None)
    for angle in np.arange(-3, 3.01, 0.5):
        R = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1)
        t = cv2.warpAffine(a, R, (w, h))
        res = cv2.matchTemplate(b, t, cv2.TM_CCORR_NORMED)
        v = float(res.max())
        if v > best[0]:
            y, x = np.unravel_index(int(res.argmax()), res.shape)
            r2 = res.copy(); cv2.circle(r2, (int(x), int(y)), max(8, int(40 * k)), -1, -1)
            best = (v, v - float(r2.max()), R, (x - pad, y - pad))
    v, lead, R, shift = best
    if v < 0.18 or lead < 0.02:
        return None, v, lead
    A = R.copy(); A[:, 2] = (A[:, 2] + shift) / k
    return A.astype(np.float32), v, lead

def align(src, dst, ga, gb):
    """2x3 matrix taking map-placed points to their true place in dst, and the number of agreeing features."""
    c = np.array([[0, 0], [ga['w'], 0], [0, ga['h']]], np.float32)
    M = cv2.getAffineTransform(c, project(c, ga, gb))
    moved = cv2.warpAffine(src, M, (gb['w'], gb['h']))
    k = min(1.0, 2400 / max(gb['w'], gb['h']))
    a, b = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for x in (moved, dst))
    sift = cv2.SIFT_create(12000, contrastThreshold=0.02)
    (ka, da), (kb, db) = sift.detectAndCompute(a, (a > 8).astype(np.uint8)), sift.detectAndCompute(b, (b > 8).astype(np.uint8))
    if da is None or db is None:
        return None, 0
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.85 * n.distance]
    # the map position is never wrong by more than about 40 m
    good = [m for m in good if np.hypot(*np.subtract(ka[m.queryIdx].pt, kb[m.trainIdx].pt)) < 400 * k]
    fallback = lambda count: ((lambda r: (r[0], -1 if r[0] is not None else count))(align_paths(moved, dst)))
    if len(good) < 12:
        return fallback(len(good))
    p = np.float32([ka[m.queryIdx].pt for m in good]) / k
    q = np.float32([kb[m.trainIdx].pt for m in good]) / k
    A, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=6, maxIters=20000, confidence=0.999)
    n = 0 if A is None else int(inl.sum())
    if n < 12 or abs(np.hypot(A[0, 0], A[1, 0]) - 1) > 0.08:
        return fallback(n)
    return A, n

saved_file = fl_.saved_file

def load(path):
    f = saved_file(path)
    return json.load(open(f)) if os.path.exists(f) else dict(fields=[], plots=[], cols=[])

def marks_of(d):
    return [s for k in ('fields', 'plots') for s in d[k] if s.get('crop')]

def by_hand(d):
    return [s for s in marks_of(d) if not (s.get('attrs') or {}).get('copied')]

def place(marks, ga, gb, A, img):
    """Marks moved into image b; only those lying almost wholly on pictured ground are kept."""
    out = []
    valid = img.sum(2) > 15
    for s in marks:
        q = cv2.transform(project(s['pts'], ga, gb)[None], A)[0]
        m = np.zeros(valid.shape, np.uint8)
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
        whole = abs(cv2.contourArea(q))
        if whole and (valid & (m > 0)).sum() / whole > 0.85:
            out.append(dict(name=s['name'], crop=s['crop'], attrs={}, pts=[[round(float(x), 1), round(float(y), 1)] for x, y in q]))
    return out

def copy_from(source, say=lambda t: None):
    flights = fl_.flight_list()
    me = next((f for f in flights if os.path.abspath(f['path']).lower() == os.path.abspath(source).lower()), None)
    if me is None:
        raise ValueError('This image is not in the flight list.')
    if not season(me['date']):
        raise ValueError('This flight has no date, so its season is not known.')
    marks = by_hand(load(source))
    if not marks:
        raise ValueError('Mark a crop on this flight first.')
    ga = geometry(source)
    if ga is None:
        raise ValueError('This image has no map position.')
    src = core.load_image(source)[0]
    done = dict(copied=[], kept=[], failed=[])
    for f in flights:
        if f is me or season(f['date']) != season(me['date']):
            continue
        name = '%s %s' % (f['date'], f['name'])
        try:
            gb = geometry(f['path'])
            if gb is None:
                continue
            # same ground at all? (map position, with room for its error)
            if not any(((q > -300) & (q < [gb['w'] + 300, gb['h'] + 300])).all() for q in (project(s['pts'], ga, gb) for s in marks)):
                continue
            if by_hand(load(f['path'])):
                done['kept'].append(name)          # never touch a flight you have marked yourself
                continue
            img = core.load_image(f['path'])[0]
            A, n = align(src, img, ga, gb)
            if A is None:
                done['failed'].append(name + ' (images could not be matched)')
                continue
            new = place(marks, ga, gb, A, img)
            d = load(f['path'])
            if by_hand(d):
                done['kept'].append(name)
                continue
            # leave out blocks that are already there from an earlier copy
            have = [np.array(s['pts'], np.float32) for s in marks_of(d)]
            new = [s for s in new if not any(cv2.pointPolygonTest(h, tuple(map(float, np.mean(s['pts'], 0))), False) >= 0 for h in have)]
            if not new:
                continue
            used = {s['name'] for s in d['fields']}
            for i, s in enumerate(new, 1):
                while 'F%d' % i in used:
                    i += 1
                s['name'] = 'F%d' % i
                s['attrs'] = {'copied': me['date']}
                used.add(s['name'])
            d['fields'] += new
            d['cols'] = sorted(set(d.get('cols', [])) | {'copied'})
            json.dump(d, open(saved_file(f['path']), 'w'))
            done['copied'].append('%s: %d blocks, %d matching points' % (name, len(new), n))
            say(done['copied'][-1])
        except Exception as e:
            done['failed'].append('%s (%s)' % (name, str(e)[:80]))
    return done

def inside(q, shape):
    return cv2.pointPolygonTest(np.array(shape, np.float32), tuple(map(float, np.mean(q, 0))), False) >= 0

def bring(target):
    """Blocks marked by hand on other flights of this field and season, nearest date first, added where this
    flight has none. They are tagged "copied" so they show as waiting to be checked."""
    flights = fl_.flight_list()
    me = next((f for f in flights if os.path.abspath(f['path']).lower() == os.path.abspath(target).lower()), None)
    if me is None or not season(me['date']):
        return dict(added=0, sources=[])
    day = datetime.date.fromisoformat
    others = [f for f in flights if f is not me and season(f['date']) == season(me['date']) and by_hand(load(f['path']))]
    others.sort(key=lambda f: abs((day(f['date']) - day(me['date'])).days))
    gb = geometry(target)
    if gb is None or not others:
        return dict(added=0, sources=[])
    img, added, sources = None, 0, []
    for f in others:
        ga, marks = geometry(f['path']), by_hand(load(f['path']))
        if ga is None or not any(((q > -300) & (q < [gb['w'] + 300, gb['h'] + 300])).all() for q in (project(s['pts'], ga, gb) for s in marks)):
            continue
        d = load(target)
        have = [s['pts'] for s in marks_of(d)]
        # nothing to do if, by map position, every block is already there
        if have and all(any(inside(project(s['pts'], ga, gb), h) for h in have) for s in marks):
            continue
        img = core.load_image(target)[0] if img is None else img
        A, n = align(core.load_image(f['path'])[0], img, ga, gb)
        if A is None:
            continue
        d = load(target)
        have = [s['pts'] for s in marks_of(d)]
        new = [s for s in place(marks, ga, gb, A, img) if not any(inside(s['pts'], h) or inside(h, s['pts']) for h in have)]
        if not new:
            continue
        used = {s['name'] for s in d['fields']}
        k = 1
        for s in new:
            while 'F%d' % k in used:
                k += 1
            s['name'] = 'F%d' % k
            s['attrs'] = {'copied': f['date']}
            used.add(s['name'])
        d['fields'] += new
        d['cols'] = sorted(set(d.get('cols', [])) | {'copied'})
        json.dump(d, open(saved_file(target), 'w'))
        added += len(new)
        sources.append(f['date'])
    d = load(target)
    if added:
        d['brought'] = True                 # do not bring them again by itself, in case you deleted some
    os.makedirs(os.path.dirname(saved_file(target)), exist_ok=True)
    json.dump(d, open(saved_file(target), 'w'))
    return dict(added=added, sources=sources)

def check(a, b):
    """How well marks copied from flight a fall on the marks drawn by hand on flight b."""
    ga, gb = geometry(a), geometry(b)
    ia, ib = core.load_image(a)[0], core.load_image(b)[0]
    A, n = align(ia, ib, ga, gb)
    mine = marks_of(load(b))
    def mask(shapes):
        m = np.zeros(ib.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(np.array(s['pts'])).astype(np.int32) for s in shapes], 1)
        return m > 0
    out = []
    for crop in sorted({s['crop'] for s in mine}):
        h = mask([s for s in mine if s['crop'] == crop])
        for label, M in (('map position only', np.float32([[1, 0, 0], [0, 1, 0]])), ('after matching', A)):
            if M is None:
                continue
            c = mask([s for s in place(marks_of(load(a)), ga, gb, M, ib) if s['crop'] == crop])
            out.append('%s, %s: overlap %.2f' % (crop, label, (h & c).sum() / max((h | c).sum(), 1)))
    return n, out
