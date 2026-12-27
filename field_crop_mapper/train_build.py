"""Training tiles from the user's crop marks (all seasons). Run: python -m field_crop_mapper.train_build
Unmarked plants are ignored (unknown); unmarked bare ground and water are "Non-crop". 255 = ignored."""
import os, json, collections
import numpy as np, cv2
from . import config, core, copymarks as cm, flights as fl_

OUT = os.path.join(config.WORK, 'train')
S, STRIDE = 512, 384
# months in which a standing crop can look like bare soil (north Indian seasons; change for your region)
RIPE_MONTHS = {'Wheat': (3, 4), 'Rice': (10, 11, 12), 'Mustard': (2, 3), 'Chickpea': (3,), 'Maize': (10,), 'Sugarcane': (12, 1, 2, 3)}


def marked_flights():
    out = []
    for i, f in enumerate(fl_.flight_list()):
        shapes = [s for s in cm.marks_of(cm.load(f['path']))
                  if s.get('crop') and s['crop'] != 'Other' and not (s.get('attrs') or {}).get('copied')]
        other = [s for s in cm.marks_of(cm.load(f['path'])) if s.get('crop') == 'Other']
        if shapes:
            f.update(id=i + 1, shapes=shapes, other=other, season=cm.season(f['date']) or '?')
            out.append(f)
    return out


def held_out(flights):
    """For each crop, the season with the fewest photos is kept out of training, when there are two or more."""
    seasons = collections.defaultdict(lambda: collections.defaultdict(set))
    for f in flights:
        for s in f['shapes']:
            seasons[s['crop']][f['season']].add(f['id'])
    test = set()
    for crop, by in seasons.items():
        if len(by) > 1:
            test |= min(by.values(), key=len)
    return test


def label(f, names):
    """(image, mask) for one flight."""
    p = core.Project(f['path'], '', '', '', 0)
    img, (h, w) = p.img, p.img.shape[:2]
    veg = p.exg > 0.05
    blocks = []
    for s in f['shapes']:
        b = np.zeros((h, w), np.uint8)
        cv2.fillPoly(b, [np.round(np.array(s['pts'])).astype(np.int32)], 1)
        blocks.append((s['crop'], (b > 0) & p.valid))
    low = [c for c, b in blocks if b.any() and veg[b].mean() < 0.6]
    height = None
    if low:                                   # ripe or sparse crop: greenness cannot tell it from soil, use height
        dsm, dtm = fl_.height_files(f['path'])
        if dsm:
            try:
                p.dsm, p.dtm = dsm, dtm
                height = p.height
            except Exception as e:
                print('   no height:', str(e)[:80])
    tall = height > 0.25 if height is not None else np.zeros((h, w), bool)
    month = int(f['date'][5:7]) if f['date'] else 0
    m = np.full((h, w), 255, np.uint8)
    bare = ~veg & ~tall
    ripe = any(month in RIPE_MONTHS.get(c, ()) for c, _ in blocks)
    if not (ripe and height is None):         # ripe unmarked crop looks like soil when there is no height
        m[bare] = 0
    for c, b in blocks:
        k = names.index(c)
        green = veg[b].mean() if b.any() else 0
        crop = b & (veg | tall)
        if green > 0.7:                       # a green stand: gaps really are soil
            m[b & ~crop] = 0
        elif height is None and month in RIPE_MONTHS.get(c, ()):
            crop = b                          # ripe and no height: the whole block is the crop
        else:
            m[b & ~crop] = 255 if height is None else 0
        m[crop] = k
    for s in f['other']:
        cv2.fillPoly(m, [np.round(np.array(s['pts'])).astype(np.int32)], 255)
    m[~p.valid] = 255
    return img, m


def tiles(h, w):
    ys = list(range(0, max(h - S, 0) + 1, STRIDE)); xs = list(range(0, max(w - S, 0) + 1, STRIDE))
    if h > S and ys[-1] != h - S: ys.append(h - S)
    if w > S and xs[-1] != w - S: xs.append(w - S)
    return [(y, x) for y in ys for x in xs]


if __name__ == '__main__':
    for d in ('images/train', 'images/val', 'masks/train', 'masks/val', 'full'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    flights = marked_flights()
    order = ['Rice', 'Wheat', 'Maize', 'Mustard', 'Chickpea', 'Sugarcane', 'Grapes', 'Mango', 'Citrus']
    found = {s['crop'] for f in flights for s in f['shapes']}
    names = ['Non-crop'] + [c for c in order if c in found] + sorted(found - set(order))
    test = held_out(flights)
    print('classes', names)
    print('flights', len(flights), 'held out', len(test), sorted(test), flush=True)
    rng = np.random.default_rng(0); count = np.zeros(len(names), np.int64)
    per = collections.defaultdict(list); meta = []
    for f in flights:
        try:
            img, m = label(f, names)
        except Exception as e:
            print('failed', f['id'], f['name'], str(e)[:120]); continue
        cv2.imwrite(os.path.join(OUT, 'full', '%03d.png' % f['id']), m)
        meta.append(dict(id=f['id'], date=f['date'], season=f['season'], name=f['name'], path=f['path'],
                         crops=sorted({s['crop'] for s in f['shapes']}), held_out=f['id'] in test))
        n_tiles = 0
        if f['id'] not in test:
            for y, x in tiles(*m.shape):
                a, b = img[y:y + S, x:x + S], m[y:y + S, x:x + S]
                lab = b[b != 255]
                if lab.size < 0.05 * S * S:
                    continue
                crop_px = lab[lab > 0]
                if crop_px.size < 0.03 * S * S and rng.random() > 0.15:      # keep only some soil-only tiles
                    continue
                a = cv2.copyMakeBorder(a, 0, S - a.shape[0], 0, S - a.shape[1], cv2.BORDER_CONSTANT)
                b = cv2.copyMakeBorder(b, 0, S - b.shape[0], 0, S - b.shape[1], cv2.BORDER_CONSTANT, value=255)
                split = 'val' if rng.random() < 0.06 else 'train'
                n = '%s/%03d_%d_%d' % (split, f['id'], y, x)
                cv2.imwrite(os.path.join(OUT, 'images', n + '.jpg'), a, [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(os.path.join(OUT, 'masks', n + '.png'), b)
                count += np.bincount(b[b != 255], minlength=len(names))
                if split == 'train':
                    main = names[np.bincount(crop_px).argmax()] if crop_px.size >= 0.03 * S * S else 'Non-crop'
                    per[main].append(os.path.abspath(os.path.join(OUT, 'images', n + '.jpg')))
                n_tiles += 1
        print(f['id'], f['date'], f['name'][:40], 'tiles', n_tiles, 'held out' if f['id'] in test else '', flush=True)
    # repeat scarce crops so each is seen often enough
    top = max(len(v) for k, v in per.items() if k != 'Non-crop'); lines = []
    for c, v in per.items():
        lines += v * (1 if c == 'Non-crop' else max(1, min(8, round(0.4 * top / len(v)))))
    open(os.path.join(OUT, 'train.txt'), 'w').write('\n'.join(lines))
    open(os.path.join(OUT, 'data.yaml'), 'w').write(
        'path: %s\ntrain: train.txt\nval: images/val\nmasks_dir: masks\nnames:\n' % OUT.replace('\\', '/')
        + ''.join('  %d: %s\n' % (k, n) for k, n in enumerate(names)))
    json.dump(dict(names=names, flights=meta), open(os.path.join(OUT, 'split.json'), 'w'), indent=1)
    print('tiles per crop', {c: len(v) for c, v in per.items()}, 'list length', len(lines))
    print('labelled pixels', dict(zip(names, count.tolist())))
    print('BUILD DONE')
