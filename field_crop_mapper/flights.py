"""The orthomosaics in the data folder, each dated and placed from the drone photos' own metadata when the photos
are beside it (Pix4D project layout), otherwise from a date in the file name. Marks are read from the workspace."""
import os, re, json, glob, hashlib, datetime
import rasterio
from rasterio.warp import transform_bounds
from PIL import Image
from . import config

SKIP = ('3_dsm_ortho', '1_initial', '2_densification', '$recycle', 'thumbnail')
NOT_MOSAIC = ('dsm', 'dtm', 'chm', 'ndvi', 'mask')


def mosaics(root):
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d.lower() not in ('1_initial', '2_densification', '1_dsm', 'extras', 'tiles', 'google_tiles')]
        parts = folder.replace('\\', '/').lower().split('/')
        if '3_dsm_ortho' in parts and parts[-1] not in ('3_dsm_ortho', '2_mosaic'):
            continue
        for f in sorted(files):
            low = f.lower()
            if low.endswith(('.tif', '.tiff')) and not any(w in low for w in NOT_MOSAIC):
                yield os.path.join(folder, f)


def photos(folder, limit=3000):
    n = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP)
        for f in sorted(files):
            if f.lower().endswith(('.jpg', '.jpeg', '.tif')) and 'mosaic' not in f.lower() and '_dsm' not in f.lower():
                yield os.path.join(root, f)
                n += 1
                if n >= limit:
                    return

def exif(path):
    try:
        with Image.open(path) as im:
            e = im.getexif()
            sub, gps = e.get_ifd(0x8769), e.get_ifd(0x8825)
        t = str(sub.get(36867) or e.get(306) or '')[:10].replace(':', '-')
        deg = lambda v, ref: (float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600) * (-1 if ref in ('S', 'W') else 1)
        lat, lon = (deg(gps[2], gps[1]), deg(gps[4], gps[3])) if 2 in gps and 4 in gps else (None, None)
        d = datetime.date.fromisoformat(t)
        return (d.isoformat() if 2000 <= d.year <= datetime.date.today().year else None), lat, lon
    except Exception:
        return None, None, None

def project_photos(mosaic):
    """The photos the Pix4D project behind this mosaic lists, and any capture dates written in it."""
    import glob, re
    proj = os.path.dirname(os.path.dirname(os.path.dirname(mosaic)))
    files = glob.glob(glob.escape(proj) + '.p4d') + glob.glob(os.path.join(glob.escape(proj), '*.p4d')) \
        + glob.glob(os.path.join(glob.escape(os.path.dirname(proj)), '*', '*.p4d' if False else os.path.basename(glob.escape(proj)) + '.p4d'))
    for f in files:
        try:
            text = open(f, encoding='utf-8', errors='ignore').read()
        except OSError:
            continue
        paths = [os.path.normpath(os.path.join(os.path.dirname(f), x)) for x in re.findall(r'<image\b[^>]*?\bpath="([^"]+)"', text)]
        stamps = []                                  # (date, lat, lon) as the project copied them from each photo
        for block in re.findall(r'<image\b.*?</image>', text, re.S):
            t = re.search(r'<time>(20\d\d):(\d\d):(\d\d)', block)
            g = re.search(r'<gps\b[^>]*?lat="([-\d.]+)"[^>]*?lng="([-\d.]+)"', block)
            if t and g:
                stamps.append(('-'.join(t.groups()), float(g[1]), float(g[2])))
        if paths or stamps:
            return paths, stamps
    return [], []

def one(row):
    path = row['Mosaic file'].strip()
    out = dict(date=None, lat=None, lon=None, note='')
    try:
        with rasterio.open(path) as s:
            W, S, E, N = transform_bounds(s.crs, 'EPSG:4326', *s.bounds)
    except Exception as e:
        return path, dict(out, note='mosaic not readable: %s' % str(e)[:60])
    out.update(lat=round((S + N) / 2, 6), lon=round((W + E) / 2, 6))     # the mosaic's own position
    found = list(photos(row['Folder'].strip()))
    stamps = []
    if not any(exif(p)[1] is not None for p in found[:5]):
        listed, stamps = project_photos(path)
        found = [p for p in listed if os.path.exists(p)] or found
    if not found and not stamps:
        return path, dict(out, note='no photos found')
    inside, dates_elsewhere = [], 0
    for p in found[::max(1, len(found) // 25)]:
        d, lat, lon = exif(p)
        if lat is None or d is None:
            continue
        if S - 0.002 <= lat <= N + 0.002 and W - 0.002 <= lon <= E + 0.002:
            inside.append(d)
        else:
            dates_elsewhere += 1
    if inside:
        out['date'] = max(set(inside), key=inside.count)
        if len(set(inside)) > 1:
            out['note'] = 'photos from several days: ' + ', '.join(sorted(set(inside)))
    elif (here := [d for d, lat, lon in stamps if S - 0.002 <= lat <= N + 0.002 and W - 0.002 <= lon <= E + 0.002]):
        out['date'], out['note'] = max(set(here), key=here.count), 'from the photo records in the processing project'
    else:
        out['note'] = 'photos were taken elsewhere' if dates_elsewhere else 'photos carry no date and position'
    return path, out

def date_in_name(name):
    for y, m, d in re.findall(r'(20\d\d)[-_.]?([01]\d)[-_.]?([0-3]\d)', name):
        try:
            return datetime.date(int(y), int(m), int(d)).isoformat()
        except ValueError:
            pass
    for d, m, y in re.findall(r'(?<!\d)([0-3]\d)[-_.]?([01]\d)[-_.]?(20\d\d|\d\d)(?!\d)', name):
        try:
            return datetime.date(int(y) + (2000 if len(y) == 2 else 0), int(m), int(d)).isoformat()
        except ValueError:
            pass
    return ''


def project_folder(path):
    up = os.path.dirname(path)
    if os.path.basename(up).lower() == '2_mosaic':
        return os.path.dirname(os.path.dirname(up))
    return up


def saved_file(path):
    tag = hashlib.md5(os.path.abspath(path).lower().encode()).hexdigest()[:8]
    return os.path.join(config.WORK, 'saved', '%s_%s.json' % (os.path.splitext(os.path.basename(path))[0], tag))


def height_files(path):
    """The DSM and DTM that Pix4D writes beside a mosaic, when they are there."""
    root = os.path.dirname(os.path.dirname(path))
    def first(*parts):
        found = sorted(glob.glob(os.path.join(glob.escape(root), *parts)))
        return found[0] if found else ''
    return first('1_dsm', '*_dsm.tif'), first('extras', 'dtm', '*_dtm.tif')


def flight_list():
    """Every mosaic, oldest first, with what has been marked on it so far."""
    cache_file = os.path.join(config.WORK, 'flight_meta.json')
    meta = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    out, new = [], False
    for path in mosaics(config.DATA):
        key = path.lower()
        if key not in meta:
            meta[key] = one({'Mosaic file': path, 'Folder': project_folder(path)})[1]
            new = True
        m = meta[key]
        saved = saved_file(path)
        d = json.load(open(saved)) if os.path.exists(saved) else {}
        shapes = d.get('fields', []) + d.get('plots', [])
        name = os.path.basename(path)
        date = m.get('date') or date_in_name(name) or date_in_name(os.path.basename(project_folder(path)))
        out.append(dict(path=path, name=re.sub(r'(_transparent)?_mosaic_group1\.tif$|\.tiff?$', '', name), date=date,
                        dated_by='photos' if m.get('date') else 'file name' if date else 'unknown', crop='', season='',
                        lat=m.get('lat'), lon=m.get('lon'),
                        marked=sorted({s.get('crop') for s in shapes if s.get('crop')}),
                        tocheck=any((s.get('attrs') or {}).get('copied') for s in shapes)))
    if new:
        os.makedirs(config.WORK, exist_ok=True)
        json.dump(meta, open(cache_file, 'w'), indent=1)
    return sorted(out, key=lambda f: (f['date'], f['path']))
