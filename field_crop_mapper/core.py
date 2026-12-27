"""Processing for the field crop app. All shapes are lists of [x, y] in working-image pixels (10 cm)."""
import os, json, math, datetime, hashlib
import numpy as np, cv2, rasterio
from . import config, shapes as shp
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from affine import Affine

HERE = config.WORK
RES = 0.10
NOT_CROP = ('Non-crop', 'Tree')
COLOURS = {'Rice': (80, 170, 0), 'Wheat': (0, 190, 240), 'Maize': (40, 60, 220), 'Mustard': (180, 80, 255), 'Mango': (166, 184, 20), 'Citrus': (0, 217, 163), 'Grapes': (143, 47, 139),
           'Chickpea': (180, 60, 160), 'Tree': (30, 90, 10), 'Water': (220, 110, 20), 'Soil': (60, 110, 160), 'Plants': (60, 200, 60)}

CACHE = os.path.join(HERE, 'cache')

def load_image(ortho, gsd_cm=None):
    """The mosaic at 10 cm and where it sits. Read once from the full file, then from a small local copy."""
    tag = hashlib.md5(('%s|%s' % (os.path.abspath(ortho).lower(), gsd_cm or 0)).encode()).hexdigest()[:12]
    jpg, meta = os.path.join(CACHE, tag + '.jpg'), os.path.join(CACHE, tag + '.json')
    if os.path.exists(meta) and os.path.exists(jpg):
        return cv2.imread(jpg), json.load(open(meta)), jpg
    with rasterio.Env(GDAL_NUM_THREADS='ALL_CPUS'), rasterio.open(ortho) as s:
        native = abs(s.transform.a) if s.crs and s.crs.is_projected else (gsd_cm or 0) / 100
        if not native:
            raise ValueError('This image has no map scale. Enter the pixel size in cm.')
        k = native / RES
        w, h = max(1, round(s.width * k)), max(1, round(s.height * k))
        if max(w, h) > 8000:
            raise ValueError('The image covers more than 800 m. Clip it to the fields first.')
        bands = [1, 2, 3] if s.count >= 3 else [1, 1, 1]
        if k < 0.5:
            # very fine mosaics: take every few lines up to 5 cm, then average down. Far less to read and unpack
            a = s.read(bands, out_shape=(3, h * 2, w * 2), resampling=Resampling.nearest)
            a = np.stack([cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA) for b in a])
        else:
            a = s.read(bands, out_shape=(3, h, w), resampling=Resampling.average)
        m = dict(w=w, h=h, crs=s.crs.to_wkt() if s.crs else '', bounds=list(s.bounds),
                 transform=list(s.transform * s.transform.scale(s.width / w, s.height / h))[:6])
    if a.dtype != np.uint8:
        a = np.clip(a.astype(np.float32) * 255 / max(np.percentile(a, 99.5), 1), 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(a.transpose(1, 2, 0)[..., ::-1])
    os.makedirs(CACHE, exist_ok=True)
    part = '%s.%d.jpg' % (jpg, os.getpid())
    cv2.imwrite(part, img, [cv2.IMWRITE_JPEG_QUALITY, 93]); os.replace(part, jpg)
    json.dump(m, open(meta, 'w'))
    return img, m, jpg

class Project:
    def __init__(self, ortho, dsm='', dtm='', sowing='', gsd_cm=None):
        self.ortho, self.dsm, self.dtm, self.sowing = ortho, dsm, dtm, sowing
        self.img, m, self.jpg = load_image(ortho, gsd_cm)
        self.w, self.h, self.crs, self.bounds = m['w'], m['h'], m['crs'], tuple(m['bounds'])
        self.transform = Affine(*m['transform'])
        self.valid = self.img.sum(2) > 15
        self.height_source = 'none (RGB only)' if not dsm else 'DSM minus DTM' if dtm else 'DSM, ground estimated from it'
        self._hcache = self._exg = None

    # the slow parts are worked out only when a step first needs them
    @property
    def exg(self):
        if self._exg is None:
            f = self.img.astype(np.float32)
            self._exg = cv2.blur((2 * f[..., 1] - f[..., 0] - f[..., 2]) / (f.sum(2) + 1), (3, 3))
        return self._exg

    @property
    def height(self):
        if self._hcache is None:
            self._hcache = self._heights()
        return self._hcache[0]

    @property
    def tall(self):
        self.height
        return self._hcache[1]

    # ---- height -------------------------------------------------------------
    def _surface(self, path):
        with rasterio.open(path) as s:
            nd = s.nodata if s.nodata is not None else -10000
            z = s.read(1, window=from_bounds(*self.bounds, s.transform), out_shape=(self.h, self.w), boundless=True,
                       fill_value=nd, resampling=Resampling.nearest).astype(np.float32)
        ok = np.isfinite(z) & (z > -1000) & (z != nd)
        return np.where(ok, z, 0), ok

    @staticmethod
    def _ground(z, ok, metres):
        k = np.ones((int(metres / RES) | 1,) * 2, np.uint8)
        low = cv2.erode(np.where(ok, z, 1e9).astype(np.float32), k)
        return cv2.dilate(np.where(low < 1e8, low, -1e9).astype(np.float32), k)

    def _heights(self):
        if not self.dsm:
            return None, None
        z, ok = self._surface(self.dsm)
        if self.dtm:
            g, gok = self._surface(self.dtm)
            h = np.where(ok & gok, np.clip(z - g, 0, 60), 0)
            return h, h
        near = np.where(ok, np.clip(z - self._ground(z, ok, 6), 0, 60), 0)
        far = np.where(ok, z - self._ground(z, ok, 25), 0)
        return near, far

    # ---- thresholds and masks ------------------------------------------------
    def field_mask(self, fields):
        m = np.zeros((self.h, self.w), np.uint8)
        for p in fields:
            cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32)], 1)
        return (m > 0 if fields else np.ones((self.h, self.w), bool)) & self.valid

    def suggest(self, fields):
        """Thresholds picked from this image (Otsu inside the fields); the user can change them."""
        inside = self.field_mask(fields)
        v = self.exg[inside]
        lo, hi = -0.1, 0.4
        g = np.clip((v - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        t = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        out = {'green': round(float(t / 255 * (hi - lo) + lo), 3), 'height': 0.25, 'tree': 2.5}
        if self.height is not None:
            soil = self.height[inside & (self.exg < out['green'])]
            if soil.size:                       # just above the height noise of this image's bare ground
                out['height'] = round(float(max(0.10, np.percentile(soil, 95))), 2)
        return out

    def masks(self, th):
        green = self.exg > th['green']
        if self.height is None:
            return green & self.valid, np.zeros_like(green)
        veg = (green | (self.height > th['height'])) & self.valid
        tree = cv2.morphologyEx((self.tall > th['tree']).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
        return veg, tree & self.valid

    def preview(self, fields, th):
        veg, tree = self.masks(th)
        inside = self.field_mask(fields)
        out = np.zeros((self.h, self.w, 4), np.uint8)
        out[inside & veg] = (*COLOURS['Plants'], 130)
        out[inside & ~veg] = (*COLOURS['Soil'], 130)
        out[inside & tree] = (*COLOURS['Tree'], 200)
        return out

    # ---- plot boundaries -----------------------------------------------------
    def find_plots(self, fields, th, min_area=4.0, gap=0.4):
        """Plots are the plant patches separated by soil gaps inside each drawn field."""
        veg, tree = self.masks(th)
        plant = (veg & ~tree).astype(np.uint8)
        k = max(1, int(round(gap / RES)))
        plots = []
        for p in fields:
            m = plant & self.field_mask([p]).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
            for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                if cv2.contourArea(c) * RES * RES < min_area:
                    continue
                r = cv2.minAreaRect(c)
                if cv2.contourArea(c) / max(r[1][0] * r[1][1], 1) > 0.7:
                    plots.append(cv2.boxPoints(r).round(1).tolist())
                else:
                    plots.append(cv2.approxPolyDP(c, 3, True)[:, 0, :].tolist())
        return plots

    # ---- crop -----------------------------------------------------------------
    def classify(self):
        """Class of every pixel of the image from the trained model. Returns (class map, class names)."""
        if not os.path.exists(config.WEIGHTS):
            raise RuntimeError('There is no crop model yet. Mark some crops, then train (see the README). Expected: ' + config.WEIGHTS)
        import torch
        from ultralytics import YOLO
        model = YOLO(config.WEIGHTS)
        names = [model.names[i] for i in sorted(model.names)]
        # leave the GPU alone when it is short of memory, e.g. while a model is training
        device = 0 if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2.5e9 else 'cpu'
        S, STEP = 512, 384
        out = np.zeros((self.h, self.w), np.uint8)
        ys = list(range(0, max(self.h - S, 0) + 1, STEP)); xs = list(range(0, max(self.w - S, 0) + 1, STEP))
        if self.h > S and ys[-1] != self.h - S: ys.append(self.h - S)
        if self.w > S and xs[-1] != self.w - S: xs.append(self.w - S)
        edge = (S - STEP) // 2
        for y in ys:
            for x in xs:
                a = self.img[y:y + S, x:x + S]; th, tw = a.shape[:2]
                a = cv2.copyMakeBorder(a, 0, S - th, 0, S - tw, cv2.BORDER_CONSTANT)
                c = model.predict(a, imgsz=S, device=device, verbose=False)[0]
                c = c.semantic_mask.data.cpu().numpy().astype(np.uint8)
                t, l = (edge if y else 0), (edge if x else 0)
                out[y + t:y + th, x + l:x + tw] = c[t:th, l:tw]
        return out, names

    # ---- results --------------------------------------------------------------
    def stage(self, crop, pixels, date):
        out = []
        if self.sowing and date:
            days = (datetime.date.fromisoformat(date) - datetime.date.fromisoformat(self.sowing)).days
            out.append('%d days after sowing' % days)
        if pixels.any():
            hsv = cv2.cvtColor(self.img[pixels][None], cv2.COLOR_BGR2HSV)[0].astype(int)
            h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
            flower = float(((h >= 20) & (h <= 35) & (s > 110) & (v > 140)).mean())
            gold = float(((h >= 10) & (h < 28) & (s > 60)).mean())
            if crop == 'Mustard' and flower > 0.15:
                out.append('flowering')
            elif crop in ('Wheat', 'Rice') and gold > 0.4:
                out.append('ripening')
            else:
                out.append('vegetative')
        return ', '.join(out)

    def results(self, fields, plots, th, date=''):
        """fields / plots: [{'name', 'pts', 'crop' (optional, set by the user)}]."""
        veg, tree = self.masks(th)
        sem, names = self.classify()
        crops = [i for i, n in enumerate(names) if n not in NOT_CROP]
        water = np.zeros_like(veg)
        overlay = np.zeros((self.h, self.w, 4), np.uint8)
        rows = []
        for kind, shapes in (('field', fields), ('plot', plots)):
            for shape in shapes:
                m = self.field_mask([shape['pts']])
                area = (veg | water) & ~tree & m
                votes = np.bincount(sem[area], minlength=len(names))[crops]
                total = max(int(votes.sum()), 1)
                best = int(votes.argmax())
                crop = shape.get('crop') or (names[crops[best]] if votes[best] else 'Unknown')
                sure = 1.0 if shape.get('crop') else float(votes[best] / max(int(area.sum()), 1))
                rows.append(dict(kind=kind, name=shape['name'], crop=crop, confidence=round(sure, 2), ask=sure < 0.6 or bool(shape.get('unsure')),
                                 area_ha=round(float(area.sum()) * RES * RES / 1e4, 4),
                                 soil_ha=round(float((~veg & ~water & m).sum()) * RES * RES / 1e4, 4),
                                 mix={names[crops[i]]: round(float(v / total), 2) for i, v in enumerate(votes) if v / total > 0.05},
                                 stage=self.stage(crop, veg & ~tree & m, date)))
                if kind == 'field':
                    overlay[m & ~veg] = (*COLOURS['Soil'], 120)
                    overlay[area] = (*COLOURS.get(crop, COLOURS['Plants']), 150)
                    overlay[m & tree] = (*COLOURS['Tree'], 200)
                else:
                    overlay[area] = (*COLOURS.get(crop, COLOURS['Plants']), 170)
        # a field whose plots hold more than one crop is reported crop by crop
        for field, row in zip(fields, rows[:len(fields)]):
            poly = np.array(field['pts'], np.float32)
            inside = [r for p, r in zip(plots, rows[len(fields):])
                      if cv2.pointPolygonTest(poly, tuple(map(float, np.mean(p['pts'], 0))), False) >= 0]
            names = sorted({r['crop'] for r in inside})
            if len(names) > 1:
                row.update(crop='Mixed', ask=False, stage='', mix={})
                for n in names:
                    part = [r for r in inside if r['crop'] == n]
                    rows.append(dict(kind='part', name='%s: %d %s plots' % (row['name'], len(part), n), crop=n, confidence='', ask=False,
                                     area_ha=round(sum(r['area_ha'] for r in part), 4), soil_ha='', stage=''))
        return rows, overlay

    # ---- shapefiles -------------------------------------------------------------
    def to_map(self, pts):
        return [list(self.transform * (x, y)) for x, y in pts]

    def read_shapes(self, path):
        inv = ~self.transform
        return [dict(s, pts=[[round(v, 1) for v in inv * tuple(p)] for p in s['pts']]) for s in shp.read(path, self.crs)]

    def write_shapes(self, path, shapes):
        shp.write(path, self.crs, [dict(s, pts=self.to_map(s['pts'])) for s in shapes])
