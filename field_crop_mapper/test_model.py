"""Test a trained model on the held-back photos. Usage: python -m field_crop_mapper.test_model weights.pt cpu|0 tag
Writes train/test_<tag>.json and train/test_<tag>.jpg (your marks outlined, model's answer coloured)."""
import sys, os, json, collections
os.environ['YOLO_OFFLINE'] = 'true'
import numpy as np, cv2, torch
from ultralytics import YOLO
from . import core, copymarks as cm
from .train_build import tiles, S, STRIDE, OUT

COL = {'Rice': (80, 170, 0), 'Wheat': (0, 190, 240), 'Maize': (40, 60, 220), 'Mustard': (180, 80, 255), 'Chickpea': (180, 60, 160),
       'Sugarcane': (74, 157, 42), 'Grapes': (143, 47, 139), 'Mango': (166, 184, 20), 'Citrus': (0, 217, 163)}


def predict(model, img, device):
    h, w = img.shape[:2]; out = np.zeros((h, w), np.uint8); edge = (S - STRIDE) // 2
    for y, x in tiles(h, w):
        a = img[y:y + S, x:x + S]; th, tw = a.shape[:2]
        if a.sum(2).max() <= 15:
            continue
        a = cv2.copyMakeBorder(a, 0, S - th, 0, S - tw, cv2.BORDER_CONSTANT)
        c = model.predict(a, imgsz=S, device=device, verbose=False)[0].semantic_mask.data.cpu().numpy().astype(np.uint8)
        t, l = (edge if y else 0), (edge if x else 0)
        out[y + t:y + th, x + l:x + tw] = c[t:th, l:tw]
    return out


if __name__ == '__main__':
    weights, device, tag = sys.argv[1:4]
    split = json.load(open(os.path.join(OUT, 'split.json'))); names = split['names']
    model = YOLO(weights)
    px = collections.defaultdict(collections.Counter); blocks = collections.defaultdict(collections.Counter); sheet = []
    for f in [f for f in split['flights'] if f['held_out']]:
        img = core.load_image(f['path'], 0)[0]; h, w = img.shape[:2]
        truth = cv2.imread(os.path.join(OUT, 'full', '%03d.png' % f['id']), 0)
        pred = predict(model, img, device)
        pred[img.sum(2) <= 15] = 0                     # outside the picture
        vis = img.copy()
        for k, n in enumerate(names[1:], 1):
            vis[pred == k] = COL.get(n, (200, 200, 200))
        vis = cv2.addWeighted(img, 0.45, vis, 0.55, 0)
        for s in cm.marks_of(cm.load(f['path'])):
            n = s.get('crop')
            if n not in names or (s.get('attrs') or {}).get('copied'):
                continue
            poly = np.round(np.array(s['pts'])).astype(np.int32)
            inside = np.zeros((h, w), np.uint8); cv2.fillPoly(inside, [poly], 1)
            sel = (inside == 1) & (truth == names.index(n))          # the crop pixels of this block
            if not sel.any():
                continue
            votes = np.bincount(pred[sel], minlength=len(names))
            px[n].update({names[k]: int(v) for k, v in enumerate(votes) if v})
            best = names[int(votes[1:].argmax()) + 1] if votes[1:].sum() else 'Non-crop'
            blocks[n][best] += 1
            cv2.polylines(vis, [poly], True, (255, 255, 255) if best == n else (0, 0, 255), max(3, w // 300))
        k = 560 / max(h, w)
        small = cv2.resize(vis, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        tile = np.full((600, 570, 3), 255, np.uint8)
        tile[34:34 + small.shape[0], 5:5 + small.shape[1]] = small
        cv2.putText(tile, '%s  %s' % (f['date'], ', '.join(f['crops'])), (8, 24), 0, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        sheet.append(tile)
        print(f['id'], f['date'], f['crops'], {n: dict(blocks[n]) for n in f['crops']}, flush=True)
    res = dict(weights=weights,
               pixels={n: dict(total=sum(c.values()), right=c[n], called={a: round(b / sum(c.values()), 3) for a, b in c.most_common(4)}) for n, c in px.items()},
               blocks={n: dict(total=sum(c.values()), right=c[n], called=dict(c)) for n, c in blocks.items()})
    json.dump(res, open(os.path.join(OUT, 'test_%s.json' % tag), 'w'), indent=1)
    while len(sheet) % 6:
        sheet.append(np.full((600, 570, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(sheet[i:i + 6]) for i in range(0, len(sheet), 6)])
    key = np.full((60, grid.shape[1], 3), 255, np.uint8); x = 12
    for n in names[1:]:
        cv2.rectangle(key, (x, 16), (x + 30, 46), COL.get(n, (200, 200, 200)), -1)
        cv2.putText(key, n, (x + 38, 40), 0, 0.8, (0, 0, 0), 2, cv2.LINE_AA); x += 60 + 17 * len(n)
    cv2.putText(key, 'Outline: white = block named correctly, red = wrong', (x + 30, 40), 0, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, 'test_%s.jpg' % tag), np.vstack([key, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    for n, r in res['blocks'].items():
        p = res['pixels'][n]
        print('%-10s blocks %d/%d   area %.0f%%   called %s' % (n, r['right'], r['total'], 100 * p['right'] / p['total'], p['called']))
    print('TEST DONE')
