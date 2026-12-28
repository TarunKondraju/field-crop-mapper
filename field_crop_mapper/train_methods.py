"""Train other methods on the tiles made by train_build.
python -m field_crop_mapper.train_methods unet deeplab segformer dinov2 rf [--steps 6000] [--batch 4]
(YOLO26 is trained with field_crop_mapper.train.)"""
import os, json, argparse, collections, time
import numpy as np, cv2
from . import config, methods
from .train_build import OUT, S

RATE = dict(unet=3e-4, deeplab=3e-4, segformer=8e-5, dinov2=1e-3)


def training_tiles():
    """[(image, mask, main class)] for every training tile."""
    out = []
    for line in sorted(set(open(os.path.join(OUT, 'train.txt')).read().split('\n'))):
        if not line:
            continue
        mask = line.replace(os.sep + 'images' + os.sep, os.sep + 'masks' + os.sep).replace('/images/', '/masks/')[:-4] + '.png'
        m = cv2.imread(mask, 0)
        lab = m[m != 255]
        crop = lab[lab > 0]
        out.append((line, mask, int(np.bincount(crop).argmax()) if crop.size >= 0.03 * S * S else 0))
    return out


def balanced(items):
    """Sampling weight per tile so that each class is drawn about equally often."""
    n = collections.Counter(c for _, _, c in items)
    w = np.array([1.0 / n[c] for _, _, c in items])
    return w / w.sum()


def train_forest(names, items):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(0)
    parts = [[] for _ in names]
    for ip, mp, _ in items:
        m = cv2.imread(mp, 0); f = methods.features(cv2.imread(ip))
        for c in range(len(names)):
            y, x = np.nonzero(m == c)
            if len(y):
                pick = rng.choice(len(y), min(len(y), 300), replace=False)
                parts[c].append(f[y[pick], x[pick]])
    data, lab = [], []
    for c, p in enumerate(parts):
        if p:
            a = np.concatenate(p)
            a = a[rng.choice(len(a), min(len(a), 60000), replace=False)]
            data.append(a); lab.append(np.full(len(a), c))
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=20, max_features='sqrt', n_jobs=-1, random_state=0)
    rf.fit(np.concatenate(data), np.concatenate(lab))
    joblib.dump(dict(model=rf, names=names), methods.path('rf'), compress=3)


def augmented(item, rng, crop=384):
    ip, mp, _ = item
    a, m = cv2.imread(ip), cv2.imread(mp, 0)
    side = int(crop * rng.uniform(0.8, 1.25))
    y, x = rng.integers(0, S - side + 1, 2)
    a = cv2.resize(a[y:y + side, x:x + side], (crop, crop), interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(m[y:y + side, x:x + side], (crop, crop), interpolation=cv2.INTER_NEAREST)
    turns = int(rng.integers(4))
    a, m = np.rot90(a, turns), np.rot90(m, turns)
    if rng.random() < 0.5:
        a, m = a[:, ::-1], m[:, ::-1]
    hsv = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-4, 4)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.4), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.6, 1.4), 0, 255)
    a = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return a, np.ascontiguousarray(m)


# the layer that names the crops, in each network
HEAD = dict(unet='head', deeplab='net.classifier.4', segformer='net.decode_head.classifier', dinov2='head.6')


def load_start(net, name, names, path):
    """Weights of an earlier model; the crop layer is copied crop by crop, matched by name."""
    import torch
    saved = torch.load(path, map_location='cpu', weights_only=True)
    mine = net.state_dict()
    for key, value in saved['state'].items():
        if key in (HEAD[name] + '.weight', HEAD[name] + '.bias'):
            for i, n in enumerate(names):
                if n in saved['names']:
                    mine[key][i] = value[saved['names'].index(n)]
        else:
            mine[key] = value
    net.load_state_dict(mine)


def train_network(name, names, items, steps, batch, start=None):
    import torch
    import torch.nn.functional as F
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    order = rng.choice(len(items), steps * batch, p=balanced(items))
    net = methods.network(name, len(names), pretrained=start is None)
    if start:
        load_start(net, name, names, start)
    net = net.to(dev).train()
    rate = RATE[name] * (0.3 if start else 1)                     # gentler when continuing an earlier model
    if name == 'deeplab':                                        # keep the pretrained batch statistics
        for m in net.net.backbone.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=rate, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.05)
    t0, total = time.time(), 0.0
    for i in range(steps):
        pairs = [augmented(items[k], rng) for k in order[i * batch:(i + 1) * batch]]
        x = torch.stack([methods.to_tensor(a) for a, _ in pairs]).to(dev)
        y = torch.from_numpy(np.stack([m for _, m in pairs]).astype(np.int64)).to(dev)
        opt.zero_grad()
        loss = F.cross_entropy(net(x), y, ignore_index=255)
        loss.backward(); opt.step(); sch.step()
        total += loss.item()
        if (i + 1) % 250 == 0 or i + 1 == steps:
            print(name, 'step', i + 1, '/', steps, 'loss %.3f' % (total / (i % 250 + 1)), 'minutes %.0f' % ((time.time() - t0) / 60), flush=True)
            total = 0.0
    torch.save(dict(state=net.cpu().state_dict(), names=names), methods.path(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('methods', nargs='+', choices=['unet', 'deeplab', 'segformer', 'dinov2', 'rf'])
    ap.add_argument('--steps', type=int, default=0, help='default 6000 (4000 for dinov2)')
    ap.add_argument('--batch', type=int, default=4)
    a = ap.parse_args()
    split = os.path.join(OUT, 'split.json')
    if not os.path.exists(split):
        raise SystemExit('Build the training tiles first: python -m field_crop_mapper.train_build')
    names = json.load(open(split))['names']
    items = training_tiles()
    os.makedirs(os.path.join(config.WORK, 'models'), exist_ok=True)
    for name in a.methods:
        print('training', name, 'on', len(items), 'tiles', flush=True)
        if name == 'rf':
            train_forest(names, items)
        else:
            train_network(name, names, items, a.steps or (4000 if name == 'dinov2' else 6000), a.batch)
        print('saved', methods.path(name), flush=True)


if __name__ == '__main__':
    main()
