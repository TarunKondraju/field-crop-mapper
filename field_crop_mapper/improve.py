"""Continue training a published network on your own marks, and compare it before and after.
python -m field_crop_mapper.improve unet|deeplab|segformer|dinov2 [--steps 1500] [--batch 4]
The new model replaces workspace/models/<name>.pt; the old one is kept as <name>_previous.pt."""
import os, sys, json, glob, argparse, shutil, subprocess
import numpy as np, cv2
from . import config, core, methods, get_models, train_methods
from .train_build import OUT

NETWORKS = ('unet', 'deeplab', 'segformer', 'dinov2')


def test_pairs():
    """(images and masks to test on, what kind of test it is)."""
    split = json.load(open(os.path.join(OUT, 'split.json')))
    held = [f for f in split['flights'] if f['held_out']]
    if held:
        return [(lambda f=f: (core.load_image(f['path'], 0)[0], cv2.imread(os.path.join(OUT, 'full', '%03d.png' % f['id']), 0))) for f in held], \
            '%d flight(s) of a season kept out of training' % len(held)
    tiles = sorted(glob.glob(os.path.join(OUT, 'images', 'val', '*.jpg')))
    return [(lambda p=p: (cv2.imread(p), cv2.imread(os.path.join(OUT, 'masks', 'val', os.path.basename(p)[:-4] + '.png'), 0))) for p in tiles], \
        '%d tiles from the training flights (a weak test: mark a second season for a real one)' % len(tiles)


def score(model_file, name, names, pairs):
    """F1 per crop of the user's classes on the test pixels."""
    import torch
    saved = torch.load(model_file, map_location='cpu', weights_only=True)
    dev = methods._device()
    net = methods.network(name, len(saved['names']))
    net.load_state_dict(saved['state']); net.to(dev).eval()
    to_mine = np.array([names.index(n) if n in names else 0 for n in saved['names']], np.uint8)   # match crops by name

    def classes_of(a):
        with torch.no_grad():
            return net(methods.to_tensor(a)[None].to(dev))[0].argmax(0).cpu().numpy().astype(np.uint8)
    conf = np.zeros((len(names), len(names)), np.int64)
    for load in pairs:
        img, truth = load()
        pred = to_mine[methods._tiled(img, classes_of)]
        keep = truth != 255
        conf += np.bincount(truth[keep].astype(int) * len(names) + pred[keep], minlength=conf.size).reshape(conf.shape)
    out = {}
    for i, n in enumerate(names[1:], 1):
        if conf[i].sum():
            out[n] = round(float(2 * conf[i, i] / max(conf[i].sum() + conf[:, i].sum(), 1)), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('method', choices=NETWORKS)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=4)
    a = ap.parse_args()
    name = a.method
    get_models.fetch(name)
    print('STAGE Making training tiles from your marks', flush=True)
    subprocess.run([sys.executable, '-m', 'field_crop_mapper.train_build'], check=True)
    names = json.load(open(os.path.join(OUT, 'split.json')))['names']
    items = train_methods.training_tiles()
    if not items:
        raise SystemExit('No training tiles: mark some crops first.')
    pairs, kind = test_pairs()
    start = get_models.base_path(name)
    print('STAGE Testing the published model on your data', flush=True)
    before = score(start, name, names, pairs) if pairs else {}
    target = methods.path(name)
    previous = target[:-3] + '_previous.pt'
    if os.path.exists(target):
        shutil.copy2(target, previous)
    print('STAGE Training', flush=True)
    train_methods.train_network(name, names, items, a.steps, a.batch, start=start)
    print('STAGE Testing the new model', flush=True)
    after = score(target, name, names, pairs) if pairs else {}
    split = json.load(open(os.path.join(OUT, 'split.json')))
    card = dict(method=name, classes=names, steps=a.steps, tiles=len(items), flights=len(split['flights']), test=kind,
                f1_before=before, f1_after=after, started_from=get_models.manifest()['files'][name + '.pt']['sha256'],
                sha256=get_models.fingerprint(target))
    json.dump(card, open(os.path.join(config.WORK, 'models', name + '_card.json'), 'w'), indent=1)
    mean = lambda d: sum(d.values()) / len(d) if d else 0
    print('RESULT mean F1 before %.2f, after %.2f, on %s' % (mean(before), mean(after), kind), flush=True)


if __name__ == '__main__':
    main()
