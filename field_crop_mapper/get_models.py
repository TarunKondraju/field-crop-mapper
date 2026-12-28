"""Download the published models into the workspace.  python -m field_crop_mapper.get_models [unet segformer ...]
Each file is checked against the fingerprint in models.json. A model you already have is left alone (--force replaces it)."""
import os, json, hashlib, argparse, shutil, urllib.request
from . import config, methods

REPO = 'TarunKondraju/field-crop-mapper'


def manifest():
    return json.load(open(os.path.join(config.PACKAGE, 'models.json')))


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def base_path(name):
    """The untouched published copy, which improving starts from."""
    return os.path.join(config.WORK, 'models', 'base', os.path.basename(methods.path(name)))


def fetch(name, force=False):
    m = manifest()
    file = 'crop.pt' if name == 'yolo' else os.path.basename(methods.path(name))
    want = m['files'][file]['sha256']
    base = base_path(name)
    if not (os.path.exists(base) and fingerprint(base) == want):
        os.makedirs(os.path.dirname(base), exist_ok=True)
        url = 'https://github.com/%s/releases/download/%s/%s' % (REPO, m['release'], file)
        print('downloading', url, '(%.0f MB)' % (m['files'][file]['bytes'] / 1e6), flush=True)
        urllib.request.urlretrieve(url, base + '.part')
        if fingerprint(base + '.part') != want:
            os.remove(base + '.part')
            raise SystemExit('The downloaded %s does not match its fingerprint; nothing was installed.' % file)
        os.replace(base + '.part', base)
    if force or not os.path.exists(methods.path(name)):
        shutil.copy2(base, methods.path(name))
        print('installed', methods.path(name))
    else:
        print('kept your own', methods.path(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('methods', nargs='*', help='default: all of ' + ' '.join(methods.LABELS))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    for name in a.methods or list(methods.LABELS):
        fetch(name, a.force)


if __name__ == '__main__':
    main()
