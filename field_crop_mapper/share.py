"""Offer an improved model to the project. Nothing is sent without your yes.
python -m field_crop_mapper.share unet [--yes] [--dry-run]
It uploads the model file and its score card to a public release on YOUR GitHub account and opens a request on the
project, where the maintainer decides. Needs the GitHub tool "gh", signed in (gh auth login).
Only networks are accepted: they load as plain numbers, so a shared file cannot run code on anyone's computer."""
import os, json, time, shutil, argparse, subprocess
from . import config, methods, get_models
from .improve import NETWORKS

REPO = get_models.REPO


def files(name):
    model = methods.path(name)
    card = os.path.join(config.WORK, 'models', name + '_card.json')
    if not (os.path.exists(card) and os.path.exists(model)):
        raise RuntimeError('Improve this model first; there is nothing new to share.')
    info = json.load(open(card))
    if info['sha256'] != get_models.fingerprint(model):
        raise RuntimeError('The model has changed since its score card was written. Improve it again.')
    return model, card, info


def summary(name):
    """What would be sent, in words, for the user to agree to."""
    model, card, info = files(name)
    return ('This uploads %s (%.0f MB) and its score card to a PUBLIC release on your GitHub account, and opens a request on %s.\n'
            'The card holds: method, crop names (%s), number of flights and tiles, and accuracy before and after.\n'
            'No images, file names, folders or coordinates are sent.'
            % (os.path.basename(model), os.path.getsize(model) / 1e6, REPO, ', '.join(info['classes'][1:])))


def share(name, dry_run=False):
    model, card, info = files(name)
    gh = shutil.which('gh')
    if not gh and not dry_run:
        raise RuntimeError('Install the GitHub tool (https://cli.github.com) and run "gh auth login" first.')

    def run(*args, capture=False):
        if dry_run:
            print('would run: gh', ' '.join(args))
            return 'your-account' if capture else ''
        r = subprocess.run([gh, *args], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError('GitHub said: ' + (r.stderr or r.stdout).strip()[-300:])
        return r.stdout.strip()

    me = run('api', 'user', '-q', '.login', capture=True)
    mine = REPO if me == REPO.split('/')[0] else me + '/' + REPO.split('/')[1]
    if mine != REPO:
        run('repo', 'fork', REPO, '--clone=false')
    tag = 'community-%s-%s' % (name, time.strftime('%Y%m%d%H%M'))
    run('release', 'create', tag, model, card, '-R', mine, '-t', tag, '-n', 'Model improved with Field Crop Mapper')
    body = 'Model: https://github.com/%s/releases/tag/%s\n\n```json\n%s\n```' % (mine, tag, json.dumps(info, indent=1))
    url = run('issue', 'create', '-R', REPO, '-t', 'Model submission: %s (%s)' % (methods.LABELS[name], ', '.join(info['classes'][1:])), '-b', body)
    return url or tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('method', choices=NETWORKS)
    ap.add_argument('--yes', action='store_true', help='agree without being asked')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    print(summary(a.method))
    if not (a.yes or a.dry_run) and input('Send it? Type yes: ').strip().lower() != 'yes':
        raise SystemExit('Nothing was sent.')
    print(share(a.method, a.dry_run))


if __name__ == '__main__':
    main()
