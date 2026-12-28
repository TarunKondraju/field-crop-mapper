"""Local web server of Field Crop Mapper."""
import os, csv, json, io, sys, threading, traceback
import numpy as np, cv2
from flask import Flask, request, jsonify, send_file, send_from_directory
from . import config, core, copymarks, flights as fl_

app = Flask(__name__)
P = None
RESULT = None
BUSY = threading.Lock()

def png(a, ext='.png'):
    return send_file(io.BytesIO(cv2.imencode(ext, a)[1].tobytes()), mimetype='image/' + ext[1:])

def saved_path():
    # kept in the workspace, so nothing is written beside the source data
    return fl_.saved_file(P.ortho)

@app.errorhandler(Exception)
def failed(e):
    traceback.print_exc()
    return jsonify(error=str(e)), 400

@app.before_request
def local_only():
    # only this computer's own page may use the app
    if request.host.split(':')[0] not in ('localhost', '127.0.0.1'):
        return 'forbidden', 403
    if request.method == 'POST' and (not request.is_json or request.headers.get('Origin', request.host_url.rstrip('/')) != request.host_url.rstrip('/')):
        return 'forbidden', 403

@app.get('/')
def index():
    return send_from_directory(os.path.join(config.PACKAGE, 'static'), 'index.html')

@app.post('/browse')
def browse():
    import subprocess
    code = ("import tkinter as tk;from tkinter import filedialog as f;r=tk.Tk();r.withdraw();r.attributes('-topmost',True);"
            "import sys;print(f.asksaveasfilename(defaultextension=sys.argv[2],filetypes=[(sys.argv[1],'*'+sys.argv[2])]) if sys.argv[3]=='1' "
            "else f.askopenfilename(filetypes=[(sys.argv[1],'*'+sys.argv[2]),('All files','*.*')]))")
    d = request.get_json()
    ext = d.get('ext', '.tif')
    r = subprocess.run([sys.executable, '-c', code, ext.strip('.').upper() + ' file', ext, '1' if d.get('save') else '0'], capture_output=True, text=True)
    return jsonify(path=r.stdout.strip())

@app.post('/open')
def open_project():
    global P, RESULT
    d = request.get_json()
    flag = os.path.join(core.CACHE, 'opening.flag')      # background preparation waits while this exists
    os.makedirs(core.CACHE, exist_ok=True); open(flag, 'w').close()
    try:
        P = core.Project(d['ortho'].strip('" '), d.get('dsm', '').strip('" '), d.get('dtm', '').strip('" '), d.get('sowing', ''), float(d.get('gsd') or 0))
    finally:
        if os.path.exists(flag):
            os.remove(flag)
    RESULT = None
    saved = saved_path()
    return jsonify(w=P.w, h=P.h, height=P.height_source, saved=json.load(open(saved)) if os.path.exists(saved) else None)

@app.get('/image')
def image():
    return send_file(P.jpg, mimetype='image/jpeg')

@app.get('/flights')
def flights():
    return jsonify(fl_.flight_list())

@app.post('/siblings')
def siblings():
    dsm, dtm = fl_.height_files(request.get_json()['path'])
    return jsonify(dsm=dsm, dtm=dtm)

@app.post('/copymarks')
def copymarks_route():
    with BUSY:
        return jsonify(copymarks.copy_from(request.get_json()['path']))

@app.post('/bring')
def bring_route():
    with BUSY:
        return jsonify(copymarks.bring(request.get_json()['path']))

@app.post('/save')
def save():
    os.makedirs(os.path.dirname(saved_path()), exist_ok=True)
    json.dump(request.get_json(), open(saved_path(), 'w'))
    return jsonify(ok=True)

@app.post('/suggest')
def suggest():
    return jsonify(P.suggest([f['pts'] for f in request.get_json()['fields']]))

@app.post('/preview')
def preview():
    d = request.get_json()
    return png(P.preview([f['pts'] for f in d['fields']], d['th']))

@app.post('/plots')
def plots():
    d = request.get_json()
    return jsonify(P.find_plots([f['pts'] for f in d['fields']], d['th'], float(d.get('min_area', 4)), float(d.get('gap', 0.4))))

@app.get('/methods')
def method_list():
    from . import methods
    have = methods.available()
    out = [dict(id=k, label=v, ready=k in have) for k, v in methods.LABELS.items()]
    out.append(dict(id='together', label='All trained methods together', ready=len(have) >= 3))
    return jsonify(out)

@app.get('/progress')
def progress():
    from . import methods
    return jsonify(methods.PROGRESS)

JOB = dict(running=False, text='', done=0.0, ok=None)

def watch(proc, steps):
    import re
    last = ''
    for line in proc.stdout:
        print(line, end='')
        last = line.strip() or last
        m = re.search(r'step (\d+) / (\d+)', line)
        if line.startswith('STAGE '):
            JOB.update(text=line[6:].strip(), done={'Making': 0.02, 'Testing the pub': 0.1, 'Training': 0.15, 'Testing the new': 0.9}.get(
                next((k for k in ('Making', 'Testing the pub', 'Training', 'Testing the new') if line[6:].startswith(k)), ''), JOB['done']))
        elif m:
            JOB.update(text='Training, step %s of %s' % m.groups(), done=0.15 + 0.75 * int(m[1]) / int(m[2]))
    ok = proc.wait() == 0
    JOB.update(running=False, ok=ok, done=1.0 if ok else JOB['done'], text=last.replace('RESULT ', '') if ok else 'Training stopped: ' + last[-200:])

@app.post('/improve')
def improve():
    import subprocess
    from .improve import NETWORKS
    name = request.get_json().get('method')
    if name not in NETWORKS:
        raise ValueError('Only U-Net, DeepLabv3, SegFormer and DINOv2 can be improved here.')
    if JOB['running']:
        raise ValueError('Training is already running.')
    JOB.update(running=True, text='Starting', done=0.0, ok=None)
    env = dict(os.environ, FCM_DATA=config.DATA, FCM_WORK=config.WORK, PYTHONIOENCODING='utf-8')
    proc = subprocess.Popen([sys.executable, '-u', '-m', 'field_crop_mapper.improve', name], env=env, text=True, encoding='utf-8',
                            errors='replace', stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    threading.Thread(target=watch, args=(proc, 1500), daemon=True).start()
    return jsonify(ok=True)

@app.get('/improve/status')
def improve_status():
    return jsonify(JOB)

@app.post('/share')
def share_model():
    from . import share
    d = request.get_json()
    if d.get('consent') is not True:                  # first call: only say what would be sent
        return jsonify(summary=share.summary(d.get('method')))
    return jsonify(sent=share.share(d.get('method')))

@app.post('/run')
def run():
    global RESULT
    d = request.get_json()
    if not d['fields']:
        raise ValueError('Draw at least one field boundary first.')
    with BUSY:
        from . import methods
        methods.PROGRESS.update(text='Finding plants and soil', done=0.0)
        rows, overlay = P.results(d['fields'], d['plots'], d['th'], d.get('date', ''), d.get('method', 'yolo'))
    RESULT = (rows, overlay, d)
    return jsonify(rows=rows)

@app.get('/overlay')
def overlay():
    return png(RESULT[1])

@app.post('/shp/read')
def shp_read():
    return jsonify(P.read_shapes(request.get_json()['path']))

@app.post('/shp/write')
def shp_write():
    d = request.get_json()
    if not d['path'].lower().endswith('.shp'):
        raise ValueError('Choose a .shp file name.')
    P.write_shapes(d['path'], d['shapes'])
    return jsonify(ok=True)

@app.post('/export')
def export():
    """Table (CSV) and map (PNG) next to the chosen name."""
    path = request.get_json()['path']
    if not path.lower().endswith('.csv'):
        raise ValueError('Choose a .csv file name.')
    rows, over, d = RESULT
    cols = ['kind', 'name', 'crop', 'confidence', 'area_ha', 'soil_ha', 'stage', 'agree']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    a = over[..., 3:4].astype(np.float32) / 255
    m = (P.img * (1 - a) + over[..., :3] * a).astype(np.uint8)
    for s in d['fields'] + d['plots']:
        cv2.polylines(m, [np.round(np.array(s['pts'])).astype(np.int32)], True, (255, 255, 255), 2)
    for s, r in zip(d['fields'], rows):
        c = np.array(s['pts']).mean(0).astype(int)
        for i, t in enumerate([r['name'], '%s %.2f ha' % (r['crop'], r['area_ha']), r['stage']]):
            org = (int(c[0]) - 80, int(c[1]) + 30 * i)
            cv2.putText(m, t, org, 0, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(m, t, org, 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.splitext(path)[0] + '_map.png', m)
    return jsonify(ok=True)
