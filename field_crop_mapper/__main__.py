"""python -m field_crop_mapper --data FOLDER [--work FOLDER] [--port 8771]"""
import argparse, os, webbrowser, threading


def main():
    ap = argparse.ArgumentParser(prog='field_crop_mapper', description='Mark and map crops on drone orthomosaics.')
    ap.add_argument('--data', default=os.environ.get('FCM_DATA', 'data'), help='folder with orthomosaic GeoTIFFs')
    ap.add_argument('--work', default=os.environ.get('FCM_WORK', 'workspace'), help='folder for marks, training data and model')
    ap.add_argument('--port', type=int, default=8771)
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    os.environ['FCM_DATA'], os.environ['FCM_WORK'] = os.path.abspath(a.data), os.path.abspath(a.work)
    from .server import app                       # imported after the folders are set
    url = 'http://localhost:%d' % a.port
    print('Field Crop Mapper on', url, '\n  images:', os.environ['FCM_DATA'], '\n  workspace:', os.environ['FCM_WORK'])
    if not a.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    app.run(host='127.0.0.1', port=a.port, threaded=True)


if __name__ == '__main__':
    main()
