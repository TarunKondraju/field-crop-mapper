"""Where the app reads images from and keeps its own files. Set by the command line or environment variables."""
import os

PACKAGE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get('FCM_DATA', 'data'))          # folder holding the orthomosaics
WORK = os.path.abspath(os.environ.get('FCM_WORK', 'workspace'))     # marks, image copies, training data, model
WEIGHTS = os.environ.get('FCM_WEIGHTS') or os.path.join(WORK, 'models', 'crop.pt')
