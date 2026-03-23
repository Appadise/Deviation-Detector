from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / 'data'
MODEL_DIR = DATA_DIR / 'models'
OUTPUT_DIR = DATA_DIR / 'outputs'
STATIC_DIR = APP_DIR / 'static'
ASSETS_DIR = STATIC_DIR / 'assets'
SAMPLES_DIR = APP_DIR / 'samples'
MODEL_FILE = MODEL_DIR / 'current_model.joblib'
METADATA_FILE = MODEL_DIR / 'current_model_metadata.json'
APP_TITLE = 'FlowGuard Local Starter Kit'
APP_VERSION = '1.0.0'
DEFAULT_CONTAMINATION = 0.05
DEFAULT_RANDOM_STATE = 42
MAX_CATEGORY_CARDINALITY = 40
TOP_ANOMALIES_PREVIEW = 25
SUPPORTED_FILE_EXTENSIONS = {'.csv'}

for directory in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, STATIC_DIR, ASSETS_DIR, SAMPLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
