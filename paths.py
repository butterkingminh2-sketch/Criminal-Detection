from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent #setting my base

#sub dirs
MODELS_DIR = BASE_DIR / "models"
FACES_DIR = BASE_DIR / "faces"
ALERTS_DIR = BASE_DIR / "alerts"
DB_DIR = BASE_DIR / "database"
LOG_DIR = BASE_DIR / "logs"

#model files
FACE_MODEL_PKL = BASE_DIR / "face_model.pkl"
YOLO_WEAPON_MODEL = MODELS_DIR / "best.pt"
CONFIG_FILE = BASE_DIR /"alert_config.txt"

#recheck if they exist
for d in [MODELS_DIR, FACES_DIR, ALERTS_DIR, DB_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)