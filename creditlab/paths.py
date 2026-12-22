import os
from pathlib import Path

def model_path():
    if os.getenv("MODEL_PATH"):
        return Path(os.environ["MODEL_PATH"])
    selected = Path("artifacts/selected/model.joblib")
    return selected if selected.is_file() else Path("artifacts/model.joblib")
