"""Shared configuration for the predictive-maintenance pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root (master folder)
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "engine_data.csv"
PREPARED_DIR = DATA_DIR / "prepared"                  # train/test splits (uploaded as a workflow artifact)
TRAIN_FILE = PREPARED_DIR / "train.csv"
TEST_FILE = PREPARED_DIR / "test.csv"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "best_model.joblib"
METADATA_FILE = MODEL_DIR / "model_metadata.json"
MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"   # local MLflow tracking store
MLFLOW_EXPERIMENT = "engine-predictive-maintenance"

# Column names exactly as they appear in the raw CSV -> clean snake_case names
EXPECTED_COLUMNS = {
    "Engine rpm": "engine_rpm",
    "Lub oil pressure": "lub_oil_pressure",
    "Fuel pressure": "fuel_pressure",
    "Coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "Coolant temp": "coolant_temp",
    "Engine Condition": "engine_condition",
}
TARGET = "engine_condition"                            # 1 = needs maintenance / faulty, 0 = normal
FEATURES = [c for c in EXPECTED_COLUMNS.values() if c != TARGET]

# Data-quality rule: coolant temperature above this is treated as a sensor spike and removed
MAX_PLAUSIBLE_COOLANT_TEMP = 150.0

TEST_SIZE = 0.20
RANDOM_STATE = 42
