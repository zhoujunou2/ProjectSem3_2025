"""Shared configuration for the ProjectSem3_2025 data and modelling pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Data generation / preprocessing settings
# ---------------------------------------------------------------------------
SEED = 42
DAYS = 2
INTERVAL_MIN = 30
SAMPLE_COUNT = DAYS * 24 * 60 // INTERVAL_MIN  # 96
START_TIMESTAMP = "2026-12-13 00:00:00"
MEDIAN_WINDOW = 5  # 2.5 hours at a 30-minute sampling interval

# ---------------------------------------------------------------------------
# Forecast setting and split
# ---------------------------------------------------------------------------
LOOKBACK = 24            # 12 hours of history
HORIZON = 24             # forecast 12 hours ahead
TRAIN_FRACTION = 0.8
TRAIN_END_INDEX = int(SAMPLE_COUNT * TRAIN_FRACTION)  # rows 0..75 are "train"
VALID_LAST_N = 24        # last 24 training origins are used for validation (capped by code)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"

RAW_CSV = RAW_DIR / "simulated_sensor_data.csv"
RAW_META = RAW_DIR / "simulated_sensor_data_meta.json"
PROCESSED_CSV = PROCESSED_DIR / "preprocessed_data.csv"
SCALER_JSON = PROCESSED_DIR / "scaler_params.json"
STATS_CSV = PROCESSED_DIR / "descriptive_statistics.csv"
METRICS_CSV = PROCESSED_DIR / "model_metrics.csv"
PREDICTIONS_CSV = PROCESSED_DIR / "test_predictions.csv"

MODEL_PATH = MODEL_DIR / "lstm_model.pt"
HISTORY_CSV = MODEL_DIR / "lstm_training_history.csv"

TARGETS = ["soil_moisture", "temperature"]
TARGET_COLUMNS_CLEAN = {
    "soil_moisture": "soil_moisture_pct_clean",
    "temperature": "temperature_c_clean",
}
TARGET_COLUMNS_NORM = {
    "soil_moisture": "soil_moisture_norm",
    "temperature": "temperature_norm",
}
TARGET_UNITS = {
    "soil_moisture": "%",
    "temperature": "degC",
}
