from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

DATA_PATH = DATA_DIR / "appointment_no_show_synthetic.csv"
MODEL_PATH = MODEL_DIR / "appointment_no_show_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
METRICS_PATH = REPORT_DIR / "holdout_metrics.json"
MODEL_COMPARISON_PATH = REPORT_DIR / "model_comparison.csv"

TARGET = "no_show"
DATE_COLUMN = "appointment_datetime"
PATIENT_ID_COLUMN = "patient_id"
PREDICTION_HORIZON_DAYS = 7
DEFAULT_THRESHOLD = 0.50
RANDOM_STATE = 42
TEST_FRACTION = 0.20
CV_SPLITS = 4

NUMERIC_FEATURES = [
    "age", "booking_lead_days", "appointment_hour",
    "appointment_day_of_week", "appointment_month", "is_weekend",
    "prior_appointment_count", "prior_no_show_count", "prior_no_show_rate",
    "prior_attendance_rate", "prior_cancellation_count",
    "days_since_last_attended",
]
CATEGORICAL_FEATURES = [
    "sex", "facility", "service_type", "appointment_type",
    "area", "transport_access", "phone_contactable",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
