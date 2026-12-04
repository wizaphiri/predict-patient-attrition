import pandas as pd
from .config import DATE_COLUMN, FEATURES


def build_model_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build model predictors. Historical predictors must be precomputed as-of cutoff."""
    df = data.copy()
    if DATE_COLUMN not in df:
        raise ValueError(f"Required column '{DATE_COLUMN}' is missing.")
    dt = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if dt.isna().any():
        raise ValueError(f"'{DATE_COLUMN}' contains missing or invalid datetimes.")

    df["appointment_hour"] = dt.dt.hour
    df["appointment_day_of_week"] = dt.dt.dayofweek
    df["appointment_month"] = dt.dt.month
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise ValueError(f"Missing required model feature columns: {missing}")
    return df[FEATURES].copy()
