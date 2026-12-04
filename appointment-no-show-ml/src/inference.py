import json
import joblib
import pandas as pd
from .config import MODEL_PATH, METADATA_PATH, DEFAULT_THRESHOLD
from .features import build_model_features


def load_model(model_path=MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run `python -m src.train`.")
    return joblib.load(model_path)


def load_metadata(metadata_path=METADATA_PATH):
    return json.loads(metadata_path.read_text()) if metadata_path.exists() else {
        "threshold": DEFAULT_THRESHOLD
    }


def risk_signals(record):
    """Heuristic indicators only; these are not SHAP values or causal explanations."""
    signals = []
    if float(record.get("prior_no_show_rate", 0) or 0) >= .30:
        signals.append("Higher historical no-show rate")
    if int(record.get("prior_no_show_count", 0) or 0) >= 2:
        signals.append("Two or more previous no-shows")
    if record.get("transport_access") == "Difficult":
        signals.append("Reported transport access difficulty")
    if record.get("phone_contactable") == "No":
        signals.append("May be difficult to reach by phone")
    if float(record.get("days_since_last_attended", 365) or 365) > 180:
        signals.append("Long interval since last attended visit")
    return signals or ["No high-risk indicators identified by these simple rules"]


def predict_no_show(record, model=None, threshold=None):
    """Predict one appointment; history fields must be as-of the prediction cut-off."""
    model = model or load_model()
    metadata = load_metadata()
    threshold = metadata.get("threshold", DEFAULT_THRESHOLD) if threshold is None else threshold
    X = build_model_features(pd.DataFrame([record]))
    probability = float(model.predict_proba(X)[0, 1])
    predicted = int(probability >= threshold)
    risk_band = "High" if probability >= .70 else "Moderate" if probability >= .40 else "Low"
    return {
        "no_show_probability": probability,
        "risk_band": risk_band,
        "predicted_no_show": predicted,
        "threshold": float(threshold),
        "risk_signals": risk_signals(record),
        "interpretation": (
            "Consider supportive appointment confirmation or reminder outreach."
            if predicted else
            "Continue standard appointment reminders; a low score does not guarantee attendance."
        ),
    }
