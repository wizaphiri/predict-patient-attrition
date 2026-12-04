import json
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from .config import DEFAULT_THRESHOLD, METRICS_PATH, REPORT_DIR


def calculate_metrics(y_true, probabilities, threshold=DEFAULT_THRESHOLD):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }


def threshold_report(y_true, probabilities):
    return [
        {
            "threshold": t,
            "precision": calculate_metrics(y_true, probabilities, t)["precision"],
            "recall": calculate_metrics(y_true, probabilities, t)["recall"],
            "f1": calculate_metrics(y_true, probabilities, t)["f1"],
            "false_positives": calculate_metrics(y_true, probabilities, t)["false_positives"],
            "false_negatives": calculate_metrics(y_true, probabilities, t)["false_negatives"],
        }
        for t in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    ]


def save_metrics(metrics, thresholds):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_PATH
    path.write_text(json.dumps({
        "holdout_metrics": metrics,
        "threshold_analysis": thresholds,
    }, indent=2))
    return path
