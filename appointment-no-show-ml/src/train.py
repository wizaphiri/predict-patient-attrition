import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from .config import (
    DATA_PATH, DATE_COLUMN, TARGET, FEATURES, TEST_FRACTION, CV_SPLITS,
    RANDOM_STATE, MODEL_DIR, MODEL_PATH, METADATA_PATH,
    MODEL_COMPARISON_PATH, DEFAULT_THRESHOLD,
)
from .evaluate import calculate_metrics, threshold_report, save_metrics
from .features import build_model_features
from .preprocessing import build_pipeline


def load_training_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=[DATE_COLUMN])
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(f"Target '{TARGET}' must contain only 0 and 1.")
    return df.sort_values(DATE_COLUMN).reset_index(drop=True)


def chronological_split(df):
    split_idx = int(len(df) * (1 - TEST_FRACTION))
    train_df, test_df = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
    if train_df[TARGET].nunique() < 2 or test_df[TARGET].nunique() < 2:
        raise ValueError("Train and holdout partitions must both contain both target classes.")
    return train_df, test_df


def get_candidate_models():
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=250, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120, learning_rate=.08, l2_regularization=1.0,
            random_state=RANDOM_STATE
        ),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data not found: {DATA_PATH}. Run `python -m src.data` first.")
    df = load_training_data()
    train_df, test_df = chronological_split(df)
    X_train, y_train = build_model_features(train_df), train_df[TARGET]
    X_test, y_test = build_model_features(test_df), test_df[TARGET]

    # Ordered folds: validation blocks always occur after their training blocks.
    cv = TimeSeriesSplit(n_splits=CV_SPLITS)
    models = {}
    results = []

    for name, estimator in get_candidate_models().items():
        pipeline = build_pipeline(estimator)
        try:
            scores = cross_val_score(
                pipeline, X_train, y_train, cv=cv,
                scoring="average_precision", n_jobs=1, error_score="raise"
            )
            models[name] = pipeline
            results.append({
                "model": name,
                "cv_average_precision_mean": float(np.mean(scores)),
                "cv_average_precision_std": float(np.std(scores)),
                "fold_scores": [float(s) for s in scores],
            })
            print(f"{name}: Average Precision {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")
        except Exception as exc:
            warnings.warn(f"Skipping {name}: {exc}")

    if not results:
        raise RuntimeError("No model trained successfully.")

    comparison = pd.DataFrame(results).sort_values(
        "cv_average_precision_mean", ascending=False
    )
    best_name = comparison.iloc[0]["model"]
    best_model = models[best_name].fit(X_train, y_train)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(y_test, probabilities, DEFAULT_THRESHOLD)
    thresholds = threshold_report(y_test, probabilities)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "selected_model": best_name,
        "target": TARGET,
        "prediction_horizon_days": 7,
        "features": FEATURES,
        "threshold": DEFAULT_THRESHOLD,
        "training_rows": int(len(train_df)),
        "holdout_rows": int(len(test_df)),
        "train_end_datetime": str(train_df[DATE_COLUMN].max()),
        "holdout_start_datetime": str(test_df[DATE_COLUMN].min()),
        "note": "Synthetic development data only; validate on representative real data.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    save_metrics(metrics, thresholds)

    print(f"\nSelected model: {best_name}")
    print("Holdout metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"\nSaved pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
