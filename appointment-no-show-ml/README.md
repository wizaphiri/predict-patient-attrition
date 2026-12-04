Appointment No-Show Prediction
A machine-learning project predicting whether a scheduled patient appointment will be missed.

Target: `no_show = 1` when the patient does not attend and has not cancelled/rescheduled in advance; `no_show = 0` when attended. Advance cancellations/reschedules are excluded from the binary model.

Prediction point: 7 days before the appointment. Every predictor must be available by that cut-off.

Setup

bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run

bash
python -m src.data
python -m src.train
streamlit run app.py
```

Structure

- `src/config.py`: paths, target, features and modelling settings
- `src/data.py`: reproducible synthetic appointment-history generator
- `src/features.py`: calendar feature construction
- `src/preprocessing.py`: leakage-safe preprocessing pipeline
- `src/train.py`: chronological split, time-series CV, model selection and persistence
- `src/evaluate.py`: holdout and threshold metrics
- `src/inference.py`: reusable single-appointment prediction function
- `app.py`: Streamlit individual-patient interface and CSV preview placeholder

Modelling notes

The candidate models are Logistic Regression, Random Forest, Extra Trees and HistGradientBoosting. They are compared using Average Precision (area under the precision-recall curve). Preprocessing is fitted inside each pipeline and therefore inside each cross-validation fold. The latest 20% of appointment dates are reserved as a chronological holdout set.

The saved joblib artifact contains the complete preprocessing and classifier pipeline. The configured threshold is a starting point, not an operationally validated decision threshold. Review precision, recall, false positives, false negatives and intervention capacity before choosing a threshold.

Production safeguards

- Generate historical features as-of the seven-day prediction timestamp.
- Never use actual attendance, eventual cancellation status, post-appointment notes or other future information as predictors.
- Retain natural no-show prevalence in validation/test data; do not balance the holdout set.
- Use chronological evaluation. Consider patient-grouped temporal validation for repeated patient records.
- Review model performance and error rates across relevant patient groups.
- Use risk scores only to support respectful outreach, never to deny or deprioritise care.
- Do not commit identifiable patient data, credentials or real health records to GitHub.

Synthetic-data warning: the included dataset and its metrics are artificial. They do not demonstrate real-world clinical performance.
