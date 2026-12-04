# predict-patient-attrition
model evaluation for predicting likelihood of patient attrition with binary classification on synthetic clinical data

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt

python -m src.data
python -m src.train

streamlit run app.py
