# Customer Churn Prediction Pipeline

**Author:** Arbaj Akbar Shaikh (Roll No. 94)

End-to-end supervised ML pipeline (Python, scikit-learn, FastAPI) that predicts churn for a
subscription business and serves the best model through a REST API.

## Project structure
```
churn_pipeline/
├── data/                  # put telco_churn.csv here (sample_churn.csv = synthetic smoke-test data)
├── models/                # churn_model.joblib is written here by training
├── reports/               # metrics.json and model_curves.png are written here
├── scripts/make_sample_data.py
├── src/
│   ├── features.py        # cleaning + feature engineering
│   ├── pipeline.py        # imputation, scaling, one-hot encoding, model
│   ├── business.py        # cost/benefit metric and threshold search
│   ├── train.py           # tuning, evaluation, model selection, saving
│   ├── schemas.py         # request/response validation
│   └── app.py             # FastAPI service
└── tests/test_api.py
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Get the data
Download the **IBM Telco Customer Churn** CSV (Kaggle: `blastchar/telco-customer-churn`) and save it as
`data/telco_churn.csv`. No dataset handy? `python scripts/make_sample_data.py` creates a synthetic file
with the same columns at `data/sample_churn.csv`.

## 2. Train
```bash
python -m src.train --data data/telco_churn.csv
```

## 3. Serve
```bash
uvicorn src.app:app --reload
```
Interactive docs: http://127.0.0.1:8000/docs

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":5,
  "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
  "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
  "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
  "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
  "MonthlyCharges":95.5,"TotalCharges":470.2}'
```
Response:
```json
{"churn_probability":0.8123,"churn_prediction":1,"risk_level":"high","threshold":0.32,"model_name":"logistic_regression"}
```
Run tests (after training): `pytest -q`

## Design decisions
| Requirement | Implementation |
|---|---|
| Cleaning / missing values | `TotalCharges` blanks coerced to NaN, median-imputed; categoricals mode-imputed; duplicates and IDs dropped |
| One-hot encoding | `OneHotEncoder(handle_unknown="ignore")` so unseen categories never crash the API |
| 3+ engineered features | `tenure_group`, `avg_monthly_spend`, `charge_ratio` (price-increase signal), `num_services` |
| Scaling | `StandardScaler` on numeric columns |
| Models + tuning | Logistic Regression, Random Forest, Gradient Boosting; `GridSearchCV` with 5-fold stratified CV on ROC-AUC |
| Evaluation | ROC-AUC, PR-AUC, precision, recall, ROC/PR plots |
| Business-driven selection | Expected profit = `TP * save_rate * customer_value - contacted * offer_cost` (see `src/business.py`). The decision threshold and the winning model are chosen from out-of-fold predictions on the training set, so the test set is only used for final reporting |
| Deployment | Single serialized pipeline (features + preprocessing + model), so the API takes raw customer fields and training/serving cannot drift |

Tweak `OFFER_COST`, `SAVE_RATE`, `CUSTOMER_VALUE` in `src/business.py` to match your business case.
