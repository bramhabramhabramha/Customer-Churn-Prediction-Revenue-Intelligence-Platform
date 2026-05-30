# Customer Churn Prediction & Revenue Intelligence Platform

> **End-to-end Data Science portfolio project** — predicts customer churn, quantifies revenue at risk, explains churn drivers with SHAP, recommends targeted retention actions, and exposes predictions through a FastAPI REST endpoint.

---

## 📌 Live Demo

| Service | Command | URL |
|---|---|---|
| Streamlit Dashboard | `streamlit run app/streamlit_app.py` | http://localhost:8501 |
| FastAPI REST API | `uvicorn api.main:app --reload` | http://localhost:8000/docs |

---

## 🗂️ Project Structure

```
├── api/                        FastAPI REST prediction endpoint
│   └── main.py
├── app/
│   └── streamlit_app.py        5-page interactive dashboard
├── data/
│   ├── raw/                    Place telco_customer_churn.csv here
│   └── processed/              Auto-generated cleaned dataset
├── database/
│   └── churn.db                Auto-generated SQLite database
├── models/
│   ├── churn_model.joblib      Auto-generated trained pipeline
│   └── preprocessor.joblib
├── notebooks/
│   ├── 01_data_cleaning_and_validation.ipynb
│   ├── 02_sql_business_analysis.ipynb
│   └── 03_eda_statistics_modeling.ipynb
├── reports/
│   ├── model_metrics.json      All 7 model comparison results
│   ├── feature_importance.csv  SHAP / coefficient feature drivers
│   ├── decision_threshold.json Tuned outreach threshold
│   ├── business_insights.md    Written retention recommendations
│   └── figures/                EDA charts (auto-generated)
├── sql/                        SQLite business analysis queries
├── src/
│   ├── analysis.py             EDA, statistical tests, charts
│   ├── config.py               Paths, feature lists, constants
│   ├── business/
│   │   └── recommendations.py  Risk categories + retention actions
│   ├── data/
│   │   └── make_dataset.py     Data loading, cleaning, fallback
│   ├── database/
│   │   └── build_database.py   SQLite ingestion + SQL analysis
│   ├── explainability/
│   │   └── explain.py          SHAP / coefficient explanations
│   ├── features/
│   │   └── build_features.py   Preprocessing pipeline
│   ├── models/
│   │   ├── train_model.py      7-model comparison + selection
│   │   └── predict.py          Batch scoring
│   └── monitoring/
│       └── run_monitoring.py   Population Stability Index drift
├── tests/
│   └── test_data_pipeline.py   Smoke tests
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ✨ What This Project Demonstrates

| Skill | Details |
|---|---|
| **Data Engineering** | Telco CSV ingestion, missing-value imputation, type casting, fallback synthetic dataset |
| **SQL Analysis** | SQLite DB, business queries (churn by contract/payment, revenue at risk) |
| **Machine Learning** | 7 models benchmarked: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost |
| **Model Selection** | Composite score (60% F2 + 40% ROC-AUC) — prioritises catching churners while rewarding discrimination |
| **Threshold Tuning** | Optimal outreach threshold chosen by F2-score on a held-out validation set |
| **Explainability** | SHAP (LinearExplainer / TreeExplainer) → per-customer churn drivers with business context |
| **Business Logic** | Rule-based retention action engine mapped to model outputs |
| **Monitoring** | Population Stability Index drift detection on 5 key numeric features |
| **Streamlit App** | Dashboard, Segment Analysis, Predict (single + batch), Explainability, Monitoring |
| **REST API** | FastAPI `/predict` endpoint with Pydantic validation and OpenAPI docs |
| **Testing** | Pytest smoke tests for the data pipeline |

---

## 🤖 Model Comparison (All 7 Models)

| Model | Recall | ROC-AUC | F1 | Composite |
|---|---|---|---|---|
| 🏆 **Logistic Regression** | **0.789** | **0.842** | 0.618 | **0.763** |
| Random Forest | 0.767 | 0.843 | 0.637 | 0.763 |
| CatBoost | 0.770 | 0.843 | 0.629 | 0.761 |
| Decision Tree | 0.791 | 0.830 | 0.617 | 0.758 |
| LightGBM | 0.765 | 0.836 | 0.633 | 0.758 |
| XGBoost | 0.741 | 0.834 | 0.622 | 0.746 |
| Gradient Boosting | 0.519 | 0.845 | 0.584 | 0.651 |

> **Selection rationale** — Composite Score = 0.60 × F2 + 0.40 × ROC-AUC.  
> F2 prioritises recall (catching churners) while still penalising excessive false alarms.  
> ROC-AUC rewards overall discrimination and breaks ties between similar models.

---

## 📊 Top Churn Drivers

| Rank | Driver | Importance |
|---|---|---|
| 1 | Product Usage Score | 0.532 |
| 2 | Monthly Charges | 0.463 |
| 3 | Support Tickets | 0.434 |
| 4 | Internet Service: Fiber optic | 0.376 |
| 5 | Tenure (months) | 0.342 |
| 6 | Internet Service: DSL | 0.302 |
| 7 | Contract: Two year | 0.194 |
| 8 | Total Charges | 0.175 |

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Set up environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Add dataset *(optional — fallback data is built-in)*

Place the IBM Telco Customer Churn CSV at:

```
data/raw/telco_customer_churn.csv
```

If the file is not present, the pipeline generates a deterministic synthetic Telco-style dataset with the same schema and business structure.

Download from Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### 4. Run the full pipeline

```bash
# Clean and build processed data
python src/data/make_dataset.py

# Build SQLite database + SQL business analysis
python src/database/build_database.py

# EDA, statistical tests, charts
python src/analysis.py

# Train all 7 models, compare, select best, tune threshold
python src/models/train_model.py

# Run monitoring drift report
python src/monitoring/run_monitoring.py
```

### 5. Launch the app

```bash
# Dashboard (port 8501)
streamlit run app/streamlit_app.py

# REST API (port 8000) — open http://localhost:8000/docs
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Run tests

```bash
pytest tests/ -v
```

---

## 🌐 REST API

The FastAPI endpoint accepts a JSON payload and returns churn probability, risk category, and recommended action.

**Endpoint:** `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
    "SupportTickets": 2,
    "ProductUsageScore": 15.0
  }'
```

**Response:**
```json
{
  "churn_probability": 0.78,
  "risk_category": "High",
  "recommended_action": "Immediate outreach — high churn risk"
}
```

Interactive docs: http://localhost:8000/docs

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `pandas`, `numpy` | Data manipulation |
| `scikit-learn` | ML pipeline, preprocessing, model evaluation |
| `xgboost`, `lightgbm`, `catboost` | Gradient boosting models |
| `shap` | Model explainability |
| `scipy` | Statistical tests |
| `streamlit`, `plotly` | Interactive dashboard |
| `fastapi`, `uvicorn` | REST API |
| `joblib` | Model serialization |
| `pytest` | Testing |

---

## 🗓️ Roadmap / Future Work

- [ ] Dockerize both services (`Dockerfile` + `docker-compose.yml`)
- [ ] Deploy to Streamlit Cloud / Hugging Face Spaces
- [ ] Add SHAP waterfall plots for individual customer explanations
- [ ] Hyperparameter tuning with Optuna
- [ ] A/B test simulation for retention strategy ROI

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
