from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATABASE_DIR = PROJECT_ROOT / "database"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SQL_DIR = PROJECT_ROOT / "sql"

RAW_DATA_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "telco_churn_clean.csv"
DATABASE_PATH = DATABASE_DIR / "churn.db"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"
MODEL_RESULTS_PATH = REPORTS_DIR / "model_results.csv"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
DECISION_THRESHOLD_PATH = REPORTS_DIR / "decision_threshold.json"
BUSINESS_INSIGHTS_PATH = REPORTS_DIR / "business_insights.md"
MONITORING_REPORT_PATH = REPORTS_DIR / "monitoring_report.json"
FINAL_REPORT_PATH = REPORTS_DIR / "final_project_report.md"

TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SupportTickets",
    "ProductUsageScore",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REQUIRED_COLUMNS = [ID_COLUMN, *MODEL_FEATURES, TARGET]
