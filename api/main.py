"""
Customer Churn Prediction & Revenue Intelligence Platform
FastAPI Backend — REST API for churn prediction

Endpoints
---------
GET  /health          — liveness check
GET  /model-info      — selected model name, threshold, metrics
POST /predict         — single-customer churn prediction
POST /predict-batch   — batch prediction from uploaded CSV file
"""

import io
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Bootstrap project root so src.* imports work when running from /api
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.business.recommendations import recommend_action, risk_category
from src.config import (
    DECISION_THRESHOLD_PATH,
    METRICS_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
)
from src.data.make_dataset import clean_telco_data
from src.explainability.explain import explain_customer

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "REST API for the Customer Churn Prediction & Revenue Intelligence Platform. "
        "Predict churn probability, risk category, and recommended retention action "
        "for individual customers or a batch CSV upload."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------
_model = None
_threshold: float = 0.50


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifact not found. Run `python src/models/train_model.py` first.",
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def get_threshold() -> float:
    global _threshold
    if DECISION_THRESHOLD_PATH.exists():
        data = json.loads(DECISION_THRESHOLD_PATH.read_text(encoding="utf-8"))
        _threshold = float(data.get("threshold", 0.50))
    return _threshold


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class CustomerInput(BaseModel):
    """All fields required for a single-customer churn prediction."""

    customerID: str = Field(default="API-CUSTOMER", description="Optional customer identifier")

    # Numeric
    SeniorCitizen: int = Field(0, ge=0, le=1)
    tenure: int = Field(12, ge=0, le=72, description="Months as customer")
    MonthlyCharges: float = Field(65.0, ge=0.0)
    TotalCharges: float = Field(780.0, ge=0.0)
    SupportTickets: int = Field(0, ge=0, le=20)
    ProductUsageScore: float = Field(50.0, ge=0.0, le=100.0)

    # Categorical
    gender: str = Field("Male", description="Male | Female")
    Partner: str = Field("No", description="Yes | No")
    Dependents: str = Field("No", description="Yes | No")
    PhoneService: str = Field("Yes", description="Yes | No")
    MultipleLines: str = Field("No", description="Yes | No | No phone service")
    InternetService: str = Field("Fiber optic", description="DSL | Fiber optic | No")
    OnlineSecurity: str = Field("No", description="Yes | No | No internet service")
    OnlineBackup: str = Field("No", description="Yes | No | No internet service")
    DeviceProtection: str = Field("No", description="Yes | No | No internet service")
    TechSupport: str = Field("No", description="Yes | No | No internet service")
    StreamingTV: str = Field("No", description="Yes | No | No internet service")
    StreamingMovies: str = Field("No", description="Yes | No | No internet service")
    Contract: str = Field("Month-to-month", description="Month-to-month | One year | Two year")
    PaperlessBilling: str = Field("Yes", description="Yes | No")
    PaymentMethod: str = Field(
        "Electronic check",
        description="Electronic check | Mailed check | Bank transfer (automatic) | Credit card (automatic)",
    )


class PredictionResponse(BaseModel):
    customerID: str
    churn_probability: float
    risk_category: str
    retention_decision: str
    recommended_action: str
    top_churn_drivers: list[dict]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_drivers(model, row_df: pd.DataFrame) -> list[dict]:
    """Return top 5 churn drivers for a single customer row."""
    try:
        explanation = explain_customer(model, row_df)
        return [
            {
                "feature": str(r["feature"]).replace("cat__", "").replace("num__", ""),
                "contribution": round(float(r["contribution"]), 4),
            }
            for _, r in explanation.iterrows()
        ]
    except Exception:
        return []


def _predict_single(customer: CustomerInput) -> PredictionResponse:
    model = get_model()
    threshold = get_threshold()

    row = pd.DataFrame([customer.model_dump()])
    # Add required Churn column for compatibility with feature extraction
    row["Churn"] = "No"
    feature_df = row[MODEL_FEATURES]

    probability = float(model.predict_proba(feature_df)[:, 1][0])
    category = risk_category(probability)
    decision = "Outreach" if probability >= threshold else "Monitor"
    action = recommend_action(row.iloc[0], probability)
    drivers = _build_drivers(model, feature_df)

    return PredictionResponse(
        customerID=customer.customerID,
        churn_probability=round(probability, 4),
        risk_category=category,
        retention_decision=decision,
        recommended_action=action,
        top_churn_drivers=drivers,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"], summary="Liveness check")
def health():
    """Returns OK when the API is running."""
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.get("/model-info", tags=["System"], summary="Model metadata and metrics")
def model_info():
    """Returns the selected model name, decision threshold, and full metrics table."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found. Run train_model.py first.")
    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    payload["decision_threshold"] = get_threshold()
    return payload


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"], summary="Predict churn for a single customer")
def predict(customer: CustomerInput):
    """
    Accepts a single customer's feature data and returns:
    - **churn_probability** — model score (0–1)
    - **risk_category** — High / Medium / Low
    - **retention_decision** — Outreach or Monitor
    - **recommended_action** — specific business action
    - **top_churn_drivers** — top 5 features driving the prediction
    """
    return _predict_single(customer)


@app.post("/predict-batch", tags=["Prediction"], summary="Batch prediction from CSV upload")
async def predict_batch(file: UploadFile = File(..., description="CSV file with customer data")):
    """
    Upload a CSV file containing multiple customers. Returns a CSV with predictions appended.

    Required columns: all MODEL_FEATURES columns (same schema as the Telco dataset).
    Missing columns will be filled with defaults where possible.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    model = get_model()
    threshold = get_threshold()

    contents = await file.read()
    try:
        raw = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    try:
        cleaned = clean_telco_data(raw)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Data cleaning failed: {exc}")

    missing = [col for col in MODEL_FEATURES if col not in cleaned.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required columns: {missing}")

    probabilities = model.predict_proba(cleaned[MODEL_FEATURES])[:, 1]
    output = cleaned.copy()
    output["churn_probability"] = probabilities.round(4)
    output["risk_category"] = output["churn_probability"].map(risk_category)
    output["retention_decision"] = output["churn_probability"].map(
        lambda p: "Outreach" if p >= threshold else "Monitor"
    )
    output["recommended_action"] = output.apply(
        lambda row: recommend_action(row, row["churn_probability"]), axis=1
    )

    csv_bytes = output.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=churn_predictions.csv"},
    )


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
