import joblib
import pandas as pd

from src.business.recommendations import add_business_outputs
from src.config import MODEL_FEATURES, MODEL_PATH


def load_model(model_path=MODEL_PATH):
    return joblib.load(model_path)


def predict_customers(data: pd.DataFrame, model_path=MODEL_PATH) -> pd.DataFrame:
    model = load_model(model_path)
    features = data[MODEL_FEATURES].copy()
    probabilities = model.predict_proba(features)[:, 1]
    return add_business_outputs(data, probabilities)

