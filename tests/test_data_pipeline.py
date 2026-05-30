import pandas as pd

from src.config import MODEL_FEATURES
from src.data.make_dataset import clean_telco_data, generate_telco_style_data
from src.features.build_features import build_preprocessor, split_features_target


def test_clean_data_handles_blank_total_charges():
    data = generate_telco_style_data(n_rows=25)
    data.loc[0, "TotalCharges"] = " "
    cleaned = clean_telco_data(data)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert set(cleaned["Churn"].unique()).issubset({"Yes", "No"})


def test_preprocessor_handles_model_features():
    data = clean_telco_data(generate_telco_style_data(n_rows=50))
    X, y = split_features_target(data)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X, y)
    assert list(X.columns) == MODEL_FEATURES
    assert transformed.shape[0] == len(data)

