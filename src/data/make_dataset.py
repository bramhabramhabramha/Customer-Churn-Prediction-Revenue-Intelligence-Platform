import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH, REQUIRED_COLUMNS


def _choice(rng, values, size, probabilities=None):
    return rng.choice(values, size=size, p=probabilities)


def generate_telco_style_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, size=n_rows)
    contract = _choice(rng, ["Month-to-month", "One year", "Two year"], n_rows, [0.55, 0.25, 0.20])
    internet = _choice(rng, ["DSL", "Fiber optic", "No"], n_rows, [0.36, 0.44, 0.20])
    payment = _choice(
        rng,
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n_rows,
        [0.35, 0.18, 0.23, 0.24],
    )
    monthly_base = np.where(internet == "Fiber optic", 78, np.where(internet == "DSL", 55, 25))
    monthly_charges = monthly_base + rng.normal(0, 13, n_rows) + np.where(contract == "Month-to-month", 5, -4)
    monthly_charges = np.clip(monthly_charges, 18, 120).round(2)
    support_tickets = rng.poisson(np.where(internet == "Fiber optic", 2.1, 1.1), n_rows)
    usage = np.clip(rng.normal(62, 18, n_rows) + np.where(contract == "Two year", 8, 0), 0, 100).round(1)

    logit = (
        -1.8
        + (contract == "Month-to-month") * 1.25
        + (payment == "Electronic check") * 0.55
        + (internet == "Fiber optic") * 0.40
        + (tenure < 12) * 0.85
        + (monthly_charges > 80) * 0.45
        + (support_tickets >= 3) * 0.55
        - (contract == "Two year") * 1.05
        - (usage > 75) * 0.35
        - (tenure > 36) * 0.50
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability, n_rows)

    no_internet = internet == "No"
    data = pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(1, n_rows + 1)],
            "gender": _choice(rng, ["Female", "Male"], n_rows),
            "SeniorCitizen": rng.binomial(1, 0.16, n_rows),
            "Partner": _choice(rng, ["Yes", "No"], n_rows, [0.48, 0.52]),
            "Dependents": _choice(rng, ["Yes", "No"], n_rows, [0.30, 0.70]),
            "tenure": tenure,
            "PhoneService": _choice(rng, ["Yes", "No"], n_rows, [0.91, 0.09]),
            "MultipleLines": _choice(rng, ["Yes", "No", "No phone service"], n_rows, [0.42, 0.49, 0.09]),
            "InternetService": internet,
            "OnlineSecurity": np.where(no_internet, "No internet service", _choice(rng, ["Yes", "No"], n_rows, [0.36, 0.64])),
            "OnlineBackup": np.where(no_internet, "No internet service", _choice(rng, ["Yes", "No"], n_rows, [0.44, 0.56])),
            "DeviceProtection": np.where(no_internet, "No internet service", _choice(rng, ["Yes", "No"], n_rows, [0.43, 0.57])),
            "TechSupport": np.where(no_internet, "No internet service", _choice(rng, ["Yes", "No"], n_rows, [0.35, 0.65])),
            "StreamingTV": np.where(no_internet, "No internet service", _choice(rng, ["Yes", "No"], n_rows, [0.50, 0.50])),
            "StreamingMovies": np.where(no_internet, "No internet service", _choice(rng, ["Yes", "No"], n_rows, [0.50, 0.50])),
            "Contract": contract,
            "PaperlessBilling": _choice(rng, ["Yes", "No"], n_rows, [0.59, 0.41]),
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": (monthly_charges * np.maximum(tenure, 1) + rng.normal(0, 25, n_rows)).round(2),
            "SupportTickets": support_tickets,
            "ProductUsageScore": usage,
            "Churn": np.where(churn == 1, "Yes", "No"),
        }
    )
    data.loc[data["tenure"] == 0, "TotalCharges"] = 0.0
    return data


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [column.strip() for column in cleaned.columns]

    if "customerID" not in cleaned.columns:
        cleaned["customerID"] = [f"CUST-{i:05d}" for i in range(1, len(cleaned) + 1)]

    cleaned = cleaned.drop_duplicates(subset=["customerID"], keep="first")

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce").fillna(0).astype(int)
    cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].fillna(cleaned["MonthlyCharges"].median())
    estimated_total = cleaned["MonthlyCharges"] * cleaned["tenure"].clip(lower=1)
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(estimated_total)

    if "SupportTickets" not in cleaned.columns:
        cleaned["SupportTickets"] = np.where(cleaned["Contract"].eq("Month-to-month"), 2, 1)
    if "ProductUsageScore" not in cleaned.columns:
        cleaned["ProductUsageScore"] = np.clip(100 - cleaned["tenure"].rsub(72).abs() + cleaned["MonthlyCharges"] / 4, 0, 100)

    text_columns = cleaned.select_dtypes(include=["object"]).columns
    for column in text_columns:
        cleaned[column] = cleaned[column].astype(str).str.strip()

    cleaned["Churn"] = cleaned["Churn"].replace({"1": "Yes", "0": "No", "True": "Yes", "False": "No"})
    cleaned = cleaned[REQUIRED_COLUMNS]
    return cleaned


def build_dataset(raw_path: Path = RAW_DATA_PATH, output_path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_path.exists():
        data = pd.read_csv(raw_path)
        source = raw_path
    else:
        data = generate_telco_style_data()
        source = "deterministic Telco-style fallback data"

    cleaned = clean_telco_data(data)
    cleaned.to_csv(output_path, index=False)
    print(f"Built processed dataset from {source}: {output_path} ({len(cleaned):,} rows)")
    return cleaned


def main():
    parser = argparse.ArgumentParser(description="Create the cleaned Telco churn dataset.")
    parser.add_argument("--raw-path", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output-path", type=Path, default=PROCESSED_DATA_PATH)
    args = parser.parse_args()
    build_dataset(args.raw_path, args.output_path)


if __name__ == "__main__":
    main()
