import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_FEATURES, MONITORING_REPORT_PATH, NUMERIC_FEATURES, PROCESSED_DATA_PATH
from src.data.make_dataset import build_dataset, clean_telco_data
from src.models.predict import predict_customers


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()
    if reference.empty or current.empty:
        return 0.0
    quantiles = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(quantiles) <= 2:
        return 0.0
    ref_counts, _ = np.histogram(reference, bins=quantiles)
    cur_counts, _ = np.histogram(current, bins=quantiles)
    ref_pct = np.maximum(ref_counts / max(ref_counts.sum(), 1), 0.001)
    cur_pct = np.maximum(cur_counts / max(cur_counts.sum(), 1), 0.001)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def monitor(current_path: Path | None = None) -> dict:
    if not PROCESSED_DATA_PATH.exists():
        reference = build_dataset()
    else:
        reference = pd.read_csv(PROCESSED_DATA_PATH)

    if current_path:
        current = clean_telco_data(pd.read_csv(current_path))
    else:
        current = reference.sample(frac=0.30, random_state=7).copy()

    predictions = predict_customers(current)
    drift = {
        feature: population_stability_index(reference[feature], current[feature])
        for feature in NUMERIC_FEATURES
        if feature in MODEL_FEATURES
    }
    report = {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "average_churn_probability": float(predictions["churn_probability"].mean()),
        "high_risk_customers": int((predictions["risk_category"] == "High").sum()),
        "numeric_feature_psi": drift,
        "drift_flag": any(value >= 0.20 for value in drift.values()),
        "notes": "PSI >= 0.20 is treated as a meaningful drift warning.",
    }
    MONITORING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MONITORING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Monitoring report saved to {MONITORING_REPORT_PATH}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run basic model monitoring checks.")
    parser.add_argument("--current-path", type=Path, default=None, help="Optional CSV with current customer data.")
    args = parser.parse_args()
    monitor(args.current_path)


if __name__ == "__main__":
    main()
