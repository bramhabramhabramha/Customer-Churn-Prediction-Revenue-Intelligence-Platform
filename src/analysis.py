import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FINAL_REPORT_PATH, PROCESSED_DATA_PATH, REPORTS_DIR
from src.data.make_dataset import build_dataset


def run_analysis() -> dict:
    if not PROCESSED_DATA_PATH.exists():
        data = build_dataset()
    else:
        data = pd.read_csv(PROCESSED_DATA_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    data = data.copy()
    data["churn_flag"] = data["Churn"].map({"No": 0, "Yes": 1})

    summary = build_statistical_summary(data)
    create_eda_figures(data)
    write_final_report(data, summary)

    (REPORTS_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Analysis summary saved to {REPORTS_DIR / 'analysis_summary.json'}")
    print(f"Final project report saved to {FINAL_REPORT_PATH}")
    return summary


def build_statistical_summary(data: pd.DataFrame) -> dict:
    contingency = pd.crosstab(data["Contract"], data["Churn"])
    chi2, p_value, _, _ = stats.chi2_contingency(contingency)

    churned = data.loc[data["Churn"] == "Yes", "MonthlyCharges"]
    retained = data.loc[data["Churn"] == "No", "MonthlyCharges"]
    t_stat, t_p_value = stats.ttest_ind(churned, retained, equal_var=False)

    ci_low, ci_high = stats.binomtest(int(data["churn_flag"].sum()), len(data)).proportion_ci(confidence_level=0.95)
    charge_diff = float(churned.mean() - retained.mean())
    charge_se = np.sqrt(churned.var(ddof=1) / len(churned) + retained.var(ddof=1) / len(retained))
    charge_ci = stats.t.interval(0.95, df=min(len(churned), len(retained)) - 1, loc=charge_diff, scale=charge_se)

    return {
        "rows": int(len(data)),
        "churn_rate": float(data["churn_flag"].mean()),
        "monthly_revenue_at_risk": float(data.loc[data["Churn"] == "Yes", "MonthlyCharges"].sum()),
        "statistical_tests": {
            "contract_vs_churn_chi_square": {"chi2": float(chi2), "p_value": float(p_value)},
            "monthly_charges_churn_t_test": {"t_statistic": float(t_stat), "p_value": float(t_p_value)},
            "churn_rate_95_ci": {"lower": float(ci_low), "upper": float(ci_high)},
            "monthly_charge_difference_95_ci": {"lower": float(charge_ci[0]), "upper": float(charge_ci[1])},
        },
    }


def create_eda_figures(data: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.countplot(data=data, x="Churn")
    plt.title("Churn Distribution")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "churn_distribution.png")
    plt.close()

    plt.figure(figsize=(9, 5))
    sns.boxplot(data=data, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges by Churn Status")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "monthly_charges_vs_churn.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    segment = data.groupby("Contract", as_index=False)["churn_flag"].mean()
    segment["churn_rate_percent"] = segment["churn_flag"] * 100
    sns.barplot(data=segment, x="Contract", y="churn_rate_percent")
    plt.title("Churn Rate by Contract Type")
    plt.ylabel("Churn Rate (%)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "contract_churn_rate.png")
    plt.close()

    plt.figure(figsize=(9, 5))
    tenure_segment = data.copy()
    tenure_segment["tenure_band"] = pd.cut(tenure_segment["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49+"])
    tenure_summary = tenure_segment.groupby("tenure_band", observed=False)["churn_flag"].mean().mul(100).reset_index()
    sns.barplot(data=tenure_summary, x="tenure_band", y="churn_flag")
    plt.title("Churn Rate by Tenure Band")
    plt.xlabel("Tenure Band (months)")
    plt.ylabel("Churn Rate (%)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "tenure_churn_rate.png")
    plt.close()

    plt.figure(figsize=(9, 5))
    ticket_segment = data.copy()
    ticket_segment["ticket_band"] = pd.cut(ticket_segment["SupportTickets"], [-1, 0, 2, 4, 20], labels=["0", "1-2", "3-4", "5+"])
    ticket_summary = ticket_segment.groupby("ticket_band", observed=False)["churn_flag"].mean().mul(100).reset_index()
    sns.barplot(data=ticket_summary, x="ticket_band", y="churn_flag")
    plt.title("Churn Rate by Support Ticket Band")
    plt.xlabel("Support Tickets")
    plt.ylabel("Churn Rate (%)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "support_tickets_churn_rate.png")
    plt.close()

    numeric = data[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "SupportTickets", "ProductUsageScore", "churn_flag"]]
    plt.figure(figsize=(9, 7))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "correlation_heatmap.png")
    plt.close()

    revenue = data.groupby("Contract").apply(lambda group: group.loc[group["Churn"].eq("Yes"), "MonthlyCharges"].sum(), include_groups=False)
    revenue = revenue.reset_index(name="revenue_at_risk")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=revenue, x="Contract", y="revenue_at_risk")
    plt.title("Monthly Revenue Lost by Contract Segment")
    plt.xlabel("Contract")
    plt.ylabel("Monthly Revenue at Risk")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "revenue_loss_by_contract.png")
    plt.close()


def write_final_report(data: pd.DataFrame, summary: dict):
    churn_rate = summary["churn_rate"] * 100
    revenue_at_risk = summary["monthly_revenue_at_risk"]
    contract_rates = data.groupby("Contract")["churn_flag"].mean().mul(100).sort_values(ascending=False)
    chi_p = summary["statistical_tests"]["contract_vs_churn_chi_square"]["p_value"]
    t_p = summary["statistical_tests"]["monthly_charges_churn_t_test"]["p_value"]
    ci = summary["statistical_tests"]["churn_rate_95_ci"]

    report = f"""# Customer Churn Prediction & Revenue Intelligence Platform

## Business Problem

The company is losing customers and needs a repeatable way to identify which customers are likely to churn, understand why they are at risk, estimate revenue exposure, and prioritize retention actions.

## Dataset

This project uses a Telecom customer churn dataset with customer profile, service usage, billing, contract, payment, support, and churn outcome fields.

Rows analyzed: **{len(data):,}**

## Key Business Insights

- Overall churn rate is **{churn_rate:.1f}%** with a 95% confidence interval of **{ci['lower'] * 100:.1f}% to {ci['upper'] * 100:.1f}%**.
- Monthly revenue currently associated with churned customers is **${revenue_at_risk:,.0f}**.
- Highest-risk contract segment: **{contract_rates.index[0]}** at **{contract_rates.iloc[0]:.1f}% churn**.
- Month-to-month customers should be prioritized for annual-plan incentives and customer success outreach.
- Customers with support friction or no tech support should receive fast service recovery actions.

## Statistical Conclusions

- Contract type and churn are statistically associated using a chi-square test, p-value **{chi_p:.4g}**.
- Monthly charges differ between churned and retained customers using Welch's t-test, p-value **{t_p:.4g}**.

## Model And Explainability

The modeling pipeline compares Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. The final model is selected using churn-focused recall first, then ROC-AUC and F1-score. Explainability outputs identify global churn drivers and customer-level reasons in the Streamlit app.

## Business Recommendations

- New or low-tenure customers: onboarding support and proactive check-ins.
- High-bill customers: targeted discount or plan optimization review.
- Month-to-month customers: annual contract incentive or loyalty bundle.
- Support-issue customers: priority service recovery within 48 hours.
- Electronic-check customers: automatic payment migration incentive.

## Limitations And Next Steps

- Docker packaging and external hosting are intentionally left for later.
- Model performance can improve further through threshold tuning, more historical usage data, and real retention outcome labels.
- Production deployment should add scheduled monitoring, retraining triggers, and secure data access controls.
"""
    FINAL_REPORT_PATH.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    run_analysis()
