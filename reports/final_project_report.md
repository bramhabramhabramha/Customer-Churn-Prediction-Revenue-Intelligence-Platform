# Customer Churn Prediction & Revenue Intelligence Platform

## Business Problem

The company is losing customers and needs a repeatable way to identify which customers are likely to churn, understand why they are at risk, estimate revenue exposure, and prioritize retention actions.

## Dataset

This project uses a Telecom customer churn dataset with customer profile, service usage, billing, contract, payment, support, and churn outcome fields.

Rows analyzed: **7,043**

## Key Business Insights

- Overall churn rate is **26.5%** with a 95% confidence interval of **25.5% to 27.6%**.
- Monthly revenue currently associated with churned customers is **$139,131**.
- Highest-risk contract segment: **Month-to-month** at **42.7% churn**.
- Month-to-month customers should be prioritized for annual-plan incentives and customer success outreach.
- Customers with support friction or no tech support should receive fast service recovery actions.

## Statistical Conclusions

- Contract type and churn are statistically associated using a chi-square test, p-value **5.863e-258**.
- Monthly charges differ between churned and retained customers using Welch's t-test, p-value **8.592e-73**.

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
