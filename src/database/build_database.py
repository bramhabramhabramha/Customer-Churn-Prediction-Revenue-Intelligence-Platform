import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BUSINESS_INSIGHTS_PATH, DATABASE_PATH, PROCESSED_DATA_PATH, SQL_DIR
from src.data.make_dataset import build_dataset


INSIGHT_QUERIES = {
    "Total customers": "SELECT COUNT(*) AS total_customers FROM customers;",
    "Overall churn rate": "SELECT ROUND(AVG(churn_flag) * 100, 2) AS churn_rate_percent FROM customers;",
    "Revenue at risk": "SELECT ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_at_risk FROM customers;",
    "Churn by contract": """
        SELECT Contract, COUNT(*) AS customers, ROUND(AVG(churn_flag) * 100, 2) AS churn_rate_percent
        FROM customers GROUP BY Contract ORDER BY churn_rate_percent DESC;
    """,
    "Churn by payment method": """
        SELECT PaymentMethod, COUNT(*) AS customers, ROUND(AVG(churn_flag) * 100, 2) AS churn_rate_percent
        FROM customers GROUP BY PaymentMethod ORDER BY churn_rate_percent DESC;
    """,
}


def build_database():
    if not PROCESSED_DATA_PATH.exists():
        data = build_dataset()
    else:
        data = pd.read_csv(PROCESSED_DATA_PATH)

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    db_data = data.copy()
    db_data["churn_flag"] = db_data["Churn"].map({"No": 0, "Yes": 1})
    db_data["estimated_lifetime_value"] = db_data["MonthlyCharges"] * db_data["tenure"].clip(lower=1)

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("PRAGMA journal_mode=OFF;")
        connection.execute("PRAGMA synchronous=OFF;")
        db_data.to_sql("customers", connection, if_exists="replace", index=False)

    write_sql_examples()
    write_business_insights()
    print(f"Built SQLite database: {DATABASE_PATH}")


def write_sql_examples():
    SQL_DIR.mkdir(parents=True, exist_ok=True)
    sql_path = SQL_DIR / "business_analysis.sql"
    sql_path.write_text(
        """-- Customer Churn Prediction & Revenue Intelligence SQL Analysis

-- Total customers
SELECT COUNT(*) AS total_customers FROM customers;

-- Overall churn rate
SELECT ROUND(AVG(churn_flag) * 100, 2) AS churn_rate_percent FROM customers;

-- Churn by contract type
SELECT Contract, COUNT(*) AS customers, ROUND(AVG(churn_flag) * 100, 2) AS churn_rate_percent
FROM customers
GROUP BY Contract
ORDER BY churn_rate_percent DESC;

-- Churn by payment method
SELECT PaymentMethod, COUNT(*) AS customers, ROUND(AVG(churn_flag) * 100, 2) AS churn_rate_percent
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate_percent DESC;

-- Average monthly charge of churned customers
SELECT ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge_churned
FROM customers
WHERE churn_flag = 1;

-- Monthly revenue currently at risk from churned customers
SELECT ROUND(SUM(CASE WHEN churn_flag = 1 THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_at_risk
FROM customers;

-- High-risk customer segments
SELECT Contract, PaymentMethod, InternetService, COUNT(*) AS customers,
       ROUND(AVG(churn_flag) * 100, 2) AS churn_rate_percent,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge
FROM customers
GROUP BY Contract, PaymentMethod, InternetService
HAVING COUNT(*) >= 20
ORDER BY churn_rate_percent DESC, customers DESC
LIMIT 15;
""",
        encoding="utf-8",
    )


def write_business_insights():
    lines = ["# Business Insights\n"]
    with sqlite3.connect(DATABASE_PATH) as connection:
        for title, query in INSIGHT_QUERIES.items():
            frame = pd.read_sql_query(query, connection)
            lines.append(f"## {title}\n")
            lines.append(dataframe_to_markdown(frame))
            lines.append("\n")
    BUSINESS_INSIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUSINESS_INSIGHTS_PATH.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.to_numpy()]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


if __name__ == "__main__":
    build_database()
