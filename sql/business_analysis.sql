-- Customer Churn Prediction & Revenue Intelligence SQL Analysis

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
