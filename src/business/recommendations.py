import pandas as pd


def risk_category(probability: float) -> str:
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def recommend_action(row: pd.Series, probability: float) -> str:
    """
    Return a specific, accurate retention action based on the customer's
    actual risk drivers — not a generic message that conflates unrelated signals.
    """
    if probability < 0.40:
        return "✅ Low risk — maintain regular engagement and monitor for changes."

    tickets = int(row.get("SupportTickets", 0))
    tech_support = row.get("TechSupport", "")
    contract = row.get("Contract", "")
    monthly = float(row.get("MonthlyCharges", 0))
    tenure = int(row.get("tenure", 0))
    payment = row.get("PaymentMethod", "")

    # Many complaints — urgent service recovery needed
    if tickets >= 3:
        return (
            f"🚨 Customer has {tickets} support tickets — escalate to priority care "
            "and resolve all open issues within 24 hours to prevent churn."
        )

    # No tech support subscribed — upsell & educate
    if tech_support == "No" and contract == "Month-to-month":
        return (
            "🛠️ Customer has no Tech Support and is on a flexible contract — "
            "offer a bundled Tech Support + annual plan discount to increase stickiness."
        )

    if tech_support == "No":
        return (
            "🛠️ Customer has no Tech Support service — proactively offer a trial "
            "or discounted Tech Support add-on to improve product experience."
        )

    # Month-to-month contract — lock in with annual plan
    if contract == "Month-to-month":
        return (
            "📋 Month-to-month contract detected — offer an annual or two-year plan "
            "incentive (e.g. 1–2 months free) to increase long-term commitment."
        )

    # High monthly bill — discount or plan review
    if monthly >= 80:
        return (
            f"💰 High monthly charge (${monthly:.2f}) — offer a targeted 10–15% discount "
            "or a plan optimization review to improve perceived value."
        )

    # New customer — onboarding at risk
    if tenure <= 12:
        return (
            f"👋 New customer (tenure: {tenure} months) — schedule a proactive customer "
            "success check-in and send onboarding tips to build early loyalty."
        )

    # Manual payment friction — encourage autopay
    if payment == "Electronic check":
        return (
            "💳 Customer pays by electronic check — encourage automatic payment "
            "enrollment with a small loyalty benefit (e.g. waived fee or credit)."
        )

    return "📣 Assign to retention campaign with personalized value messaging based on usage history."


def add_business_outputs(data: pd.DataFrame, probabilities) -> pd.DataFrame:
    output = data.copy()
    output["churn_probability"] = probabilities
    output["risk_category"] = output["churn_probability"].map(risk_category)
    output["recommended_action"] = output.apply(
        lambda row: recommend_action(row, row["churn_probability"]), axis=1
    )
    return output
