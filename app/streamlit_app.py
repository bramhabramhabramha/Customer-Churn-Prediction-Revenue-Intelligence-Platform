import sys
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.business.recommendations import add_business_outputs, recommend_action, risk_category
from src.config import CATEGORICAL_FEATURES, DECISION_THRESHOLD_PATH, FEATURE_IMPORTANCE_PATH, METRICS_PATH, MODEL_FEATURES, MODEL_PATH, PROCESSED_DATA_PATH
from src.data.make_dataset import build_dataset, clean_telco_data
from src.explainability.explain import explain_customer
from src.models.predict import predict_customers
from src.monitoring.run_monitoring import population_stability_index


st.set_page_config(page_title="Churn Revenue Intelligence", layout="wide")

PRIMARY = "#5b8ff9"
RISK_COLORS = {"Low": "#2fb344", "Medium": "#f59f00", "High": "#e03131"}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: #171b22;
        border: 1px solid #2a303a;
        border-radius: 8px;
        padding: 14px 16px;
    }
    div[data-testid="stMetricLabel"] p {font-size: 0.86rem;}
    .insight-box {
        background: #171b22;
        border: 1px solid #2a303a;
        border-radius: 8px;
        padding: 16px;
        min-height: 112px;
    }
    .risk-high {color: #ff8787; font-weight: 700;}
    .risk-medium {color: #ffd43b; font-weight: 700;}
    .risk-low {color: #69db7c; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    if not PROCESSED_DATA_PATH.exists():
        return build_dataset()
    return pd.read_csv(PROCESSED_DATA_PATH)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model artifact not found. Run `python src/models/train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_threshold() -> float:
    if not DECISION_THRESHOLD_PATH.exists():
        return 0.50
    return float(pd.read_json(DECISION_THRESHOLD_PATH, typ="series")["threshold"])


_FEATURE_DISPLAY_NAMES = {
    # Numeric
    "SeniorCitizen": "Senior Citizen",
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly Charges",
    "TotalCharges": "Total Charges",
    "SupportTickets": "Support Tickets",
    "ProductUsageScore": "Product Usage Score",
    # Categorical
    "gender": "Gender",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
}


def clean_feature_label(feature: str) -> str:
    """Convert internal feature name (e.g. cat__InternetService_DSL) to a
    readable label (e.g. 'Internet Service: DSL').  Numeric features get their
    display name only (e.g. 'Monthly Charges')."""
    if feature.startswith("num__"):
        raw = feature[5:]
        return _FEATURE_DISPLAY_NAMES.get(raw, raw)

    if feature.startswith("cat__"):
        raw = feature[5:]  # e.g. "InternetService_DSL"
        # Find the matching feature name (longest prefix match)
        best_key = ""
        best_display = ""
        for key, display in _FEATURE_DISPLAY_NAMES.items():
            if raw.startswith(key + "_") and len(key) > len(best_key):
                best_key = key
                best_display = display
        if best_key:
            category_val = raw[len(best_key) + 1:]  # e.g. "DSL", "Fiber optic"
            return f"{best_display}: {category_val}"
        # fallback — strip underscores
        return raw.replace("_", " ")

    # No prefix — already clean
    return _FEATURE_DISPLAY_NAMES.get(feature, feature.replace("_", " "))


def get_driver_direction(feature_name: str, contribution: float, customer_row: pd.Series) -> str:
    if feature_name.startswith("num__"):
        base_feature = feature_name[5:]
        val = customer_row[base_feature]
        if base_feature == "ProductUsageScore":
            if val < 20:
                desc = f"Very Low usage ({val:.0f})"
            elif val < 50:
                desc = f"Low usage ({val:.0f})"
            elif val > 80:
                desc = f"High usage ({val:.0f})"
            else:
                desc = f"Moderate usage ({val:.0f})"
        elif base_feature == "tenure":
            if val < 6:
                desc = f"Very short tenure ({val:.0f} mo)"
            elif val < 18:
                desc = f"Short tenure ({val:.0f} mo)"
            elif val > 48:
                desc = f"Long tenure ({val:.0f} mo)"
            else:
                desc = f"Tenure ({val:.0f} mo)"
        elif base_feature == "MonthlyCharges":
            if val < 30:
                desc = f"Low monthly charges (${val:.2f})"
            elif val > 80:
                desc = f"High monthly charges (${val:.2f})"
            else:
                desc = f"Monthly charges (${val:.2f})"
        elif base_feature == "TotalCharges":
            desc = f"Total charges (${val:.2f})"
        elif base_feature == "SupportTickets":
            if val == 0:
                desc = "No support tickets"
            elif val >= 3:
                desc = f"High support tickets ({val:.0f})"
            else:
                desc = f"Support tickets ({val:.0f})"
        elif base_feature == "SeniorCitizen":
            desc = "Senior citizen" if val == 1 else "Non-senior citizen"
        else:
            desc = f"{base_feature}: {val}"
        return f"↑ {desc}" if contribution > 0 else f"↓ {desc}"
            
    elif feature_name.startswith("cat__"):
        matched_feature = None
        category_val = None
        for f in CATEGORICAL_FEATURES:
            prefix = f"cat__{f}_"
            if feature_name.startswith(prefix):
                matched_feature = f
                category_val = feature_name[len(prefix):]
                break
        if matched_feature and category_val:
            if matched_feature == "Contract":
                if category_val == "Month-to-month":
                    desc = "Month-to-month contract"
                elif category_val == "One year":
                    desc = "1-year contract"
                elif category_val == "Two year":
                    desc = "2-year contract"
                else:
                    desc = f"{category_val} contract"
            elif matched_feature == "InternetService":
                if category_val == "Fiber optic":
                    desc = "Fiber optic internet"
                elif category_val == "DSL":
                    desc = "DSL internet"
                elif category_val == "No":
                    desc = "No internet service"
                else:
                    desc = f"{category_val} internet"
            elif matched_feature == "PaymentMethod":
                if category_val == "Electronic check":
                    desc = "Paying via Electronic Check"
                elif "automatic" in category_val.lower():
                    desc = f"Auto-pay ({category_val.split(' (')[0]})"
                else:
                    desc = category_val
            elif matched_feature in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]:
                short_name = matched_feature.replace("Online", "").replace("Device", "").replace("Tech", "Tech ")
                if category_val == "Yes":
                    desc = f"Has {short_name}"
                elif category_val == "No":
                    desc = f"No {short_name}"
                else:
                    desc = f"No internet ({short_name} N/A)"
            else:
                desc = f"{matched_feature}: {category_val}"
            if contribution < 0:
                desc = f"{desc} (lower risk)"
            else:
                desc = f"{desc} (higher risk)"
            return f"↑ {desc}" if contribution > 0 else f"↓ {desc}"
    return f"↑ {clean_feature_label(feature_name)}" if contribution > 0 else f"↓ {clean_feature_label(feature_name)}"


def style_plot(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f0f10",
        plot_bgcolor="#0f0f10",
        font_color="#d8e2f0",
        title_font_size=18,
        margin=dict(l=20, r=20, t=54, b=35),
    )
    return fig


def format_segment_summary(summary: pd.DataFrame, group_col: str) -> pd.DataFrame:
    formatted = summary.copy()
    formatted["customers"] = formatted["customers"].map(lambda value: f"{value:,}")
    formatted["churn_rate"] = formatted["churn_rate"].map(lambda value: f"{value:.1f}%")
    formatted["monthly_revenue"] = formatted["monthly_revenue"].map(lambda value: f"${value:,.0f}")
    # Rename columns to proper display names
    formatted = formatted.rename(columns={
        group_col: _FEATURE_DISPLAY_NAMES.get(group_col, group_col.replace("_", " ").title()),
        "customers": "Customers",
        "churn_rate": "Churn Rate",
        "monthly_revenue": "Monthly Revenue",
    })
    return formatted


def score_customers(data: pd.DataFrame) -> pd.DataFrame | None:
    if not MODEL_PATH.exists():
        return None
    return predict_customers(data)


def metric_cards(data: pd.DataFrame):
    churn_flag = data["Churn"].map({"No": 0, "Yes": 1})
    revenue_at_risk = data.loc[data["Churn"] == "Yes", "MonthlyCharges"].sum()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers", f"{len(data):,}")
    col2.metric("Churn Rate", f"{churn_flag.mean() * 100:.1f}%")
    col3.metric("Monthly Revenue at Risk", f"${revenue_at_risk:,.0f}")
    col4.metric("Avg Monthly Charge", f"${data['MonthlyCharges'].mean():,.2f}")


def dashboard_page(data: pd.DataFrame):
    st.title("Customer Churn Prediction & Revenue Intelligence")
    metric_cards(data)
    data = data.copy()
    data["churn_flag"] = data["Churn"].map({"No": 0, "Yes": 1})
    scored = score_customers(data)

    left, right = st.columns(2)
    with left:
        contract = data.groupby("Contract", as_index=False)["churn_flag"].mean()
        contract["Churn Rate"] = contract["churn_flag"] * 100
        fig = px.bar(contract, x="Contract", y="Churn Rate", text=contract["Churn Rate"].map(lambda value: f"{value:.1f}%"), title="Churn by Contract", color_discrete_sequence=[PRIMARY])
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_plot(fig), use_container_width=True)
    with right:
        payment = data.groupby("PaymentMethod", as_index=False)["churn_flag"].mean()
        payment["Churn Rate"] = payment["churn_flag"] * 100
        fig = px.bar(
            payment, x="PaymentMethod", y="Churn Rate",
            text=payment["Churn Rate"].map(lambda value: f"{value:.1f}%"),
            title="Churn by Payment Method",
            color_discrete_sequence=[PRIMARY],
            labels={"PaymentMethod": "Payment Method"},
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_plot(fig), use_container_width=True)

    if scored is not None:
        st.subheader("Current Retention Queue")
        risk_counts = scored["risk_category"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0).reset_index()
        risk_counts.columns = ["Risk", "Customers"]
        col1, col2 = st.columns([1, 2])
        with col1:
            st.plotly_chart(style_plot(px.pie(risk_counts, names="Risk", values="Customers", color="Risk", color_discrete_map=RISK_COLORS, title="Predicted Risk Mix")), use_container_width=True)
        with col2:
            high_risk = scored.query("risk_category == 'High'").sort_values("churn_probability", ascending=False)
            display_high_risk = high_risk[["customerID", "Contract", "PaymentMethod", "MonthlyCharges", "churn_probability", "recommended_action"]].head(10).copy()
            display_high_risk = display_high_risk.rename(columns={
                "customerID": "Customer ID",
                "Contract": "Contract",
                "PaymentMethod": "Payment Method",
                "MonthlyCharges": "Monthly Charges",
                "churn_probability": "Churn Probability",
                "recommended_action": "Recommended Action",
            })
            st.dataframe(
                display_high_risk.style.format({"Monthly Charges": "${:,.2f}", "Churn Probability": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )

    box_data = data.copy()
    box_data["Churn Status"] = box_data["Churn"].map({"No": "No Churn", "Yes": "Churned"})
    st.plotly_chart(
        style_plot(px.box(
            box_data, x="Churn Status", y="MonthlyCharges", color="Churn Status",
            title="Monthly Charges vs Churn Status",
            labels={"MonthlyCharges": "Monthly Charges ($)", "Churn Status": ""},
            color_discrete_map={"No Churn": "#5b8ff9", "Churned": "#e03131"},
            category_orders={"Churn Status": ["No Churn", "Churned"]},
        )),
        use_container_width=True,
    )

    st.subheader("Executive Readout")
    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='insight-box'><b>Main churn signal</b><br>Month-to-month contracts show the highest churn rate and should be the first retention segment.</div>", unsafe_allow_html=True)
    c2.markdown("<div class='insight-box'><b>Revenue signal</b><br>Churned customers have higher monthly charges, so discounts and plan reviews are financially justified.</div>", unsafe_allow_html=True)
    c3.markdown("<div class='insight-box'><b>Action signal</b><br>Prioritize high-risk customers with support issues, high bills, and no long-term contract.</div>", unsafe_allow_html=True)


def segments_page(data: pd.DataFrame):
    st.title("Segment Analysis")
    # Map raw column names to display labels for the dropdown
    _SEGMENT_OPTIONS = {
        "Contract": "Contract",
        "PaymentMethod": "Payment Method",
        "InternetService": "Internet Service",
        "tenure_band": "Tenure Band",
    }
    group_label = st.selectbox("Segment", list(_SEGMENT_OPTIONS.values()))
    group_by = {v: k for k, v in _SEGMENT_OPTIONS.items()}[group_label]

    segment_data = data.copy()
    segment_data["tenure_band"] = pd.cut(
        segment_data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"],
    )
    segment_data["churn_flag"] = segment_data["Churn"].map({"No": 0, "Yes": 1})
    summary = (
        segment_data.groupby(group_by, observed=False)
        .agg(customers=("customerID", "count"), churn_rate=("churn_flag", "mean"), monthly_revenue=("MonthlyCharges", "sum"))
        .reset_index()
    )
    summary["churn_rate"] = summary["churn_rate"] * 100
    st.dataframe(format_segment_summary(summary, group_by), use_container_width=True, hide_index=True)
    fig = px.bar(
        summary, x=group_by, y="churn_rate",
        text=summary["churn_rate"].map(lambda value: f"{value:.1f}%"),
        title=f"Churn Rate by {group_label}",
        labels={group_by: group_label, "churn_rate": "Churn Rate (%)"},
        color_discrete_sequence=[PRIMARY],
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(style_plot(fig), use_container_width=True)


def customer_form(data: pd.DataFrame) -> pd.DataFrame:
    defaults = data.iloc[0]
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", sorted(data["gender"].unique()))
        senior = st.selectbox("Senior Citizen", [0, 1], index=int(defaults["SeniorCitizen"]))
        partner = st.selectbox("Partner", sorted(data["Partner"].unique()))
        dependents = st.selectbox("Dependents", sorted(data["Dependents"].unique()))
        tenure = st.slider("Tenure", 0, 72, int(defaults["tenure"]))
    with col2:
        phone = st.selectbox("Phone Service", sorted(data["PhoneService"].unique()))
        multiple = st.selectbox("Multiple Lines", sorted(data["MultipleLines"].unique()))
        internet = st.selectbox("Internet Service", sorted(data["InternetService"].unique()))
        security = st.selectbox("Online Security", sorted(data["OnlineSecurity"].unique()))
        backup = st.selectbox("Online Backup", sorted(data["OnlineBackup"].unique()))
    with col3:
        protection = st.selectbox("Device Protection", sorted(data["DeviceProtection"].unique()))
        tech = st.selectbox("Tech Support", sorted(data["TechSupport"].unique()))
        contract = st.selectbox("Contract", sorted(data["Contract"].unique()))
        billing = st.selectbox("Paperless Billing", sorted(data["PaperlessBilling"].unique()))
        payment = st.selectbox("Payment Method", sorted(data["PaymentMethod"].unique()))

    monthly = st.slider("Monthly Charges", 18.0, 120.0, float(defaults["MonthlyCharges"]))
    total = st.number_input("Total Charges", min_value=0.0, value=float(max(defaults["TotalCharges"], 0)))
    tickets = st.slider("Support Tickets", 0, 10, int(defaults["SupportTickets"]))
    usage = st.slider("Product Usage Score", 0.0, 100.0, float(defaults["ProductUsageScore"]))

    return pd.DataFrame(
        [
            {
                "customerID": "FORM-CUSTOMER",
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple,
                "InternetService": internet,
                "OnlineSecurity": security,
                "OnlineBackup": backup,
                "DeviceProtection": protection,
                "TechSupport": tech,
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": contract,
                "PaperlessBilling": billing,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
                "SupportTickets": tickets,
                "ProductUsageScore": usage,
                "Churn": "No",
            }
        ]
    )


def prediction_page(data: pd.DataFrame):
    st.title("Predict Churn")
    model = load_model()
    threshold = load_threshold()
    tab1, tab2 = st.tabs(["Single Customer", "Batch Upload"])

    with tab1:
        customer = customer_form(data)
        if st.button("Predict", type="primary"):
            probability = float(model.predict_proba(customer[MODEL_FEATURES])[:, 1][0])
            category = risk_category(probability)

            # ── Prediction result cards ──────────────────────────────────────
            st.subheader("Prediction Result")
            risk_color = {"High": "#e03131", "Medium": "#f59f00", "Low": "#2fb344"}.get(category, "#5b8ff9")
            st.markdown(
                f"""
                <div style="background:linear-gradient(135deg,#171b22,#1e2330);border:1px solid {risk_color};
                            border-radius:12px;padding:20px 24px;margin-bottom:16px;">
                  <div style="display:flex;align-items:center;gap:32px;flex-wrap:wrap;">
                    <div>
                      <div style="font-size:0.8rem;color:#8895a7;text-transform:uppercase;letter-spacing:.08em;">Churn Probability</div>
                      <div style="font-size:2.4rem;font-weight:700;color:{risk_color};">{probability*100:.1f}%</div>
                    </div>
                    <div>
                      <div style="font-size:0.8rem;color:#8895a7;text-transform:uppercase;letter-spacing:.08em;">Risk Category</div>
                      <div style="font-size:1.6rem;font-weight:700;color:{risk_color};">{category}</div>
                    </div>
                    <div>
                      <div style="font-size:0.8rem;color:#8895a7;text-transform:uppercase;letter-spacing:.08em;">Retention Decision</div>
                      <div style="font-size:1.6rem;font-weight:700;color:#d8e2f0;">{"🚨 Outreach" if probability >= threshold else "👁️ Monitor"}</div>
                    </div>
                    <div>
                      <div style="font-size:0.8rem;color:#8895a7;text-transform:uppercase;letter-spacing:.08em;">Monthly Charge</div>
                      <div style="font-size:1.6rem;font-weight:700;color:#d8e2f0;">${float(customer.iloc[0]["MonthlyCharges"]):,.2f}</div>
                    </div>
                  </div>
                  <div style="font-size:0.75rem;color:#8895a7;margin-top:8px;">Outreach threshold: {threshold:.0%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ── Recommended action ───────────────────────────────────────────
            action = recommend_action(customer.iloc[0], probability)
            st.info(action)

            # ── Churn drivers ────────────────────────────────────────────────
            st.subheader("Top Churn Drivers")
            explanation = explain_customer(model, customer[MODEL_FEATURES])
            explanation["driver"] = explanation["feature"].map(clean_feature_label)
            explanation = explanation.sort_values("contribution", ascending=True)

            colors = ["#e03131" if v > 0 else "#2fb344" for v in explanation["contribution"]]
            fig = go.Figure(go.Bar(
                x=explanation["contribution"],
                y=explanation["driver"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in explanation["contribution"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Contribution: %{x:.4f}<extra></extra>",
            ))
            fig.add_vline(x=0, line_color="#8895a7", line_width=1)
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0f0f10",
                plot_bgcolor="#0f0f10",
                font_color="#d8e2f0",
                height=280,
                margin=dict(l=20, r=60, t=20, b=20),
                xaxis_title="Feature Contribution (+ pushes toward churn, − reduces risk)",
                yaxis_title=None,
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── Styled contribution table ────────────────────────────────────
            explanation["direction_context"] = explanation.apply(
                lambda row_df: get_driver_direction(row_df["feature"], row_df["contribution"], customer.iloc[0]),
                axis=1
            )
            display_df = explanation.sort_values("abs_contribution", ascending=False).reset_index(drop=True)
            display_df = display_df[["driver", "contribution", "direction_context"]]
            display_df.columns = ["Driver", "Contribution", "Direction & Business Context"]

            def color_contribution(val):
                if val > 0:
                    return "color: #ff6b6b; font-weight:600"
                elif val < 0:
                    return "color: #69db7c; font-weight:600"
                return ""

            st.dataframe(
                display_df.style
                .format({"Contribution": "{:+.4f}"})
                .applymap(color_contribution, subset=["Contribution"]),
                use_container_width=True,
                hide_index=True,
            )

    with tab2:
        uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
        if uploaded:
            batch = clean_telco_data(pd.read_csv(uploaded))
            predictions = predict_customers(batch)
            predictions["retention_decision"] = predictions["churn_probability"].map(lambda value: "Outreach" if value >= threshold else "Monitor")
            batch_summary = predictions["risk_category"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
            st.metric("High Risk Customers", f"{batch_summary['High']:,}")
            st.dataframe(
                predictions[["customerID", "churn_probability", "risk_category", "retention_decision", "recommended_action"]]
                .sort_values("churn_probability", ascending=False)
                .style.format({"churn_probability": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download Predictions",
                predictions.to_csv(index=False),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )


def explainability_page():
    st.title("Model Explainability")
    if METRICS_PATH.exists():
        metrics_payload = load_metrics()
        metrics = pd.DataFrame(metrics_payload["metrics"])
        selected_model = metrics_payload.get("selected_model", "")

        # Compute composite score (60% F2 + 40% ROC-AUC) — mirrors training selection
        def _f2(p, r):
            return 5 * p * r / (4 * p + r) if (4 * p + r) > 0 else 0.0
        metrics["f2"] = metrics.apply(lambda r: _f2(r["precision"], r["recall"]), axis=1)
        metrics["composite"] = 0.60 * metrics["f2"] + 0.40 * metrics["roc_auc"]
        metrics = metrics.sort_values("composite", ascending=False).reset_index(drop=True)

        st.subheader("Model Scorecard")
        st.caption(
            f"Ranked by Composite Score (60% F2 + 40% ROC-AUC).  "
            f"Selected model: **{selected_model}** 🏆"
        )

        def _highlight_winner(row):
            if row["model"] == f"🏆 {selected_model}":
                return ["background-color: #1e3a2f; color: #69db7c; font-weight:700"] * len(row)
            return [""] * len(row)

        scorecard_df = metrics.copy()
        scorecard_df["model"] = scorecard_df["model"].map(
            lambda m: f"🏆 {m}" if m == selected_model else m
        )
        scorecard_cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "f2", "composite"]
        st.dataframe(
            scorecard_df[scorecard_cols]
            .style
            .format({col: "{:.3f}" for col in scorecard_cols if col != "model"})
            .apply(_highlight_winner, axis=1),
            use_container_width=True,
            hide_index=True,
        )

    if FEATURE_IMPORTANCE_PATH.exists():
        importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
        importance["driver"] = importance["feature"].map(clean_feature_label)

        # Remove "No internet service" subcategory rows — they fire simultaneously and
        # carry identical importance; "Internet Service: No" already represents them.
        importance = importance[~importance["driver"].str.contains("No internet service", na=False)]
        # Take top 15 truly distinct drivers
        importance = importance.head(15)

        sorted_imp = importance.sort_values("importance")
        fig = px.bar(
            sorted_imp,
            x="importance",
            y="driver",
            orientation="h",
            title="Top 15 Churn Drivers (absolute feature contribution)",
            color_discrete_sequence=[PRIMARY],
            text=sorted_imp["importance"].map(lambda v: f"{v:.3f}"),
        )
        fig.update_traces(textposition="outside", textfont_size=10)
        fig.update_layout(
            height=520,
            margin=dict(l=200, r=70, t=54, b=20),
            yaxis=dict(tickfont=dict(size=12)),
        )
        st.plotly_chart(style_plot(fig), use_container_width=True)
        st.dataframe(
            importance[["driver", "importance", "method"]]
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
            .style.format({"importance": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run `python src/models/train_model.py` to generate feature importance.")


def monitoring_page(data: pd.DataFrame):
    st.title("Model Monitoring")
    st.write("Upload a recent customer file to compare against the training reference data.")
    uploaded = st.file_uploader("Current customer CSV", type=["csv"], key="monitoring_upload")
    current = clean_telco_data(pd.read_csv(uploaded)) if uploaded else data.sample(frac=0.30, random_state=7)
    predictions = predict_customers(current)
    # Raw → display name mapping for monitored features
    _MONITOR_FEATURES = {
        "tenure": "Tenure (months)",
        "MonthlyCharges": "Monthly Charges",
        "TotalCharges": "Total Charges",
        "SupportTickets": "Support Tickets",
        "ProductUsageScore": "Product Usage Score",
    }
    drift = {
        feature: population_stability_index(data[feature], current[feature])
        for feature in _MONITOR_FEATURES
    }
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Rows", f"{len(current):,}")
    col2.metric("Avg Churn Probability", f"{predictions['churn_probability'].mean() * 100:.1f}%")
    col3.metric("High Risk Customers", f"{(predictions['risk_category'] == 'High').sum():,}")

    drift_frame = pd.DataFrame([
        {
            "feature": _MONITOR_FEATURES[key],
            "psi": value,
            "status": "⚠️ Drift" if value >= 0.20 else ("⚡ Moderate" if value >= 0.10 else "✅ Stable"),
        }
        for key, value in drift.items()
    ])

    if any(v >= 0.20 for v in drift.values()):
        st.warning("⚠️ At least one feature crossed the PSI drift threshold of 0.20 — model retraining recommended.")
    else:
        st.success("✅ No meaningful drift detected. All PSI values are below 0.20.")

    bar_colors = ["#e03131" if v >= 0.20 else "#f59f00" if v >= 0.10 else PRIMARY for v in drift_frame["psi"]]
    fig = go.Figure(go.Bar(
        x=drift_frame["feature"],
        y=drift_frame["psi"],
        marker_color=bar_colors,
        text=drift_frame["psi"].map(lambda v: f"{v:.4f}"),
        textposition="outside",
    ))
    fig.add_hline(y=0.20, line_dash="dash", line_color="#ff6b6b", annotation_text="Drift threshold (0.20)", annotation_font_color="#ff6b6b")
    fig.add_hline(y=0.10, line_dash="dot", line_color="#f59f00", annotation_text="Moderate (0.10)", annotation_font_color="#f59f00")
    st.plotly_chart(
        style_plot(fig.update_layout(
            title="Population Stability Index by Feature",
            yaxis_title="PSI",
            xaxis_tickfont_size=12,
        )),
        use_container_width=True,
    )
    st.dataframe(
        drift_frame.rename(columns={"feature": "Feature", "psi": "PSI", "status": "Status"})
        .style.format({"PSI": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )


def main():
    data = load_data()
    page = st.sidebar.radio("Navigation", ["Dashboard", "Segments", "Predict", "Explainability", "Monitoring"])
    if page == "Dashboard":
        dashboard_page(data)
    elif page == "Segments":
        segments_page(data)
    elif page == "Predict":
        prediction_page(data)
    elif page == "Explainability":
        explainability_page()
    else:
        monitoring_page(data)


if __name__ == "__main__":
    main()
