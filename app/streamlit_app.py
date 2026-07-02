"""Streamlit dashboard for customer churn prediction.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Allow running the app from project root without installing the package.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import METADATA_PATH, METRICS_PATH, REPORTS_DIR
from src.data_preprocessing import FEATURE_COLUMNS, load_data, clean_data
from src.predict import predict_single_customer, score_batch

st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📉",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_clean_dataset() -> pd.DataFrame:
    """Load and clean the dataset for dashboard visuals."""
    return clean_data(load_data())


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    """Load model metrics if available."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def safe_metric(metrics: dict, key: str, default: str = "Train model") -> str:
    """Format a metric value for display."""
    try:
        return f"{metrics['final_xgboost'][key]:.3f}"
    except KeyError:
        return default


def render_sidebar() -> None:
    st.sidebar.title("📉 ChurnAI Dashboard")
    st.sidebar.markdown(
        "A business-friendly machine learning dashboard for identifying customers "
        "who are likely to churn."
    )
    st.sidebar.divider()
    st.sidebar.markdown("### How to use")
    st.sidebar.markdown(
        "1. Review portfolio metrics.\n"
        "2. Predict one customer manually.\n"
        "3. Upload a CSV for batch scoring.\n"
        "4. Use risk labels for retention planning."
    )
    st.sidebar.divider()
    st.sidebar.caption("Built with Python, Scikit-learn, XGBoost, and Streamlit.")


def render_overview(df: pd.DataFrame, metrics: dict) -> None:
    st.title("Customer Churn Prediction Dashboard")
    st.markdown(
        "This dashboard predicts **customer churn risk** and converts model output "
        "into simple business actions for customer-success teams."
    )

    churn_rate = df["Churn"].mean()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers", f"{df.shape[0]:,}")
    col2.metric("Churn Rate", f"{churn_rate:.1%}")
    col3.metric("XGBoost Recall", safe_metric(metrics, "recall"))
    col4.metric("ROC-AUC", safe_metric(metrics, "roc_auc"))

    st.divider()
    left, right = st.columns(2)

    with left:
        churn_counts = df["Churn"].map({0: "Not Churn", 1: "Churn"}).value_counts().reset_index()
        churn_counts.columns = ["Status", "Customers"]
        fig = px.bar(churn_counts, x="Status", y="Customers", title="Churn Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.histogram(
            df,
            x="tenure",
            color=df["Churn"].map({0: "Not Churn", 1: "Churn"}),
            nbins=30,
            title="Tenure Distribution by Churn Status",
            labels={"color": "Status"},
        )
        st.plotly_chart(fig, use_container_width=True)


def render_single_prediction() -> None:
    st.header("Single Customer Churn Prediction")
    st.markdown(
        "Enter customer details and the model will estimate churn probability, "
        "risk level, and recommended retention action."
    )

    with st.form("single_customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure months", 0, 72, 12)
            monthly = st.number_input("Monthly Charges", min_value=0.0, value=79.85, step=1.0)
            total = st.number_input("Total Charges", min_value=0.0, value=950.0, step=10.0)

        with col2:
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

        with col3:
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        submitted = st.form_submit_button("Predict Churn Risk")

    if submitted:
        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        try:
            result = predict_single_customer(customer)
            probability = result["churn_probability"]
            risk = result["risk_label"]

            st.subheader("Prediction Result")
            c1, c2, c3 = st.columns(3)
            c1.metric("Churn Probability", f"{probability:.1%}")
            c2.metric("Risk Segment", risk)
            c3.metric("Model Threshold", f"{result['decision_threshold']:.2f}")

            if risk == "High Risk":
                st.error(result["recommendation"])
            elif risk == "Medium Risk":
                st.warning(result["recommendation"])
            else:
                st.success(result["recommendation"])

        except FileNotFoundError as exc:
            st.error(str(exc))


def render_batch_prediction() -> None:
    st.header("Batch Customer Scoring")
    st.markdown(
        "Upload a CSV with the same feature columns as the Telco dataset. "
        "The dashboard will return churn probability, predicted churn, risk label, "
        "and recommended action."
    )

    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded is None:
        st.info("Tip: use the original dataset format but remove the Churn column for live scoring.")
        return

    input_df = pd.read_csv(uploaded)
    st.write("Preview of uploaded data")
    st.dataframe(input_df.head(), use_container_width=True)

    missing = sorted(set(FEATURE_COLUMNS) - set(input_df.columns))
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    try:
        scored = score_batch(input_df)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    st.subheader("Scoring Summary")
    high_risk_count = int((scored["risk_label"] == "High Risk").sum())
    medium_risk_count = int((scored["risk_label"] == "Medium Risk").sum())
    average_risk = float(scored["churn_probability"].mean())

    c1, c2, c3 = st.columns(3)
    c1.metric("High-Risk Customers", high_risk_count)
    c2.metric("Medium-Risk Customers", medium_risk_count)
    c3.metric("Average Churn Probability", f"{average_risk:.1%}")

    fig = px.histogram(
        scored,
        x="churn_probability",
        color="risk_label",
        nbins=20,
        title="Predicted Churn Probability Distribution",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(scored, use_container_width=True)
    csv = scored.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored CSV",
        data=csv,
        file_name="customer_churn_predictions.csv",
        mime="text/csv",
    )


def render_feature_importance() -> None:
    st.header("Model Explainability")
    importance_path = REPORTS_DIR / "feature_importance.csv"
    if not importance_path.exists():
        st.info("Train the model first to generate feature importance.")
        return

    importance_df = pd.read_csv(importance_path).head(15)
    fig = px.bar(
        importance_df.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Top Features Influencing Churn Prediction",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "Feature importance helps business users understand which customer signals "
        "contribute most to churn risk. For example, contract type, tenure, monthly "
        "charges, and support services are often strong churn indicators."
    )


def main() -> None:
    render_sidebar()
    df = get_clean_dataset()
    metrics = get_metrics()

    tabs = st.tabs([
        "Overview",
        "Single Prediction",
        "Batch Scoring",
        "Explainability",
    ])

    with tabs[0]:
        render_overview(df, metrics)
    with tabs[1]:
        render_single_prediction()
    with tabs[2]:
        render_batch_prediction()
    with tabs[3]:
        render_feature_importance()


if __name__ == "__main__":
    main()
