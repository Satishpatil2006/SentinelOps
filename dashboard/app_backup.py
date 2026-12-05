import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import json
import plotly.express as px

from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SentinelAI | Predictive Maintenance",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ SentinelAI")
st.subheader("Intelligent Anomaly Detection & Predictive Maintenance")

st.caption(
    "Machine failure prediction | Anomaly detection | Explainable AI"
)

# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    xgb = joblib.load("models/xgboost.joblib")

    anomaly = joblib.load(
        "models/isolation_forest.joblib"
    )

    preprocessor = joblib.load(
        "models/preprocessor.joblib"
    )

    explainer = shap.TreeExplainer(xgb)

    with open("models/feature_names.json") as file:
        feature_names = json.load(file)

    data = np.load("data/processed/processed_data.npz")

    X_train = data["X_train"]
    y_train = data["y_train"]

    normal_data = X_train[y_train == 0]

    reference_scores = -anomaly.decision_function(
        normal_data
    )

    reference_scores = np.sort(reference_scores)

    return (
        xgb,
        anomaly,
        preprocessor,
        explainer,
        feature_names,
        reference_scores
    )


try:

    (
        xgb_model,
        anomaly_model,
        preprocessor,
        explainer,
        feature_names,
        reference_scores
    ) = load_models()

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "Machine Prediction",
        "Risk Reports"
    ]
)

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.header("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Dataset Records", "10,000")
    col2.metric("ML Models", "3")
    col3.metric("Failure Rate", "3.39%")
    col4.metric("AI Components", "3")

    st.markdown("---")

    st.subheader("SentinelAI Architecture")

    architecture = pd.DataFrame({
        "Component": [
            "Failure Prediction",
            "Anomaly Detection",
            "Explainable AI",
            "Risk Scoring"
        ],
        "Technology": [
            "XGBoost",
            "Isolation Forest",
            "SHAP",
            "Weighted Risk Engine"
        ]
    })

    st.dataframe(
        architecture,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "SentinelAI is an experimental predictive maintenance "
        "system built using the UCI AI4I 2020 dataset."
    )


# ==========================================
# MACHINE PREDICTION
# ==========================================

elif page == "Machine Prediction":

    st.header("Machine Health Assessment")

    st.write(
        "Enter the operating measurements of a machine "
        "to generate an AI-based assessment."
    )

    with st.form("machine_form"):

        col1, col2 = st.columns(2)

        with col1:

            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"]
            )

            air_temperature = st.number_input(
                "Air Temperature (K)",
                min_value=290.0,
                max_value=310.0,
                value=300.0
            )

            process_temperature = st.number_input(
                "Process Temperature (K)",
                min_value=300.0,
                max_value=320.0,
                value=310.0
            )

        with col2:

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=100.0,
                value=40.0
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0,
                max_value=300,
                value=100
            )

        submitted = st.form_submit_button(
            "Analyze Machine",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame({

            "Type": [machine_type],

            "Air temperature [K]": [air_temperature],

            "Process temperature [K]": [
                process_temperature
            ],

            "Rotational speed [rpm]": [
                rotational_speed
            ],

            "Torque [Nm]": [torque],

            "Tool wear [min]": [tool_wear]

        })

        # Transform input
        transformed = preprocessor.transform(input_data)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        # Failure prediction
        failure_probability = (
            xgb_model.predict_proba(transformed)[0][1]
        )

        failure_prediction = int(
            xgb_model.predict(transformed)[0]
        )

        failure_score = failure_probability * 100

        # Anomaly detection
        raw_anomaly_score = -anomaly_model.decision_function(
            transformed
        )[0]

        anomaly_score = (
            np.searchsorted(
                reference_scores,
                raw_anomaly_score,
                side="right"
            ) / len(reference_scores)
        ) * 100

        # Combined risk score
        risk_score = (
            0.70 * failure_score +
            0.30 * anomaly_score
        )

        risk_score = float(np.clip(risk_score, 0, 100))

        # Classification
        if risk_score >= 75:
            risk_level = "Critical"
            recommendation = (
                "Prioritize immediate machine inspection."
            )

        elif risk_score >= 50:
            risk_level = "High"
            recommendation = (
                "Schedule a maintenance inspection."
            )

        elif risk_score >= 25:
            risk_level = "Medium"
            recommendation = (
                "Monitor machine operating conditions."
            )

        else:
            risk_level = "Low"
            recommendation = (
                "Continue routine monitoring."
            )

        st.markdown("---")

        st.subheader("Machine Assessment")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Failure Probability",
            f"{failure_score:.2f}%"
        )

        c2.metric(
            "Anomaly Score",
            f"{anomaly_score:.2f}/100"
        )

        c3.metric(
            "Combined Risk",
            f"{risk_score:.2f}/100"
        )

        st.subheader("Risk Classification")

        st.progress(int(risk_score))

        if risk_level == "Critical":
            st.error(f"CRITICAL RISK — {risk_score:.2f}/100")

        elif risk_level == "High":
            st.warning(f"HIGH RISK — {risk_score:.2f}/100")

        elif risk_level == "Medium":
            st.info(f"MEDIUM RISK — {risk_score:.2f}/100")

        else:
            st.success(f"LOW RISK — {risk_score:.2f}/100")

        st.write("**Recommended action:**", recommendation)

        st.write(
            "**Predicted failure:**",
            "Yes" if failure_prediction == 1 else "No"
        )

        st.markdown("---")

        # SHAP EXPLANATION
        st.subheader("Why did the AI make this prediction?")

        shap_values = explainer.shap_values(transformed)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        elif len(shap_values.shape) == 3:
            shap_values = shap_values[:, :, 1]

        contributions = shap_values[0]

        explanation_df = pd.DataFrame({

            "Feature": feature_names,

            "SHAP Contribution": contributions

        })

        explanation_df["Absolute Contribution"] = (
            explanation_df["SHAP Contribution"].abs()
        )

        explanation_df = explanation_df.sort_values(
            "Absolute Contribution",
            ascending=False
        ).head(8)

        fig = px.bar(
            explanation_df.sort_values(
                "SHAP Contribution"
            ),
            x="SHAP Contribution",
            y="Feature",
            orientation="h",
            title="Feature Contributions to Failure Prediction"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Positive SHAP contributions push the model output "
            "toward failure; negative contributions push it away. "
            "SHAP values explain the model output, not physical causation."
        )

        st.warning(
            "Experimental model: predictions and risk scores "
            "are not guarantees of future machine failure. "
            "Validate results before making maintenance decisions."
        )


# ==========================================
# RISK REPORTS
# ==========================================

elif page == "Risk Reports":

    st.header("Machine Risk Reports")

    report_path = Path(
        "outputs/risk/machine_risk_report.csv"
    )

    if report_path.exists():

        report = pd.read_csv(report_path)

        st.subheader("Risk Distribution")

        risk_counts = (
            report["Risk_Level"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High", "Critical"],
                fill_value=0
            )
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Machine Count"
        ]

        fig = px.bar(
            risk_counts,
            x="Risk Level",
            y="Machine Count",
            title="Machine Risk Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Machine Risk Records")

        st.dataframe(
            report,
            use_container_width=True
        )

        csv = report.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Risk Report",
            data=csv,
            file_name="sentinelai_risk_report.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "Risk report not found. Run src/risk_scoring.py first."
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "SentinelAI | AI & Data Science Project | "
    "Experimental Predictive Maintenance System"
)

