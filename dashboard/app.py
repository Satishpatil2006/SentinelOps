import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import shap

from pathlib import Path


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="SentinelAI | Industrial Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080F1B;
    color: #E5EAF2;
}

[data-testid="stSidebar"] {
    background: #101A2A;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #E5EAF2;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #F1F5F9;
    margin-bottom: 3px;
}

.subtitle {
    color: #8EA1B9;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #F1F5F9;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(145deg, #142238, #101A2A);
    border: 1px solid #263B56;
    border-radius: 13px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #91A4BC;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #F8FAFC;
    font-size: 29px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-caption {
    color: #8295AD;
    font-size: 12px;
    margin-top: 5px;
}

.panel {
    background: #101A2A;
    border: 1px solid #263449;
    border-radius: 13px;
    padding: 20px;
}

.status-normal {
    color: #34D399;
    font-weight: 700;
}

.status-medium {
    color: #FBBF24;
    font-weight: 700;
}

.status-high {
    color: #FB923C;
    font-weight: 700;
}

.status-critical {
    color: #F87171;
    font-weight: 700;
}

div.stButton > button {
    background: #0D9488;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #0F766E;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #142238;
    border: 1px solid #263B56;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
}

hr {
    border-color: #263449;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# PLOTLY THEME
# =====================================================

CHART_LAYOUT = {
    "paper_bgcolor": "#101A2A",
    "plot_bgcolor": "#101A2A",
    "font": {"color": "#DCE5F1"},
    "margin": {"l": 20, "r": 20, "t": 50, "b": 20},
    "xaxis": {
        "gridcolor": "#263449",
        "zerolinecolor": "#263449"
    },
    "yaxis": {
        "gridcolor": "#263449",
        "zerolinecolor": "#263449"
    },
    "legend": {
        "bgcolor": "rgba(0,0,0,0)"
    }
}


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_models():

    models = {}

    models["failure"] = joblib.load(
        ROOT / "models" / "xgboost.joblib"
    )

    models["anomaly"] = joblib.load(
        ROOT / "models" / "isolation_forest.joblib"
    )

    models["preprocessor"] = joblib.load(
        ROOT / "models" / "preprocessor.joblib"
    )

    models["explainer"] = shap.TreeExplainer(
        models["failure"]
    )

    return models


@st.cache_data
def load_dataset():

    path = ROOT / "data" / "raw" / "ai4i2020.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


@st.cache_data
def load_risk_report():

    path = ROOT / "outputs" / "risk" / "machine_risk_report.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


# =====================================================
# LOAD APPLICATION DATA
# =====================================================

try:

    models = load_models()
    dataset = load_dataset()
    report = load_risk_report()

except Exception as error:

    st.error("Unable to load SentinelAI resources.")
    st.exception(error)
    st.stop()


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def metric_card(title, value, caption):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def risk_level(score):

    if score >= 75:
        return "Critical"

    elif score >= 50:
        return "High"

    elif score >= 25:
        return "Medium"

    return "Low"


def risk_color(level):

    colors = {
        "Low": "#34D399",
        "Medium": "#FBBF24",
        "High": "#FB923C",
        "Critical": "#F87171"
    }

    return colors.get(level, "#94A3B8")


def make_chart(fig):

    fig.update_layout(**CHART_LAYOUT)

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def find_column(frame, possible_names):

    for name in possible_names:

        if name in frame.columns:
            return name

    return None


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:10px 0 25px 0;">

            <div style="font-size:30px;font-weight:800;color:#2DD4BF;">
                ⚙️ SentinelAI
            </div>

            <div style="font-size:12px;color:#8295AD;">
                INDUSTRIAL INTELLIGENCE PLATFORM
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Machine Monitoring",
            "AI Predictions",
            "Risk Analytics",
            "Explainable AI",
            "Maintenance Center",
            "Dataset Explorer"
        ]
    )

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")

    st.markdown(
        '<p class="status-normal">● ML Models Loaded</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="status-normal">● Anomaly Detection Ready</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="status-normal">● Risk Engine Ready</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.caption("SentinelAI Version 2.0")
    st.caption("Experimental Predictive Maintenance")


# =====================================================
# OVERVIEW
# =====================================================

if page == "Overview":

    st.markdown(
        '<div class="main-title">Industrial Intelligence Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor machine performance, failure predictions and operational risk.</div>',
        unsafe_allow_html=True
    )

    total = len(dataset)

    failure_count = 0

    if total and "Machine failure" in dataset.columns:
        failure_count = int(dataset["Machine failure"].sum())

    failure_rate = (
        failure_count / total * 100
        if total else 0
    )

    average_risk = (
        report["Risk Score"].mean()
        if "Risk Score" in report.columns and not report.empty
        else (
            report["Combined Risk Score"].mean()
            if "Combined Risk Score" in report.columns and not report.empty
            else 0
        )
    )

    critical_count = 0

    if "Risk Level" in report.columns:
        critical_count = int(
            (report["Risk Level"] == "Critical").sum()
        )

    elif "Risk Category" in report.columns:
        critical_count = int(
            (report["Risk Category"] == "Critical").sum()
        )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL RECORDS",
            f"{total:,}",
            "Available dataset records"
        )

    with c2:
        metric_card(
            "FAILURE RATE",
            f"{failure_rate:.2f}%",
            "Historical dataset failure rate"
        )

    with c3:
        metric_card(
            "AVERAGE RISK",
            f"{average_risk:.1f}",
            "Experimental combined risk score"
        )

    with c4:
        metric_card(
            "CRITICAL MACHINES",
            f"{critical_count}",
            "Require priority review"
        )

    st.markdown(
        '<div class="section-title">Operational Analytics</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Failure Distribution")

        if not dataset.empty:

            counts = dataset["Machine failure"].value_counts()

            chart_data = pd.DataFrame({
                "Status": ["Normal", "Failure"],
                "Count": [
                    int(counts.get(0, 0)),
                    int(counts.get(1, 0))
                ]
            })

            fig = px.pie(
                chart_data,
                names="Status",
                values="Count",
                hole=0.65,
                color="Status",
                color_discrete_map={
                    "Normal": "#0D9488",
                    "Failure": "#F87171"
                }
            )

            fig.update_traces(
                textinfo="percent+label"
            )

            make_chart(fig)

    with right:

        st.markdown("#### Machine Type Analysis")

        if not dataset.empty and "Type" in dataset.columns:

            type_data = (
                dataset.groupby("Type")["Machine failure"]
                .mean()
                .reset_index()
            )

            type_data["Failure Rate"] *= 100

            fig = px.bar(
                type_data,
                x="Type",
                y="Failure Rate",
                color="Failure Rate",
                color_continuous_scale="Teal",
                title="Failure Rate by Machine Type (%)"
            )

            make_chart(fig)

    st.markdown(
        '<div class="section-title">Machine Risk Distribution</div>',
        unsafe_allow_html=True
    )

    if not report.empty and "Risk Level" in report.columns:

        risk_data = (
            report["Risk Level"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High", "Critical"],
                fill_value=0
            )
            .reset_index()
        )

        risk_data.columns = ["Risk Level", "Machine Count"]

        fig = px.bar(
            risk_data,
            x="Risk Level",
            y="Machine Count",
            color="Risk Level",
            color_discrete_map={
                "Low": "#34D399",
                "Medium": "#FBBF24",
                "High": "#FB923C",
                "Critical": "#F87171"
            },
            title="Distribution of Machine Risk"
        )

        make_chart(fig)

    else:

        st.info("Risk report is unavailable.")


# =====================================================
# MACHINE MONITORING
# =====================================================

elif page == "Machine Monitoring":

    st.markdown(
        '<div class="main-title">Machine Monitoring</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore machine operating conditions and sensor measurements.</div>',
        unsafe_allow_html=True
    )

    if dataset.empty:

        st.warning("Dataset unavailable.")

    else:

        numeric_columns = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        available = [
            column for column in numeric_columns
            if column in dataset.columns
        ]

        selected_feature = st.selectbox(
            "Select sensor measurement",
            available
        )

        fig = px.histogram(
            dataset,
            x=selected_feature,
            color="Machine failure",
            marginal="box",
            color_discrete_map={
                0: "#0D9488",
                1: "#F87171"
            },
            title=f"{selected_feature} Distribution"
        )

        make_chart(fig)

        st.markdown("### Sensor Statistics")

        st.dataframe(
            dataset[available].describe().round(2),
            use_container_width=True
        )

        st.markdown("### Machine Records")

        if "UDI" in dataset.columns:

            selected_id = st.number_input(
                "Enter Machine UDI",
                min_value=1,
                max_value=int(dataset["UDI"].max()),
                value=1
            )

            machine = dataset[
                dataset["UDI"] == selected_id
            ]

            if not machine.empty:

                st.dataframe(
                    machine,
                    use_container_width=True
                )


# =====================================================
# AI PREDICTIONS
# =====================================================

elif page == "AI Predictions":

    st.markdown(
        '<div class="main-title">AI Failure Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Evaluate machine operating conditions using trained ML models.</div>',
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        st.markdown("### Machine Configuration")

        col1, col2 = st.columns(2)

        with col1:

            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"]
            )

            air_temp = st.number_input(
                "Air Temperature (K)",
                290.0, 310.0, 300.0
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                300.0, 320.0, 310.0
            )

        with col2:

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                1000, 3000, 1500
            )

            torque = st.number_input(
                "Torque (Nm)",
                0.0, 100.0, 40.0
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                0, 300, 100
            )

        submitted = st.form_submit_button(
            "ANALYZE MACHINE"
        )

    if submitted:

        input_data = pd.DataFrame(
            [[
                air_temp,
                process_temp,
                rotational_speed,
                torque,
                tool_wear,
                machine_type
            ]],
            columns=[
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
                "Type"
            ]
        )

        try:

            transformed = models["preprocessor"].transform(
                input_data
            )

            failure_probability = float(
                models["failure"].predict_proba(
                    transformed
                )[0][1]
            )

            failure_score = failure_probability * 100

            anomaly_prediction = int(
                models["anomaly"].predict(
                    transformed
                )[0]
            )

            anomaly_raw = float(
                -models["anomaly"].decision_function(
                    transformed
                )[0]
            )

            anomaly_score = None

            try:

                npz_path = ROOT / "data" / "processed" / "processed_data.npz"

                with np.load(npz_path) as saved:

                    if "X_train" in saved and "y_train" in saved:

                        X_train = saved["X_train"]
                        y_train = saved["y_train"]

                        normal_data = X_train[y_train == 0]

                        reference_scores = -models[
                            "anomaly"
                        ].decision_function(normal_data)

                        anomaly_score = (
                            np.sum(reference_scores <= anomaly_raw)
                            / len(reference_scores)
                        ) * 100

            except Exception:
                anomaly_score = None

            if anomaly_score is None:

                anomaly_score = (
                    100 if anomaly_prediction == -1 else 0
                )

            combined_score = (
                0.70 * failure_score
                + 0.30 * anomaly_score
            )

            level = risk_level(combined_score)

            st.markdown("---")

            st.markdown("### AI Analysis Results")

            a, b, c = st.columns(3)

            with a:

                metric_card(
                    "FAILURE PROBABILITY",
                    f"{failure_score:.2f}%",
                    "Model-estimated probability"
                )

            with b:

                metric_card(
                    "ANOMALY SCORE",
                    f"{anomaly_score:.2f}%",
                    "Relative anomaly percentile"
                )

            with c:

                metric_card(
                    "COMBINED RISK",
                    f"{combined_score:.2f}/100",
                    level
                )

            st.markdown("### Risk Classification")

            color = risk_color(level)

            st.markdown(
                f"""
                <div class="panel">
                    <h2 style="color:{color};">
                        {level.upper()} RISK
                    </h2>
                    <p>Experimental machine risk score</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                min(100, max(0, int(combined_score)))
            )

            if level == "Critical":

                st.error(
                    "Priority inspection recommended. "
                    "Verify the machine's physical condition."
                )

            elif level == "High":

                st.warning(
                    "Schedule an inspection and review "
                    "the operating conditions."
                )

            elif level == "Medium":

                st.warning(
                    "Monitor the machine and review "
                    "sensor readings."
                )

            else:

                st.success(
                    "No elevated risk identified by "
                    "the current scoring system."
                )

            st.caption(
                "This score uses provisional weights and thresholds. "
                "It is not a calibrated probability of physical failure."
            )

            st.markdown("### Machine Input Summary")

            st.dataframe(
                input_data,
                use_container_width=True
            )

            st.session_state["last_prediction"] = {
                "input": input_data,
                "transformed": transformed,
                "failure_score": failure_score,
                "anomaly_score": anomaly_score,
                "combined_score": combined_score,
                "level": level
            }

        except Exception as error:

            st.error("Prediction failed.")
            st.exception(error)


# =====================================================
# RISK ANALYTICS
# =====================================================

elif page == "Risk Analytics":

    st.markdown(
        '<div class="main-title">Risk Analytics Center</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Analyze machine risk scores and identify priority machines.</div>',
        unsafe_allow_html=True
    )

    if report.empty:

        st.warning(
            "Risk report not found. Run src/risk_scoring.py."
        )

    else:

        risk_column = find_column(
            report,
            ["Risk Level", "Risk Category"]
        )

        score_column = find_column(
            report,
            ["Risk Score", "Combined Risk Score", "Combined Risk"]
        )

        machine_column = find_column(
            report,
            ["Machine_ID", "Machine ID", "UDI"]
        )

        if risk_column:

            selected_risk = st.multiselect(
                "Filter by risk level",
                ["Low", "Medium", "High", "Critical"],
                default=["Low", "Medium", "High", "Critical"]
            )

            filtered = report[
                report[risk_column].isin(selected_risk)
            ]

        else:

            filtered = report.copy()

        st.markdown("### Risk Summary")

        st.metric(
            "Machines displayed",
            len(filtered)
        )

        if risk_column:

            counts = (
                filtered[risk_column]
                .value_counts()
                .reindex(
                    ["Low", "Medium", "High", "Critical"],
                    fill_value=0
                )
                .reset_index()
            )

            counts.columns = [
                "Risk Level",
                "Machine Count"
            ]

            fig = px.bar(
                counts,
                x="Risk Level",
                y="Machine Count",
                color="Risk Level",
                color_discrete_map={
                    "Low": "#34D399",
                    "Medium": "#FBBF24",
                    "High": "#FB923C",
                    "Critical": "#F87171"
                }
            )

            make_chart(fig)

        if score_column:

            fig = px.histogram(
                filtered,
                x=score_column,
                nbins=30,
                title="Machine Risk Score Distribution"
            )

            make_chart(fig)

        st.markdown("### Machine Risk Records")

        if score_column:

            filtered = filtered.sort_values(
                score_column,
                ascending=False
            )

        st.dataframe(
            filtered,
            use_container_width=True
        )

        st.download_button(
            "Download Risk Report",
            filtered.to_csv(index=False).encode("utf-8"),
            "sentinelai_risk_report.csv",
            "text/csv"
        )


# =====================================================
# EXPLAINABLE AI
# =====================================================

elif page == "Explainable AI":

    st.markdown(
        '<div class="main-title">Explainable Artificial Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understand which sensor measurements influence model predictions.</div>',
        unsafe_allow_html=True
    )

    shap_dir = ROOT / "outputs" / "shap"

    charts = [
        (
            "Global Feature Importance",
            "global_feature_importance.png"
        ),
        (
            "SHAP Summary",
            "shap_summary.png"
        ),
        (
            "Individual Machine Explanation",
            "machine_explanation.png"
        )
    ]

    for title, filename in charts:

        image_path = shap_dir / filename

        st.markdown(f"### {title}")

        if image_path.exists():

            st.image(
                str(image_path),
                use_container_width=True
            )

        else:

            st.info(
                f"{filename} not found. "
                "Run src/explain_model.py."
            )

    if "last_prediction" in st.session_state:

        st.markdown("---")

        st.markdown("### Explain Latest Prediction")

        last = st.session_state["last_prediction"]

        try:

            shap_values = models["explainer"].shap_values(
                last["transformed"]
            )

            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, -1]

            if shap_values.ndim == 1:
                values = shap_values
            else:
                values = shap_values[0]

            feature_names = [
                "Air Temperature",
                "Process Temperature",
                "Rotational Speed",
                "Torque",
                "Tool Wear",
                "Type H",
                "Type L",
                "Type M"
            ]

            explanation = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Contribution": values
            })

            explanation["Absolute Contribution"] = (
                explanation["SHAP Contribution"].abs()
            )

            explanation = explanation.sort_values(
                "Absolute Contribution",
                ascending=True
            )

            fig = px.bar(
                explanation,
                x="SHAP Contribution",
                y="Feature",
                orientation="h",
                color="SHAP Contribution",
                color_continuous_scale="RdBu"
            )

            make_chart(fig)

        except Exception as error:

            st.warning(
                f"Unable to generate the local explanation: {error}"
            )

    st.caption(
        "SHAP values explain the model's behavior, not physical causation."
    )


# =====================================================
# MAINTENANCE CENTER
# =====================================================

elif page == "Maintenance Center":

    st.markdown(
        '<div class="main-title">Maintenance Intelligence Center</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Prioritize inspections using experimental machine risk assessments.</div>',
        unsafe_allow_html=True
    )

    if report.empty:

        st.warning("Risk report is unavailable.")

    else:

        risk_column = find_column(
            report,
            ["Risk Level", "Risk Category"]
        )

        if risk_column:

            priority = report[
                report[risk_column].isin(
                    ["High", "Critical"]
                )
            ].copy()

            st.markdown("### Priority Inspection List")

            st.metric(
                "Machines requiring review",
                len(priority)
            )

            st.dataframe(
                priority,
                use_container_width=True
            )

            st.markdown("### Suggested Actions")

            st.info(
                "CRITICAL: Prioritize a physical inspection "
                "and verify operating conditions."
            )

            st.warning(
                "HIGH: Schedule an inspection and review "
                "recent sensor measurements."
            )

            st.success(
                "MEDIUM / LOW: Continue routine monitoring "
                "according to the maintenance schedule."
            )

            st.caption(
                "These are general decision-support suggestions, "
                "not confirmed equipment diagnoses."
            )

        else:

            st.info(
                "Risk classification column was not found."
            )


# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    st.markdown(
        '<div class="main-title">Dataset Explorer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore the AI4I 2020 predictive maintenance dataset.</div>',
        unsafe_allow_html=True
    )

    if dataset.empty:

        st.warning("Dataset unavailable.")

    else:

        st.markdown("### Dataset Information")

        a, b, c = st.columns(3)

        with a:
            st.metric("Rows", f"{dataset.shape[0]:,}")

        with b:
            st.metric("Columns", dataset.shape[1])

        with c:
            st.metric(
                "Missing Values",
                int(dataset.isnull().sum().sum())
            )

        st.markdown("### Preview")

        st.dataframe(
            dataset.head(100),
            use_container_width=True
        )

        st.markdown("### Statistical Summary")

        st.dataframe(
            dataset.describe(include="all").T,
            use_container_width=True
        )

        st.markdown("### Missing Value Analysis")

        missing = (
            dataset.isnull()
            .sum()
            .reset_index()
        )

        missing.columns = [
            "Feature",
            "Missing Values"
        ]

        fig = px.bar(
            missing,
            x="Feature",
            y="Missing Values",
            title="Missing Values by Feature"
        )

        make_chart(fig)


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

left, right = st.columns(2)

with left:

    st.caption(
        "⚙️ SentinelAI | Intelligent Predictive Maintenance"
    )

with right:

    st.caption(
        "AI & Data Science | Experimental Research Project"
    )