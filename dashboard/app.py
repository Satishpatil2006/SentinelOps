import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# SHAP is optional. SentinelOps can run its core dashboard and predictions
# even if Windows Application Control blocks a compiled SHAP/scikit-learn DLL.
try:
    import shap
    SHAP_AVAILABLE = True
    SHAP_IMPORT_ERROR = None
except Exception as shap_error:
    shap = None
    SHAP_AVAILABLE = False
    SHAP_IMPORT_ERROR = str(shap_error)


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
RISK_PATH = ROOT / "outputs" / "risk" / "machine_risk_report.csv"
ROOT_CAUSE_PATH = ROOT / "outputs" / "monitoring" / "root_cause_report.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "processed_data.npz"
SHAP_DIR = ROOT / "outputs" / "shap"

st.set_page_config(
    page_title="SentinelOps | Industrial Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# STYLING
# =====================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #080F1B; color: #E5EAF2; }
    [data-testid="stSidebar"] {
        background: #101A2A;
        border-right: 1px solid #263449;
    }
    [data-testid="stSidebar"] * { color: #E5EAF2; }
    .main-title {
        font-size: 34px; font-weight: 800;
        color: #F1F5F9; margin-bottom: 3px;
    }
    .subtitle {
        color: #8EA1B9; font-size: 14px; margin-bottom: 25px;
    }
    .section-title {
        font-size: 21px; font-weight: 700;
        color: #F1F5F9; margin: 20px 0 15px 0;
    }
    .metric-card {
        background: linear-gradient(145deg, #142238, #101A2A);
        border: 1px solid #263B56; border-radius: 13px;
        padding: 20px; min-height: 125px;
    }
    .metric-label { color: #91A4BC; font-size: 13px; font-weight: 600; }
    .metric-value {
        color: #F8FAFC; font-size: 29px;
        font-weight: 800; margin-top: 9px;
    }
    .metric-caption { color: #8295AD; font-size: 12px; margin-top: 5px; }
    .panel {
        background: #101A2A; border: 1px solid #263449;
        border-radius: 13px; padding: 20px;
    }
    .status-normal { color: #34D399; font-weight: 700; }
    div.stButton > button {
        background: #0D9488; color: white; border: none;
        border-radius: 8px; padding: 10px 22px; font-weight: 700;
    }
    div.stButton > button:hover { background: #0F766E; color: white; }
    div[data-testid="stMetric"] {
        background: #142238; border: 1px solid #263449;
        padding: 15px; border-radius: 12px;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #263449; border-radius: 10px;
    }
    hr { border-color: #263449; }
    </style>
    """,
    unsafe_allow_html=True,
)

CHART_LAYOUT = {
    "paper_bgcolor": "#101A2A",
    "plot_bgcolor": "#101A2A",
    "font": {"color": "#DCE5F1"},
    "margin": {"l": 20, "r": 20, "t": 50, "b": 20},
    "xaxis": {"gridcolor": "#263449", "zerolinecolor": "#263449"},
    "yaxis": {"gridcolor": "#263449", "zerolinecolor": "#263449"},
    "legend": {"bgcolor": "rgba(0,0,0,0)"},
}


# =====================================================
# RESOURCE LOADING
# =====================================================

@st.cache_resource
def load_models():
    required = {
        "failure": ROOT / "models" / "xgboost.joblib",
        "anomaly": ROOT / "models" / "isolation_forest.joblib",
        "preprocessor": ROOT / "models" / "preprocessor.joblib",
    }

    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing model files: " + ", ".join(missing))

    models = {name: joblib.load(path) for name, path in required.items()}

    models["explainer"] = None
    if SHAP_AVAILABLE:
        try:
            models["explainer"] = shap.TreeExplainer(models["failure"])
        except Exception:
            models["explainer"] = None

    return models


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()


@st.cache_data
def load_risk_report():
    return pd.read_csv(RISK_PATH) if RISK_PATH.exists() else pd.DataFrame()


@st.cache_data
def load_root_cause_report():
    return pd.read_csv(ROOT_CAUSE_PATH) if ROOT_CAUSE_PATH.exists() else pd.DataFrame()


try:
    models = load_models()
    dataset = load_dataset()
    report = load_risk_report()
    root_cause_report = load_root_cause_report()
except Exception as exc:
    st.error("SentinelOps could not load one or more required resources.")
    st.exception(exc)
    st.stop()


# =====================================================
# HELPERS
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
        unsafe_allow_html=True,
    )


def risk_level(score):
    if score >= 75:
        return "Critical"
    if score >= 50:
        return "High"
    if score >= 25:
        return "Medium"
    return "Low"


def risk_color(level):
    return {
        "Low": "#34D399",
        "Medium": "#FBBF24",
        "High": "#FB923C",
        "Critical": "#F87171",
    }.get(level, "#94A3B8")


def make_chart(fig):
    fig.update_layout(**CHART_LAYOUT)
    st.plotly_chart(fig, width="stretch")


def find_column(frame, candidates):
    """Find a column while tolerating capitalization and spaces."""
    if frame.empty:
        return None

    normalized = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in frame.columns
    }

    for candidate in candidates:
        key = str(candidate).strip().lower().replace(" ", "_")
        if key in normalized:
            return normalized[key]

    return None


def get_risk_columns(frame):
    """
    Support both machine_risk_report.csv and root_cause_report.csv.
    Root-cause investigation_priority is used as the classification when
    a dedicated risk classification column is not present.
    """
    risk_col = find_column(
        frame,
        [
            "Risk Level",
            "Risk Category",
            "risk_classification",
            "investigation_priority",
            "risk_level",
            "risk_category",
        ],
    )

    score_col = find_column(
        frame,
        [
            "Risk Score",
            "Combined Risk Score",
            "Combined Risk",
            "risk_score",
            "combined_risk_score",
            "anomaly_score",
        ],
    )

    machine_col = find_column(
        frame,
        [
            "Machine_ID",
            "Machine ID",
            "UDI",
            "machine_id",
            "anomaly_number",
        ],
    )

    return risk_col, score_col, machine_col


def get_transformed_feature_names(preprocessor, transformed):
    """Get names from the fitted transformer; fall back safely if unavailable."""
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        names = []

    feature_count = transformed.shape[1]
    if len(names) != feature_count:
        names = [f"Feature {i + 1}" for i in range(feature_count)]

    return [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in names
    ]


def calculate_anomaly_percentile(model, anomaly_raw_score):
    """Compare the current anomaly score with normal training scores."""
    if not PROCESSED_PATH.exists():
        return None

    try:
        with np.load(PROCESSED_PATH) as saved:
            if "X_train" not in saved or "y_train" not in saved:
                return None

            x_train = saved["X_train"]
            y_train = saved["y_train"]
            normal_data = x_train[y_train == 0]

            if len(normal_data) == 0:
                return None

            reference = -model.decision_function(normal_data)
            return float(
                (np.sum(reference <= anomaly_raw_score) / len(reference)) * 100
            )
    except Exception:
        return None


def get_shap_vector(explainer, transformed):
    if explainer is None:
        raise RuntimeError("SHAP explainer is unavailable.")

    values = explainer.shap_values(transformed)

    if isinstance(values, list):
        values = values[-1]

    values = np.asarray(values)

    if values.ndim == 3:
        values = values[0, :, -1]
    elif values.ndim == 2:
        values = values[0]
    elif values.ndim != 1:
        raise ValueError(f"Unsupported SHAP output shape: {values.shape}")

    return values


def normalize_risk_label(value):
    """Normalize classification labels to LOW/MEDIUM/HIGH/CRITICAL."""
    if pd.isna(value):
        return "UNCLASSIFIED"

    label = str(value).strip().upper()

    aliases = {
        "CRITICAL": "CRITICAL",
        "SEVERE": "CRITICAL",
        "HIGH": "HIGH",
        "MEDIUM": "MEDIUM",
        "MODERATE": "MEDIUM",
        "LOW": "LOW",
    }
    return aliases.get(label, "UNCLASSIFIED")


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding:10px 0 25px 0;">
            <div style="font-size:30px;font-weight:800;color:#2DD4BF;">
                ⚙️ SentinelOps
            </div>
            <div style="font-size:12px;color:#8295AD;">
                INDUSTRIAL INTELLIGENCE PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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
            "Dataset Explorer",
        ],
    )

    st.markdown("---")
    st.markdown("### SYSTEM STATUS")
    st.markdown(
        '<p class="status-normal">● Failure model loaded</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="status-normal">● Anomaly model loaded</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="status-normal">● Risk analytics available</p>',
        unsafe_allow_html=True,
    )

    if SHAP_AVAILABLE and models.get("explainer") is not None:
        st.markdown(
            '<p class="status-normal">● SHAP explainability available</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p style="color:#FBBF24;font-weight:700;">'
            '● SHAP explainability unavailable (optional)</p>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.caption("SentinelOps | Experimental predictive maintenance")
    st.caption("Model outputs are decision-support estimates.")


# =====================================================
# OVERVIEW
# =====================================================

if page == "Overview":
    st.markdown(
        '<div class="main-title">Industrial Intelligence Overview</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Review historical machine performance, model predictions and operational risk.</div>',
        unsafe_allow_html=True,
    )

    total = len(dataset)
    failure_count = 0

    if total and "Machine failure" in dataset.columns:
        failure_count = int(
            pd.to_numeric(
                dataset["Machine failure"], errors="coerce"
            ).fillna(0).sum()
        )

    failure_rate = failure_count / total * 100 if total else 0
    risk_level_col, risk_score_col, _ = get_risk_columns(report)

    average_risk = (
        pd.to_numeric(report[risk_score_col], errors="coerce").mean()
        if risk_score_col and not report.empty else 0
    )

    critical_count = 0
    if risk_level_col and not report.empty:
        critical_count = int(
            report[risk_level_col]
            .apply(normalize_risk_label)
            .eq("CRITICAL")
            .sum()
        )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL RECORDS", f"{total:,}", "Records in AI4I dataset")
    with c2:
        metric_card(
            "HISTORICAL FAILURE RATE",
            f"{failure_rate:.2f}%",
            "Observed dataset failure rate",
        )
    with c3:
        metric_card(
            "AVERAGE RISK SCORE",
            f"{average_risk:.1f}" if pd.notna(average_risk) else "N/A",
            "Experimental score, 0–100",
        )
    with c4:
        metric_card(
            "CRITICAL RECORDS",
            f"{critical_count:,}",
            "Records classified as critical",
        )

    st.markdown(
        '<div class="section-title">Operational Analytics</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)

    with left:
        st.markdown("#### Historical Failure Distribution")
        if not dataset.empty and "Machine failure" in dataset.columns:
            counts = pd.to_numeric(
                dataset["Machine failure"], errors="coerce"
            ).value_counts()

            chart_data = pd.DataFrame({
                "Status": ["Normal", "Failure"],
                "Count": [
                    int(counts.get(0, 0)),
                    int(counts.get(1, 0)),
                ],
            })

            fig = px.pie(
                chart_data,
                names="Status",
                values="Count",
                hole=0.62,
                color="Status",
                color_discrete_map={
                    "Normal": "#0D9488",
                    "Failure": "#F87171",
                },
            )
            fig.update_traces(textinfo="percent+label")
            make_chart(fig)
        else:
            st.info("Failure label is not available in the dataset.")

    with right:
        st.markdown("#### Failure Rate by Machine Type")
        if not dataset.empty and {
            "Type", "Machine failure"
        }.issubset(dataset.columns):
            type_data = (
                dataset.groupby("Type", dropna=False)["Machine failure"]
                .mean()
                .mul(100)
                .reset_index(name="Failure Rate")
            )

            fig = px.bar(
                type_data,
                x="Type",
                y="Failure Rate",
                color="Failure Rate",
                color_continuous_scale="Teal",
                title="Observed failure rate by type (%)",
            )
            make_chart(fig)
        else:
            st.info("Machine type or failure label is unavailable.")

    st.markdown(
        '<div class="section-title">Machine Risk Distribution</div>',
        unsafe_allow_html=True,
    )

    if not report.empty and risk_level_col:
        risk_values = report[risk_level_col].apply(normalize_risk_label)
        order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

        risk_data = (
            risk_values.value_counts()
            .reindex(order, fill_value=0)
            .rename_axis("Risk Level")
            .reset_index(name="Record Count")
        )

        fig = px.bar(
            risk_data,
            x="Risk Level",
            y="Record Count",
            color="Risk Level",
            category_orders={"Risk Level": order},
            color_discrete_map={
                "LOW": "#34D399",
                "MEDIUM": "#FBBF24",
                "HIGH": "#FB923C",
                "CRITICAL": "#F87171",
            },
        )
        make_chart(fig)
    else:
        st.info("Risk report or risk-level column is unavailable.")


# =====================================================
# MACHINE MONITORING
# =====================================================

elif page == "Machine Monitoring":
    st.markdown(
        '<div class="main-title">Machine Monitoring</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Explore historical sensor measurements from the AI4I 2020 dataset.</div>',
        unsafe_allow_html=True,
    )

    if dataset.empty:
        st.warning("Dataset unavailable.")
    else:
        numeric_columns = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]

        available = [
            col for col in numeric_columns if col in dataset.columns
        ]

        if available:
            selected_feature = st.selectbox(
                "Select sensor measurement", available
            )

            color_column = (
                "Machine failure"
                if "Machine failure" in dataset.columns
                else None
            )

            fig = px.histogram(
                dataset,
                x=selected_feature,
                color=color_column,
                marginal="box",
                title=f"{selected_feature} distribution",
                color_discrete_map={
                    0: "#0D9488",
                    1: "#F87171",
                },
            )
            make_chart(fig)

            st.markdown("### Sensor Statistics")
            st.dataframe(
                dataset[available].describe().round(2),
                width="stretch",
            )
        else:
            st.info("No expected sensor columns were found.")

        st.markdown("### Machine Record Lookup")

        if "UDI" in dataset.columns:
            max_udi = int(
                pd.to_numeric(
                    dataset["UDI"], errors="coerce"
                ).max()
            )

            selected_id = st.number_input(
                "Enter machine UDI",
                min_value=1,
                max_value=max(1, max_udi),
                value=1,
                step=1,
            )

            machine = dataset[dataset["UDI"] == selected_id]

            if not machine.empty:
                st.dataframe(machine, width="stretch")
            else:
                st.info("No record found for that UDI.")
        else:
            st.info("UDI column is unavailable.")


# =====================================================
# AI PREDICTIONS
# =====================================================

elif page == "AI Predictions":
    st.markdown(
        '<div class="main-title">AI Failure Prediction</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Estimate failure likelihood and unusual operating behaviour from machine sensor inputs.</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        st.markdown("### Machine Configuration")
        col1, col2 = st.columns(2)

        with col1:
            machine_type = st.selectbox(
                "Machine Type", ["L", "M", "H"]
            )
            air_temp = st.number_input(
                "Air Temperature (K)", 290.0, 310.0, 300.0
            )
            process_temp = st.number_input(
                "Process Temperature (K)", 300.0, 320.0, 310.0
            )

        with col2:
            rotational_speed = st.number_input(
                "Rotational Speed (rpm)", 1000, 3000, 1500
            )
            torque = st.number_input(
                "Torque (Nm)", 0.0, 100.0, 40.0
            )
            tool_wear = st.number_input(
                "Tool Wear (min)", 0, 300, 100
            )

        submitted = st.form_submit_button("ANALYZE MACHINE")

    if submitted:
        input_data = pd.DataFrame(
            [[
                air_temp,
                process_temp,
                rotational_speed,
                torque,
                tool_wear,
                machine_type,
            ]],
            columns=[
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
                "Type",
            ],
        )

        try:
            transformed = models["preprocessor"].transform(input_data)

            failure_probability = float(
                models["failure"].predict_proba(transformed)[0][1]
            )
            failure_score = float(
                np.clip(failure_probability * 100, 0, 100)
            )

            anomaly_prediction = int(
                models["anomaly"].predict(transformed)[0]
            )
            anomaly_raw = float(
                -models["anomaly"].decision_function(transformed)[0]
            )

            anomaly_score = calculate_anomaly_percentile(
                models["anomaly"], anomaly_raw
            )

            if anomaly_score is None:
                anomaly_score = (
                    100.0 if anomaly_prediction == -1 else 0.0
                )

            combined_score = float(
                0.70 * failure_score + 0.30 * anomaly_score
            )
            level = risk_level(combined_score)

            st.markdown("---")
            st.markdown("### AI Analysis Results")
            a, b, c = st.columns(3)

            with a:
                metric_card(
                    "MODEL FAILURE ESTIMATE",
                    f"{failure_score:.2f}%",
                    "XGBoost output; calibration not assumed",
                )

            with b:
                metric_card(
                    "ANOMALY PERCENTILE",
                    f"{anomaly_score:.2f}%",
                    "Relative to normal training reference, when available",
                )

            with c:
                metric_card(
                    "COMBINED RISK INDEX",
                    f"{combined_score:.2f}/100",
                    level,
                )

            st.markdown("### Risk Classification")
            color = risk_color(level)

            st.markdown(
                f'<div class="panel"><h2 style="color:{color};">'
                f'{level.upper()} RISK</h2>'
                '<p>Experimental decision-support index; not a verified '
                'equipment diagnosis.</p></div>',
                unsafe_allow_html=True,
            )

            st.progress(
                int(np.clip(round(combined_score), 0, 100))
            )

            if level == "Critical":
                st.error(
                    "Priority inspection recommended. Verify the machine's physical condition."
                )
            elif level == "High":
                st.warning(
                    "Schedule an inspection and review recent operating conditions."
                )
            elif level == "Medium":
                st.warning(
                    "Continue monitoring and review sensor readings."
                )
            else:
                st.success(
                    "The current scoring system did not identify elevated risk."
                )

            st.caption(
                "The combined index uses provisional weights "
                "(70% model estimate, 30% anomaly percentile). "
                "It is not a calibrated probability of physical failure."
            )

            st.markdown("### Machine Input Summary")
            st.dataframe(input_data, width="stretch")

            st.session_state["last_prediction"] = {
                "input": input_data,
                "transformed": transformed,
                "failure_score": failure_score,
                "anomaly_score": anomaly_score,
                "combined_score": combined_score,
                "level": level,
            }

        except Exception as exc:
            st.error(
                "Prediction failed. Check that the preprocessor and both "
                "models use the same feature schema."
            )
            st.exception(exc)


# =====================================================
# RISK ANALYTICS
# =====================================================

elif page == "Risk Analytics":
    st.markdown(
        '<div class="main-title">Risk Analytics Center</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Filter risk records and identify machines requiring review.</div>',
        unsafe_allow_html=True,
    )

    if report.empty:
        st.warning("Risk report not found. Run src/risk_scoring.py.")
    else:
        risk_col, score_col, machine_col = get_risk_columns(report)

        if risk_col:
            risk_options = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

            selected_risks = st.multiselect(
                "Filter by risk level",
                risk_options,
                default=risk_options,
            )

            normalized_risks = report[risk_col].apply(normalize_risk_label)
            filtered = report[
                normalized_risks.isin(selected_risks)
            ].copy()
        else:
            filtered = report.copy()
            st.warning(
                "Risk-level column not found; showing all records."
            )

        st.metric("Records displayed", f"{len(filtered):,}")

        if risk_col:
            order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            counts = (
                filtered[risk_col]
                .apply(normalize_risk_label)
                .value_counts()
                .reindex(order, fill_value=0)
                .rename_axis("Risk Level")
                .reset_index(name="Record Count")
            )

            fig = px.bar(
                counts,
                x="Risk Level",
                y="Record Count",
                color="Risk Level",
                category_orders={"Risk Level": order},
                color_discrete_map={
                    "LOW": "#34D399",
                    "MEDIUM": "#FBBF24",
                    "HIGH": "#FB923C",
                    "CRITICAL": "#F87171",
                },
            )
            make_chart(fig)

        if score_col and not filtered.empty:
            filtered[score_col] = pd.to_numeric(
                filtered[score_col], errors="coerce"
            )
            fig = px.histogram(
                filtered,
                x=score_col,
                nbins=30,
                title="Risk score distribution",
            )
            make_chart(fig)
            filtered = filtered.sort_values(
                score_col,
                ascending=False,
                na_position="last",
            )

        st.markdown("### Machine Risk Records")
        st.dataframe(filtered, width="stretch")

        st.download_button(
            "Download Risk Report",
            filtered.to_csv(index=False).encode("utf-8"),
            "sentinelops_risk_report.csv",
            "text/csv",
        )


# =====================================================
# EXPLAINABLE AI
# =====================================================

elif page == "Explainable AI":
    st.markdown(
        '<div class="main-title">Explainable Artificial Intelligence</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Inspect global explanations and the latest individual prediction.</div>',
        unsafe_allow_html=True,
    )

    charts = [
        ("Global Feature Importance", "global_feature_importance.png"),
        ("SHAP Summary", "shap_summary.png"),
        ("Individual Machine Explanation", "machine_explanation.png"),
    ]

    for title, filename in charts:
        image_path = SHAP_DIR / filename
        st.markdown(f"### {title}")

        if image_path.exists():
            st.image(str(image_path), width="stretch")
        else:
            st.info(
                f"{filename} not found. Run src/explain_model.py."
            )

    if "last_prediction" in st.session_state:
        st.markdown("---")
        st.markdown("### Explain Latest Prediction")
        last = st.session_state["last_prediction"]

        if (
            not SHAP_AVAILABLE
            or models.get("explainer") is None
        ):
            st.warning(
                "Local SHAP explanation is unavailable. Windows blocked "
                "a compiled dependency during SHAP import, or the explainer "
                "could not be created. The prediction and other dashboard "
                "features remain available."
            )

            if SHAP_IMPORT_ERROR:
                with st.expander("Technical details"):
                    st.code(SHAP_IMPORT_ERROR)
        else:
            try:
                shap_values = get_shap_vector(
                    models["explainer"],
                    last["transformed"],
                )

                feature_names = get_transformed_feature_names(
                    models["preprocessor"],
                    last["transformed"],
                )

                if len(feature_names) != len(shap_values):
                    raise ValueError(
                        f"Feature-name count ({len(feature_names)}) "
                        f"does not match SHAP value count "
                        f"({len(shap_values)})."
                    )

                explanation = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP Contribution": shap_values,
                })

                explanation["Absolute Contribution"] = (
                    explanation["SHAP Contribution"].abs()
                )

                explanation = explanation.sort_values(
                    "Absolute Contribution",
                    ascending=True,
                )

                fig = px.bar(
                    explanation,
                    x="SHAP Contribution",
                    y="Feature",
                    orientation="h",
                    color="SHAP Contribution",
                    color_continuous_scale="RdBu",
                    title="Feature contribution to the model output",
                )
                make_chart(fig)

                st.caption(
                    "SHAP describes how features influence this model output; "
                    "it does not establish physical causation."
                )

            except Exception as exc:
                st.warning(
                    f"Unable to generate the local explanation: {exc}"
                )
    else:
        st.info(
            "Run an analysis in AI Predictions to generate an individual explanation."
        )


# =====================================================
# MAINTENANCE CENTER
# =====================================================

elif page == "Maintenance Center":
    st.markdown(
        '<div class="main-title">Maintenance Intelligence Center</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Prioritize inspections using experimental AI risk assessments and root cause analysis.</div>',
        unsafe_allow_html=True,
    )

    # Prefer the machine risk report when it contains a recognized risk
    # classification. Otherwise use the root-cause investigation report.
    maintenance_report = report.copy()

    maintenance_risk_col, _, _ = get_risk_columns(
        maintenance_report
    ) if not maintenance_report.empty else (None, None, None)

    if not maintenance_risk_col and not root_cause_report.empty:
        maintenance_report = root_cause_report.copy()

    if maintenance_report.empty:
        st.warning(
            "Neither the machine risk report nor the root cause report "
            "is available. Generate a risk report or run root cause analysis first."
        )
    else:
        # Create a normalized copy of the column names for reliable matching.
        maintenance_report.columns = (
            maintenance_report.columns
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
        )

        # Derive risk_classification from existing report fields.
        if "risk_classification" not in maintenance_report.columns:
            if "investigation_priority" in maintenance_report.columns:
                maintenance_report["risk_classification"] = (
                    maintenance_report["investigation_priority"]
                )
            elif "risk_level" in maintenance_report.columns:
                maintenance_report["risk_classification"] = (
                    maintenance_report["risk_level"]
                )
            elif "risk_category" in maintenance_report.columns:
                maintenance_report["risk_classification"] = (
                    maintenance_report["risk_category"]
                )

        if "risk_classification" not in maintenance_report.columns:
            st.warning(
                "Risk classification column was not found. "
                "Expected risk_classification, investigation_priority, "
                "risk_level or risk_category."
            )
            st.write(
                "Available report columns:",
                maintenance_report.columns.tolist(),
            )
        else:
            maintenance_report["risk_classification"] = (
                maintenance_report["risk_classification"]
                .apply(normalize_risk_label)
            )

            priority_order = {
                "CRITICAL": 4,
                "HIGH": 3,
                "MEDIUM": 2,
                "LOW": 1,
                "UNCLASSIFIED": 0,
            }

            maintenance_report["priority_rank"] = (
                maintenance_report["risk_classification"]
                .map(priority_order)
                .fillna(0)
                .astype(int)
            )

            # Read a usable score column if one exists.
            maintenance_score_col = find_column(
                maintenance_report,
                [
                    "risk_score",
                    "combined_risk_score",
                    "combined_risk",
                    "anomaly_score",
                    "failure_score",
                ],
            )

            if maintenance_score_col:
                maintenance_report[maintenance_score_col] = pd.to_numeric(
                    maintenance_report[maintenance_score_col],
                    errors="coerce",
                )

            # Count classifications.
            critical_count = int(
                maintenance_report["risk_classification"]
                .eq("CRITICAL").sum()
            )
            high_count = int(
                maintenance_report["risk_classification"]
                .eq("HIGH").sum()
            )
            medium_count = int(
                maintenance_report["risk_classification"]
                .eq("MEDIUM").sum()
            )
            low_count = int(
                maintenance_report["risk_classification"]
                .eq("LOW").sum()
            )
            unclassified_count = int(
                maintenance_report["risk_classification"]
                .eq("UNCLASSIFIED").sum()
            )

            st.markdown("### Maintenance Risk Overview")

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric("Total Records", len(maintenance_report))
            with c2:
                st.metric("Critical", critical_count)
            with c3:
                st.metric("High", high_count)
            with c4:
                st.metric("Medium / Low", medium_count + low_count)

            if unclassified_count:
                st.caption(
                    f"{unclassified_count} record(s) have no recognized "
                    "risk classification."
                )

            st.markdown("---")
            st.markdown("### Risk Classification Distribution")

            risk_distribution = (
                maintenance_report["risk_classification"]
                .value_counts()
                .reindex(
                    ["LOW", "MEDIUM", "HIGH", "CRITICAL", "UNCLASSIFIED"],
                    fill_value=0,
                )
                .rename_axis("Risk Classification")
                .reset_index(name="Records")
            )

            fig = px.bar(
                risk_distribution,
                x="Risk Classification",
                y="Records",
                color="Risk Classification",
                color_discrete_map={
                    "LOW": "#34D399",
                    "MEDIUM": "#FBBF24",
                    "HIGH": "#FB923C",
                    "CRITICAL": "#F87171",
                    "UNCLASSIFIED": "#94A3B8",
                },
                title="Experimental Maintenance Risk Distribution",
            )
            make_chart(fig)

            # Prioritize CRITICAL first, then HIGH. Use a numeric risk score
            # as a secondary sort when the report provides one.
            priority = maintenance_report[
                maintenance_report["risk_classification"].isin(
                    ["HIGH", "CRITICAL"]
                )
            ].copy()

            sort_columns = ["priority_rank"]
            ascending_values = [False]

            if maintenance_score_col:
                sort_columns.append(maintenance_score_col)
                ascending_values.append(False)

            if not priority.empty:
                priority = priority.sort_values(
                    by=sort_columns,
                    ascending=ascending_values,
                    na_position="last",
                )

            st.markdown("### Priority Inspection List")
            st.metric(
                "Records Requiring Review",
                f"{len(priority):,}",
            )

            if not priority.empty:
                preferred_columns = [
                    "anomaly_number",
                    "machine_id",
                    "udi",
                    "timestamp",
                    "risk_classification",
                    "investigation_priority",
                    "priority_rank",
                    "anomaly_score",
                    "possible_causes",
                    "evidence",
                    "recommendations",
                    "status",
                ]

                display_columns = [
                    column
                    for column in preferred_columns
                    if column in priority.columns
                ]

                # Include any remaining report fields, too.
                if not display_columns:
                    display_columns = priority.columns.tolist()

                st.dataframe(
                    priority[display_columns],
                    width="stretch",
                    hide_index=True,
                )

                st.download_button(
                    "Download Priority Inspection Report",
                    priority.to_csv(index=False).encode("utf-8"),
                    "sentinelops_maintenance_priority.csv",
                    "text/csv",
                )
            else:
                st.success(
                    "No HIGH or CRITICAL records were identified "
                    "in the available report."
                )

            st.markdown("---")
            st.markdown("### General Decision-Support Guidance")

            if critical_count:
                st.error(
                    f"CRITICAL: {critical_count} record(s) require priority "
                    "review and a qualified physical inspection."
                )
            else:
                st.success("No CRITICAL records are present in this report.")

            if high_count:
                st.warning(
                    f"HIGH: {high_count} record(s) should be scheduled "
                    "for inspection."
                )
            else:
                st.info("No HIGH-priority records are present in this report.")

            st.info(
                f"MEDIUM: {medium_count} record(s) should remain under "
                "routine monitoring."
            )
            st.success(
                f"LOW: {low_count} record(s) have lower experimental "
                "risk priority."
            )

            st.caption(
                "Risk classifications in the root-cause report are mapped "
                "from investigation_priority. These are experimental "
                "decision-support labels, not calibrated probabilities, "
                "verified equipment diagnoses, or automatic maintenance instructions."
            )


# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":
    st.markdown(
        '<div class="main-title">Dataset Explorer</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Explore the AI4I 2020 predictive-maintenance dataset.</div>',
        unsafe_allow_html=True,
    )

    if dataset.empty:
        st.warning("Dataset unavailable.")
    else:
        a, b, c = st.columns(3)

        with a:
            st.metric("Rows", f"{dataset.shape[0]:,}")
        with b:
            st.metric("Columns", dataset.shape[1])
        with c:
            st.metric(
                "Missing Values",
                int(dataset.isnull().sum().sum()),
            )

        st.markdown("### Preview")
        st.dataframe(dataset.head(100), width="stretch")

        st.markdown("### Statistical Summary")
        st.dataframe(
            dataset.describe(include="all").T,
            width="stretch",
        )

        st.markdown("### Missing Value Analysis")
        missing = (
            dataset.isnull()
            .sum()
            .rename_axis("Feature")
            .reset_index(name="Missing Values")
        )

        fig = px.bar(
            missing,
            x="Feature",
            y="Missing Values",
            title="Missing values by feature",
        )
        make_chart(fig)


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")
left, right = st.columns(2)

with left:
    st.caption("⚙️ SentinelOps | Intelligent Predictive Maintenance")

with right:
    st.caption("AI & Data Science | Experimental research project")
