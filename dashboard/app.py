import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# SHAP is optional. The dashboard remains usable if its compiled dependencies
# cannot be imported on the host machine.
try:
    import shap
    SHAP_AVAILABLE = True
    SHAP_IMPORT_ERROR = None
except Exception as shap_error:
    shap = None
    SHAP_AVAILABLE = False
    SHAP_IMPORT_ERROR = str(shap_error)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
RISK_PATH = ROOT / "outputs" / "risk" / "machine_risk_report.csv"
ROOT_CAUSE_PATH = ROOT / "outputs" / "monitoring" / "root_cause_report.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "processed_data.npz"
SHAP_DIR = ROOT / "outputs" / "shap"

st.set_page_config(
    page_title="SentinelOps | AIOps Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# DESIGN SYSTEM
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #080d18;
        --surface: #101827;
        --surface-2: #141f31;
        --surface-3: #19263a;
        --border: rgba(148, 163, 184, .15);
        --text: #edf3fb;
        --muted: #91a2b9;
        --teal: #36d6c3;
        --blue: #60a5fa;
        --green: #4ade80;
        --amber: #fbbf24;
        --orange: #fb923c;
        --red: #fb7185;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 15% 0%, rgba(20, 184, 166, .09), transparent 34%),
            radial-gradient(ellipse at 95% 10%, rgba(59, 130, 246, .08), transparent 30%),
            var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(8, 13, 24, .78);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101a2a 0%, #0c1422 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }
    [data-testid="stSidebar"] * {
        color: var(--text);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .42rem .25rem;
    }
    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -.025em;
        color: var(--text);
    }
    p, label, li {
        color: #d4deeb;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.45rem 1.65rem;
        margin-bottom: 1.35rem;
        border: 1px solid rgba(54, 214, 195, .22);
        border-radius: 18px;
        background:
            linear-gradient(110deg, rgba(19, 43, 57, .96), rgba(17, 29, 47, .96) 58%, rgba(23, 38, 62, .94));
        box-shadow: 0 18px 55px rgba(0, 0, 0, .18);
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 240px;
        height: 240px;
        right: -65px;
        top: -125px;
        border-radius: 50%;
        border: 1px solid rgba(54, 214, 195, .18);
        box-shadow: 0 0 0 25px rgba(54, 214, 195, .025),
                    0 0 0 55px rgba(54, 214, 195, .02);
    }
    .eyebrow {
        color: var(--teal);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.75rem, 3vw, 2.45rem);
        font-weight: 700;
        line-height: 1.15;
        color: #f8fbff;
        margin: 0;
    }
    .hero-subtitle {
        color: #a9bbcf;
        font-size: .94rem;
        margin-top: .55rem;
        max-width: 760px;
    }
    .hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: .55rem;
        margin-top: 1rem;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: .38rem;
        padding: .34rem .68rem;
        border: 1px solid rgba(148, 163, 184, .20);
        border-radius: 999px;
        background: rgba(8, 13, 24, .28);
        color: #c8d6e7;
        font-size: .72rem;
        font-weight: 700;
    }
    .pill-live {
        color: #76f0c1;
        border-color: rgba(74, 222, 128, .3);
    }
    .section-heading {
        display: flex;
        align-items: center;
        gap: .65rem;
        margin: 1.55rem 0 .8rem;
        color: #eff6ff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.12rem;
        font-weight: 700;
    }
    .section-heading:before {
        content: "";
        width: 4px;
        height: 20px;
        border-radius: 5px;
        background: linear-gradient(180deg, var(--teal), var(--blue));
    }
    .metric-card {
        position: relative;
        min-height: 132px;
        padding: 1.05rem 1.1rem;
        overflow: hidden;
        border: 1px solid var(--border);
        border-radius: 15px;
        background: linear-gradient(145deg, rgba(23, 36, 56, .98), rgba(15, 25, 40, .98));
        box-shadow: 0 10px 28px rgba(0, 0, 0, .13);
    }
    .metric-card:after {
        content: "";
        position: absolute;
        right: -24px;
        bottom: -45px;
        width: 105px;
        height: 105px;
        border-radius: 50%;
        background: rgba(54, 214, 195, .055);
    }
    .metric-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: .5rem;
    }
    .metric-label {
        color: #9aadc3;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .075em;
        text-transform: uppercase;
    }
    .metric-icon {
        display: grid;
        place-items: center;
        width: 30px;
        height: 30px;
        border-radius: 9px;
        color: var(--teal);
        background: rgba(54, 214, 195, .10);
        font-size: .95rem;
    }
    .metric-value {
        color: #f5f8fc;
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.55rem, 2.3vw, 2rem);
        font-weight: 700;
        line-height: 1.25;
        margin-top: .55rem;
    }
    .metric-caption {
        color: #8397b0;
        font-size: .73rem;
        margin-top: .28rem;
    }
    .surface {
        padding: 1rem 1.1rem;
        border: 1px solid var(--border);
        border-radius: 15px;
        background: rgba(16, 24, 39, .88);
    }
    .status-line {
        display: flex;
        align-items: center;
        gap: .55rem;
        margin: .45rem 0;
        color: #cbd8e7;
        font-size: .82rem;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        display: inline-block;
        border-radius: 50%;
        background: var(--green);
        box-shadow: 0 0 12px rgba(74, 222, 128, .45);
    }
    .status-warn { background: var(--amber); box-shadow: 0 0 12px rgba(251, 191, 36, .35); }
    .status-off { background: #64748b; box-shadow: none; }
    .risk-badge {
        display: inline-block;
        padding: .38rem .78rem;
        border-radius: 999px;
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .07em;
    }
    .risk-low { color: #86efac; background: rgba(34, 197, 94, .12); border: 1px solid rgba(34,197,94,.24); }
    .risk-medium { color: #fde68a; background: rgba(245, 158, 11, .12); border: 1px solid rgba(245,158,11,.24); }
    .risk-high { color: #fdba74; background: rgba(249, 115, 22, .12); border: 1px solid rgba(249,115,22,.24); }
    .risk-critical { color: #fda4af; background: rgba(244, 63, 94, .12); border: 1px solid rgba(244,63,94,.24); }
    .small-muted { color: #8da1b8; font-size: .78rem; }
    .footer {
        border-top: 1px solid var(--border);
        margin-top: 2.5rem;
        padding-top: 1rem;
        color: #73869e;
        font-size: .74rem;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border: 1px solid rgba(54, 214, 195, .32);
        border-radius: 10px;
        color: #041714;
        background: linear-gradient(110deg, #48e0c8, #36c9b8);
        font-weight: 800;
        padding: .62rem 1.05rem;
        transition: all .18s ease;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        border-color: #8ff8e8;
        color: #041714;
        background: #72ead8;
        box-shadow: 0 5px 20px rgba(54, 214, 195, .17);
    }
    .stDownloadButton > button {
        border-radius: 9px;
        border: 1px solid rgba(96, 165, 250, .35);
        background: rgba(37, 99, 235, .12);
        color: #bfdbfe;
        font-weight: 700;
    }
    [data-testid="stMetric"] {
        padding: .8rem 1rem;
        border: 1px solid var(--border);
        border-radius: 13px;
        background: rgba(20, 31, 49, .85);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background: #111d2e;
        border-color: #2a3b52;
    }
    hr { border-color: var(--border); }
    [data-testid="stAlert"] { border-radius: 11px; }
    </style>
    """,
    unsafe_allow_html=True,
)

CHART_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"color": "#d7e2f0", "family": "DM Sans, sans-serif"},
    "margin": {"l": 18, "r": 18, "t": 48, "b": 18},
    "xaxis": {
        "gridcolor": "rgba(148,163,184,.12)",
        "zerolinecolor": "rgba(148,163,184,.12)",
        "linecolor": "rgba(148,163,184,.18)",
    },
    "yaxis": {
        "gridcolor": "rgba(148,163,184,.12)",
        "zerolinecolor": "rgba(148,163,184,.12)",
        "linecolor": "rgba(148,163,184,.18)",
    },
    "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"color": "#cbd5e1"}},
    "hoverlabel": {
        "bgcolor": "#17263a",
        "bordercolor": "#36d6c3",
        "font": {"color": "#f8fafc"},
    },
}


# =========================================================
# DATA AND MODEL LOADING
# =========================================================

@st.cache_resource
def load_models():
    required = {
        "failure": ROOT / "models" / "xgboost.joblib",
        "anomaly": ROOT / "models" / "isolation_forest.joblib",
        "preprocessor": ROOT / "models" / "preprocessor.joblib",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required model files: " + ", ".join(missing))

    loaded = {name: joblib.load(path) for name, path in required.items()}
    loaded["explainer"] = None
    if SHAP_AVAILABLE:
        try:
            loaded["explainer"] = shap.TreeExplainer(loaded["failure"])
        except Exception:
            loaded["explainer"] = None
    return loaded


@st.cache_data
def load_csv(path_string):
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


models = None
model_load_error = None
try:
    models = load_models()
except Exception as exc:
    model_load_error = str(exc)

dataset = load_csv(str(DATA_PATH))
report = load_csv(str(RISK_PATH))
root_cause_report = load_csv(str(ROOT_CAUSE_PATH))


# =========================================================
# SHARED HELPERS
# =========================================================

def metric_card(title, value, caption, icon="◈"):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">
                <div class="metric-label">{title}</div>
                <div class="metric-icon">{icon}</div>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(eyebrow, title, subtitle, tags=None):
    tag_html = ""
    if tags:
        tag_html = '<div class="hero-meta">' + "".join(
            f'<span class="pill">{tag}</span>' for tag in tags
        ) + "</div>"
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{eyebrow}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
            {tag_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)


def make_chart(fig, height=340):
    fig.update_layout(**CHART_LAYOUT, height=height)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def find_column(frame, candidates):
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
    risk_col = find_column(
        frame,
        [
            "Risk Level", "Risk Category", "risk_classification",
            "investigation_priority", "risk_level", "risk_category",
        ],
    )
    score_col = find_column(
        frame,
        [
            "Risk Score", "Combined Risk Score", "Combined Risk",
            "risk_score", "combined_risk_score", "combined_risk",
            "anomaly_score", "failure_score",
        ],
    )
    machine_col = find_column(
        frame,
        ["Machine_ID", "Machine ID", "UDI", "machine_id", "anomaly_number"],
    )
    return risk_col, score_col, machine_col


def normalize_risk_label(value):
    if pd.isna(value):
        return "UNCLASSIFIED"
    label = str(value).strip().upper()
    aliases = {
        "CRITICAL": "CRITICAL", "SEVERE": "CRITICAL",
        "HIGH": "HIGH", "MEDIUM": "MEDIUM",
        "MODERATE": "MEDIUM", "LOW": "LOW",
    }
    return aliases.get(label, "UNCLASSIFIED")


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
        "Low": "#4ade80",
        "Medium": "#fbbf24",
        "High": "#fb923c",
        "Critical": "#fb7185",
    }.get(level, "#94a3b8")


def risk_badge(level):
    css = {
        "LOW": "risk-low",
        "MEDIUM": "risk-medium",
        "HIGH": "risk-high",
        "CRITICAL": "risk-critical",
    }.get(str(level).upper(), "")
    return f'<span class="risk-badge {css}">{str(level).upper()}</span>'


def get_transformed_feature_names(preprocessor, transformed):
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
                np.sum(reference <= anomaly_raw_score) / len(reference) * 100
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


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

NAV_ITEMS = [
    "◫  Command Center",
    "⌁  Machine Monitoring",
    "✦  AI Predictions",
    "◉  Risk Analytics",
    "⌖  Explainable AI",
    "▣  Maintenance Center",
    "▤  Dataset Explorer",
]
NAV_TO_PAGE = {
    "◫  Command Center": "Command Center",
    "⌁  Machine Monitoring": "Machine Monitoring",
    "✦  AI Predictions": "AI Predictions",
    "◉  Risk Analytics": "Risk Analytics",
    "⌖  Explainable AI": "Explainable AI",
    "▣  Maintenance Center": "Maintenance Center",
    "▤  Dataset Explorer": "Dataset Explorer",
}

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 4px 0 18px 0;">
            <div style="display:flex;align-items:center;gap:10px;">
                <div style="width:42px;height:42px;border-radius:13px;
                    display:grid;place-items:center;
                    background:linear-gradient(135deg,#36d6c3,#2584bd);
                    color:#06131c;font-size:23px;font-weight:900;">S</div>
                <div>
                    <div style="font-family:Space Grotesk,sans-serif;
                        font-size:23px;font-weight:700;color:#f5f9ff;">
                        Sentinel<span style="color:#36d6c3;">Ops</span>
                    </div>
                    <div style="font-size:9px;letter-spacing:1.5px;
                        color:#8fa4bd;font-weight:800;">AIOPS PLATFORM</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    selected_nav = st.radio(
        "WORKSPACE",
        NAV_ITEMS,
        index=0,
        label_visibility="visible",
    )
    page = NAV_TO_PAGE[selected_nav]

    st.markdown("---")
    st.markdown("#### PLATFORM STATUS")
    if model_load_error:
        st.markdown(
            '<div class="status-line"><span class="status-dot status-off"></span>AI models not loaded</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-line"><span class="status-dot"></span>Failure model ready</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="status-line"><span class="status-dot"></span>Anomaly model ready</div>',
            unsafe_allow_html=True,
        )

    if not dataset.empty:
        st.markdown(
            '<div class="status-line"><span class="status-dot"></span>AI4I dataset available</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-line"><span class="status-dot status-warn"></span>Dataset unavailable</div>',
            unsafe_allow_html=True,
        )

    if SHAP_AVAILABLE and models and models.get("explainer") is not None:
        st.markdown(
            '<div class="status-line"><span class="status-dot"></span>SHAP explainability ready</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-line"><span class="status-dot status-warn"></span>SHAP optional / unavailable</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.caption("BUILD 1.0 · INDUSTRIAL INTELLIGENCE")
    st.caption("AI outputs are experimental decision-support estimates.")

if model_load_error:
    st.error("Required AI model files could not be loaded.")
    st.code(model_load_error)
    st.info(
        "Check that xgboost.joblib, isolation_forest.joblib and "
        "preprocessor.joblib exist in the project's models folder."
    )
    st.stop()


# =========================================================
# COMMAND CENTER
# =========================================================

if page == "Command Center":
    page_header(
        "OPERATIONS OVERVIEW",
        "AIOps Command Center",
        "A unified view of industrial failure patterns, model-generated risk and dataset health.",
        ["AI4I 2020 DATASET", "PREDICTIVE MAINTENANCE", "MODEL-DRIVEN INSIGHTS"],
    )

    total = len(dataset)
    failure_count = 0
    if total and "Machine failure" in dataset.columns:
        failure_count = int(
            safe_numeric(dataset["Machine failure"]).fillna(0).sum()
        )
    failure_rate = failure_count / total * 100 if total else 0

    risk_col, score_col, _ = get_risk_columns(report)
    average_risk = (
        safe_numeric(report[score_col]).mean()
        if score_col and not report.empty else np.nan
    )
    critical_count = 0
    high_count = 0
    if risk_col and not report.empty:
        labels = report[risk_col].apply(normalize_risk_label)
        critical_count = int(labels.eq("CRITICAL").sum())
        high_count = int(labels.eq("HIGH").sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("DATASET RECORDS", f"{total:,}", "Available historical observations", "▤")
    with c2:
        metric_card("OBSERVED FAILURE RATE", f"{failure_rate:.2f}%", "Historical AI4I dataset label rate", "◉")
    with c3:
        metric_card(
            "AVERAGE RISK SCORE",
            f"{average_risk:.1f}" if pd.notna(average_risk) else "N/A",
            "Report score · experimental 0–100 scale",
            "◈",
        )
    with c4:
        metric_card("HIGH / CRITICAL", f"{high_count + critical_count:,}", "Records flagged for review", "⚑")

    section("Operational intelligence")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### Historical machine outcomes")
        if not dataset.empty and "Machine failure" in dataset.columns:
            counts = safe_numeric(dataset["Machine failure"]).value_counts()
            chart_data = pd.DataFrame({
                "Outcome": ["Normal", "Failure"],
                "Records": [int(counts.get(0, 0)), int(counts.get(1, 0))],
            })
            fig = px.pie(
                chart_data,
                names="Outcome",
                values="Records",
                hole=.68,
                color="Outcome",
                color_discrete_map={"Normal": "#36d6c3", "Failure": "#fb7185"},
            )
            fig.update_traces(
                textposition="outside",
                textinfo="percent+label",
                marker=dict(line=dict(color="#101827", width=3)),
            )
            make_chart(fig, 330)
        else:
            st.info("Machine failure labels are unavailable.")

    with right:
        st.markdown("#### Failure rate by machine type")
        if not dataset.empty and {"Type", "Machine failure"}.issubset(dataset.columns):
            type_data = (
                dataset.groupby("Type", dropna=False)["Machine failure"]
                .mean().mul(100).reset_index(name="Failure Rate")
            )
            fig = px.bar(
                type_data,
                x="Type",
                y="Failure Rate",
                color="Type",
                text=type_data["Failure Rate"].map(lambda x: f"{x:.2f}%"),
                color_discrete_sequence=["#36d6c3", "#60a5fa", "#a78bfa"],
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(title="Observed failure rate (%)")
            make_chart(fig, 330)
        else:
            st.info("Machine type or failure labels are unavailable.")

    section("Risk posture")
    if not report.empty and risk_col:
        order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        labels = report[risk_col].apply(normalize_risk_label)
        risk_data = (
            labels.value_counts().reindex(order, fill_value=0)
            .rename_axis("Risk level").reset_index(name="Records")
        )
        fig = px.bar(
            risk_data,
            x="Risk level",
            y="Records",
            color="Risk level",
            category_orders={"Risk level": order},
            color_discrete_map={
                "LOW": "#4ade80", "MEDIUM": "#fbbf24",
                "HIGH": "#fb923c", "CRITICAL": "#fb7185",
            },
        )
        fig.update_traces(marker_line_width=0)
        make_chart(fig, 300)
    else:
        st.info("A machine risk report with a recognized risk column has not been generated.")

    st.markdown(
        '<div class="small-muted">Scope note: the overview currently summarizes the AI4I historical dataset and generated risk reports. It is not a live infrastructure telemetry screen.</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# MACHINE MONITORING
# =========================================================

elif page == "Machine Monitoring":
    page_header(
        "SENSOR OBSERVABILITY",
        "Machine Monitoring",
        "Explore historical sensor behaviour and inspect individual AI4I machine records.",
        ["HISTORICAL SENSOR DATA", "AI4I 2020"],
    )

    if dataset.empty:
        st.warning("Dataset unavailable. Check data/raw/ai4i2020.csv.")
    else:
        numeric_columns = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
        available = [col for col in numeric_columns if col in dataset.columns]

        if available:
            selected_feature = st.selectbox("Sensor channel", available)
            color_column = "Machine failure" if "Machine failure" in dataset.columns else None
            fig = px.histogram(
                dataset,
                x=selected_feature,
                color=color_column,
                marginal="box",
                nbins=45,
                opacity=.88,
                color_discrete_map={0: "#36d6c3", 1: "#fb7185"},
                title=f"{selected_feature} · distribution",
            )
            make_chart(fig, 390)

            section("Sensor statistics")
            stats = dataset[available].describe().T.round(2)
            st.dataframe(stats, use_container_width=True)

        section("Machine record lookup")
        if "UDI" in dataset.columns:
            udi_values = safe_numeric(dataset["UDI"]).dropna()
            if not udi_values.empty:
                min_udi = int(udi_values.min())
                max_udi = int(udi_values.max())
                selected_id = st.number_input(
                    "Machine record UDI",
                    min_value=min_udi,
                    max_value=max_udi,
                    value=min_udi,
                    step=1,
                )
                machine = dataset[safe_numeric(dataset["UDI"]) == selected_id]
                if not machine.empty:
                    st.dataframe(machine, use_container_width=True, hide_index=True)
                else:
                    st.info("No record found for the selected UDI.")
            else:
                st.info("UDI values are not valid numeric identifiers.")
        else:
            st.info("UDI column is unavailable in this dataset.")


# =========================================================
# AI PREDICTIONS
# =========================================================

elif page == "AI Predictions":
    page_header(
        "PREDICTIVE INTELLIGENCE",
        "AI Failure Assessment",
        "Submit machine sensor conditions to evaluate the XGBoost failure estimate and Isolation Forest anomaly behaviour.",
        ["XGBOOST", "ISOLATION FOREST", "EXPERIMENTAL MODEL OUTPUT"],
    )

    with st.form("prediction_form", border=True):
        section("Machine operating conditions")
        col1, col2 = st.columns(2)
        with col1:
            machine_type = st.selectbox("Machine type", ["L", "M", "H"])
            air_temp = st.number_input("Air temperature (K)", 290.0, 310.0, 300.0, .1)
            process_temp = st.number_input("Process temperature (K)", 300.0, 320.0, 310.0, .1)
        with col2:
            rotational_speed = st.number_input("Rotational speed (rpm)", 1000, 3000, 1500, 10)
            torque = st.number_input("Torque (Nm)", 0.0, 100.0, 40.0, .5)
            tool_wear = st.number_input("Tool wear (min)", 0, 300, 100, 1)

        submitted = st.form_submit_button("Run AI assessment", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame(
            [[air_temp, process_temp, rotational_speed, torque, tool_wear, machine_type]],
            columns=[
                "Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Type",
            ],
        )
        try:
            transformed = models["preprocessor"].transform(input_data)
            failure_probability = float(models["failure"].predict_proba(transformed)[0][1])
            failure_score = float(np.clip(failure_probability * 100, 0, 100))

            anomaly_prediction = int(models["anomaly"].predict(transformed)[0])
            anomaly_raw = float(-models["anomaly"].decision_function(transformed)[0])
            anomaly_score = calculate_anomaly_percentile(models["anomaly"], anomaly_raw)
            if anomaly_score is None:
                anomaly_score = 100.0 if anomaly_prediction == -1 else 0.0

            combined_score = float(0.70 * failure_score + 0.30 * anomaly_score)
            level = risk_level(combined_score)

            section("Assessment results")
            a, b, c = st.columns(3)
            with a:
                metric_card("XGBOOST OUTPUT", f"{failure_score:.2f}%", "Model score · calibration not assumed", "✦")
            with b:
                metric_card("ANOMALY PERCENTILE", f"{anomaly_score:.2f}%", "Relative training-reference score when available", "⌁")
            with c:
                metric_card("COMBINED RISK INDEX", f"{combined_score:.2f}/100", f"{level} · provisional weighted index", "⚑")

            color = risk_color(level)
            st.markdown(
                f"""
                <div class="surface" style="margin-top:1rem;">
                    <div class="small-muted">MODEL-BASED RISK CLASSIFICATION</div>
                    <div style="font-family:Space Grotesk,sans-serif;font-size:2rem;
                        font-weight:700;color:{color};margin:.35rem 0;">
                        {level.upper()} RISK
                    </div>
                    <div class="small-muted">Combined index: {combined_score:.1f} / 100</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(int(np.clip(round(combined_score), 0, 100)))

            if level == "Critical":
                st.error("Priority review suggested. Verify the machine's physical condition with a qualified inspection.")
            elif level == "High":
                st.warning("Review operating conditions and consider scheduling an inspection.")
            elif level == "Medium":
                st.info("Continue monitoring and review sensor trends.")
            else:
                st.success("The current experimental scoring method did not identify elevated risk.")

            st.caption(
                "The combined index uses provisional weights (70% XGBoost output, "
                "30% anomaly percentile). It is not a calibrated probability of physical failure."
            )

            section("Submitted sensor profile")
            st.dataframe(input_data, use_container_width=True, hide_index=True)

            st.session_state["last_prediction"] = {
                "input": input_data,
                "transformed": transformed,
                "failure_score": failure_score,
                "anomaly_score": anomaly_score,
                "combined_score": combined_score,
                "level": level,
            }
        except Exception as exc:
            st.error("Prediction could not be completed. Verify model and preprocessor feature compatibility.")
            with st.expander("Technical details"):
                st.exception(exc)

    elif "last_prediction" in st.session_state:
        last = st.session_state["last_prediction"]
        section("Most recent assessment")
        a, b, c = st.columns(3)
        with a:
            metric_card("XGBOOST OUTPUT", f'{last["failure_score"]:.2f}%', "Previous model assessment", "✦")
        with b:
            metric_card("ANOMALY PERCENTILE", f'{last["anomaly_score"]:.2f}%', "Previous reference percentile", "⌁")
        with c:
            metric_card("COMBINED RISK INDEX", f'{last["combined_score"]:.2f}/100', last["level"], "⚑")


# =========================================================
# RISK ANALYTICS
# =========================================================

elif page == "Risk Analytics":
    page_header(
        "RISK INTELLIGENCE",
        "Risk Analytics",
        "Filter generated machine-risk assessments, inspect score distributions and export records for further review.",
        ["RISK REPORT", "PRIORITIZATION", "CSV EXPORT"],
    )

    if report.empty:
        st.warning("Risk report not found. Generate it using the project's risk-scoring workflow.")
    else:
        risk_col, score_col, machine_col = get_risk_columns(report)
        filtered = report.copy()

        if risk_col:
            options = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            selected = st.multiselect("Risk classification", options, default=options)
            normalized = report[risk_col].apply(normalize_risk_label)
            filtered = report[normalized.isin(selected)].copy()
        else:
            st.warning("No recognized risk-classification column was found. Showing all report records.")

        total_filtered = len(filtered)
        st.metric("Records in current view", f"{total_filtered:,}")

        if risk_col:
            order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            counts = (
                filtered[risk_col].apply(normalize_risk_label)
                .value_counts().reindex(order, fill_value=0)
                .rename_axis("Risk level").reset_index(name="Records")
            )
            fig = px.bar(
                counts, x="Risk level", y="Records", color="Risk level",
                category_orders={"Risk level": order},
                color_discrete_map={
                    "LOW": "#4ade80", "MEDIUM": "#fbbf24",
                    "HIGH": "#fb923c", "CRITICAL": "#fb7185",
                },
            )
            make_chart(fig, 300)

        if score_col and not filtered.empty:
            filtered[score_col] = safe_numeric(filtered[score_col])
            fig = px.histogram(filtered, x=score_col, nbins=32, title="Risk score distribution")
            make_chart(fig, 300)
            filtered = filtered.sort_values(score_col, ascending=False, na_position="last")

        section("Machine risk records")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered risk report",
            filtered.to_csv(index=False).encode("utf-8"),
            "sentinelops_risk_report.csv",
            "text/csv",
            use_container_width=True,
        )


# =========================================================
# EXPLAINABLE AI
# =========================================================

elif page == "Explainable AI":
    page_header(
        "MODEL TRANSPARENCY",
        "Explainable AI",
        "Review saved global explanation artifacts and inspect feature contributions for the latest prediction.",
        ["SHAP", "FEATURE CONTRIBUTIONS", "MODEL INTERPRETABILITY"],
    )

    charts = [
        ("Global feature importance", "global_feature_importance.png"),
        ("SHAP summary", "shap_summary.png"),
        ("Individual machine explanation", "machine_explanation.png"),
    ]
    for title, filename in charts:
        image_path = SHAP_DIR / filename
        with st.container(border=True):
            st.markdown(f"#### {title}")
            if image_path.exists():
                st.image(str(image_path), use_container_width=True)
            else:
                st.info(f"{filename} is not available. Run the project's explainability workflow to generate it.")

    if "last_prediction" not in st.session_state:
        st.info("Run an assessment in AI Predictions to generate a local explanation.")
    else:
        section("Latest prediction explanation")
        last = st.session_state["last_prediction"]
        if not SHAP_AVAILABLE or models.get("explainer") is None:
            st.warning("Local SHAP explanation is unavailable. Prediction functionality remains available.")
            if SHAP_IMPORT_ERROR:
                with st.expander("SHAP import diagnostics"):
                    st.code(SHAP_IMPORT_ERROR)
        else:
            try:
                shap_values = get_shap_vector(models["explainer"], last["transformed"])
                feature_names = get_transformed_feature_names(models["preprocessor"], last["transformed"])
                if len(feature_names) != len(shap_values):
                    raise ValueError(
                        f"Feature-name count ({len(feature_names)}) does not match "
                        f"SHAP value count ({len(shap_values)})."
                    )
                explanation = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP contribution": shap_values,
                })
                explanation["Absolute contribution"] = explanation["SHAP contribution"].abs()
                explanation = explanation.sort_values("Absolute contribution", ascending=True)
                fig = px.bar(
                    explanation,
                    x="SHAP contribution",
                    y="Feature",
                    orientation="h",
                    color="SHAP contribution",
                    color_continuous_scale=["#fb7185", "#26364c", "#36d6c3"],
                    title="Feature contribution to model output",
                )
                make_chart(fig, 420)
                st.caption("SHAP explains model output behaviour; it does not establish physical causation.")
            except Exception as exc:
                st.warning(f"Unable to generate the local explanation: {exc}")


# =========================================================
# MAINTENANCE CENTER
# =========================================================

elif page == "Maintenance Center":
    page_header(
        "MAINTENANCE OPERATIONS",
        "Maintenance Intelligence",
        "Prioritize inspection candidates using the available machine-risk and root-cause reports.",
        ["INSPECTION PRIORITY", "ROOT-CAUSE REPORT", "DECISION SUPPORT"],
    )

    maintenance_report = report.copy()
    maintenance_risk_col, _, _ = get_risk_columns(maintenance_report) if not maintenance_report.empty else (None, None, None)
    if not maintenance_risk_col and not root_cause_report.empty:
        maintenance_report = root_cause_report.copy()

    if maintenance_report.empty:
        st.warning("Neither the machine risk report nor the root-cause report is available.")
    else:
        maintenance_report.columns = (
            maintenance_report.columns.astype(str).str.strip().str.lower()
            .str.replace(r"\s+", "_", regex=True)
        )
        if "risk_classification" not in maintenance_report.columns:
            for candidate in ["investigation_priority", "risk_level", "risk_category"]:
                if candidate in maintenance_report.columns:
                    maintenance_report["risk_classification"] = maintenance_report[candidate]
                    break

        if "risk_classification" not in maintenance_report.columns:
            st.warning("No recognized risk-classification column was found.")
            st.write("Available columns:", maintenance_report.columns.tolist())
        else:
            maintenance_report["risk_classification"] = maintenance_report["risk_classification"].apply(normalize_risk_label)
            rank_map = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "UNCLASSIFIED": 0}
            maintenance_report["priority_rank"] = maintenance_report["risk_classification"].map(rank_map).fillna(0).astype(int)

            score_col = find_column(
                maintenance_report,
                ["risk_score", "combined_risk_score", "combined_risk", "anomaly_score", "failure_score"],
            )
            if score_col:
                maintenance_report[score_col] = safe_numeric(maintenance_report[score_col])

            counts = maintenance_report["risk_classification"].value_counts()
            critical_count = int(counts.get("CRITICAL", 0))
            high_count = int(counts.get("HIGH", 0))
            medium_count = int(counts.get("MEDIUM", 0))
            low_count = int(counts.get("LOW", 0))
            unclassified_count = int(counts.get("UNCLASSIFIED", 0))

            a, b, c, d = st.columns(4)
            with a:
                metric_card("TOTAL RECORDS", f"{len(maintenance_report):,}", "Available report entries", "▤")
            with b:
                metric_card("CRITICAL", f"{critical_count:,}", "Highest review priority", "⚑")
            with c:
                metric_card("HIGH", f"{high_count:,}", "Inspection candidates", "!")
            with d:
                metric_card("MEDIUM / LOW", f"{medium_count + low_count:,}", "Routine review / monitoring", "◈")

            if unclassified_count:
                st.caption(f"{unclassified_count} record(s) have unrecognized classification labels.")

            section("Risk classification distribution")
            distribution = (
                maintenance_report["risk_classification"].value_counts()
                .reindex(["LOW", "MEDIUM", "HIGH", "CRITICAL", "UNCLASSIFIED"], fill_value=0)
                .rename_axis("Risk classification").reset_index(name="Records")
            )
            fig = px.bar(
                distribution, x="Risk classification", y="Records",
                color="Risk classification",
                color_discrete_map={
                    "LOW": "#4ade80", "MEDIUM": "#fbbf24",
                    "HIGH": "#fb923c", "CRITICAL": "#fb7185",
                    "UNCLASSIFIED": "#94a3b8",
                },
            )
            make_chart(fig, 300)

            priority = maintenance_report[
                maintenance_report["risk_classification"].isin(["CRITICAL", "HIGH"])
            ].copy()
            sort_cols = ["priority_rank"]
            if score_col:
                sort_cols.append(score_col)
            if not priority.empty:
                priority = priority.sort_values(sort_cols, ascending=[False] * len(sort_cols), na_position="last")

            section("Priority inspection queue")
            st.metric("Records requiring review", f"{len(priority):,}")
            if not priority.empty:
                preferred = [
                    "anomaly_number", "machine_id", "udi", "timestamp",
                    "risk_classification", "investigation_priority",
                    "priority_rank", "anomaly_score", "possible_causes",
                    "evidence", "recommendations", "status",
                ]
                display_columns = [column for column in preferred if column in priority.columns]
                if not display_columns:
                    display_columns = priority.columns.tolist()
                st.dataframe(priority[display_columns], use_container_width=True, hide_index=True)
                st.download_button(
                    "Download priority inspection report",
                    priority.to_csv(index=False).encode("utf-8"),
                    "sentinelops_maintenance_priority.csv",
                    "text/csv",
                    use_container_width=True,
                )
            else:
                st.success("No HIGH or CRITICAL records were identified in the available report.")

            section("Decision-support guidance")
            if critical_count:
                st.error(f"CRITICAL: {critical_count} record(s) require priority review and qualified physical inspection.")
            else:
                st.success("No CRITICAL records are present in this report.")
            if high_count:
                st.warning(f"HIGH: {high_count} record(s) should be considered for scheduled inspection.")
            else:
                st.info("No HIGH-priority records are present.")
            st.caption(
                "These classifications are experimental decision-support labels, not calibrated probabilities, "
                "verified equipment diagnoses or automatic maintenance instructions."
            )


# =========================================================
# DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":
    page_header(
        "DATA GOVERNANCE",
        "Dataset Explorer",
        "Inspect the AI4I 2020 predictive-maintenance dataset, schema, completeness and descriptive statistics.",
        ["DATA QUALITY", "SCHEMA INSPECTION", "AI4I 2020"],
    )

    if dataset.empty:
        st.warning("Dataset unavailable.")
    else:
        rows, columns = dataset.shape
        missing_total = int(dataset.isnull().sum().sum())
        duplicate_rows = int(dataset.duplicated().sum())
        a, b, c, d = st.columns(4)
        with a:
            metric_card("ROWS", f"{rows:,}", "Dataset observations", "▤")
        with b:
            metric_card("FEATURES", f"{columns:,}", "Available columns", "◫")
        with c:
            metric_card("MISSING VALUES", f"{missing_total:,}", "Null cells across dataset", "!")
        with d:
            metric_card("DUPLICATE ROWS", f"{duplicate_rows:,}", "Exact duplicate records", "⧉")

        section("Dataset preview")
        st.dataframe(dataset.head(100), use_container_width=True, hide_index=True)

        section("Descriptive statistics")
        st.dataframe(dataset.describe(include="all").T, use_container_width=True)

        section("Missing-value profile")
        missing = (
            dataset.isnull().sum().rename_axis("Feature")
            .reset_index(name="Missing values")
        )
        missing = missing.sort_values("Missing values", ascending=False)
        fig = px.bar(
            missing, x="Feature", y="Missing values",
            color="Missing values", color_continuous_scale=["#36d6c3", "#fb7185"],
        )
        make_chart(fig, 320)


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
            <span><strong style="color:#b7c8dc;">SENTINELOPS</strong> · AI-powered AIOps & predictive-maintenance research platform</span>
            <span>Experimental decision support · Verify critical findings with qualified inspection</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
