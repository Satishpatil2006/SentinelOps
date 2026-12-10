from __future__ import annotations

import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------
# SentinelOps | Enterprise Operations & Security Command Center
# Compatible with the SQLite schema shown in the project's db_manager.py
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DB_CANDIDATES = [
    ROOT / "database" / "sentinelops.db",
    ROOT / "sentinelops.db",
]
SECURITY_DB_CANDIDATES = [
    ROOT / "database" / "sentinel_security.db",
    ROOT / "database" / "security_alerts.db",
    ROOT / "database" / "sentinelops.db",
]
AUTH_DB_CANDIDATES = [
    ROOT / "database" / "sentinel_auth.db",
]

st.set_page_config(
    page_title="SentinelOps | Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------- Styling -------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #0a0f1a;
        --panel: #111827;
        --panel2: #151f30;
        --line: rgba(148,163,184,.15);
        --muted: #91a0b7;
        --text: #edf3fc;
        --cyan: #38bdf8;
        --green: #34d399;
        --amber: #fbbf24;
        --red: #fb7185;
        --purple: #a78bfa;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(14,165,233,.10), transparent 34%),
          radial-gradient(ellipse at 95% 8%, rgba(139,92,246,.08), transparent 30%),
          var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: #0c1422;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #dbe6f5; }
    .block-container { padding-top: 1.7rem; padding-bottom: 2rem; max-width: 1600px; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.035em; }
    h1 { font-size: 2rem !important; }
    h2 { font-size: 1.25rem !important; }
    .brand {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.45rem; font-weight: 700; letter-spacing: -.05em;
        color: #f8fbff; padding: .35rem 0 .15rem;
    }
    .brand span { color: #38bdf8; }
    .eyebrow {
        color: #7f91aa; text-transform: uppercase; font-size: .68rem;
        letter-spacing: .16em; font-weight: 700;
    }
    .page-title { font-family: 'Space Grotesk'; font-size: 1.95rem; font-weight: 700; color: #f4f8ff; }
    .subtle { color: var(--muted); font-size: .88rem; }
    .top-meta { color: #8da0ba; font-size: .78rem; text-align: right; }
    .metric-card {
        background: linear-gradient(145deg, rgba(21,31,48,.98), rgba(15,23,38,.98));
        border: 1px solid var(--line); border-radius: 15px;
        padding: 17px 18px 15px; min-height: 124px;
        box-shadow: 0 12px 30px rgba(0,0,0,.13);
    }
    .metric-label { color: #9aabc1; font-size: .76rem; font-weight: 600; letter-spacing: .02em; }
    .metric-value { color: #f4f8ff; font-family: 'Space Grotesk'; font-size: 1.85rem; font-weight: 700; margin-top: 7px; }
    .metric-foot { color: #8496ad; font-size: .72rem; margin-top: 3px; }
    .dot { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px; }
    .section-head { display:flex; justify-content:space-between; align-items:center; margin: 1.1rem 0 .65rem; }
    .section-title { color:#edf3fc; font-family:'Space Grotesk'; font-size:1.05rem; font-weight:600; }
    .panel {
        background: rgba(17,24,39,.82); border:1px solid var(--line);
        border-radius:15px; padding:16px 18px;
    }
    .status-pill {
        display:inline-block; padding:4px 9px; border-radius:20px;
        font-size:.68rem; font-weight:700; letter-spacing:.03em;
        border:1px solid rgba(255,255,255,.10);
    }
    .pill-green { color:#6ee7b7; background:rgba(16,185,129,.10); }
    .pill-amber { color:#fcd34d; background:rgba(245,158,11,.10); }
    .pill-red { color:#fda4af; background:rgba(244,63,94,.10); }
    .pill-blue { color:#7dd3fc; background:rgba(14,165,233,.10); }
    .stButton > button {
        border-radius: 9px; border: 1px solid rgba(56,189,248,.35);
        background: rgba(14,165,233,.12); color:#c9efff;
    }
    .stButton > button:hover { border-color:#38bdf8; color:white; background:rgba(14,165,233,.22); }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .small-note { color:#71839c; font-size:.72rem; }
    hr { border-color: var(--line) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#a9b8cc", family="DM Sans"),
    margin=dict(l=12, r=12, t=32, b=12),
    xaxis=dict(showgrid=False, zeroline=False, color="#8192aa"),
    yaxis=dict(gridcolor="rgba(148,163,184,.12)", zeroline=False, color="#8192aa"),
    legend=dict(orientation="h", y=1.12, x=0),
)

# ------------------------------- Data layer -------------------------------
def existing_path(paths: list[Path]) -> Path | None:
    return next((p for p in paths if p.exists()), None)


def read_sqlite(path: Path | None, query: str, params: tuple = ()) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(path) as conn:
            return pd.read_sql_query(query, conn, params=params)
    except Exception:
        return pd.DataFrame()


def table_names(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    try:
        with sqlite3.connect(path) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        return [r[0] for r in rows]
    except Exception:
        return []


def load_metrics() -> pd.DataFrame:
    db = existing_path(DB_CANDIDATES)
    df = read_sqlite(db, "SELECT * FROM system_metrics ORDER BY timestamp ASC")
    if df.empty:
        for csv_path in [
            ROOT / "outputs" / "monitoring" / "system_metrics.csv",
            ROOT / "outputs" / "monitoring" / "metrics.csv",
            ROOT / "monitoring" / "system_metrics.csv",
        ]:
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    break
                except Exception:
                    pass
    if not df.empty:
        df.columns = [str(c).lower().strip() for c in df.columns]
        if "timestamp" in df:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        for col in ["cpu_usage", "memory_usage", "disk_usage"]:
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_alerts() -> pd.DataFrame:
    db = existing_path(DB_CANDIDATES)
    df = read_sqlite(db, "SELECT * FROM alerts ORDER BY timestamp DESC")
    if df.empty:
        for csv_path in [
            ROOT / "outputs" / "monitoring" / "alerts.csv",
            ROOT / "outputs" / "alerts.csv",
        ]:
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    break
                except Exception:
                    pass
    if not df.empty:
        df.columns = [str(c).lower().strip() for c in df.columns]
        if "timestamp" in df:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        for col in ["severity", "alert_type", "message"]:
            if col not in df:
                df[col] = "Unknown"
        df["severity"] = df["severity"].astype(str).str.upper()
    return df


def load_security_alerts() -> pd.DataFrame:
    for db in SECURITY_DB_CANDIDATES:
        for table in table_names(db):
            if "security" in table.lower() and "alert" in table.lower():
                df = read_sqlite(db, f'SELECT * FROM "{table}" ORDER BY 1 DESC')
                if not df.empty:
                    df.columns = [str(c).lower().strip() for c in df.columns]
                    return df
    return pd.DataFrame()


def load_users_count() -> int | None:
    db = existing_path(AUTH_DB_CANDIDATES)
    if not db:
        return None
    for table in table_names(db):
        if table.lower() == "users":
            df = read_sqlite(db, 'SELECT COUNT(*) AS n FROM "users"')
            if not df.empty:
                return int(df.iloc[0]["n"])
    return None


def safe_latest(df: pd.DataFrame, column: str) -> float | None:
    if df.empty or column not in df:
        return None
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    return float(series.iloc[-1]) if not series.empty else None


def fmt_pct(value: float | None) -> str:
    return f"{value:.1f}%" if value is not None else "—"


def severity_count(df: pd.DataFrame, severity: str) -> int:
    if df.empty or "severity" not in df:
        return 0
    return int((df["severity"].astype(str).str.upper() == severity).sum())


def status_for(value: float | None, warning: float, critical: float) -> tuple[str, str]:
    if value is None:
        return "NO DATA", "pill-blue"
    if value >= critical:
        return "CRITICAL", "pill-red"
    if value >= warning:
        return "ELEVATED", "pill-amber"
    return "HEALTHY", "pill-green"


metrics = load_metrics()
alerts = load_alerts()
security_alerts = load_security_alerts()
users_count = load_users_count()

# ------------------------------- Sidebar -------------------------------
with st.sidebar:
    st.markdown('<div class="brand">SENTINEL<span>OPS</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Operations intelligence platform</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Command Center", "Infrastructure", "Alert Management", "Security Center", "Access & Audit"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown('<div class="eyebrow">DATA SOURCES</div>', unsafe_allow_html=True)
    main_db = existing_path(DB_CANDIDATES)
    st.markdown(f"🟢 Metrics DB · {'Connected' if main_db else 'Not found'}")
    st.markdown(f"🟢 Alerts DB · {'Connected' if main_db else 'Not found'}")
    st.markdown(f"{'🟢' if not security_alerts.empty else '🟡'} Security DB · {'Loaded' if not security_alerts.empty else 'Not detected'}")
    st.markdown("---")
    if st.button("↻ Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.markdown('<div class="small-note">SentinelOps • Local deployment</div>', unsafe_allow_html=True)

# ------------------------------- Header -------------------------------
now = datetime.now()
header_left, header_right = st.columns([3, 1])
with header_left:
    st.markdown('<div class="eyebrow">SENTINELOPS / CONTROL PLANE</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-title">{page}</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtle">Unified infrastructure observability, anomaly intelligence and security operations.</div>', unsafe_allow_html=True)
with header_right:
    st.markdown(
        f'<div class="top-meta"><span class="dot" style="background:#34d399"></span>LOCAL INSTANCE<br>{now.strftime("%d %b %Y · %H:%M:%S")}</div>',
        unsafe_allow_html=True,
    )
st.markdown("")

# ------------------------------- Command Center -------------------------------
if page == "Command Center":
    cpu = safe_latest(metrics, "cpu_usage")
    ram = safe_latest(metrics, "memory_usage")
    disk = safe_latest(metrics, "disk_usage")
    high = severity_count(alerts, "HIGH")
    critical = severity_count(alerts, "CRITICAL")
    total_alerts = len(alerts)
    sec_total = len(security_alerts)

    cards = [
        ("CPU UTILIZATION", fmt_pct(cpu), "Latest recorded system metric", cpu, 75, 90),
        ("MEMORY PRESSURE", fmt_pct(ram), "Latest recorded system metric", ram, 80, 92),
        ("DISK CAPACITY", fmt_pct(disk), "Latest recorded system metric", disk, 80, 92),
        ("OPEN HIGH ALERTS", str(high + critical), f"{critical} critical · {high} high in alert history", None, 0, 0),
    ]
    cols = st.columns(4)
    for col, (label, value, foot, metric, warn, crit) in zip(cols, cards):
        with col:
            state, pill = status_for(metric, warn, crit) if metric is not None else ("ATTENTION" if high + critical else "MONITORING", "pill-amber" if high + critical else "pill-green")
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div>'
                f'<div style="margin-top:10px"><span class="status-pill {pill}">{state}</span></div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-head"><div class="section-title">Operational overview</div><div class="subtle">Latest available telemetry</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.65, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        if not metrics.empty and "timestamp" in metrics:
            available = [c for c in ["cpu_usage", "memory_usage", "disk_usage"] if c in metrics]
            chart_df = metrics.dropna(subset=["timestamp"]).tail(120)
            if available and not chart_df.empty:
                long_df = chart_df.melt(id_vars=["timestamp"], value_vars=available, var_name="Metric", value_name="Usage")
                long_df["Metric"] = long_df["Metric"].map({"cpu_usage": "CPU", "memory_usage": "Memory", "disk_usage": "Disk"})
                fig = px.line(long_df, x="timestamp", y="Usage", color="Metric", markers=False)
                fig.update_layout(**PLOT_LAYOUT, height=300, yaxis_title="Utilization (%)", xaxis_title="")
                fig.update_yaxes(range=[0, 100])
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Metrics are present, but no valid timestamped series is available yet.")
        else:
            st.info("No historical metrics found. Start the system monitor and metrics logger to populate this panel.")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Alert posture**")
        labels = ["Critical", "High", "Medium", "Low"]
        values = [severity_count(alerts, x.upper()) for x in labels]
        if sum(values):
            fig = go.Figure(go.Pie(
                labels=labels, values=values, hole=.72,
                marker=dict(colors=["#fb7185", "#f59e0b", "#38bdf8", "#64748b"]),
                textinfo="none", hovertemplate="%{label}: %{value}<extra></extra>",
            ))
            fig.update_layout(**PLOT_LAYOUT, height=220, showlegend=True, legend=dict(orientation="h", y=-.12, x=.05))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown('<div style="padding:45px 5px;text-align:center;color:#91a0b7">No alerts recorded yet</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="subtle">{total_alerts} operational alerts · {sec_total} security records loaded</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-head"><div class="section-title">Recent incidents</div><div class="subtle">Most recent records first</div></div>', unsafe_allow_html=True)
    if not alerts.empty:
        view_cols = [c for c in ["timestamp", "alert_type", "severity", "message"] if c in alerts]
        st.dataframe(alerts[view_cols].head(8), use_container_width=True, hide_index=True)
    else:
        st.info("No operational alerts found in the configured SQLite database or CSV locations.")

# ------------------------------- Infrastructure -------------------------------
elif page == "Infrastructure":
    cpu = safe_latest(metrics, "cpu_usage")
    ram = safe_latest(metrics, "memory_usage")
    disk = safe_latest(metrics, "disk_usage")
    st.markdown('<div class="section-title">Host resource health</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, label, value, warn, crit in [
        (cols[0], "CPU", cpu, 75, 90),
        (cols[1], "Memory", ram, 80, 92),
        (cols[2], "Disk", disk, 80, 92),
    ]:
        state, pill = status_for(value, warn, crit)
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{fmt_pct(value)}</div><span class="status-pill {pill}">{state}</span></div>', unsafe_allow_html=True)
    st.markdown("")
    if not metrics.empty:
        st.markdown('<div class="section-title">Resource utilization timeline</div>', unsafe_allow_html=True)
        if "timestamp" in metrics:
            valid = metrics.dropna(subset=["timestamp"]).tail(500)
            series = [c for c in ["cpu_usage", "memory_usage", "disk_usage"] if c in valid]
            if series and not valid.empty:
                long_df = valid.melt(id_vars=["timestamp"], value_vars=series, var_name="Resource", value_name="Usage")
                long_df["Resource"] = long_df["Resource"].str.replace("_usage", "", regex=False).str.upper()
                fig = px.line(long_df, x="timestamp", y="Usage", color="Resource")
                fig.update_layout(**PLOT_LAYOUT, height=390, yaxis_title="Usage (%)", xaxis_title="")
                fig.update_yaxes(range=[0, 100])
                st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="section-title">Raw telemetry</div>', unsafe_allow_html=True)
        st.dataframe(metrics.tail(100).sort_values("timestamp", ascending=False) if "timestamp" in metrics else metrics.tail(100), use_container_width=True, hide_index=True)
    else:
        st.warning("No system metrics are available. Verify that monitoring saves records into database/system_metrics or the expected CSV output.")

# ------------------------------- Alert Management -------------------------------
elif page == "Alert Management":
    st.markdown('<div class="section-title">Operational alert queue</div>', unsafe_allow_html=True)
    if not alerts.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total alerts", len(alerts))
        c2.metric("Critical", severity_count(alerts, "CRITICAL"))
        c3.metric("High", severity_count(alerts, "HIGH"))
        c4.metric("Medium", severity_count(alerts, "MEDIUM"))
        f1, f2 = st.columns(2)
        severity_options = ["All"] + sorted(alerts["severity"].dropna().astype(str).unique().tolist())
        type_options = ["All"] + sorted(alerts["alert_type"].dropna().astype(str).unique().tolist())
        selected_severity = f1.selectbox("Filter by severity", severity_options)
        selected_type = f2.selectbox("Filter by alert type", type_options)
        filtered = alerts.copy()
        if selected_severity != "All":
            filtered = filtered[filtered["severity"] == selected_severity]
        if selected_type != "All":
            filtered = filtered[filtered["alert_type"].astype(str) == selected_type]
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Export filtered alerts (CSV)",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name="sentinelops_alerts.csv",
            mime="text/csv",
        )
    else:
        st.info("The alert queue is empty. Run `python -m monitoring.alert_engine` after collecting monitoring data.")

# ------------------------------- Security Center -------------------------------
elif page == "Security Center":
    st.markdown('<div class="section-title">Security event intelligence</div>', unsafe_allow_html=True)
    if not security_alerts.empty:
        st.caption(f"{len(security_alerts)} records loaded from the discovered security-alert table.")
        severity_col = next((c for c in ["severity", "risk_level"] if c in security_alerts.columns), None)
        if severity_col:
            counts = security_alerts[severity_col].astype(str).str.upper().value_counts().rename_axis("Severity").reset_index(name="Events")
            fig = px.bar(counts, x="Severity", y="Events", color="Severity")
            fig.update_layout(**PLOT_LAYOUT, height=280, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(security_alerts, use_container_width=True, hide_index=True)
        st.download_button("⬇ Export security records", security_alerts.to_csv(index=False).encode("utf-8"), "sentinelops_security_alerts.csv", "text/csv")
    else:
        st.warning("No security-alert table was discovered. Check the database path and the table created by security/security_alerts.py.")
        st.markdown("**Security modules detected in your project logs**")
        st.markdown("- Brute-force login detection\n- Suspicious process detection\n- Network anomaly detection\n- File-integrity event detection")
        st.caption("The sample detections from your earlier test are not shown as live incidents unless they are persisted in a database table.")

# ------------------------------- Access & Audit -------------------------------
elif page == "Access & Audit":
    st.markdown('<div class="section-title">Identity and access overview</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="metric-card"><div class="metric-label">REGISTERED USERS</div><div class="metric-value">' + (str(users_count) if users_count is not None else "—") + '</div><div class="metric-foot">Read from sentinel_auth.db when available</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="metric-card"><div class="metric-label">ACCESS MODEL</div><div class="metric-value" style="font-size:1.35rem">RBAC</div><div class="metric-foot">Role-based permission checks implemented</div></div>', unsafe_allow_html=True)
    st.markdown("")
    roles = pd.DataFrame([
        ["SUPER_ADMIN", "Full administration"],
        ["SECURITY_ADMIN", "Security administration"],
        ["SECURITY_ANALYST", "Review alerts and investigate threats"],
        ["IT_OPERATOR", "Operational monitoring and response"],
        ["AUDITOR", "Read and audit activity"],
    ], columns=["Role", "Intended responsibility"])
    st.markdown("**Configured role model**")
    st.dataframe(roles, use_container_width=True, hide_index=True)
    st.info("Authentication and role checks exist in your Python modules. This dashboard currently presents the access overview; login/session enforcement must be connected before exposing it to other users.")

st.markdown("---")
st.markdown(
    '<div style="display:flex;justify-content:space-between;color:#71839c;font-size:.72rem">'
    '<span> SENTINELOPS · INFRASTRUCTURE & SECURITY INTELLIGENCE </span>'
    '<span>Local development build · Data shown from available local sources</span></div>',
    unsafe_allow_html=True,
)
