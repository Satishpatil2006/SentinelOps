
import pandas as pd
import psutil

from datetime import datetime
from pathlib import Path

from database.db_manager import (
    initialize_database,
    save_alert,
    get_alerts
)


# ==================================================
# SENTINELOPS CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "monitoring"

METRICS_FILE = OUTPUT_DIR / "system_metrics.csv"
ANOMALY_FILE = OUTPUT_DIR / "anomaly_results.csv"
ROOT_CAUSE_FILE = OUTPUT_DIR / "root_cause_report.csv"
ALERT_FILE = OUTPUT_DIR / "alerts.csv"

CPU_THRESHOLD = 80.0
RAM_THRESHOLD = 90.0
DISK_THRESHOLD = 90.0

PROCESS_RAM_THRESHOLD = 500.0

ALERT_COLUMNS = [
    "timestamp",
    "alert_type",
    "severity",
    "message"
]


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

def initialize_storage():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    initialize_database()

    print("[OK] Database initialized.")
    print("[OK] Monitoring output directory ready.")


# ==================================================
# ALERT GENERATOR
# ==================================================

def create_alert(
    alert_type,
    severity,
    message,
    timestamp=None
):

    return {
        "timestamp": timestamp or datetime.now().isoformat(),
        "alert_type": alert_type,
        "severity": severity,
        "message": message
    }


# ==================================================
# SYSTEM METRICS ANALYSIS
# ==================================================

def analyze_system_metrics():

    alerts = []

    print("\nSYSTEM METRICS ANALYSIS")
    print("-" * 60)

    if not METRICS_FILE.exists():

        print("[WARNING] Metrics file not found.")
        return alerts

    try:

        df = pd.read_csv(METRICS_FILE)

        if df.empty:

            print("[WARNING] No metrics available.")
            return alerts

        latest = df.iloc[-1]

        metric_columns = {
            "cpu_usage": ["cpu_usage", "cpu_percent"],
            "memory_usage": ["memory_usage", "ram_usage"],
            "disk_usage": ["disk_usage", "disk_percent"]
        }

        values = {}

        for metric, candidates in metric_columns.items():

            column = next(
                (
                    c for c in candidates
                    if c in df.columns
                ),
                None
            )

            if column is not None:

                value = pd.to_numeric(
                    latest[column],
                    errors="coerce"
                )

                if pd.notna(value):

                    values[metric] = float(value)

                    print(
                        f"{metric}: {value:.2f}%"
                    )

        timestamp = latest.get(
            "timestamp",
            datetime.now().isoformat()
        )

        # CPU ALERT

        if values.get("cpu_usage", 0) >= CPU_THRESHOLD:

            alerts.append(create_alert(
                "SYSTEM_CPU",
                "HIGH",
                f"CPU usage reached {values['cpu_usage']:.2f}%",
                timestamp
            ))

        # RAM ALERT

        if values.get("memory_usage", 0) >= RAM_THRESHOLD:

            alerts.append(create_alert(
                "SYSTEM_RAM",
                "CRITICAL",
                f"System RAM usage reached {values['memory_usage']:.2f}%",
                timestamp
            ))

        # DISK ALERT

        if values.get("disk_usage", 0) >= DISK_THRESHOLD:

            alerts.append(create_alert(
                "SYSTEM_DISK",
                "HIGH",
                f"Disk usage reached {values['disk_usage']:.2f}%",
                timestamp
            ))

    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError
    ) as error:

        print(f"[ERROR] Metrics analysis failed: {error}")

    return alerts


# ==================================================
# MACHINE LEARNING ANOMALY ANALYSIS
# ==================================================

def analyze_anomalies():

    alerts = []

    print("\nMACHINE LEARNING ANALYSIS")
    print("-" * 60)

    if not ANOMALY_FILE.exists():

        print("[WARNING] Anomaly file not found.")
        return alerts

    try:

        df = pd.read_csv(ANOMALY_FILE)

        if df.empty:

            print("[WARNING] No anomaly records available.")
            return alerts

        if "anomaly_status" not in df.columns:

            print("[ERROR] anomaly_status column missing.")
            return alerts

        anomalies = df[
            df["anomaly_status"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("anomaly")
        ]

        print(
            "Total anomalies detected:",
            len(anomalies)
        )

        for index, row in anomalies.iterrows():

            source_time = row.get(
                "timestamp",
                "Unknown"
            )

            score = row.get(
                "anomaly_score",
                "Unavailable"
            )

            message = (
                "Isolation Forest detected an unusual "
                f"system observation. "
                f"Anomaly score: {score}. "
                f"Source timestamp: {source_time}"
            )

            alerts.append(create_alert(
                "ML_ANOMALY",
                "HIGH",
                message,
                str(source_time)
            ))

    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError
    ) as error:

        print(f"[ERROR] ML analysis failed: {error}")

    return alerts


# ==================================================
# ROOT CAUSE ANALYSIS INTEGRATION
# ==================================================

def analyze_root_causes():

    alerts = []

    print("\nROOT CAUSE ANALYSIS")
    print("-" * 60)

    if not ROOT_CAUSE_FILE.exists():

        print("[WARNING] Root cause report not found.")
        print("Run root_cause_analyzer.py first.")

        return alerts

    try:

        df = pd.read_csv(ROOT_CAUSE_FILE)

        if df.empty:

            print("[INFO] No root cause records available.")
            return alerts

        required_columns = [
            "timestamp",
            "investigation_priority",
            "possible_causes",
            "evidence",
            "recommendations",
            "status"
        ]

        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing:

            print(
                "[ERROR] Missing root cause columns:",
                missing
            )

            return alerts

        print(
            "Root cause reports found:",
            len(df)
        )

        for _, row in df.iterrows():

            priority = str(
                row["investigation_priority"]
            ).strip().upper()

            timestamp = str(
                row["timestamp"]
            )

            causes = str(
                row["possible_causes"]
            )

            evidence = str(
                row["evidence"]
            )

            recommendations = str(
                row["recommendations"]
            )

            anomaly_number = row.get(
                "anomaly_number",
                "Unknown"
            )

            # Map investigation priority to alert severity

            severity_map = {
                "CRITICAL": "CRITICAL",
                "HIGH": "HIGH",
                "MEDIUM": "MEDIUM",
                "LOW": "LOW"
            }

            severity = severity_map.get(
                priority,
                "MEDIUM"
            )

            message = (
                f"Root Cause Investigation | "
                f"Anomaly #{anomaly_number} | "
                f"Priority: {priority} | "
                f"Possible Causes: {causes} | "
                f"Evidence: {evidence} | "
                f"Recommended Actions: {recommendations}"
            )

            alerts.append(create_alert(
                "ROOT_CAUSE_ANALYSIS",
                severity,
                message,
                timestamp
            ))

            print(
                f"[{severity}] "
                f"Anomaly #{anomaly_number} - "
                f"{priority}"
            )

    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError
    ) as error:

        print(
            f"[ERROR] Root cause analysis failed: {error}"
        )

    return alerts


# ==================================================
# PROCESS LEVEL ANALYSIS
# ==================================================

def analyze_processes():

    alerts = []

    print("\nPROCESS LEVEL ANALYSIS")
    print("-" * 60)

    for process in psutil.process_iter(
        ["pid", "name", "memory_info"]
    ):

        try:

            info = process.info

            pid = info["pid"]

            name = info["name"] or "Unknown"

            memory = info["memory_info"]

            memory_mb = (
                memory.rss / (1024 * 1024)
                if memory else 0
            )

            if memory_mb >= PROCESS_RAM_THRESHOLD:

                alerts.append(create_alert(
                    "PROCESS_RAM",
                    "HIGH",
                    f"{name} (PID: {pid}) uses "
                    f"{memory_mb:.2f} MB RAM"
                ))

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess
        ):

            continue

    print(
        "Process alerts generated:",
        len(alerts)
    )

    return alerts


# ==================================================
# DUPLICATE ALERT PREVENTION
# ==================================================

def remove_duplicate_alerts(alerts):

    existing = get_alerts()

    existing_keys = {

        (
            row["alert_type"],
            row["message"]
        )

        for row in existing
    }

    unique_alerts = []

    current_keys = set()

    for alert in alerts:

        key = (
            alert["alert_type"],
            alert["message"]
        )

        if (
            key in existing_keys
            or key in current_keys
        ):

            continue

        unique_alerts.append(alert)

        current_keys.add(key)

    return unique_alerts


# ==================================================
# SAVE ALERTS TO DATABASE AND CSV
# ==================================================

def save_alerts(alerts):

    if not alerts:

        print("\n[INFO] No new alerts to save.")
        return

    saved_alerts = []

    for alert in alerts:

        try:

            save_alert(
                alert["alert_type"],
                alert["severity"],
                alert["message"],
                alert["timestamp"]
            )

            saved_alerts.append(alert)

        except Exception as error:

            print(
                f"[ERROR] Database save failed: {error}"
            )

    if not saved_alerts:

        return

    new_df = pd.DataFrame(
        saved_alerts,
        columns=ALERT_COLUMNS
    )

    try:

        if ALERT_FILE.exists():

            old_df = pd.read_csv(ALERT_FILE)

            combined = pd.concat(
                [old_df, new_df],
                ignore_index=True
            )

            combined = combined.drop_duplicates(
                subset=[
                    "alert_type",
                    "message"
                ],
                keep="first"
            )

        else:

            combined = new_df

        combined.to_csv(
            ALERT_FILE,
            index=False
        )

        print(
            "\n[OK] Alerts saved to SQLite database."
        )

        print(
            "[OK] Alerts saved to CSV."
        )

    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError
    ) as error:

        print(
            f"[ERROR] CSV save failed: {error}"
        )


# ==================================================
# ALERT REPORT
# ==================================================

def generate_report(alerts):

    print("\n")

    print("=" * 65)

    print(
        "          SENTINELOPS - ALERT REPORT"
    )

    print("=" * 65)

    if not alerts:

        print("\nNo new alerts detected.")

        return

    for index, alert in enumerate(
        alerts,
        start=1
    ):

        print(f"\nALERT #{index}")

        print("-" * 60)

        print(
            "Type:",
            alert["alert_type"]
        )

        print(
            "Severity:",
            alert["severity"]
        )

        print(
            "Message:",
            alert["message"]
        )

        print(
            "Timestamp:",
            alert["timestamp"]
        )

    critical = sum(
        a["severity"] == "CRITICAL"
        for a in alerts
    )

    high = sum(
        a["severity"] == "HIGH"
        for a in alerts
    )

    medium = sum(
        a["severity"] == "MEDIUM"
        for a in alerts
    )

    low = sum(
        a["severity"] == "LOW"
        for a in alerts
    )

    print("\n" + "=" * 65)

    print(
        "TOTAL NEW ALERTS:",
        len(alerts)
    )

    print(
        "CRITICAL ALERTS:",
        critical
    )

    print(
        "HIGH ALERTS:",
        high
    )

    print(
        "MEDIUM ALERTS:",
        medium
    )

    print(
        "LOW ALERTS:",
        low
    )

    print("=" * 65)


# ==================================================
# MAIN ALERT ENGINE
# ==================================================

def run_alert_engine():

    print("=" * 65)

    print(
        "       SENTINELOPS - AUTOMATED ALERT ENGINE"
    )

    print("=" * 65)

    initialize_storage()

    alerts = []

    # 1. System metrics

    alerts.extend(
        analyze_system_metrics()
    )

    # 2. Machine learning anomalies

    alerts.extend(
        analyze_anomalies()
    )

    # 3. Root cause analysis

    alerts.extend(
        analyze_root_causes()
    )

    # 4. Process-level monitoring

    alerts.extend(
        analyze_processes()
    )

    # 5. Duplicate prevention

    alerts = remove_duplicate_alerts(
        alerts
    )

    # 6. Generate report

    generate_report(
        alerts
    )

    # 7. Save alerts

    save_alerts(
        alerts
    )

    print(
        "\nSentinelOps alert engine execution completed."
    )


# ==================================================
# EXECUTION
# ==================================================

if __name__ == "__main__":

    run_alert_engine()
