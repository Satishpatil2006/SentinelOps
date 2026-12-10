import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs/monitoring/anomaly_results.csv"

REPORT_FILE = BASE_DIR / "outputs/monitoring/root_cause_report.csv"


def investigate_anomaly(row):

    findings = []

    cpu = float(row["cpu_usage"])
    ram = float(row["memory_usage"])
    disk = float(row["disk_usage"])

    available_ram = float(row["memory_available_gb"])
    free_disk = float(row["disk_free_gb"])

    upload = float(row["upload_mbps"])
    download = float(row["download_mbps"])

    # CPU investigation
    if cpu >= 95:

        findings.append({
            "severity": "CRITICAL",
            "cause": "Extremely high CPU utilization",
            "evidence": f"CPU usage is {cpu}%",
            "recommendation": "Investigate CPU-intensive processes and reduce unnecessary workloads."
        })

    elif cpu >= 90:

        findings.append({
            "severity": "HIGH",
            "cause": "High CPU utilization",
            "evidence": f"CPU usage is {cpu}%",
            "recommendation": "Inspect running processes and identify resource-intensive applications."
        })

    elif cpu >= 75:

        findings.append({
            "severity": "MEDIUM",
            "cause": "Elevated CPU utilization",
            "evidence": f"CPU usage is {cpu}%",
            "recommendation": "Monitor CPU usage and review background applications."
        })

    # RAM investigation
    if ram >= 95:

        findings.append({
            "severity": "CRITICAL",
            "cause": "Extremely high memory utilization",
            "evidence": f"RAM usage is {ram}%",
            "recommendation": "Close unnecessary applications and investigate memory-intensive processes."
        })

    elif ram >= 90:

        findings.append({
            "severity": "HIGH",
            "cause": "Critical RAM utilization",
            "evidence": f"RAM usage is {ram}%",
            "recommendation": "Inspect memory usage and reduce unnecessary background workloads."
        })

    elif ram >= 80:

        findings.append({
            "severity": "MEDIUM",
            "cause": "High RAM utilization",
            "evidence": f"RAM usage is {ram}%",
            "recommendation": "Monitor memory consumption and review running applications."
        })

    # Available RAM investigation
    if available_ram < 0.5:

        findings.append({
            "severity": "CRITICAL",
            "cause": "Extremely low available memory",
            "evidence": f"Only {available_ram} GB RAM available",
            "recommendation": "Free memory immediately and investigate possible memory leaks."
        })

    elif available_ram < 1:

        findings.append({
            "severity": "HIGH",
            "cause": "Low available memory",
            "evidence": f"Only {available_ram} GB RAM available",
            "recommendation": "Review memory-intensive processes and reduce memory consumption."
        })

    # Disk investigation
    if disk >= 95:

        findings.append({
            "severity": "CRITICAL",
            "cause": "Critical disk utilization",
            "evidence": f"Disk usage is {disk}%",
            "recommendation": "Review large files, temporary files and unnecessary stored data."
        })

    elif disk >= 90:

        findings.append({
            "severity": "HIGH",
            "cause": "High disk utilization",
            "evidence": f"Disk usage is {disk}%",
            "recommendation": "Identify large files and safely remove unnecessary data."
        })

    # Free disk investigation
    if free_disk < 10:

        findings.append({
            "severity": "HIGH",
            "cause": "Low available disk capacity",
            "evidence": f"Only {free_disk} GB disk space available",
            "recommendation": "Free disk space and review storage consumption."
        })

    # Network investigation
    if upload >= 50 or download >= 100:

        findings.append({
            "severity": "MEDIUM",
            "cause": "Unusually high network throughput",
            "evidence": (
                f"Upload: {upload} Mbps, "
                f"Download: {download} Mbps"
            ),
            "recommendation": "Review network-intensive applications and verify traffic is expected."
        })

    return findings


def calculate_priority(findings):

    if not findings:
        return "LOW"

    severities = [
        finding["severity"]
        for finding in findings
    ]

    if "CRITICAL" in severities:
        return "CRITICAL"

    if "HIGH" in severities:
        return "HIGH"

    if "MEDIUM" in severities:
        return "MEDIUM"

    return "LOW"


def generate_recommendations(findings):

    recommendations = []

    for finding in findings:

        recommendation = finding["recommendation"]

        if recommendation not in recommendations:
            recommendations.append(recommendation)

    if not recommendations:

        recommendations.append(
            "Continue monitoring system behaviour."
        )

    return recommendations


def analyze_all_anomalies(data):

    anomalies = data[
        data["anomaly_status"] == "Anomaly"
    ]

    if anomalies.empty:

        print("\nNo anomalies detected.")

        return pd.DataFrame()

    reports = []

    print("\nTotal anomalies:", len(anomalies))

    # FIX: Sequential anomaly numbering
    for index, (_, row) in enumerate(
        anomalies.iterrows(),
        start=1
    ):

        findings = investigate_anomaly(row)

        priority = calculate_priority(findings)

        recommendations = generate_recommendations(
            findings
        )

        print("\n" + "=" * 65)

        # FIX: Display 1, 2, 3 instead of original CSV indexes
        print("ANOMALY:", index)

        print("=" * 65)

        print("Timestamp:", row["timestamp"])
        print("CPU:", row["cpu_usage"], "%")
        print("RAM:", row["memory_usage"], "%")
        print("Disk:", row["disk_usage"], "%")

        print("\nPOSSIBLE ROOT CAUSES")

        if findings:

            for finding in findings:

                print(
                    f"[{finding['severity']}] "
                    f"{finding['cause']}"
                )

                print(
                    "Evidence:",
                    finding["evidence"]
                )

        else:

            print(
                "No threshold-based cause identified. "
                "Further investigation is required."
            )

        print("\nRECOMMENDED ACTIONS")

        for recommendation in recommendations:

            print("-", recommendation)

        print("\nInvestigation Priority:", priority)

        print("Status: Investigation Required")

        reports.append({

            "anomaly_number": index,

            "timestamp": row["timestamp"],

            "cpu_usage": row["cpu_usage"],

            "memory_usage": row["memory_usage"],

            "disk_usage": row["disk_usage"],

            "anomaly_score": row["anomaly_score"],

            "investigation_priority": priority,

            "possible_causes": " | ".join(
                finding["cause"]
                for finding in findings
            ),

            "evidence": " | ".join(
                finding["evidence"]
                for finding in findings
            ),

            "recommendations": " | ".join(
                recommendations
            ),

            "status": "INVESTIGATION_REQUIRED"

        })

    return pd.DataFrame(reports)


def save_report(report):

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    print("\nRoot cause report saved:")
    print(REPORT_FILE)


def main():

    print("=" * 65)

    print(
        "       SENTINELOPS - ROOT CAUSE ANALYSIS ENGINE"
    )

    print("=" * 65)

    if not DATA_FILE.exists():

        print("\nAnomaly results not found.")

        print("Run anomaly_detector.py first.")

        return

    try:

        data = pd.read_csv(DATA_FILE)

        required_columns = [

            "timestamp",
            "cpu_usage",
            "memory_usage",
            "disk_usage",
            "memory_available_gb",
            "disk_free_gb",
            "upload_mbps",
            "download_mbps",
            "anomaly_status",
            "anomaly_score"

        ]

        missing = [

            column
            for column in required_columns
            if column not in data.columns

        ]

        if missing:

            raise ValueError(
                f"Missing required columns: {missing}"
            )

        report = analyze_all_anomalies(data)

        if not report.empty:

            save_report(report)

        print("\n" + "=" * 65)

        print("ROOT CAUSE ANALYSIS COMPLETED")

        print("=" * 65)

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":

    main()