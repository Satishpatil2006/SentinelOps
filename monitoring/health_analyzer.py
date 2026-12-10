
import csv
from pathlib import Path

DATA_FILE = Path("outputs/monitoring/system_metrics.csv")


def analyze_health(metrics):
    """Analyze system metrics and generate alerts."""

    alerts = []

    cpu = float(metrics["cpu_usage"])
    ram = float(metrics["memory_usage"])
    disk = float(metrics["disk_usage"])
    available_ram = float(metrics["memory_available_gb"])
    free_disk = float(metrics["disk_free_gb"])

    # CPU analysis
    if cpu >= 90:
        alerts.append(("CRITICAL", "CPU usage is extremely high"))
    elif cpu >= 80:
        alerts.append(("WARNING", "CPU usage is high"))

    # RAM analysis
    if ram >= 90:
        alerts.append(("CRITICAL", "RAM usage is critically high"))
    elif ram >= 80:
        alerts.append(("WARNING", "RAM usage is high"))

    # Disk analysis
    if disk >= 90:
        alerts.append(("CRITICAL", "Disk storage is almost full"))
    elif disk >= 80:
        alerts.append(("WARNING", "Disk storage usage is high"))

    # Available memory
    if available_ram < 0.5:
        alerts.append(("CRITICAL", "Very little RAM is available"))

    # Free storage
    if free_disk < 10:
        alerts.append(("CRITICAL", "Very little disk space is available"))

    return alerts


def calculate_health_score(metrics):
    """Calculate weighted system health score."""

    cpu = float(metrics["cpu_usage"])
    ram = float(metrics["memory_usage"])
    disk = float(metrics["disk_usage"])

    cpu_score = max(0, 100 - cpu)
    ram_score = max(0, 100 - ram)
    disk_score = max(0, 100 - disk)

    health_score = (
        cpu_score * 0.30 +
        ram_score * 0.35 +
        disk_score * 0.35
    )

    if health_score >= 80:
        status = "HEALTHY"
    elif health_score >= 60:
        status = "WARNING"
    else:
        status = "CRITICAL"

    return round(health_score, 2), status


def main():

    # Check whether metrics file exists
    if not DATA_FILE.exists():
        print("Metrics file not found.")
        print("Run metrics_logger.py first.")
        return

    # Read historical metrics
    with DATA_FILE.open("r", newline="") as file:
        records = list(csv.DictReader(file))

    if not records:
        print("No monitoring records found.")
        return

    # Get latest system reading
    latest = records[-1]

    # Analyze health
    alerts = analyze_health(latest)
    score, status = calculate_health_score(latest)

    print("=" * 60)
    print("          SENTINELOPS - SYSTEM HEALTH ANALYZER")
    print("=" * 60)

    print("\nLATEST SYSTEM METRICS")
    print("-" * 60)

    print("Timestamp:", latest["timestamp"])
    print("System:", latest["system"])
    print("CPU Usage:", latest["cpu_usage"], "%")
    print("RAM Usage:", latest["memory_usage"], "%")
    print("Available RAM:", latest["memory_available_gb"], "GB")
    print("Disk Usage:", latest["disk_usage"], "%")
    print("Free Disk:", latest["disk_free_gb"], "GB")
    print("Upload Speed:", latest["upload_mbps"], "Mbps")
    print("Download Speed:", latest["download_mbps"], "Mbps")

    print("\nOVERALL SYSTEM HEALTH")
    print("-" * 60)

    print("Health Score:", score, "/ 100")
    print("Health Status:", status)

    print("\nSYSTEM ALERTS")
    print("-" * 60)

    if alerts:
        for severity, message in alerts:
            print(f"[{severity}] {message}")
    else:
        print("[HEALTHY] No threshold violations detected.")

    print("-" * 60)
    print("Total Records Analyzed:", len(records))
    print("=" * 60)


if __name__ == "__main__":
    main()