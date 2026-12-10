import csv
import sys
import time

from pathlib import Path
from datetime import datetime

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Make project modules importable
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from monitoring.system_monitor import get_system_metrics
from database.db_manager import save_metrics


# Output paths
OUTPUT_DIR = BASE_DIR / "outputs" / "monitoring"
OUTPUT_FILE = OUTPUT_DIR / "system_metrics.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


COLUMNS = [
    "timestamp",
    "system",
    "cpu_usage",
    "memory_usage",
    "memory_available_gb",
    "disk_usage",
    "disk_free_gb",
    "upload_mbps",
    "download_mbps",
    "uptime_hours"
]


def save_to_csv(metrics):

    file_exists = OUTPUT_FILE.exists()

    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=COLUMNS)

        if not file_exists or OUTPUT_FILE.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(metrics)


def save_to_database(metrics):

    save_metrics(
        cpu=metrics["cpu_usage"],
        memory=metrics["memory_usage"],
        disk=metrics["disk_usage"],
        memory_available_gb=metrics["memory_available_gb"],
        disk_free_gb=metrics["disk_free_gb"],
        upload_mbps=metrics["upload_mbps"],
        download_mbps=metrics["download_mbps"],
        uptime_hours=metrics["uptime_hours"]
    )


def main():

    print("=" * 60)
    print("          SENTINELOPS - LIVE MONITORING")
    print("=" * 60)

    print("CSV:", OUTPUT_FILE)
    print("Database: sentinelops.db")
    print("Collection interval: 4 seconds")
    print("\nMonitoring started. Press CTRL+C to stop.\n")

    try:

        while True:

            metrics = get_system_metrics()

            # Save to CSV
            save_to_csv(metrics)

            # Save to SQLite
            save_to_database(metrics)

            # Display live metrics
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                f"CPU: {metrics['cpu_usage']}% | "
                f"RAM: {metrics['memory_usage']}% | "
                f"Disk: {metrics['disk_usage']}% | "
                f"Upload: {metrics['upload_mbps']} Mbps | "
                f"Download: {metrics['download_mbps']} Mbps"
            )

            time.sleep(4)

    except KeyboardInterrupt:

        print("\n\nMonitoring stopped.")
        print("Metrics saved successfully.")
        print("CSV:", OUTPUT_FILE)


if __name__ == "__main__":
    main()