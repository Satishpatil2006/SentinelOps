import psutil
import platform
import time
import os
from datetime import datetime

previous_network = psutil.net_io_counters()
previous_time = time.time()


def get_system_metrics():
    global previous_network, previous_time

    cpu_usage = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()

    system_drive = os.environ.get("SystemDrive", "C:") + "\\"
    disk = psutil.disk_usage(system_drive)

    network = psutil.net_io_counters()
    current_time = time.time()

    elapsed = current_time - previous_time

    upload_speed = (
        (network.bytes_sent - previous_network.bytes_sent) * 8
        / elapsed / (1024 * 1024)
    )

    download_speed = (
        (network.bytes_recv - previous_network.bytes_recv) * 8
        / elapsed / (1024 * 1024)
    )

    previous_network = network
    previous_time = current_time

    boot_time = datetime.fromtimestamp(psutil.boot_time())
    uptime = datetime.now() - boot_time

    return {
        "timestamp": datetime.now().isoformat(),
        "system": platform.system(),
        "cpu_usage": cpu_usage,
        "memory_usage": memory.percent,
        "memory_available_gb": round(memory.available / (1024 ** 3), 2),
        "disk_usage": disk.percent,
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "upload_mbps": round(upload_speed, 2),
        "download_mbps": round(download_speed, 2),
        "uptime_hours": round(uptime.total_seconds() / 3600, 2)
    }


if __name__ == "__main__":
    print("=" * 55)
    print("       SENTINELOPS - LIVE SYSTEM MONITOR")
    print("=" * 55)

    try:
        while True:
            metrics = get_system_metrics()

            print("\nTimestamp:", metrics["timestamp"])
            print("CPU Usage:", metrics["cpu_usage"], "%")
            print("RAM Usage:", metrics["memory_usage"], "%")
            print("Available RAM:", metrics["memory_available_gb"], "GB")
            print("Disk Usage:", metrics["disk_usage"], "%")
            print("Free Disk:", metrics["disk_free_gb"], "GB")
            print("Upload Speed:", metrics["upload_mbps"], "Mbps")
            print("Download Speed:", metrics["download_mbps"], "Mbps")
            print("System Uptime:", metrics["uptime_hours"], "hours")
            print("-" * 55)

            time.sleep(2)

    except KeyboardInterrupt:
        print("\nSentinelOps monitoring stopped.")