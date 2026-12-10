
import psutil
import time
from datetime import datetime

# ==========================================
# SENTINELOPS - PROCESS MONITOR
# ==========================================

CPU_THRESHOLD = 50.0
MEMORY_THRESHOLD = 500  # MB


def get_process_metrics():

    processes = []

    print("\nCollecting process information...")

    process_objects = []

    # First CPU measurement (initial baseline)
    for process in psutil.process_iter(
        ['pid', 'name', 'memory_info']
    ):
        try:
            process.cpu_percent(interval=None)
            process_objects.append(process)

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess
        ):
            continue

    # Wait for CPU usage measurement
    time.sleep(2)

    # Collect updated process metrics
    for process in process_objects:

        try:
            info = process.as_dict(
                attrs=['pid', 'name', 'memory_info']
            )

            memory_mb = (
                info['memory_info'].rss / (1024 * 1024)
                if info['memory_info'] else 0
            )

            cpu_usage = process.cpu_percent(interval=None)

            processes.append({
                'pid': info['pid'],
                'name': info['name'] or 'Unknown',
                'cpu': cpu_usage,
                'memory': memory_mb
            })

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess
        ):
            continue

    return processes


def monitor_processes():

    print("=" * 60)
    print("       SENTINELOPS - PROCESS MONITOR")
    print("=" * 60)

    # Collect process metrics
    processes = get_process_metrics()

    if not processes:
        print("\nNo process information available.")
        return

    # Sort by CPU usage
    top_cpu = sorted(
        processes,
        key=lambda x: x['cpu'],
        reverse=True
    )[:10]

    # Sort by RAM usage
    top_memory = sorted(
        processes,
        key=lambda x: x['memory'],
        reverse=True
    )[:10]

    # ==========================================
    # TOP CPU PROCESSES
    # ==========================================

    print("\nTOP CPU CONSUMING PROCESSES")
    print("-" * 60)

    print(
        f"{'PID':<10}"
        f"{'PROCESS':<25}"
        f"{'CPU %':<12}"
    )

    for p in top_cpu:

        print(
            f"{p['pid']:<10}"
            f"{p['name'][:24]:<25}"
            f"{p['cpu']:<12.2f}"
        )

    # ==========================================
    # TOP MEMORY PROCESSES
    # ==========================================

    print("\nTOP MEMORY CONSUMING PROCESSES")
    print("-" * 60)

    print(
        f"{'PID':<10}"
        f"{'PROCESS':<25}"
        f"{'RAM (MB)':<12}"
    )

    for p in top_memory:

        print(
            f"{p['pid']:<10}"
            f"{p['name'][:24]:<25}"
            f"{p['memory']:<12.2f}"
        )

    # ==========================================
    # PROCESS ALERTS
    # ==========================================

    print("\nPROCESS ALERTS")
    print("-" * 60)

    alerts = 0

    for p in processes:

        if p['cpu'] >= CPU_THRESHOLD:

            print(
                f"[HIGH CPU] {p['name']} "
                f"(PID: {p['pid']}) - "
                f"{p['cpu']:.2f}%"
            )

            alerts += 1

        if p['memory'] >= MEMORY_THRESHOLD:

            print(
                f"[HIGH RAM] {p['name']} "
                f"(PID: {p['pid']}) - "
                f"{p['memory']:.2f} MB"
            )

            alerts += 1

    if alerts == 0:
        print("No process-level resource alerts detected.")

    # ==========================================
    # SUMMARY
    # ==========================================

    print("\nPROCESS MONITORING SUMMARY")
    print("-" * 60)

    print("Total processes analyzed:", len(processes))
    print("Total alerts generated:", alerts)

    print(
        "Timestamp:",
        datetime.now().isoformat()
    )

    print("=" * 60)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    monitor_processes()
