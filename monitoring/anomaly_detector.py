import pandas as pd
import joblib

from pathlib import Path
import sys

from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from database.db_manager import (
    save_anomaly_event,
    get_connection
)


DATA_FILE = BASE_DIR / "outputs/monitoring/system_metrics.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs/monitoring"

MODEL_FILE = MODEL_DIR / "isolation_forest_system.joblib"
RESULT_FILE = OUTPUT_DIR / "anomaly_results.csv"


FEATURES = [
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "memory_available_gb",
    "disk_free_gb",
    "upload_mbps",
    "download_mbps"
]


def load_data():

    print("\nLoading system monitoring data...")

    if not DATA_FILE.exists():
        raise FileNotFoundError("Metrics CSV not found.")

    data = pd.read_csv(DATA_FILE)

    if len(data) < 30:
        raise ValueError("Collect at least 30 records.")

    for col in FEATURES:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data[FEATURES] = data[FEATURES].fillna(
        data[FEATURES].median()
    )

    print("Records loaded:", len(data))

    return data


def train_model(data):

    print("\nTraining Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        n_jobs=-1
    )

    model.fit(data[FEATURES])

    print("Training completed!")

    return model


def detect_anomalies(model, data):

    print("\nDetecting anomalies...")

    results = data.copy()

    predictions = model.predict(data[FEATURES])

    results["anomaly_prediction"] = predictions

    results["anomaly_status"] = results[
        "anomaly_prediction"
    ].map({
        1: "Normal",
        -1: "Anomaly"
    })

    results["anomaly_score"] = model.decision_function(
        data[FEATURES]
    )

    return results


def classify_severity(row):

    cpu = row["cpu_usage"]
    memory = row["memory_usage"]
    disk = row["disk_usage"]

    if cpu >= 95 or memory >= 95 or disk >= 95:
        return "CRITICAL"

    if cpu >= 90 or memory >= 90 or disk >= 90:
        return "HIGH"

    return "MEDIUM"


def save_anomalies_to_database(results):

    anomalies = results[
        results["anomaly_status"] == "Anomaly"
    ]

    saved_count = 0
    duplicate_count = 0

    for _, row in anomalies.iterrows():

        timestamp = str(row["timestamp"])

        description = (
            f"Timestamp: {timestamp} | "
            f"CPU: {row['cpu_usage']}% | "
            f"RAM: {row['memory_usage']}% | "
            f"Disk: {row['disk_usage']}% | "
            f"Available RAM: {row['memory_available_gb']} GB | "
            f"Free Disk: {row['disk_free_gb']} GB | "
            f"Upload: {row['upload_mbps']} Mbps | "
            f"Download: {row['download_mbps']} Mbps"
        )

        # Prevent duplicate anomaly records
        with get_connection() as conn:

            existing = conn.execute(
                """
                SELECT id
                FROM anomaly_events
                WHERE source = ?
                  AND anomaly_type = ?
                  AND description = ?
                LIMIT 1
                """,
                (
                    "SYSTEM_MONITOR",
                    "SYSTEM_RESOURCE_ANOMALY",
                    description
                )
            ).fetchone()

        if existing:
            duplicate_count += 1
            continue

        severity = classify_severity(row)

        save_anomaly_event(
            source="SYSTEM_MONITOR",
            anomaly_type="SYSTEM_RESOURCE_ANOMALY",
            anomaly_score=float(row["anomaly_score"]),
            severity=severity,
            description=description
        )

        saved_count += 1

    print("\nDATABASE ANOMALY STORAGE")
    print("-" * 45)
    print("New anomalies saved:", saved_count)
    print("Duplicates skipped:", duplicate_count)


def save_outputs(model, results):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    results.to_csv(
        RESULT_FILE,
        index=False
    )

    print("\nModel saved:", MODEL_FILE)
    print("Results saved:", RESULT_FILE)


def generate_report(results):

    total = len(results)

    anomalies = (
        results["anomaly_status"] == "Anomaly"
    ).sum()

    normal = total - anomalies

    percentage = (anomalies / total) * 100

    print("\n" + "=" * 55)
    print("       SENTINELOPS - ANOMALY DETECTION")
    print("=" * 55)

    print("Total records:", total)
    print("Normal records:", normal)
    print("Anomalies detected:", anomalies)
    print("Anomaly percentage:", round(percentage, 2), "%")

    print("\nLATEST OBSERVATIONS")
    print("-" * 55)

    print(
        results[
            [
                "timestamp",
                "cpu_usage",
                "memory_usage",
                "anomaly_status"
            ]
        ].tail(10).to_string(index=False)
    )

    print("=" * 55)


def main():

    print("=" * 55)
    print("       SENTINELOPS - ISOLATION FOREST")
    print("=" * 55)

    try:

        data = load_data()

        model = train_model(data)

        results = detect_anomalies(model, data)

        save_outputs(model, results)

        save_anomalies_to_database(results)

        generate_report(results)

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":
    main()