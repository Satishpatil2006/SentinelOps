import sqlite3
from pathlib import Path
from datetime import datetime, timezone


DB_DIR = Path(__file__).resolve().parent
DB_PATH = DB_DIR / "sentinelops.db"


def current_timestamp():
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def add_column_if_missing(conn, table, column, definition):
    existing = {
        row["name"]
        for row in conn.execute(
            f"PRAGMA table_info({table})"
        ).fetchall()
    }

    if column not in existing:
        conn.execute(
            f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
        )


def initialize_database():

    with get_connection() as conn:

        # Existing alerts table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)

        # Existing system metrics table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS system_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cpu_usage REAL,
                memory_usage REAL,
                disk_usage REAL,
                timestamp TEXT NOT NULL
            )
        """)

        # Extend system monitoring information safely
        metric_columns = {
            "memory_available_gb": "REAL",
            "disk_free_gb": "REAL",
            "upload_mbps": "REAL",
            "download_mbps": "REAL",
            "uptime_hours": "REAL"
        }

        for column, definition in metric_columns.items():
            add_column_if_missing(
                conn,
                "system_metrics",
                column,
                definition
            )

        # Machine failure prediction history
        conn.execute("""
            CREATE TABLE IF NOT EXISTS machine_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT,
                machine_type TEXT,
                air_temperature REAL,
                process_temperature REAL,
                rotational_speed REAL,
                torque REAL,
                tool_wear REAL,
                failure_prediction INTEGER NOT NULL,
                failure_probability REAL,
                model_name TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # Anomaly detection history
        conn.execute("""
            CREATE TABLE IF NOT EXISTS anomaly_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                anomaly_type TEXT,
                anomaly_score REAL,
                severity TEXT,
                description TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # Maintenance tracking
        conn.execute("""
            CREATE TABLE IF NOT EXISTS maintenance_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT,
                issue TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                priority TEXT DEFAULT 'MEDIUM',
                status TEXT DEFAULT 'PENDING',
                created_at TEXT NOT NULL,
                completed_at TEXT
            )
        """)

        # Useful indexes
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_timestamp
            ON alerts(timestamp)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_created
            ON machine_predictions(created_at)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_anomalies_created
            ON anomaly_events(created_at)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_maintenance_status
            ON maintenance_records(status)
        """)

    print("SentinelOps database initialized successfully.")


# --------------------------------------------------
# ALERT MANAGEMENT
# --------------------------------------------------

def save_alert(alert_type, severity, message, timestamp=None):

    timestamp = timestamp or current_timestamp()

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO alerts (
                alert_type,
                severity,
                message,
                timestamp
            )
            VALUES (?, ?, ?, ?)
        """, (
            alert_type,
            severity,
            message,
            timestamp
        ))


def get_alerts(limit=100):

    with get_connection() as conn:
        return conn.execute("""
            SELECT *
            FROM alerts
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,)).fetchall()


# --------------------------------------------------
# SYSTEM MONITORING
# --------------------------------------------------

def save_metrics(
    cpu,
    memory,
    disk,
    memory_available_gb=None,
    disk_free_gb=None,
    upload_mbps=None,
    download_mbps=None,
    uptime_hours=None
):

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO system_metrics (
                cpu_usage,
                memory_usage,
                disk_usage,
                timestamp,
                memory_available_gb,
                disk_free_gb,
                upload_mbps,
                download_mbps,
                uptime_hours
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            cpu,
            memory,
            disk,
            current_timestamp(),
            memory_available_gb,
            disk_free_gb,
            upload_mbps,
            download_mbps,
            uptime_hours
        ))


def get_metrics(limit=1000):

    with get_connection() as conn:
        return conn.execute("""
            SELECT *
            FROM system_metrics
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,)).fetchall()


# --------------------------------------------------
# MACHINE FAILURE PREDICTIONS
# --------------------------------------------------

def save_machine_prediction(
    machine_id,
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
    failure_prediction,
    failure_probability,
    model_name="XGBoost"
):

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO machine_predictions (
                machine_id,
                machine_type,
                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear,
                failure_prediction,
                failure_probability,
                model_name,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            machine_id,
            machine_type,
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear,
            int(failure_prediction),
            float(failure_probability),
            model_name,
            current_timestamp()
        ))

        return cursor.lastrowid


def get_machine_predictions(limit=100):

    with get_connection() as conn:
        return conn.execute("""
            SELECT *
            FROM machine_predictions
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()


# --------------------------------------------------
# ANOMALY DETECTION
# --------------------------------------------------

def save_anomaly_event(
    source,
    anomaly_type,
    anomaly_score,
    severity,
    description
):

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO anomaly_events (
                source,
                anomaly_type,
                anomaly_score,
                severity,
                description,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            source,
            anomaly_type,
            anomaly_score,
            severity,
            description,
            current_timestamp()
        ))

        return cursor.lastrowid


def get_anomaly_events(limit=100):

    with get_connection() as conn:
        return conn.execute("""
            SELECT *
            FROM anomaly_events
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()


# --------------------------------------------------
# MAINTENANCE MANAGEMENT
# --------------------------------------------------

def save_maintenance_record(
    machine_id,
    issue,
    recommendation,
    priority="MEDIUM"
):

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO maintenance_records (
                machine_id,
                issue,
                recommendation,
                priority,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, 'PENDING', ?)
        """, (
            machine_id,
            issue,
            recommendation,
            priority,
            current_timestamp()
        ))

        return cursor.lastrowid


def update_maintenance_status(record_id, status):

    allowed_statuses = {
        "PENDING",
        "IN_PROGRESS",
        "COMPLETED",
        "CANCELLED"
    }

    status = status.upper()

    if status not in allowed_statuses:
        raise ValueError("Invalid maintenance status")

    completed_at = (
        current_timestamp()
        if status == "COMPLETED"
        else None
    )

    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE maintenance_records
            SET status = ?, completed_at = ?
            WHERE id = ?
        """, (
            status,
            completed_at,
            record_id
        ))

        return cursor.rowcount > 0


def get_maintenance_records(limit=100):

    with get_connection() as conn:
        return conn.execute("""
            SELECT *
            FROM maintenance_records
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()


# --------------------------------------------------
# DATABASE STATISTICS
# --------------------------------------------------

def get_database_statistics():

    tables = [
        "alerts",
        "system_metrics",
        "machine_predictions",
        "anomaly_events",
        "maintenance_records",
        "security_alerts"
    ]

    statistics = {}

    with get_connection() as conn:

        existing_tables = {
            row["name"]
            for row in conn.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
            """).fetchall()
        }

        for table in tables:

            if table not in existing_tables:
                continue

            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            statistics[table] = count

    return statistics


if __name__ == "__main__":

    initialize_database()

    print("\nDATABASE STATISTICS")

    for table, count in get_database_statistics().items():
        print(f"{table}: {count} records")

    print("\nDatabase location:", DB_PATH)