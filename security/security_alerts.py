
import logging
from datetime import datetime, timezone
from database.db_manager import get_connection


# ==========================================
# SENTINELOPS SECURITY ALERT ENGINE
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("SentinelOps.SecurityAlerts")


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

def initialize_security_alerts():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS security_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                source TEXT,
                description TEXT NOT NULL,
                status TEXT DEFAULT 'OPEN',
                created_at TEXT NOT NULL,
                acknowledged_by TEXT,
                acknowledged_at TEXT
            )
        """)

        conn.commit()

    logger.info("Security alerts database initialized.")


# ==========================================
# SEVERITY CLASSIFICATION
# ==========================================

def classify_severity(alert_type):

    severity_map = {

        "BRUTE_FORCE": "HIGH",
        "UNAUTHORIZED_ACCESS": "CRITICAL",
        "SUSPICIOUS_PROCESS": "HIGH",
        "MALWARE_INDICATOR": "CRITICAL",
        "NETWORK_ANOMALY": "MEDIUM",
        "PRIVILEGE_ESCALATION": "CRITICAL",
        "FAILED_LOGIN": "MEDIUM",
        "FILE_INTEGRITY": "HIGH",
        "ACCOUNT_LOCKOUT": "MEDIUM"

    }

    return severity_map.get(
        alert_type.upper(),
        "MEDIUM"
    )


# ==========================================
# CREATE SECURITY ALERT
# ==========================================

def create_security_alert(
    alert_type,
    description,
    source="SYSTEM",
    severity=None
):

    alert_type = alert_type.strip().upper()

    if not alert_type or not description.strip():
        raise ValueError("Alert type and description are required.")

    allowed_severities = {
        "LOW", "MEDIUM", "HIGH", "CRITICAL"
    }

    if severity is None:
        severity = classify_severity(alert_type)
    else:
        severity = severity.upper()

    if severity not in allowed_severities:
        raise ValueError("Invalid alert severity.")

    timestamp = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO security_alerts (
                alert_type,
                severity,
                source,
                description,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, 'OPEN', ?)
        """, (
            alert_type,
            severity,
            source,
            description,
            timestamp
        ))

        alert_id = cursor.lastrowid

        conn.commit()

    logger.warning(
        "Security alert generated: %s | %s",
        alert_type,
        severity
    )

    return alert_id


# ==========================================
# RETRIEVE SECURITY ALERTS
# ==========================================

def get_security_alerts(status=None, severity=None):

    query = "SELECT * FROM security_alerts WHERE 1=1"
    params = []

    if status:
        query += " AND status = ?"
        params.append(status.upper())

    if severity:
        query += " AND severity = ?"
        params.append(severity.upper())

    query += " ORDER BY created_at DESC"

    with get_connection() as conn:
        return conn.execute(query, params).fetchall()


# ==========================================
# ACKNOWLEDGE SECURITY ALERT
# ==========================================

def acknowledge_alert(alert_id, username):

    if not username or not username.strip():
        raise ValueError("Username is required.")

    timestamp = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE security_alerts
            SET status = 'ACKNOWLEDGED',
                acknowledged_by = ?,
                acknowledged_at = ?
            WHERE id = ?
              AND status = 'OPEN'
        """, (
            username,
            timestamp,
            alert_id
        ))

        conn.commit()

        return cursor.rowcount > 0


# ==========================================
# RESOLVE SECURITY ALERT
# ==========================================

def resolve_alert(alert_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE security_alerts
            SET status = 'RESOLVED'
            WHERE id = ?
              AND status IN ('OPEN', 'ACKNOWLEDGED')
        """, (alert_id,))

        conn.commit()

        return cursor.rowcount > 0


# ==========================================
# SECURITY ALERT STATISTICS
# ==========================================

def get_security_statistics():

    with get_connection() as conn:

        result = conn.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN severity = 'CRITICAL'
                    AND status != 'RESOLVED'
                    THEN 1 ELSE 0 END) AS critical,
                SUM(CASE WHEN severity = 'HIGH'
                    AND status != 'RESOLVED'
                    THEN 1 ELSE 0 END) AS high,
                SUM(CASE WHEN status = 'OPEN'
                    THEN 1 ELSE 0 END) AS open_alerts,
                SUM(CASE WHEN status = 'RESOLVED'
                    THEN 1 ELSE 0 END) AS resolved
            FROM security_alerts
        """).fetchone()

    return {
        "total": result[0] or 0,
        "critical": result[1] or 0,
        "high": result[2] or 0,
        "open": result[3] or 0,
        "resolved": result[4] or 0
    }


# ==========================================
# TEST MODULE
# ==========================================

if __name__ == "__main__":

    initialize_security_alerts()

    alert_id = create_security_alert(
        alert_type="BRUTE_FORCE",
        description=(
            "Multiple failed login attempts detected."
        ),
        source="AUTHENTICATION_MODULE"
    )

    print("\nSecurity alert generated successfully.")
    print("Alert ID:", alert_id)

    print("\nSECURITY STATISTICS")

    statistics = get_security_statistics()

    for key, value in statistics.items():
        print(f"{key.upper()}: {value}")

    print("\nLATEST SECURITY ALERTS")

    for alert in get_security_alerts():
        print(dict(alert) if hasattr(alert, "keys") else alert)
