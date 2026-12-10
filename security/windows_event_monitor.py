
import json
import logging
import re
import subprocess
import time

from collections import Counter
from datetime import datetime, timezone

from database.db_manager import get_connection
from security.security_alerts import (
    initialize_security_alerts,
    create_security_alert
)


# ==========================================
# SENTINELOPS WINDOWS EVENT MONITOR
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("SentinelOps.WindowsMonitor")


# ==========================================
# CONFIGURATION
# ==========================================

POLL_INTERVAL = 30
LOOKBACK_MINUTES = 2

SECURITY_EVENT_IDS = [
    4624, 4625, 4634, 4648,
    4672, 4720, 4722, 4726,
    4732, 1102
]


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

def initialize_event_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS windows_security_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id INTEGER UNIQUE NOT NULL,
                event_id INTEGER NOT NULL,
                event_time TEXT,
                computer TEXT,
                message TEXT,
                source_ip TEXT,
                processed_at TEXT
            )
        """)

        conn.commit()

    logger.info("Windows event database initialized.")


# ==========================================
# WINDOWS EVENT COLLECTION
# ==========================================

def collect_windows_events():

    event_ids = ",".join(
        str(event_id) for event_id in SECURITY_EVENT_IDS
    )

    powershell_script = f"""
    $events = @(
        Get-WinEvent -FilterHashtable @{{
            LogName = 'Security'
            Id = @({event_ids})
            StartTime = (Get-Date).AddMinutes(-{LOOKBACK_MINUTES})
        }} -ErrorAction Stop |
        Select-Object -First 500
    )

    $results = @(
        foreach ($event in $events) {{
            [PSCustomObject]@{{
                record_id = [long]$event.RecordId
                event_id = [int]$event.Id
                event_time = $event.TimeCreated.ToUniversalTime().ToString('o')
                computer = $event.MachineName
                message = $event.Message
            }}
        }}
    )

    ConvertTo-Json -InputObject $results -Depth 3 -Compress
    """

    try:

        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                powershell_script
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True
        )

        output = result.stdout.strip()

        if not output:
            return []

        events = json.loads(output)

        if isinstance(events, dict):
            events = [events]

        return events

    except FileNotFoundError:

        logger.error("PowerShell executable not found.")
        return []

    except subprocess.TimeoutExpired:

        logger.error("Windows event collection timed out.")
        return []

    except subprocess.CalledProcessError as error:

        logger.error(
            "Windows event collection failed: %s",
            error.stderr.strip()
        )

        return []

    except json.JSONDecodeError:

        logger.error("Invalid JSON received from PowerShell.")
        return []


# ==========================================
# EXTRACT SOURCE IP
# ==========================================

def extract_source_ip(message):

    if not message:
        return "UNKNOWN"

    match = re.search(
        r"Source Network Address:\s*([^\s]+)",
        message,
        re.IGNORECASE
    )

    if match:

        ip = match.group(1).strip()

        if ip not in {"-", "::1", "127.0.0.1"}:
            return ip

    return "UNKNOWN"


# ==========================================
# STORE AND FILTER NEW EVENTS
# ==========================================

def store_new_events(events):

    new_events = []

    with get_connection() as conn:

        for event in events:

            record_id = event.get("record_id")
            event_id = event.get("event_id")

            if record_id is None or event_id is None:
                continue

            message = event.get("message") or ""

            source_ip = (
                extract_source_ip(message)
                if event_id == 4625
                else "UNKNOWN"
            )

            cursor = conn.execute("""
                INSERT OR IGNORE INTO windows_security_events (
                    record_id,
                    event_id,
                    event_time,
                    computer,
                    message,
                    source_ip,
                    processed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                record_id,
                event_id,
                event.get("event_time"),
                event.get("computer"),
                message,
                source_ip,
                datetime.now(timezone.utc).isoformat()
            ))

            if cursor.rowcount > 0:

                event["source_ip"] = source_ip
                new_events.append(event)

        conn.commit()

    return new_events


# ==========================================
# ANALYZE WINDOWS SECURITY EVENTS
# ==========================================

def analyze_windows_events(events):

    failed_logins = Counter()

    detected = []

    for event in events:

        event_id = event.get("event_id")
        source_ip = event.get("source_ip", "UNKNOWN")
        message = event.get("message", "")

        if event_id == 4625:

            failed_logins[source_ip] += 1

        elif event_id == 1102:

            detected.append({
                "type": "AUDIT_LOG_CLEARED",
                "severity": "CRITICAL",
                "source": event.get("computer", "WINDOWS"),
                "message": (
                    "Windows Security audit log was cleared."
                )
            })

        elif event_id == 4720:

            detected.append({
                "type": "USER_ACCOUNT_CREATED",
                "severity": "HIGH",
                "source": event.get("computer", "WINDOWS"),
                "message": (
                    "A new Windows user account was created."
                )
            })

        elif event_id == 4726:

            detected.append({
                "type": "USER_ACCOUNT_DELETED",
                "severity": "HIGH",
                "source": event.get("computer", "WINDOWS"),
                "message": (
                    "A Windows user account was deleted."
                )
            })

        elif event_id == 4732:

            detected.append({
                "type": "GROUP_MEMBERSHIP_CHANGED",
                "severity": "HIGH",
                "source": event.get("computer", "WINDOWS"),
                "message": (
                    "A member was added to a local security group."
                )
            })

        elif event_id == 4672:

            detected.append({
                "type": "PRIVILEGED_LOGON",
                "severity": "MEDIUM",
                "source": event.get("computer", "WINDOWS"),
                "message": (
                    "Special privileges were assigned to a new logon."
                )
            })

        elif event_id == 4648:

            detected.append({
                "type": "EXPLICIT_CREDENTIALS",
                "severity": "MEDIUM",
                "source": event.get("computer", "WINDOWS"),
                "message": (
                    "A process attempted to log on using explicit credentials."
                )
            })

    # Generate alerts for repeated failed logins.

    for source, count in failed_logins.items():

        if count >= 5:

            detected.append({
                "type": "BRUTE_FORCE",
                "severity": "HIGH",
                "source": source,
                "message": (
                    f"{count} failed login events detected "
                    f"from {source} in this monitoring batch."
                )
            })

    # Save findings to the SentinelOps alert database.

    for finding in detected:

        create_security_alert(
            alert_type=finding["type"],
            severity=finding["severity"],
            source=finding["source"],
            description=finding["message"]
        )

        logger.warning(
            "SECURITY ALERT | %s | %s",
            finding["severity"],
            finding["type"]
        )

    return detected


# ==========================================
# MONITORING CYCLE
# ==========================================

def monitor_once():

    events = collect_windows_events()

    if not events:
        logger.info("No new Windows events found.")
        return 0

    new_events = store_new_events(events)

    if not new_events:
        logger.info("No previously unseen events.")
        return 0

    findings = analyze_windows_events(new_events)

    logger.info(
        "Collected %s new events; generated %s findings.",
        len(new_events),
        len(findings)
    )

    return len(new_events)


# ==========================================
# CONTINUOUS MONITORING
# ==========================================

def start_monitoring():

    initialize_event_database()
    initialize_security_alerts()

    logger.info("SentinelOps Windows monitoring started.")
    logger.info("Polling interval: %s seconds", POLL_INTERVAL)

    try:

        while True:

            monitor_once()

            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:

        logger.info("Windows event monitoring stopped.")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    start_monitoring()
