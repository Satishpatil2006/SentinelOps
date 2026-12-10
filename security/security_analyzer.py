
import logging
from collections import Counter
from datetime import datetime, timezone

from security.security_alerts import create_security_alert


# ==========================================
# SENTINELOPS SECURITY ANALYSIS
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("SentinelOps.SecurityAnalysis")


# ==========================================
# RISK CONFIGURATION
# ==========================================

RISK_LEVELS = {
    "LOW": (0, 24),
    "MEDIUM": (25, 49),
    "HIGH": (50, 74),
    "CRITICAL": (75, 100)
}


# ==========================================
# RISK CLASSIFICATION
# ==========================================

def classify_risk(score):

    score = max(0, min(100, int(score)))

    for level, (minimum, maximum) in RISK_LEVELS.items():

        if minimum <= score <= maximum:
            return level

    return "LOW"


# ==========================================
# FAILED LOGIN ANALYSIS
# ==========================================

def analyze_failed_logins(events):

    findings = []

    attempts = Counter(
        event.get("source", "UNKNOWN")
        for event in events
        if event.get("event_type") == "FAILED_LOGIN"
    )

    for source, count in attempts.items():

        if count >= 10:

            findings.append({
                "alert_type": "BRUTE_FORCE",
                "severity": "HIGH",
                "risk_score": 85,
                "source": source,
                "description": (
                    f"{count} failed login attempts detected "
                    f"from source {source}."
                )
            })

        elif count >= 5:

            findings.append({
                "alert_type": "FAILED_LOGIN",
                "severity": "MEDIUM",
                "risk_score": 50,
                "source": source,
                "description": (
                    f"{count} failed login attempts detected "
                    f"from source {source}."
                )
            })

    return findings


# ==========================================
# PROCESS ANALYSIS
# ==========================================

def analyze_processes(processes):

    findings = []

    suspicious_names = {
        "mimikatz.exe",
        "keylogger.exe",
        "cryptominer.exe",
        "unknown.exe"
    }

    for process in processes:

        name = str(
            process.get("name", "")
        ).lower()

        if name in suspicious_names:

            findings.append({
                "alert_type": "SUSPICIOUS_PROCESS",
                "severity": "HIGH",
                "risk_score": 75,
                "source": name,
                "description": (
                    f"Process with suspicious name detected: {name}"
                )
            })

    return findings


# ==========================================
# NETWORK ANALYSIS
# ==========================================

def analyze_network_connections(connections):

    findings = []

    for connection in connections:

        remote_port = connection.get("remote_port")

        state = connection.get("status", "").upper()

        if (
            remote_port in {4444, 5555, 6667}
            and state == "ESTABLISHED"
        ):

            findings.append({
                "alert_type": "NETWORK_ANOMALY",
                "severity": "HIGH",
                "risk_score": 70,
                "source": str(remote_port),
                "description": (
                    f"Connection to a configured suspicious "
                    f"port detected: {remote_port}"
                )
            })

    return findings


# ==========================================
# FILE INTEGRITY ANALYSIS
# ==========================================

def analyze_file_integrity(events):

    findings = []

    for event in events:

        if event.get("event_type") == "UNAUTHORIZED_FILE_CHANGE":

            findings.append({
                "alert_type": "FILE_INTEGRITY",
                "severity": "HIGH",
                "risk_score": 80,
                "source": event.get("source", "UNKNOWN"),
                "description": (
                    "Unauthorized file modification event detected."
                )
            })

    return findings


# ==========================================
# COMPLETE SECURITY ANALYSIS
# ==========================================

def analyze_security_events(
    login_events=None,
    processes=None,
    connections=None,
    file_events=None
):

    login_events = login_events or []
    processes = processes or []
    connections = connections or []
    file_events = file_events or []

    findings = []

    findings.extend(
        analyze_failed_logins(login_events)
    )

    findings.extend(
        analyze_processes(processes)
    )

    findings.extend(
        analyze_network_connections(connections)
    )

    findings.extend(
        analyze_file_integrity(file_events)
    )

    generated_alerts = []

    for finding in findings:

        alert_id = create_security_alert(
            alert_type=finding["alert_type"],
            description=finding["description"],
            source=finding["source"],
            severity=finding["severity"]
        )

        generated_alerts.append({
            **finding,
            "alert_id": alert_id,
            "timestamp": datetime.now(timezone.utc).isoformat()
        })

    summary = {
        "analysis_time": datetime.now(timezone.utc).isoformat(),
        "total_threats": len(findings),
        "critical": sum(
            f["severity"] == "CRITICAL" for f in findings
        ),
        "high": sum(
            f["severity"] == "HIGH" for f in findings
        ),
        "medium": sum(
            f["severity"] == "MEDIUM" for f in findings
        ),
        "low": sum(
            f["severity"] == "LOW" for f in findings
        )
    }

    logger.info("Security analysis completed: %s", summary)

    return {
        "summary": summary,
        "findings": generated_alerts
    }


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("       SENTINELOPS SECURITY ANALYSIS")
    print("=" * 55)

    test_login_events = [
        {"event_type": "FAILED_LOGIN", "source": "192.168.1.10"}
        for _ in range(12)
    ]

    test_processes = [
        {"name": "mimikatz.exe"},
        {"name": "chrome.exe"}
    ]

    test_connections = [
        {
            "remote_port": 4444,
            "status": "ESTABLISHED"
        }
    ]

    test_file_events = [
        {
            "event_type": "UNAUTHORIZED_FILE_CHANGE",
            "source": "sensitive_config"
        }
    ]

    result = analyze_security_events(
        login_events=test_login_events,
        processes=test_processes,
        connections=test_connections,
        file_events=test_file_events
    )

    print("\nSECURITY ANALYSIS SUMMARY")

    for key, value in result["summary"].items():
        print(f"{key.upper()}: {value}")

    print("\nDETECTED SECURITY THREATS")

    for finding in result["findings"]:

        print("-" * 45)
        print("Alert ID:", finding["alert_id"])
        print("Type:", finding["alert_type"])
        print("Severity:", finding["severity"])
        print("Risk Score:", finding["risk_score"])
        print("Source:", finding["source"])
        print("Description:", finding["description"])

    print("\nSecurity analysis completed.")
