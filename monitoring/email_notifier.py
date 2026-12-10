
import os
import smtplib
from email.message import EmailMessage


def send_critical_email(alert):
    """
    Send email notification for a CRITICAL alert.
    """

    sender = os.getenv("SENTINEL_EMAIL")
    password = os.getenv("SENTINEL_EMAIL_PASSWORD")
    receiver = os.getenv("SENTINEL_ADMIN_EMAIL")

    if not all([sender, password, receiver]):
        print("[WARNING] Email configuration missing.")
        return False

    message = EmailMessage()

    message["Subject"] = (
        f"[SENTINELOPS CRITICAL] {alert['alert_type']}"
    )

    message["From"] = sender
    message["To"] = receiver

    message.set_content(f"""
SENTINELOPS - CRITICAL ALERT

Alert Type: {alert['alert_type']}

Severity: {alert['severity']}

Message: {alert['message']}

Timestamp: {alert['timestamp']}

Immediate investigation is recommended.

SentinelOps Automated Monitoring System
""")

    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(message)

        print("[OK] Critical alert email sent.")
        return True

    except (smtplib.SMTPException, OSError) as error:
        print(f"[ERROR] Email notification failed: {error}")
        return False