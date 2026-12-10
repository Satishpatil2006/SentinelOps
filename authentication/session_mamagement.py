
import sqlite3
import secrets
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from authentication.auth_manager import get_all_users

DB_PATH = Path(__file__).resolve().parent.parent / "database" / "sentinel_auth.db"

SESSION_DURATION_HOURS = 8


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def utc_now():
    return datetime.now(timezone.utc)


def initialize_session_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                revoked_at TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_user
            ON user_sessions(user_id)
        """)

        conn.commit()

    print("Session database initialized successfully.")


def hash_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id):
    """
    Create a secure session for an existing employee.
    Returns the raw token once. Store it securely on the client.
    """

    token = secrets.token_urlsafe(32)
    token_hash = hash_token(token)

    now = utc_now()
    expires = now + timedelta(hours=SESSION_DURATION_HOURS)

    with get_connection() as conn:
        user = conn.execute(
            "SELECT id, is_active FROM users WHERE id = ?",
            (user_id,)
        ).fetchone()

        if user is None or not user["is_active"]:
            raise ValueError("User does not exist or is inactive.")

        conn.execute("""
            INSERT INTO user_sessions
            (user_id, token_hash, created_at, expires_at, last_seen_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            token_hash,
            now.isoformat(),
            expires.isoformat(),
            now.isoformat()
        ))

        conn.commit()

    return {
        "session_token": token,
        "user_id": user_id,
        "expires_at": expires.isoformat()
    }


def validate_session(token):
    """Validate a token and return its employee details."""

    if not token:
        return None

    token_hash = hash_token(token)
    now = utc_now()

    with get_connection() as conn:
        session = conn.execute("""
            SELECT
                s.id AS session_id,
                s.user_id,
                s.expires_at,
                s.revoked_at,
                u.username,
                u.email,
                u.role,
                u.is_active
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
        """, (token_hash,)).fetchone()

        if session is None:
            return None

        if session["revoked_at"] is not None:
            return None

        if not session["is_active"]:
            return None

        expires = datetime.fromisoformat(session["expires_at"])

        if now >= expires:
            return None

        conn.execute("""
            UPDATE user_sessions
            SET last_seen_at = ?
            WHERE id = ?
        """, (now.isoformat(), session["session_id"]))

        conn.commit()

        return {
            "user_id": session["user_id"],
            "username": session["username"],
            "email": session["email"],
            "role": session["role"],
            "session_id": session["session_id"]
        }


def logout_session(token):
    """Revoke the current session."""

    if not token:
        return False

    token_hash = hash_token(token)

    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE user_sessions
            SET revoked_at = ?
            WHERE token_hash = ?
            AND revoked_at IS NULL
        """, (utc_now().isoformat(), token_hash))

        conn.commit()

        return cursor.rowcount > 0


def revoke_user_sessions(user_id):
    """Revoke all active sessions belonging to one employee."""

    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE user_sessions
            SET revoked_at = ?
            WHERE user_id = ?
            AND revoked_at IS NULL
        """, (utc_now().isoformat(), user_id))

        conn.commit()

        return cursor.rowcount


def get_active_sessions():
    """Return currently valid sessions without exposing tokens."""

    now = utc_now().isoformat()

    with get_connection() as conn:
        return conn.execute("""
            SELECT
                s.id,
                s.user_id,
                u.username,
                u.role,
                s.created_at,
                s.expires_at,
                s.last_seen_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.revoked_at IS NULL
            AND s.expires_at > ?
            AND u.is_active = 1
            ORDER BY s.created_at DESC
        """, (now,)).fetchall()


if __name__ == "__main__":
    initialize_session_database()
    print("Secure session manager is ready.")
