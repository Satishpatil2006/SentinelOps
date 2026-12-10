
import sqlite3
import logging
import secrets

from datetime import datetime, timezone
from pathlib import Path
from argon2 import PasswordHasher
from argon2.exceptions import (
    VerifyMismatchError,
    VerificationError,
    InvalidHashError
)

# ==========================================
# SENTINELOPS AUTHENTICATION MANAGER
# ==========================================

logger = logging.getLogger("SentinelOps.AuthManager")

BASE_DIR = Path(__file__).resolve().parent.parent
AUTH_DB_PATH = BASE_DIR / "database" / "sentinel_auth.db"

password_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2
)

ALLOWED_ROLES = {
    "SUPER_ADMIN",
    "SECURITY_ADMIN",
    "SECURITY_ANALYST",
    "IT_OPERATOR",
    "AUDITOR"
}


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_auth_connection():

    AUTH_DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        AUTH_DB_PATH,
        timeout=15
    )

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

def initialize_auth_database():

    with get_auth_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                is_active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS login_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                success INTEGER NOT NULL,
                attempted_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_login_attempts
            ON login_attempts(username, attempted_at)
        """)

        conn.commit()

    logger.info("Authentication database initialized.")


# ==========================================
# PASSWORD HASHING
# ==========================================

def hash_password(password):

    if not isinstance(password, str) or len(password) < 12:
        raise ValueError(
            "Password must contain at least 12 characters."
        )

    return password_hasher.hash(password)


# ==========================================
# PASSWORD VERIFICATION
# ==========================================

def verify_password(password, stored_hash):

    try:
        return password_hasher.verify(
            stored_hash,
            password
        )

    except (
        VerifyMismatchError,
        VerificationError,
        InvalidHashError
    ):
        return False


# ==========================================
# REGISTER EMPLOYEE
# ==========================================

def register_user(username, email, password, role):

    username = username.strip()
    email = email.strip().lower()
    role = role.strip().upper()

    if not username or not email:
        raise ValueError("Username and email are required.")

    if role not in ALLOWED_ROLES:
        raise ValueError("Invalid employee role.")

    if "@" not in email:
        raise ValueError("Invalid email address.")

    password_hash = hash_password(password)

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    try:

        with get_auth_connection() as conn:

            conn.execute("""
                INSERT INTO users (
                    username,
                    email,
                    password_hash,
                    role,
                    is_active,
                    created_at
                )
                VALUES (?, ?, ?, ?, 1, ?)
            """, (
                username,
                email,
                password_hash,
                role,
                created_at
            ))

            conn.commit()

        logger.info("Employee registered: %s", username)

        return True

    except sqlite3.IntegrityError:
        raise ValueError(
            "Username or email already exists."
        )


# ==========================================
# LOGIN ATTEMPT TRACKING
# ==========================================

def record_login_attempt(username, success):

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    with get_auth_connection() as conn:

        conn.execute("""
            INSERT INTO login_attempts (
                username,
                success,
                attempted_at
            )
            VALUES (?, ?, ?)
        """, (
            username,
            int(success),
            timestamp
        ))

        conn.commit()


# ==========================================
# CHECK FAILED LOGIN ATTEMPTS
# ==========================================

def too_many_failed_attempts(username):

    with get_auth_connection() as conn:

        result = conn.execute("""
            SELECT COUNT(*)
            FROM login_attempts
            WHERE username = ?
            AND success = 0
            AND attempted_at >= datetime('now', '-15 minutes')
        """, (username,)).fetchone()

    return result[0] >= 5


# ==========================================
# EMPLOYEE LOGIN
# ==========================================

def login_user(username, password):

    username = username.strip()

    if not username or not isinstance(password, str):
        return None

    with get_auth_connection() as conn:

        user = conn.execute("""
            SELECT *
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()

    if user is None:

        record_login_attempt(username, False)
        return None

    if not user["is_active"]:
        record_login_attempt(username, False)
        return None

    if too_many_failed_attempts(username):

        logger.warning(
            "Login temporarily blocked: %s",
            username
        )

        return None

    if not verify_password(
        password,
        user["password_hash"]
    ):

        record_login_attempt(username, False)

        logger.warning(
            "Failed login attempt: %s",
            username
        )

        return None

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    with get_auth_connection() as conn:

        conn.execute("""
            UPDATE users
            SET last_login = ?
            WHERE id = ?
        """, (
            timestamp,
            user["id"]
        ))

        conn.commit()

    record_login_attempt(username, True)

    logger.info(
        "Successful login: %s",
        username
    )

    if password_hasher.check_needs_rehash(
        user["password_hash"]
    ):
        new_hash = hash_password(password)

        with get_auth_connection() as conn:
            conn.execute("""
                UPDATE users
                SET password_hash = ?
                WHERE id = ?
            """, (new_hash, user["id"]))
            conn.commit()

    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "role": user["role"],
        "is_active": bool(user["is_active"])
    }


# ==========================================
# DEACTIVATE EMPLOYEE
# ==========================================

def deactivate_user(user_id):

    with get_auth_connection() as conn:

        cursor = conn.execute("""
            UPDATE users
            SET is_active = 0
            WHERE id = ?
        """, (user_id,))

        conn.commit()

        return cursor.rowcount > 0


# ==========================================
# LIST EMPLOYEES
# ==========================================

def get_all_users():

    with get_auth_connection() as conn:

        users = conn.execute("""
            SELECT
                id,
                username,
                email,
                role,
                is_active,
                created_at,
                last_login
            FROM users
            ORDER BY id DESC
        """).fetchall()

    return [dict(user) for user in users]


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    initialize_auth_database()

    print("SentinelOps Authentication Manager")
    print("Authentication database:", AUTH_DB_PATH)
    print("Registered employees:", len(get_all_users()))
    print("Authentication module initialized.")
