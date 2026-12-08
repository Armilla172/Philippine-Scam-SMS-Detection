"""Local SQLite user authentication helpers for the SMS detection dashboard."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

USERS_DB_PATH = Path("data/users.db")
PBKDF2_ITERATIONS = 200_000
USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")


@contextmanager
def _connect(db_path: Path = USERS_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open and cleanly close a SQLite connection to the user database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    if salt is None:
        salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return digest.hex(), salt.hex()


def _verify_password(password: str, stored_hash: str, salt_hex: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash in constant time."""
    salt = bytes.fromhex(salt_hex)
    candidate_hash, _ = _hash_password(password, salt=salt)
    return hmac.compare_digest(candidate_hash, stored_hash)


def init_auth_db(db_path: Path = USERS_DB_PATH) -> None:
    """Create the users table if missing and seed a starter demo user when empty."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL
            )
            """
        )
        row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        if row and row["cnt"] == 0:
            pw_hash, salt_hex = _hash_password("demo123")
            conn.execute(
                """
                INSERT INTO users (username, full_name, email, password_hash, salt, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "demo",
                    "Demo User",
                    "demo@example.com",
                    pw_hash,
                    salt_hex,
                    "user",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
        conn.commit()


def register_user(
    username: str,
    full_name: str,
    password: str,
    confirm_password: str,
    email: str = "",
    db_path: Path = USERS_DB_PATH,
) -> tuple[bool, str]:
    """Validate inputs and register a new user account."""
    clean_username = username.strip().lower()
    clean_name = full_name.strip()
    clean_email = email.strip()

    if not clean_name:
        return False, "Please enter your full name."
    if not USERNAME_PATTERN.match(clean_username):
        return (
            False,
            "Username must be 3–32 characters using letters, numbers, '.', '_', or '-'.",
        )
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."
    if password != confirm_password:
        return False, "Passwords do not match."

    init_auth_db(db_path)
    pw_hash, salt_hex = _hash_password(password)

    try:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO users (username, full_name, email, password_hash, salt, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_username,
                    clean_name,
                    clean_email,
                    pw_hash,
                    salt_hex,
                    "user",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            conn.commit()
    except sqlite3.IntegrityError:
        return False, f"Username '{clean_username}' is already taken."

    return True, "Account created successfully. You can now log in."


def authenticate_user(
    username: str,
    password: str,
    db_path: Path = USERS_DB_PATH,
) -> dict[str, Any] | None:
    """Authenticate credentials and return a sanitized user dict, or None on failure."""
    clean_username = username.strip().lower()
    if not clean_username or not password:
        return None

    init_auth_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, username, full_name, email, role, created_at, password_hash, salt
            FROM users
            WHERE username = ?
            """,
            (clean_username,),
        ).fetchone()

    if row is None:
        return None

    if not _verify_password(password, row["password_hash"], row["salt"]):
        return None

    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row["role"],
        "created_at": row["created_at"],
    }
