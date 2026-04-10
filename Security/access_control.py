"""
access_control.py — Authentication & Access Control for Forensic Dashboard
===========================================================================
Chain-of-Custody Security Rationale
-------------------------------------
In digital forensics, chain of custody demands an unbroken, auditable record
of who accessed evidence, when, and with what authority. This module enforces
that principle at the software layer by:

  1. Authenticating every user before granting dashboard access — ensuring
     only known, authorised personnel can view or interact with case data.

  2. Assigning role-based permissions (admin / investigator / viewer) so that
     access is limited to what each role legitimately needs (least-privilege).

  3. Recording last_login timestamps, providing an audit trail that can be
     cross-referenced with evidence-access logs during case review.

  4. Locking accounts after repeated failed attempts, preventing brute-force
     credential attacks that could lead to unauthorised evidence access.

  5. Storing only salted, hashed passwords (bcrypt) — even a full database
     leak cannot expose credentials or allow impersonation.
"""

import sqlite3
import threading
import functools
import logging
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Callable

import bcrypt
from flask import request, jsonify

# ---------------------------------------------------------------------------
# Logging — every auth event is logged for the forensic audit trail
# ---------------------------------------------------------------------------
logging.basicConfig(
    filename="auth_audit.log",
    level=logging.INFO,
    format="%(asctime)s UTC | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DB_PATH = "users.db"

# Brute-force lockout settings
MAX_FAILED_ATTEMPTS = 5          # Lock account after this many consecutive failures
LOCKOUT_DURATION_SECONDS = 300   # 5-minute lockout window

# Valid roles — checked at user creation to prevent privilege escalation
VALID_ROLES = {"admin", "investigator", "viewer"}

# ---------------------------------------------------------------------------
# In-memory failed-attempt tracker (role: thread-safe dict)
# For production, replace with a Redis or DB-backed store so the counter
# survives process restarts and works across multiple workers.
# ---------------------------------------------------------------------------
_failed_attempts: dict[str, dict] = {}
_attempts_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def _get_connection() -> sqlite3.Connection:
    """
    Open a SQLite connection with row_factory for dict-like row access.
    isolation_level=None enables autocommit; we manage transactions manually.
    """
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    # Enforce foreign keys and use WAL mode for concurrent reads
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def _db():
    """Context manager that opens a connection, commits on success, rolls back
    on any exception, and always closes the connection — preventing leaks."""
    conn = _get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialise_db() -> None:
    """
    Create the users table if it does not already exist.
    Call once at application startup.

    The table uses parameterised column definitions (not user input), so
    there is no injection risk here; this is a schema migration, not a
    data operation.
    """
    with _db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER  PRIMARY KEY AUTOINCREMENT,
                username      TEXT     NOT NULL UNIQUE,
                password_hash TEXT     NOT NULL,
                role          TEXT     NOT NULL CHECK(role IN ('admin', 'investigator', 'viewer')),
                last_login    TIMESTAMP
            )
        """)
    logger.info("Database initialised / verified at '%s'.", DB_PATH)


# ---------------------------------------------------------------------------
# Brute-force protection helpers
# ---------------------------------------------------------------------------

def _record_failed_attempt(username: str) -> int:
    """
    Increment the failed-login counter for *username* and return the new count.
    Uses a lock so concurrent login requests don't race on the counter.
    """
    now = datetime.now(timezone.utc).timestamp()
    with _attempts_lock:
        entry = _failed_attempts.get(username, {"count": 0, "first_failure": now})

        # Reset window if the lockout duration has elapsed since the first failure
        if now - entry["first_failure"] > LOCKOUT_DURATION_SECONDS:
            entry = {"count": 0, "first_failure": now}

        entry["count"] += 1
        _failed_attempts[username] = entry
        return entry["count"]


def _is_locked_out(username: str) -> bool:
    """Return True if *username* is currently locked out due to too many failures."""
    now = datetime.now(timezone.utc).timestamp()
    with _attempts_lock:
        entry = _failed_attempts.get(username)
        if not entry:
            return False
        # Automatically lift the lock once the window expires
        if now - entry["first_failure"] > LOCKOUT_DURATION_SECONDS:
            del _failed_attempts[username]
            return False
        return entry["count"] >= MAX_FAILED_ATTEMPTS


def _clear_failed_attempts(username: str) -> None:
    """Reset the counter after a successful login."""
    with _attempts_lock:
        _failed_attempts.pop(username, None)


# ---------------------------------------------------------------------------
# Core authentication functions
# ---------------------------------------------------------------------------

def create_user(username: str, password: str, role: str) -> dict:
    """
    Create a new user and store a bcrypt hash of their password.

    Security notes
    --------------
    • bcrypt.hashpw() automatically generates a random 128-bit salt and
      embeds it in the hash string — no manual salt management required.
    • The work factor (rounds=12) makes each hash ~250 ms to compute,
      which is negligible for a login flow but massively expensive to
      brute-force at scale.
    • The plaintext *password* never touches the database; only the hash is
      stored, satisfying forensic data-handling standards.
    • Role is validated against VALID_ROLES before insertion to prevent
      privilege escalation through crafted role strings.
    • All SQL uses parameterised queries (the ? placeholders) to eliminate
      SQL injection — user-supplied strings are never interpolated into SQL.

    Parameters
    ----------
    username : str  — must be unique
    password : str  — plaintext (handled in memory only, never persisted)
    role     : str  — one of 'admin', 'investigator', 'viewer'

    Returns a dict with 'success' and 'message' keys.
    """
    # --- Input validation ---------------------------------------------------
    if not username or not isinstance(username, str):
        return {"success": False, "message": "Username must be a non-empty string."}
    if not password or len(password) < 8:
        return {"success": False, "message": "Password must be at least 8 characters."}
    if role not in VALID_ROLES:
        return {"success": False, "message": f"Role must be one of: {', '.join(VALID_ROLES)}."}

    # --- Hash the password --------------------------------------------------
    # encode() converts str → bytes; bcrypt operates on bytes only.
    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12))

    # --- Persist to DB using parameterised query ----------------------------
    try:
        with _db() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, password_hash.decode("utf-8"), role),
                # decode back to str for TEXT storage; re-encoded on verify
            )
        logger.info("User created | username='%s' role='%s'", username, role)
        return {"success": True, "message": f"User '{username}' created with role '{role}'."}

    except sqlite3.IntegrityError:
        # UNIQUE constraint on username violated
        logger.warning("Create user failed — duplicate username='%s'", username)
        return {"success": False, "message": f"Username '{username}' already exists."}


def authenticate_user(username: str, password: str) -> dict:
    """
    Verify credentials and return user info on success.

    Security notes
    --------------
    • Checks lockout BEFORE hitting the database — denies the attempt
      without leaking timing information about whether the user exists.
    • bcrypt.checkpw() performs a constant-time comparison, preventing
      timing side-channel attacks that could reveal partial hash matches.
    • On failure, the same generic message is returned regardless of whether
      the username exists — this prevents user enumeration.
    • Failed attempts are counted and the account is locked after
      MAX_FAILED_ATTEMPTS to resist online brute-force attacks.
    • Successful login clears the counter and updates last_login via
      update_last_login(), establishing the chain-of-custody timestamp.

    Parameters
    ----------
    username : str
    password : str  — plaintext, compared in memory and never stored

    Returns a dict with 'success', 'message', and on success: 'user' info.
    """
    if not username or not password:
        return {"success": False, "message": "Username and password are required."}

    # --- Brute-force gate ---------------------------------------------------
    if _is_locked_out(username):
        logger.warning(
            "Login blocked — account locked | username='%s' ip='%s'",
            username, request.remote_addr if request else "N/A",
        )
        return {
            "success": False,
            "message": (
                f"Account locked after {MAX_FAILED_ATTEMPTS} failed attempts. "
                f"Try again in {LOCKOUT_DURATION_SECONDS // 60} minutes."
            ),
        }

    # --- Fetch user record (parameterised query) ----------------------------
    with _db() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, role FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    # --- Verify password (constant-time) ------------------------------------
    # We intentionally do NOT short-circuit on a missing user; we still
    # call checkpw() against a dummy hash to keep timing consistent and
    # prevent user-enumeration via response time differences.
    _DUMMY_HASH = bcrypt.hashpw(b"dummy", bcrypt.gensalt()).decode()
    stored_hash = row["password_hash"] if row else _DUMMY_HASH
    password_matches = bcrypt.checkpw(
        password.encode("utf-8"),
        stored_hash.encode("utf-8"),
    )

    if not row or not password_matches:
        count = _record_failed_attempt(username)
        remaining = MAX_FAILED_ATTEMPTS - count
        logger.warning(
            "Failed login | username='%s' attempt=%d ip='%s'",
            username, count, request.remote_addr if request else "N/A",
        )
        msg = "Invalid username or password."
        if remaining <= 2 and remaining > 0:
            msg += f" {remaining} attempt(s) remaining before lockout."
        return {"success": False, "message": msg}

    # --- Success -----------------------------------------------------------
    _clear_failed_attempts(username)
    update_last_login(username)
    logger.info(
        "Successful login | username='%s' role='%s' ip='%s'",
        username, row["role"], request.remote_addr if request else "N/A",
    )
    return {
        "success": True,
        "message": "Authentication successful.",
        "user": {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
        },
    }


def update_last_login(username: str) -> None:
    """
    Record the current UTC timestamp as the user's last_login.

    Chain-of-custody note
    ----------------------
    Accurate login timestamps are a first-class forensic artefact. They let
    investigators establish a timeline of who was logged in when evidence was
    accessed, supporting both incident response and legal proceedings.
    Timestamps are stored in UTC to avoid ambiguity across time zones.
    """
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _db() as conn:
        conn.execute(
            "UPDATE users SET last_login = ? WHERE username = ?",
            (now_utc, username),
        )


# ---------------------------------------------------------------------------
# Role-based access control decorator
# ---------------------------------------------------------------------------

def role_required(*allowed_roles: str) -> Callable:
    """
    Flask endpoint decorator that enforces role-based access control.

    Usage
    -----
    @app.route("/admin/evidence")
    @role_required("admin")
    def admin_evidence():
        ...

    @app.route("/case/notes")
    @role_required("admin", "investigator")
    def case_notes():
        ...

    Chain-of-custody note
    ----------------------
    Least-privilege access is a cornerstone of evidence integrity. Limiting
    who can reach each endpoint ensures that casual viewers cannot accidentally
    (or intentionally) alter evidence metadata, and that only authorised
    investigators can perform case-modifying actions.

    Expects the Flask session or request context to expose `g.current_user`
    (a dict with 'username' and 'role') — set this in a before_request hook
    after calling authenticate_user().

    Returns 401 if unauthenticated, 403 if authenticated but insufficiently
    privileged, ensuring clients can distinguish the two states.
    """
    from flask import g  # imported here to keep the module usable without Flask

    def decorator(f: Callable) -> Callable:
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            # --- Authentication check ---------------------------------------
            current_user = getattr(g, "current_user", None)
            if not current_user:
                logger.warning(
                    "Unauthenticated access attempt | endpoint='%s' ip='%s'",
                    request.path, request.remote_addr,
                )
                return jsonify({"error": "Authentication required."}), 401

            # --- Authorisation check ----------------------------------------
            if current_user.get("role") not in allowed_roles:
                logger.warning(
                    "Authorisation denied | username='%s' role='%s' endpoint='%s' required=%s",
                    current_user.get("username"),
                    current_user.get("role"),
                    request.path,
                    allowed_roles,
                )
                return jsonify({
                    "error": (
                        f"Access denied. Required role(s): {', '.join(allowed_roles)}. "
                        f"Your role: {current_user.get('role')}."
                    )
                }), 403

            return f(*args, **kwargs)
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Module entry point — initialise DB when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    initialise_db()
    print("Database initialised. Creating sample users...")

    print(create_user("alice_admin",      "Adm!nSecure99",  "admin"))
    print(create_user("bob_investigator", "Invest!gate42",  "investigator"))
    print(create_user("carol_viewer",     "V!ewOnly2024",   "viewer"))

    print("\nAuthenticating alice_admin...")
    print(authenticate_user("alice_admin", "Adm!nSecure99"))

    print("\nTesting brute-force lockout (6 bad attempts)...")
    for i in range(6):
        result = authenticate_user("carol_viewer", "wrongpassword")
        print(f"  Attempt {i+1}: {result['message']}")