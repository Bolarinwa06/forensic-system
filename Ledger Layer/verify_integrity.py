"""
verify_integrity.py
-------------------
Verifies the integrity of the forensic_ledger by checking that each record's
previous_hash correctly matches the SHA-256 hash of the preceding row.

Any mismatch indicates tampering or corruption.

Dependencies:
    pip install psycopg2-binary

Project layout:
    Forensic-system/
    └── Ledger Layer/
        └── verify_integrity.py   ← this script
"""

import sys
import hashlib
import logging
from datetime import datetime, timezone

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from psycopg2 import OperationalError
except ImportError:
    print("[ERROR] psycopg2 is not installed.")
    print("        Run:  pip install psycopg2-binary")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("verify_integrity.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   "forensic_system",
    "user":     "postgres",
    "password": "your_password",      # ← replace with your postgres password
}

TABLE_NAME  = "forensic_ledger"
GENESIS_HASH = "GENESIS"

# Fields that were hashed in hash_generator.py — must match exactly
HASH_FIELDS = ("timestamp", "event", "user", "ip", "status", "label")

# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------

SQL_FETCH_ALL = """
    SELECT
        evidence_id,
        hash,
        timestamp,
        "user",
        ip,
        event,
        status,
        label,
        previous_hash,
        stored_at
    FROM forensic_ledger
    ORDER BY stored_at ASC;
"""

# ---------------------------------------------------------------------------
# Database connection
# ---------------------------------------------------------------------------

def get_connection(config: dict = DB_CONFIG) -> psycopg2.extensions.connection:
    """
    Open and return a psycopg2 connection.

    Args:
        config: Dict with host, port, dbname, user, password.

    Returns:
        An open psycopg2 connection.

    Raises:
        OperationalError: If the connection cannot be established.
    """
    log.info(
        "Connecting to PostgreSQL  →  host=%s  dbname=%s  user=%s",
        config["host"], config["dbname"], config["user"],
    )
    return psycopg2.connect(
        host     = config["host"],
        port     = config["port"],
        dbname   = config["dbname"],
        user     = config["user"],
        password = config["password"],
    )

# ---------------------------------------------------------------------------
# Fetch ledger rows
# ---------------------------------------------------------------------------

def fetch_all_rows(cursor) -> list[dict]:
    """
    Retrieve all rows from forensic_ledger ordered by insertion time.

    Args:
        cursor: An active psycopg2 RealDictCursor.

    Returns:
        List of row dicts ordered oldest → newest.
    """
    cursor.execute(SQL_FETCH_ALL)
    rows = cursor.fetchall()
    log.info("Fetched %d rows from '%s'.", len(rows), TABLE_NAME)
    return [dict(row) for row in rows]

# ---------------------------------------------------------------------------
# Hashing — must mirror hash_generator.py exactly
# ---------------------------------------------------------------------------

def compute_hash(row: dict) -> str:
    """
    Recompute the SHA-256 hash for a ledger row using the same
    fields and pipe-delimiter used in hash_generator.py.

    Args:
        row: A ledger row dict (from fetch_all_rows).

    Returns:
        64-character lowercase hex SHA-256 digest.
    """
    raw_string = "|".join(str(row.get(field, "")).strip() for field in HASH_FIELDS)
    return hashlib.sha256(raw_string.encode("utf-8")).hexdigest()

# ---------------------------------------------------------------------------
# Chain verification
# ---------------------------------------------------------------------------

def verify_chain(rows: list[dict]) -> bool:
    """
    Walk every row in chronological order and confirm that each record's
    previous_hash matches the actual hash of the row before it.

    Chain rule:
        rows[0].previous_hash  == "GENESIS"
        rows[i].previous_hash  == rows[i-1].hash      for i >= 1

    Args:
        rows: All ledger rows ordered oldest → newest.

    Returns:
        True  if the entire chain is intact.
        False if any link is broken (tampering detected).
    """
    if not rows:
        log.warning("Ledger is empty — nothing to verify.")
        print("\n  ⚠  Ledger is empty. No records to verify.\n")
        return False

    total  = len(rows)
    log.info("Verifying chain of %d records …", total)

    for idx, row in enumerate(rows):
        evidence_id     = row["evidence_id"]
        actual_previous = row["previous_hash"]

        # ── First row must anchor to GENESIS ─────────────────────────────
        if idx == 0:
            if actual_previous != GENESIS_HASH:
                _report_broken(
                    evidence_id = evidence_id,
                    idx         = idx,
                    expected    = GENESIS_HASH,
                    actual      = actual_previous,
                    reason      = "First record must have previous_hash = 'GENESIS'",
                )
                return False

        # ── All subsequent rows must link to the previous row's hash ─────
        else:
            expected_previous = compute_hash(rows[idx - 1])

            if actual_previous != expected_previous:
                _report_broken(
                    evidence_id = evidence_id,
                    idx         = idx,
                    expected    = expected_previous,
                    actual      = actual_previous,
                    reason      = "previous_hash does not match hash of preceding row",
                )
                return False

        # Progress indicator every 100 rows
        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            log.info("  Verified %d / %d records …", idx + 1, total)

    return True

# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def _report_broken(
    evidence_id: str,
    idx:         int,
    expected:    str,
    actual:      str,
    reason:      str,
) -> None:
    """Print and log a chain-break report."""
    print(f"\n{'=' * 64}")
    print(f"  ✗  CHAIN BROKEN at evidence_id: {evidence_id}")
    print(f"{'=' * 64}")
    print(f"  Row index       : {idx}")
    print(f"  Reason          : {reason}")
    print(f"  Expected hash   : {expected}")
    print(f"  Actual hash     : {actual}")
    print(f"{'=' * 64}\n")
    log.error(
        "CHAIN BROKEN at evidence_id=%s  reason=%s", evidence_id, reason
    )


def _report_valid(total: int) -> None:
    """Print and log a clean-chain confirmation."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n{'=' * 64}")
    print(f"  ✓  CHAIN VALID — No tampering detected.")
    print(f"{'=' * 64}")
    print(f"  Records verified : {total:,}")
    print(f"  Verified at      : {now}")
    print(f"  Table            : {TABLE_NAME}")
    print(f"  Database         : {DB_CONFIG['dbname']}")
    print(f"  Log file         : verify_integrity.log")
    print(f"{'=' * 64}\n")
    log.info("CHAIN VALID — %d records verified with no tampering.", total)

# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_verification(config: dict = DB_CONFIG) -> bool:
    """
    Connect to PostgreSQL, fetch all ledger rows, and run verify_chain().

    Args:
        config: Database connection parameters.

    Returns:
        True if the chain is valid, False if broken or empty.
    """
    connection = None
    cursor     = None

    try:
        connection = get_connection(config)
        cursor     = connection.cursor(cursor_factory=RealDictCursor)

        rows  = fetch_all_rows(cursor)
        valid = verify_chain(rows)

        if valid:
            _report_valid(len(rows))
        # broken case is already reported inside verify_chain()

        return valid

    except OperationalError as exc:
        log.error("Could not connect to PostgreSQL: %s", exc)
        log.error("Check DB_CONFIG credentials and that PostgreSQL is running.")
        sys.exit(1)

    except Exception as exc:                              # noqa: BLE001
        log.error("Unexpected error during verification: %s", exc)
        sys.exit(1)

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()
            log.info("Connection closed.")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\n{'=' * 64}")
    print("  FORENSIC LEDGER  —  INTEGRITY VERIFICATION")
    print(f"{'=' * 64}\n")

    is_valid = run_verification(DB_CONFIG)
    sys.exit(0 if is_valid else 1)