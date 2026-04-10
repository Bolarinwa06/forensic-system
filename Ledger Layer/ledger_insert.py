"""
ledger_insert.py
----------------
Loads hashed forensic evidence from 'hashed_logs.json' and inserts each
record into the PostgreSQL 'forensic_ledger' table.

Each record is chained to the previous one via previous_hash, starting
with "GENESIS" for the very first record.

Dependencies:
    pip install psycopg2-binary

Project layout:
    Forensic-system/
    ├── Aquisition Layer/
    │   └── hashed_logs.json   (or ai model/datasets/hashed_logs.json)
    └── Ledger Layer/
        └── ledger_insert.py   ← this script
"""

import json
import sys
import logging
from pathlib import Path

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from psycopg2 import OperationalError, DatabaseError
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
        logging.FileHandler("ledger_insert.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_FOLDER  = PROJECT_ROOT / "ai model" / "datasets"
INPUT_FILE   = str(DATA_FOLDER / "hashed_logs.json")

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   "forensic_system",
    "user":     "postgres",
    "password": "your_password",      # ← replace with your postgres password
}

TABLE_NAME    = "forensic_ledger"
GENESIS_HASH  = "GENESIS"             # sentinel value for the first record

# ---------------------------------------------------------------------------
# SQL statements
# ---------------------------------------------------------------------------

SQL_GET_LAST_HASH = """
    SELECT hash
    FROM   forensic_ledger
    ORDER  BY stored_at DESC
    LIMIT  1;
"""

SQL_INSERT_RECORD = """
    INSERT INTO forensic_ledger (
        evidence_id,
        hash,
        timestamp,
        "user",
        ip,
        event,
        status,
        label,
        previous_hash
    ) VALUES (
        %(evidence_id)s,
        %(hash)s,
        %(timestamp)s,
        %(user)s,
        %(ip)s,
        %(event)s,
        %(status)s,
        %(label)s,
        %(previous_hash)s
    );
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
    conn = psycopg2.connect(
        host     = config["host"],
        port     = config["port"],
        dbname   = config["dbname"],
        user     = config["user"],
        password = config["password"],
    )
    conn.autocommit = False          # explicit commits for data integrity
    return conn

# ---------------------------------------------------------------------------
# Load hashed logs
# ---------------------------------------------------------------------------

def load_hashed_logs(filepath: str = INPUT_FILE) -> list[dict]:
    """
    Read and parse hashed evidence records from a JSON file.

    Args:
        filepath: Path to hashed_logs.json.

    Returns:
        List of hashed evidence dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the JSON is not a list.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Hashed logs not found: '{filepath}'\n"
            "  → Run hash_generator.py first to generate hashed_logs.json."
        )

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError("hashed_logs.json must contain a JSON array at the top level.")

    log.info("Loaded %d records from '%s'.", len(data), filepath)
    return data

# ---------------------------------------------------------------------------
# Chain helpers
# ---------------------------------------------------------------------------

def get_last_hash(cursor) -> str:
    """
    Fetch the hash of the most recently stored record in forensic_ledger.

    Returns:
        The last hash string, or 'GENESIS' if the table is empty.

    Args:
        cursor: An active psycopg2 cursor.
    """
    cursor.execute(SQL_GET_LAST_HASH)
    row = cursor.fetchone()
    return row["hash"] if row else GENESIS_HASH


def build_row(record: dict, previous_hash: str) -> dict:
    """
    Flatten a hashed evidence record into a flat dict ready for SQL insertion.

    Args:
        record:        A single entry from hashed_logs.json.
        previous_hash: Hash of the preceding ledger row (or 'GENESIS').

    Returns:
        Flat dict matching the forensic_ledger column names.
    """
    data = record.get("data", {})
    return {
        "evidence_id":   record["evidence_id"],
        "hash":          record["hash"],
        "timestamp":     data.get("timestamp", ""),
        "user":          data.get("user", ""),
        "ip":            data.get("ip", ""),
        "event":         data.get("event", ""),
        "status":        data.get("status", ""),
        "label":         data.get("label", ""),
        "previous_hash": previous_hash,
    }

# ---------------------------------------------------------------------------
# Core insert function  (reusable by other scripts)
# ---------------------------------------------------------------------------

def insert_evidence(cursor, record: dict, previous_hash: str) -> str:
    """
    Insert a single evidence record into forensic_ledger.

    This function is intentionally kept stateless so it can be imported
    and reused by other scripts (e.g. blockchain_mock.py).

    Args:
        cursor:        An active psycopg2 cursor (within an open transaction).
        record:        A single hashed evidence dict from hashed_logs.json.
        previous_hash: Hash of the last row already in the ledger.

    Returns:
        The evidence_id of the inserted row.
    """
    row = build_row(record, previous_hash)
    cursor.execute(SQL_INSERT_RECORD, row)
    print(f"  Stored  →  {row['evidence_id']}")
    return row["evidence_id"]

# ---------------------------------------------------------------------------
# Batch insert orchestrator
# ---------------------------------------------------------------------------

def insert_all(records: list[dict], config: dict = DB_CONFIG) -> None:
    """
    Open a single database connection and insert every record from *records*,
    chaining each one to the previous hash.

    Args:
        records: List of hashed evidence dicts from load_hashed_logs().
        config:  Database connection parameters.
    """
    connection = None
    cursor     = None
    inserted   = 0
    failed     = 0

    try:
        connection = get_connection(config)
        cursor     = connection.cursor(cursor_factory=RealDictCursor)

        total         = len(records)
        previous_hash = get_last_hash(cursor)

        log.info(
            "Starting insertion of %d records. Chain starts at: %s",
            total,
            previous_hash,
        )
        print(f"\n  Chain origin  →  {previous_hash}\n")

        for idx, record in enumerate(records, start=1):
            try:
                insert_evidence(cursor, record, previous_hash)

                # Advance the chain: this record's hash becomes next record's previous
                previous_hash = record["hash"]
                inserted     += 1

            except (DatabaseError, KeyError) as exc:
                log.warning("Skipping record %d — %s", idx, exc)
                connection.rollback()
                failed += 1
                continue

        connection.commit()
        _print_summary(total, inserted, failed)

    except OperationalError as exc:
        log.error("Could not connect to PostgreSQL: %s", exc)
        log.error("Check DB_CONFIG credentials and that PostgreSQL is running.")
        sys.exit(1)

    except Exception as exc:                              # noqa: BLE001
        log.error("Unexpected error: %s", exc)
        if connection:
            connection.rollback()
        sys.exit(1)

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()
            log.info("Connection closed.")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _print_summary(total: int, inserted: int, failed: int) -> None:
    """Print a final insertion summary."""
    print(f"\n{'=' * 56}")
    print(f"  LEDGER INSERT SUMMARY")
    print(f"{'=' * 56}")
    print(f"  Total records   : {total:,}")
    print(f"  ✓ Inserted      : {inserted:,}")
    print(f"  ✗ Skipped       : {failed:,}")
    print(f"  Table           : {TABLE_NAME}")
    print(f"  Database        : {DB_CONFIG['dbname']}")
    print(f"  Log file        : ledger_insert.log")
    print(f"{'=' * 56}\n")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\n{'=' * 56}")
    print("  FORENSIC LEDGER  —  EVIDENCE INSERT")
    print(f"{'=' * 56}\n")

    # Step 1 — Load hashed logs
    print(f"Step 1 — Loading hashed logs from:\n  {INPUT_FILE}\n")
    try:
        hashed_logs = load_hashed_logs(INPUT_FILE)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        sys.exit(1)

    # Step 2 — Insert into ledger
    print(f"Step 2 — Inserting {len(hashed_logs):,} records into '{TABLE_NAME}' …\n")
    insert_all(hashed_logs, DB_CONFIG)