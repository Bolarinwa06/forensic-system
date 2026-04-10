"""
hash_generator.py
-----------------
Imports collected evidence logs from collect_logs.py, generates a SHA-256
hash for each log entry, and saves all hashed records to 'hashed_logs.json'
inside the ai model/datasets/ folder.

Project layout:
    Forensic-system/
    ├── Aquisition Layer/
    │   ├── collect_logs.py
    │   └── hash_generator.py   ← this script
    └── ai model/
        └── datasets/
            ├── raw_logs.csv
            └── hashed_logs.json
"""

import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Path bootstrap — make sure collect_logs.py is importable
# ---------------------------------------------------------------------------

SCRIPT_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_FOLDER  = PROJECT_ROOT / "ai model" / "datasets"
OUTPUT_FILE  = str(DATA_FOLDER / "hashed_logs.json")

# Add this script's folder to sys.path so collect_logs can be imported
# regardless of where Python is invoked from.
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from collect_logs import collect_logs          # noqa: E402  (import after path fix)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

HASH_FIELDS = ("timestamp", "event", "user", "ip", "status", "label")


def build_hash_input(log: dict) -> str:
    """
    Concatenate the relevant fields into a single canonical string that will
    be fed into SHA-256.

    Fields are joined with '|' so that adjacent values cannot bleed into each
    other (e.g. user='a', ip='b' vs user='a|b', ip='').

    Args:
        log: A single evidence dict from collect_logs().

    Returns:
        A pipe-delimited string of the hashed fields.
    """
    return "|".join(str(log.get(field, "")).strip() for field in HASH_FIELDS)


def generate_sha256(raw_string: str) -> str:
    """
    Return the hex-encoded SHA-256 digest of *raw_string* (UTF-8 encoded).

    Args:
        raw_string: The canonical string to hash.

    Returns:
        64-character lowercase hex digest.
    """
    return hashlib.sha256(raw_string.encode("utf-8")).hexdigest()


def hash_log(log: dict) -> dict:
    """
    Wrap a single evidence log with its SHA-256 hash.

    Args:
        log: Evidence dict produced by collect_logs().

    Returns:
        Dict with keys:
            evidence_id  – carried over from the original log
            hash         – SHA-256 hex digest of the core fields
            hash_input   – the exact string that was hashed (for auditability)
            hashed_at    – UTC timestamp of when the hash was created
            data         – the full original evidence dict
    """
    raw_string = build_hash_input(log)
    return {
        "evidence_id": log["evidence_id"],
        "hash":        generate_sha256(raw_string),
        "hash_input":  raw_string,
        "hashed_at":   datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "data":        log,
    }


def hash_all_logs(logs: list[dict]) -> list[dict]:
    """
    Apply hash_log() to every entry in *logs*.

    Args:
        logs: List of evidence dicts from collect_logs().

    Returns:
        List of hashed evidence dicts.
    """
    return [hash_log(log) for log in logs]


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_to_json(hashed_logs: list[dict], filepath: str = OUTPUT_FILE) -> None:
    """
    Serialise *hashed_logs* to a pretty-printed JSON file.

    Args:
        hashed_logs: List of hashed evidence dicts.
        filepath:    Destination path (default: OUTPUT_FILE).

    Raises:
        OSError: If the directory cannot be created or the file cannot be written.
    """
    destination = Path(filepath)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with open(destination, "w", encoding="utf-8") as fh:
        json.dump(hashed_logs, fh, indent=4, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_sample(hashed_logs: list[dict], n: int = 3) -> None:
    """
    Pretty-print *n* hashed records and a summary to stdout.

    Args:
        hashed_logs: Full list of hashed evidence dicts.
        n:           Number of sample records to display.
    """
    total = len(hashed_logs)

    print(f"\n{'=' * 64}")
    print(f"  HASH GENERATOR  —  {total:,} records hashed")
    print(f"{'=' * 64}")
    print(f"\n  Sample ({min(n, total)} of {total:,} records):\n")

    for record in hashed_logs[:n]:
        print(json.dumps(record, indent=4))
        print()

    # Verify every hash is unique (collision check)
    unique_hashes = len({r["hash"] for r in hashed_logs})
    collision_note = (
        "✓ All hashes are unique"
        if unique_hashes == total
        else f"⚠ {total - unique_hashes} duplicate hash(es) detected"
    )

    print(f"{'─' * 64}")
    print(f"  Total records   : {total:,}")
    print(f"  Unique hashes   : {unique_hashes:,}  —  {collision_note}")
    print(f"  Algorithm       : SHA-256")
    print(f"  Hashed fields   : {' | '.join(HASH_FIELDS)}")
    print(f"  Output file     : {OUTPUT_FILE}")
    print(f"{'=' * 64}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Collect raw evidence logs
    print("Step 1 — Collecting logs from collect_logs.py …")
    logs = collect_logs()
    print(f"         {len(logs):,} evidence records loaded.\n")

    # 2. Hash every log
    print("Step 2 — Generating SHA-256 hashes …")
    hashed_logs = hash_all_logs(logs)
    print(f"         {len(hashed_logs):,} records hashed.\n")

    # 3. Save to JSON
    print(f"Step 3 — Saving to '{OUTPUT_FILE}' …")
    save_to_json(hashed_logs, OUTPUT_FILE)
    print(f"         Saved successfully.\n")

    # 4. Print sample + summary
    print_sample(hashed_logs, n=3)