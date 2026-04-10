"""
collect_logs.py
---------------
Reads raw cybersecurity logs from 'raw_logs.csv', converts each row into a
structured JSON-style evidence object, and returns the full collection as a
Python list.
"""

import csv
import json
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Project layout:
#
#   Forensic-system/
#   ├── Aquisition Layer/   ← this script lives here
#   └── ai model/
#       └── datasets/
#           └── raw_logs.csv
#
SCRIPT_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_FOLDER  = PROJECT_ROOT / "AI Model" / "Dataset"
INPUT_FILE   = str(DATA_FOLDER / "raw_logs.csv")

REQUIRED_FIELDS = {"timestamp", "event", "user", "ip", "status", "label"}


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def read_csv(filepath: str) -> list[dict]:
    """
    Read a CSV file and return its rows as a list of raw dicts.

    Args:
        filepath: Path to the CSV file.

    Returns:
        List of row dicts with string values.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError:        If required columns are missing.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: '{filepath}'")

    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)

        # Validate columns before reading all rows
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        return list(reader)


def build_evidence(row: dict) -> dict:
    """
    Convert a single CSV row into a structured evidence object.

    Args:
        row: A raw dict from csv.DictReader.

    Returns:
        Evidence dict with an auto-generated UUID and all log fields.
    """
    return {
        "evidence_id": str(uuid.uuid4()),
        "timestamp":   row["timestamp"].strip(),
        "event":       row["event"].strip(),
        "user":        row["user"].strip(),
        "ip":          row["ip"].strip(),
        "status":      row["status"].strip(),
        "label":       row["label"].strip(),
    }


def collect_logs(filepath: str = INPUT_FILE) -> list[dict]:
    """
    Read *filepath*, convert every row to an evidence object, and return the
    full list.

    Args:
        filepath: Path to the source CSV (default: INPUT_FILE).

    Returns:
        List of evidence dicts ready for downstream processing.
    """
    raw_rows = read_csv(filepath)
    return [build_evidence(row) for row in raw_rows]


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_sample(logs: list[dict], n: int = 5) -> None:
    """
    Pretty-print the first *n* evidence objects and a summary footer.

    Args:
        logs: Full list of evidence dicts.
        n:    Number of sample entries to display.
    """
    from collections import Counter

    label_counts = Counter(entry["label"] for entry in logs)

    print(f"\n{'=' * 56}")
    print(f"  EVIDENCE COLLECTION  —  {len(logs):,} records loaded")
    print(f"{'=' * 56}")

    print(f"\n  Sample ({min(n, len(logs))} of {len(logs):,} records):\n")
    for entry in logs[:n]:
        print(json.dumps(entry, indent=4))
        print()

    print(f"{'─' * 56}")
    print("  Label breakdown:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        bar = "█" * (count // 10)
        pct = count / len(logs) * 100
        print(f"    {label:<36} {count:>4}  ({pct:5.1f}%)  {bar}")
    print(f"{'=' * 56}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Reading logs from:\n  {INPUT_FILE}\n")

    logs = collect_logs(INPUT_FILE)
    print_sample(logs, n=5)

    print(f"  collect_logs() returned {len(logs):,} evidence objects.\n")