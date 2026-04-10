"""
analyze_logs.py
---------------
Analysis layer for the forensic system.

Reads all .log, .txt, and .json files from a target directory, extracts
forensic events (timestamps, IPs, usernames, errors, warnings, logins),
summarises activity, and exports findings to JSON and CSV.

Dependencies: standard library only (no pip installs required)

Project layout:
    Forensic-system/
    ├── Analysis Layer/
    │   └── analyze_logs.py     ← this script
    └── ai model/
        └── datasets/
            ├── raw_logs.csv
            ├── hashed_logs.json
            └── reports/
                ├── report.json
                └── report.csv
"""

import os
import re
import csv
import json
import sys
import logging
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("analyze_logs.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_FOLDER  = PROJECT_ROOT / "ai model" / "datasets"
REPORTS_DIR  = DATA_FOLDER / "reports"

# Default input: the datasets folder (contains raw_logs.csv, hashed_logs.json)
DEFAULT_INPUT_DIR = str(DATA_FOLDER)

SUPPORTED_EXTENSIONS = {".log", ".txt", ".json"}

REPORT_JSON = str(REPORTS_DIR / "report.json")
REPORT_CSV  = str(REPORTS_DIR / "report.csv")

# ---------------------------------------------------------------------------
# Regex patterns for event extraction
# ---------------------------------------------------------------------------

PATTERNS = {
    # ISO-style timestamps: 2024-06-01 00:03:17  or  2024-06-01T00:03:17
    "timestamp": re.compile(
        r"\b(\d{4}-\d{2}-\d{2}[T ]?\d{2}:\d{2}:\d{2})\b"
    ),
    # IPv4 addresses
    "ip": re.compile(
        r"\b((?:\d{1,3}\.){3}\d{1,3})\b"
    ),
    # Usernames — key:value patterns common in structured logs
    "username": re.compile(
        r'(?:user[name]?\s*[=:"\s]+)([A-Za-z0-9_\-\.@]+)',
        re.IGNORECASE,
    ),
    # Severity keywords
    "error":   re.compile(r"\b(error|exception|critical|fatal)\b",   re.IGNORECASE),
    "warning": re.compile(r"\b(warning|warn|caution)\b",             re.IGNORECASE),
    "login":   re.compile(r"\b(login|log_in|signin|sign_in|logon)\b", re.IGNORECASE),
    "failure": re.compile(r"\b(fail(?:ure|ed)?|denied|rejected|unauthorized)\b", re.IGNORECASE),
    "success": re.compile(r"\b(success(?:ful)?|accepted|granted|authorized)\b",  re.IGNORECASE),
}

# ---------------------------------------------------------------------------
# 1.  Load logs
# ---------------------------------------------------------------------------

def load_logs(directory: str = DEFAULT_INPUT_DIR) -> list[dict]:
    """
    Recursively walk *directory* and read every .log, .txt, and .json file.

    Each returned item describes one physical file and contains:
        path      — absolute path string
        extension — lower-case file extension
        lines     — list of raw text lines (JSON files are pretty-printed)

    Args:
        directory: Root folder to scan.

    Returns:
        List of file-descriptor dicts.

    Raises:
        FileNotFoundError: If *directory* does not exist.
    """
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: '{directory}'")

    loaded = []

    for filepath in sorted(root.rglob("*")):
        if filepath.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if not filepath.is_file():
            continue

        try:
            if filepath.suffix.lower() == ".json":
                with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
                    data = json.load(fh)
                # Flatten JSON to one line per entry for uniform processing
                if isinstance(data, list):
                    lines = [json.dumps(item) for item in data]
                else:
                    lines = [json.dumps(data)]
            else:
                with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
                    lines = fh.readlines()

            loaded.append({
                "path":      str(filepath),
                "extension": filepath.suffix.lower(),
                "lines":     lines,
            })
            log.info("Loaded  %-12s  %d lines  →  %s",
                     filepath.suffix.lower(), len(lines), filepath.name)

        except json.JSONDecodeError as exc:
            log.warning("Skipping malformed JSON '%s': %s", filepath.name, exc)
        except OSError as exc:
            log.warning("Could not read '%s': %s", filepath.name, exc)

    log.info("Total files loaded: %d", len(loaded))
    return loaded


# ---------------------------------------------------------------------------
# 2.  Extract events
# ---------------------------------------------------------------------------

def _parse_line(line: str, source_file: str, line_number: int) -> dict | None:
    """
    Attempt to extract forensic fields from a single log line.

    Returns None (and does not raise) if the line is empty or unparseable.

    Args:
        line:        Raw text of the line.
        source_file: Filename the line came from (for provenance).
        line_number: 1-based line index within the file.

    Returns:
        Event dict or None.
    """
    line = line.strip()
    if not line:
        return None

    try:
        # ── Timestamps ────────────────────────────────────────────────────
        ts_matches = PATTERNS["timestamp"].findall(line)
        timestamp  = ts_matches[0] if ts_matches else None

        # ── IP addresses ──────────────────────────────────────────────────
        ip_matches = PATTERNS["ip"].findall(line)
        ips        = list(dict.fromkeys(ip_matches))   # deduplicate, keep order

        # ── Username ──────────────────────────────────────────────────────
        user_match = PATTERNS["username"].search(line)
        username   = user_match.group(1) if user_match else None

        # ── Severity / event type ─────────────────────────────────────────
        event_types = []
        for label in ("error", "warning", "login", "failure", "success"):
            if PATTERNS[label].search(line):
                event_types.append(label)

        # ── JSON fields (structured logs) ─────────────────────────────────
        json_fields = {}
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                # Pull well-known forensic fields if present
                for key in ("evidence_id", "hash", "label", "status", "event"):
                    if key in parsed:
                        json_fields[key] = str(parsed[key])
                if not timestamp and "timestamp" in parsed:
                    timestamp = parsed["timestamp"]
                if not username and "user" in parsed:
                    username = parsed["user"]
                if not ips:
                    ip_val = parsed.get("ip") or parsed.get("data", {}).get("ip")
                    if ip_val:
                        ips = [ip_val]
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass   # plain-text line — that is fine

        return {
            "source_file": Path(source_file).name,
            "line_number": line_number,
            "raw":         line[:200],        # cap at 200 chars for storage
            "timestamp":   timestamp,
            "ips":         ips,
            "username":    username,
            "event_types": event_types,
            **json_fields,
        }

    except Exception as exc:                  # noqa: BLE001 — never crash on bad input
        log.debug("Malformed line %d in '%s': %s", line_number, source_file, exc)
        return None


def extract_events(file_descriptors: list[dict]) -> list[dict]:
    """
    Parse every line in every loaded file and return a flat list of events.

    Malformed or empty lines are silently skipped.

    Args:
        file_descriptors: Output of load_logs().

    Returns:
        List of event dicts.
    """
    events = []
    for fd in file_descriptors:
        for idx, line in enumerate(fd["lines"], start=1):
            event = _parse_line(line, fd["path"], idx)
            if event:
                events.append(event)

    log.info("Extracted %d events from %d files.", len(events), len(file_descriptors))
    return events


# ---------------------------------------------------------------------------
# 3.  Summarise activity
# ---------------------------------------------------------------------------

def summarize_activity(events: list[dict]) -> dict:
    """
    Aggregate extracted events into a forensic activity summary.

    Counts produced:
        total_events      — all parsed lines
        by_event_type     — breakdown by error / warning / login / etc.
        top_ips           — 10 most frequent IP addresses
        top_users         — 10 most active usernames
        top_sources       — files with most activity
        by_label          — distribution of forensic labels (if present)
        by_status         — success vs failure counts (if present)
        timeline          — event counts bucketed by date (YYYY-MM-DD)
        malformed_lines   — lines that yielded no parseable fields

    Args:
        events: Output of extract_events().

    Returns:
        Summary dict.
    """
    type_counter   = Counter()
    ip_counter     = Counter()
    user_counter   = Counter()
    source_counter = Counter()
    label_counter  = Counter()
    status_counter = Counter()
    timeline       = Counter()

    for ev in events:
        # Event types
        for et in ev.get("event_types", []):
            type_counter[et] += 1

        # IPs
        for ip in ev.get("ips", []):
            ip_counter[ip] += 1

        # Users
        if ev.get("username"):
            user_counter[ev["username"]] += 1

        # Source files
        source_counter[ev["source_file"]] += 1

        # Forensic labels / statuses (structured logs)
        if ev.get("label"):
            label_counter[ev["label"]] += 1
        if ev.get("status"):
            status_counter[ev["status"]] += 1

        # Timeline
        if ev.get("timestamp"):
            date = ev["timestamp"][:10]      # YYYY-MM-DD
            timeline[date] += 1

    summary = {
        "total_events":    len(events),
        "by_event_type":   dict(type_counter.most_common()),
        "top_ips":         dict(ip_counter.most_common(10)),
        "top_users":       dict(user_counter.most_common(10)),
        "top_sources":     dict(source_counter.most_common(10)),
        "by_label":        dict(label_counter.most_common()),
        "by_status":       dict(status_counter.most_common()),
        "timeline":        dict(sorted(timeline.items())),
        "generated_at":    datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    log.info("Activity summary generated  —  %d total events.", len(events))
    return summary


# ---------------------------------------------------------------------------
# 4.  Export report
# ---------------------------------------------------------------------------

def export_report(
    events:   list[dict],
    summary:  dict,
    json_path: str = REPORT_JSON,
    csv_path:  str = REPORT_CSV,
) -> None:
    """
    Write forensic findings to a JSON report and a flat CSV file.

    JSON report structure:
        {
            "summary": { … },
            "events":  [ … ]
        }

    CSV columns:
        source_file, line_number, timestamp, username, ips,
        event_types, label, status, raw

    Args:
        events:    All extracted events.
        summary:   Output of summarize_activity().
        json_path: Destination for the JSON report.
        csv_path:  Destination for the CSV report.
    """
    # ── Ensure output directory exists ────────────────────────────────────
    for path in (json_path, csv_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    # ── JSON ──────────────────────────────────────────────────────────────
    report = {"summary": summary, "events": events}
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=4, ensure_ascii=False, default=str)
    log.info("JSON report saved  →  %s", json_path)

    # ── CSV ───────────────────────────────────────────────────────────────
    csv_fields = [
        "source_file", "line_number", "timestamp", "username",
        "ips", "event_types", "label", "status", "raw",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for ev in events:
            row = dict(ev)
            # Flatten lists to pipe-delimited strings for CSV
            row["ips"]         = "|".join(ev.get("ips", []))
            row["event_types"] = "|".join(ev.get("event_types", []))
            writer.writerow(row)

    log.info("CSV  report saved  →  %s", csv_path)


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------

def print_report(summary: dict) -> None:
    """
    Print a human-readable forensic activity report to stdout.

    Args:
        summary: Output of summarize_activity().
    """
    div  = "=" * 64
    thin = "─" * 64

    print(f"\n{div}")
    print("  FORENSIC ANALYSIS REPORT")
    print(f"  Generated : {summary['generated_at']}")
    print(div)

    print(f"\n  Total events parsed   :  {summary['total_events']:,}")

    # ── Event types ───────────────────────────────────────────────────────
    if summary["by_event_type"]:
        print(f"\n{thin}")
        print("  Event Type Breakdown")
        print(thin)
        for etype, count in summary["by_event_type"].items():
            bar = "█" * min(count // max(summary["by_event_type"].values(), 1) * 20, 20)
            print(f"    {etype:<12}  {count:>6,}   {bar}")

    # ── Top IPs ───────────────────────────────────────────────────────────
    if summary["top_ips"]:
        print(f"\n{thin}")
        print("  Top 10 IP Addresses")
        print(thin)
        for ip, count in summary["top_ips"].items():
            print(f"    {ip:<20}  {count:>6,} occurrences")

    # ── Top users ─────────────────────────────────────────────────────────
    if summary["top_users"]:
        print(f"\n{thin}")
        print("  Top 10 Usernames")
        print(thin)
        for user, count in summary["top_users"].items():
            print(f"    {user:<20}  {count:>6,} occurrences")

    # ── Forensic labels ───────────────────────────────────────────────────
    if summary["by_label"]:
        print(f"\n{thin}")
        print("  Forensic Label Distribution")
        print(thin)
        for label, count in summary["by_label"].items():
            print(f"    {label:<36}  {count:>6,}")

    # ── Status breakdown ──────────────────────────────────────────────────
    if summary["by_status"]:
        print(f"\n{thin}")
        print("  Status Breakdown")
        print(thin)
        for status, count in summary["by_status"].items():
            print(f"    {status:<20}  {count:>6,}")

    # ── Timeline ──────────────────────────────────────────────────────────
    if summary["timeline"]:
        print(f"\n{thin}")
        print("  Activity Timeline  (events per day)")
        print(thin)
        max_count = max(summary["timeline"].values(), default=1)
        for date, count in list(summary["timeline"].items())[:20]:
            bar = "█" * int(count / max_count * 30)
            print(f"    {date}   {count:>6,}   {bar}")
        if len(summary["timeline"]) > 20:
            print(f"    … and {len(summary['timeline']) - 20} more days")

    # ── Top source files ──────────────────────────────────────────────────
    if summary["top_sources"]:
        print(f"\n{thin}")
        print("  Most Active Source Files")
        print(thin)
        for src, count in summary["top_sources"].items():
            print(f"    {src:<40}  {count:>6,} events")

    print(f"\n{div}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_analysis(input_dir: str = DEFAULT_INPUT_DIR) -> dict:
    """
    Full analysis pipeline:
        load_logs → extract_events → summarize_activity → export_report

    Args:
        input_dir: Directory containing log files to analyse.

    Returns:
        The activity summary dict.
    """
    print(f"\n{'=' * 64}")
    print("  FORENSIC ANALYSIS LAYER")
    print(f"{'=' * 64}\n")

    # Step 1 — Load
    print(f"Step 1 — Loading log files from:\n  {input_dir}\n")
    file_descriptors = load_logs(input_dir)
    if not file_descriptors:
        log.warning("No supported log files found in '%s'.", input_dir)
        print("  ⚠  No .log / .txt / .json files found. Exiting.\n")
        sys.exit(0)

    # Step 2 — Extract
    print(f"\nStep 2 — Extracting events …")
    events = extract_events(file_descriptors)

    # Step 3 — Summarise
    print(f"\nStep 3 — Summarising activity …")
    summary = summarize_activity(events)

    # Step 4 — Export
    print(f"\nStep 4 — Exporting reports to:\n  {REPORT_JSON}\n  {REPORT_CSV}\n")
    export_report(events, summary, REPORT_JSON, REPORT_CSV)

    # Step 5 — Console report
    print_report(summary)

    return summary


if __name__ == "__main__":
    # Allow an optional CLI argument to override the input directory:
    #   python analyze_logs.py "C:\path\to\logs"
    input_directory = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT_DIR

    try:
        run_analysis(input_directory)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        sys.exit(1)