"""
detect_anomalies.py
-------------------
Rule-based anomaly detection engine for the forensic analysis layer.

Detection rules:
    1. Brute-force     — >10 failed logins from the same IP within 5 minutes
    2. Geo-anomaly     — access from a country outside the trusted whitelist
    3. Large transfer  — file transfer events exceeding FILE_SIZE_THRESHOLD bytes
    4. After-hours     — any login or access event outside business hours

Input : JSON or CSV log files (hashed_logs.json / raw_logs.csv)
Output: anomalies.json  (saved to ai model/datasets/reports/)

Dependencies: standard library only.

Project layout:
    Forensic-system/
    ├── Analysis Layer/
    │   └── detect_anomalies.py     ← this script
    └── ai model/
        └── datasets/
            ├── raw_logs.csv
            ├── hashed_logs.json
            └── reports/
                └── anomalies.json
"""

import os
import csv
import json
import sys
import re
import logging
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("detect_anomalies.log", encoding="utf-8"),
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
OUTPUT_FILE  = str(REPORTS_DIR / "anomalies.json")

# Input files (script tries JSON first, then CSV)
JSON_INPUT = str(DATA_FOLDER / "hashed_logs.json")
CSV_INPUT  = str(DATA_FOLDER / "raw_logs.csv")

# ── Rule thresholds ────────────────────────────────────────────────────────

# Rule 1: Brute-force
BRUTE_FORCE_THRESHOLD = 10          # failed logins
BRUTE_FORCE_WINDOW    = 5 * 60      # seconds (5 minutes)

# Rule 3: Large file transfer (bytes)
FILE_SIZE_THRESHOLD = 10_000_000    # 10 MB

# Rule 4: Business hours (24-h clock, inclusive)
BUSINESS_HOURS_START = 8            # 08:00
BUSINESS_HOURS_END   = 18           # 18:00
BUSINESS_DAYS        = {0, 1, 2, 3, 4}   # Mon=0 … Fri=4

# ── Trusted countries whitelist ────────────────────────────────────────────
# IPs whose first octet maps to a known-trusted country range.
# For a mock system we use a static country-name list; real deployments
# would integrate a GeoIP database.

TRUSTED_COUNTRIES = {
    "Nigeria", "United States", "United Kingdom", "Canada",
    "Germany", "France", "Netherlands", "Australia", "India",
}

# Static IP-prefix → country mapping (illustrative subset)
# Extend this dict as needed for your environment.
IP_COUNTRY_MAP: dict[str, str] = {
    # Trusted
    "192.168": "Nigeria",
    "10.0":    "Nigeria",
    "172.16":  "United States",
    "172.17":  "United States",
    # Suspicious / untrusted
    "45.33":   "Russia",
    "185.220": "Romania",
    "198.51":  "China",
    "203.0":   "North Korea",
    "91.108":  "Iran",
    "77.88":   "Belarus",
    "5.188":   "Ukraine",
    "109.70":  "Tor Exit Node",
    "193.32":  "Bulgaria",
    "31.220":  "Moldova",
    "162.247": "Tor Exit Node",
    "171.25":  "Tor Exit Node",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TIMESTAMP_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S UTC",
    "%Y-%m-%dT%H:%M:%SZ",
]


def parse_timestamp(raw: str) -> datetime | None:
    """
    Try multiple timestamp formats and return a naive datetime, or None.

    Args:
        raw: Raw timestamp string from a log entry.

    Returns:
        datetime object (naive, stripped of timezone) or None if unparseable.
    """
    if not raw:
        return None
    raw = raw.strip().rstrip(" UTC").rstrip("Z")
    for fmt in TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def get_country(ip: str) -> str:
    """
    Look up the country for an IP address using the static prefix map.

    Args:
        ip: IPv4 address string.

    Returns:
        Country name string, or 'Unknown' if not in the map.
    """
    if not ip:
        return "Unknown"
    for prefix, country in IP_COUNTRY_MAP.items():
        if ip.startswith(prefix):
            return country
    return "Unknown"


def make_anomaly(
    rule:        str,
    severity:    str,
    evidence_id: str,
    timestamp:   str,
    ip:          str,
    user:        str,
    detail:      str,
    raw:         dict,
) -> dict:
    """
    Build a standardised anomaly record.

    Args:
        rule:        Short rule identifier (e.g. 'brute_force').
        severity:    'HIGH', 'MEDIUM', or 'LOW'.
        evidence_id: ID of the triggering log entry.
        timestamp:   ISO timestamp string.
        ip:          IP address involved.
        user:        Username involved.
        detail:      Human-readable description of the anomaly.
        raw:         The original log entry dict.

    Returns:
        Anomaly dict.
    """
    return {
        "rule":          rule,
        "severity":      severity,
        "evidence_id":   evidence_id,
        "timestamp":     timestamp,
        "ip":            ip,
        "user":          user,
        "detail":        detail,
        "detected_at":   datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "raw":           raw,
    }


# ---------------------------------------------------------------------------
# 1.  Load logs
# ---------------------------------------------------------------------------

def _load_json(filepath: str) -> list[dict]:
    """Load and flatten a hashed_logs.json file into a list of flat event dicts."""
    with open(filepath, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    records = []
    for item in data:
        # hashed_logs.json nests the original fields under "data"
        flat = {
            "evidence_id": item.get("evidence_id", ""),
            "hash":        item.get("hash", ""),
            "timestamp":   item.get("data", {}).get("timestamp", ""),
            "event":       item.get("data", {}).get("event", ""),
            "user":        item.get("data", {}).get("user", ""),
            "ip":          item.get("data", {}).get("ip", ""),
            "status":      item.get("data", {}).get("status", ""),
            "label":       item.get("data", {}).get("label", ""),
            "bytes":       item.get("data", {}).get("bytes", 0),
        }
        records.append(flat)
    return records


def _load_csv(filepath: str) -> list[dict]:
    """Load a raw_logs.csv file into a list of flat event dicts."""
    records = []
    with open(filepath, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row.setdefault("evidence_id", "")
            row.setdefault("bytes", 0)
            records.append(dict(row))
    return records


def load_logs(
    json_path: str = JSON_INPUT,
    csv_path:  str = CSV_INPUT,
) -> list[dict]:
    """
    Load structured forensic log events from JSON or CSV.

    Tries JSON first; falls back to CSV if JSON is absent or malformed.

    Args:
        json_path: Path to hashed_logs.json.
        csv_path:  Path to raw_logs.csv (fallback).

    Returns:
        List of flat event dicts.

    Raises:
        FileNotFoundError: If neither file exists.
    """
    if Path(json_path).exists():
        try:
            records = _load_json(json_path)
            log.info("Loaded %d records from JSON  →  %s", len(records), json_path)
            return records
        except (json.JSONDecodeError, KeyError) as exc:
            log.warning("JSON load failed (%s) — falling back to CSV.", exc)

    if Path(csv_path).exists():
        records = _load_csv(csv_path)
        log.info("Loaded %d records from CSV  →  %s", len(records), csv_path)
        return records

    raise FileNotFoundError(
        f"No input file found.\n"
        f"  Tried JSON : {json_path}\n"
        f"  Tried CSV  : {csv_path}\n"
        f"  → Run hash_generator.py or generate_fake_logs.py first."
    )


# ---------------------------------------------------------------------------
# 2.  Detection rules
# ---------------------------------------------------------------------------

def rule_brute_force(events: list[dict]) -> list[dict]:
    """
    Rule 1 — Brute-force detection.

    Flag any IP that accumulates more than BRUTE_FORCE_THRESHOLD failed
    login attempts within a rolling BRUTE_FORCE_WINDOW-second window.

    Args:
        events: Flat list of log event dicts.

    Returns:
        List of anomaly dicts.
    """
    anomalies = []

    # Group failed-login timestamps by IP
    ip_failures: dict[str, list[tuple[datetime, dict]]] = defaultdict(list)

    for ev in events:
        status = str(ev.get("status", "")).lower()
        label  = str(ev.get("label", "")).lower()
        is_failure = (
            status == "failure"
            or "fail" in label
            or "brute" in label
        )
        if not is_failure:
            continue

        ts = parse_timestamp(str(ev.get("timestamp", "")))
        if ts is None:
            continue

        ip = str(ev.get("ip", "")).strip()
        if ip:
            ip_failures[ip].append((ts, ev))

    # Sliding-window check per IP
    for ip, entries in ip_failures.items():
        entries.sort(key=lambda x: x[0])   # sort by time ascending

        for i, (ts_i, ev_i) in enumerate(entries):
            window_end   = ts_i + timedelta(seconds=BRUTE_FORCE_WINDOW)
            window_events = [
                e for ts_j, e in entries[i:]
                if ts_j <= window_end
            ]

            if len(window_events) > BRUTE_FORCE_THRESHOLD:
                anomalies.append(make_anomaly(
                    rule        = "brute_force",
                    severity    = "HIGH",
                    evidence_id = ev_i.get("evidence_id", ""),
                    timestamp   = ev_i.get("timestamp", ""),
                    ip          = ip,
                    user        = ev_i.get("user", ""),
                    detail      = (
                        f"{len(window_events)} failed logins from {ip} "
                        f"within {BRUTE_FORCE_WINDOW // 60} minutes "
                        f"(threshold: {BRUTE_FORCE_THRESHOLD})"
                    ),
                    raw         = ev_i,
                ))
                break   # one anomaly per IP burst is enough

    log.info("Rule 1 [brute_force]   → %d anomalies", len(anomalies))
    return anomalies


def rule_geo_anomaly(events: list[dict]) -> list[dict]:
    """
    Rule 2 — Geographic anomaly detection.

    Flag any event whose source IP resolves to a country outside
    TRUSTED_COUNTRIES.

    Args:
        events: Flat list of log event dicts.

    Returns:
        List of anomaly dicts.
    """
    anomalies = []
    seen_ips: set[str] = set()   # report each untrusted IP once

    for ev in events:
        ip      = str(ev.get("ip", "")).strip()
        country = get_country(ip)

        if not ip or ip in seen_ips:
            continue

        if country not in TRUSTED_COUNTRIES:
            seen_ips.add(ip)
            anomalies.append(make_anomaly(
                rule        = "geo_anomaly",
                severity    = "MEDIUM",
                evidence_id = ev.get("evidence_id", ""),
                timestamp   = ev.get("timestamp", ""),
                ip          = ip,
                user        = ev.get("user", ""),
                detail      = (
                    f"Access from untrusted country/region: '{country}' "
                    f"(IP: {ip})"
                ),
                raw         = ev,
            ))

    log.info("Rule 2 [geo_anomaly]   → %d anomalies", len(anomalies))
    return anomalies


def rule_large_transfer(events: list[dict]) -> list[dict]:
    """
    Rule 3 — Large file transfer detection.

    Flag any event whose 'bytes' field exceeds FILE_SIZE_THRESHOLD.

    Args:
        events: Flat list of log event dicts.

    Returns:
        List of anomaly dicts.
    """
    anomalies = []

    for ev in events:
        try:
            size = int(ev.get("bytes", 0) or 0)
        except (ValueError, TypeError):
            continue

        if size > FILE_SIZE_THRESHOLD:
            anomalies.append(make_anomaly(
                rule        = "large_transfer",
                severity    = "MEDIUM",
                evidence_id = ev.get("evidence_id", ""),
                timestamp   = ev.get("timestamp", ""),
                ip          = ev.get("ip", ""),
                user        = ev.get("user", ""),
                detail      = (
                    f"File transfer of {size:,} bytes exceeds threshold "
                    f"({FILE_SIZE_THRESHOLD:,} bytes)"
                ),
                raw         = ev,
            ))

    log.info("Rule 3 [large_transfer]→ %d anomalies", len(anomalies))
    return anomalies


def rule_after_hours(events: list[dict]) -> list[dict]:
    """
    Rule 4 — After-hours access detection.

    Flag any login or file-access event that occurs outside business hours
    (Mon–Fri, 08:00–18:00) or on weekends.

    Args:
        events: Flat list of log event dicts.

    Returns:
        List of anomaly dicts.
    """
    anomalies = []

    login_keywords  = {"login", "login_attempt", "signin", "logon", "auth"}
    access_keywords = {"file_modified", "file_access", "read", "write", "upload"}

    for ev in events:
        event_str = str(ev.get("event", "")).lower()
        label_str = str(ev.get("label", "")).lower()

        is_relevant = (
            any(kw in event_str for kw in login_keywords | access_keywords)
            or any(kw in label_str for kw in {"login", "access", "unusual_time"})
        )
        if not is_relevant:
            continue

        ts = parse_timestamp(str(ev.get("timestamp", "")))
        if ts is None:
            continue

        is_weekend      = ts.weekday() not in BUSINESS_DAYS
        is_outside_hours = not (BUSINESS_HOURS_START <= ts.hour < BUSINESS_HOURS_END)

        if is_weekend or is_outside_hours:
            reason = (
                "weekend access" if is_weekend
                else f"access at {ts.strftime('%H:%M')} (outside {BUSINESS_HOURS_START:02d}:00–{BUSINESS_HOURS_END:02d}:00)"
            )
            anomalies.append(make_anomaly(
                rule        = "after_hours",
                severity    = "LOW",
                evidence_id = ev.get("evidence_id", ""),
                timestamp   = ev.get("timestamp", ""),
                ip          = ev.get("ip", ""),
                user        = ev.get("user", ""),
                detail      = (
                    f"Activity detected outside business hours — {reason}"
                ),
                raw         = ev,
            ))

    log.info("Rule 4 [after_hours]   → %d anomalies", len(anomalies))
    return anomalies


# ---------------------------------------------------------------------------
# 3.  Detect anomalies  (orchestrator)
# ---------------------------------------------------------------------------

def detect_anomalies(events: list[dict]) -> list[dict]:
    """
    Run all detection rules against *events* and return a combined, time-sorted
    list of anomalies.

    Args:
        events: Output of load_logs().

    Returns:
        List of anomaly dicts ordered by timestamp ascending.
    """
    if not events:
        log.warning("No events provided to detect_anomalies().")
        return []

    all_anomalies: list[dict] = []
    all_anomalies.extend(rule_brute_force(events))
    all_anomalies.extend(rule_geo_anomaly(events))
    all_anomalies.extend(rule_large_transfer(events))
    all_anomalies.extend(rule_after_hours(events))

    # Sort chronologically
    all_anomalies.sort(
        key=lambda a: a.get("timestamp") or ""
    )

    log.info("Total anomalies detected: %d", len(all_anomalies))
    return all_anomalies


# ---------------------------------------------------------------------------
# 4.  Export anomalies
# ---------------------------------------------------------------------------

def export_anomalies(
    anomalies: list[dict],
    filepath:  str = OUTPUT_FILE,
) -> None:
    """
    Save all detected anomalies to a JSON file.

    Output structure:
        {
            "generated_at": "...",
            "total":        N,
            "by_rule":      { rule: count, ... },
            "by_severity":  { HIGH/MEDIUM/LOW: count },
            "anomalies":    [ ... ]
        }

    Args:
        anomalies: Output of detect_anomalies().
        filepath:  Destination JSON path (default: OUTPUT_FILE).
    """
    from collections import Counter

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    by_rule     = Counter(a["rule"]     for a in anomalies)
    by_severity = Counter(a["severity"] for a in anomalies)

    output = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total":        len(anomalies),
        "by_rule":      dict(by_rule),
        "by_severity":  dict(by_severity),
        "anomalies":    anomalies,
    }

    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=4, ensure_ascii=False, default=str)

    log.info("Anomalies exported  →  %s  (%d records)", filepath, len(anomalies))


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------

def print_anomaly_report(anomalies: list[dict]) -> None:
    """
    Print a human-readable anomaly report to stdout.

    Args:
        anomalies: Output of detect_anomalies().
    """
    from collections import Counter

    div  = "=" * 66
    thin = "─" * 66

    SEVERITY_ICON = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}

    by_rule     = Counter(a["rule"]     for a in anomalies)
    by_severity = Counter(a["severity"] for a in anomalies)

    print(f"\n{div}")
    print("  ANOMALY DETECTION REPORT")
    print(f"  Generated : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(div)
    print(f"\n  Total anomalies detected  :  {len(anomalies):,}")

    # ── Severity summary ──────────────────────────────────────────────────
    print(f"\n{thin}")
    print("  Severity Breakdown")
    print(thin)
    for sev in ("HIGH", "MEDIUM", "LOW"):
        icon  = SEVERITY_ICON.get(sev, " ")
        count = by_severity.get(sev, 0)
        bar   = "█" * min(count, 40)
        print(f"    {icon}  {sev:<8}  {count:>5,}   {bar}")

    # ── Rule summary ──────────────────────────────────────────────────────
    print(f"\n{thin}")
    print("  Anomalies by Rule")
    print(thin)
    rule_labels = {
        "brute_force":    "Brute-Force Login",
        "geo_anomaly":    "Geographic Anomaly",
        "large_transfer": "Large File Transfer",
        "after_hours":    "After-Hours Access",
    }
    for rule, label in rule_labels.items():
        count = by_rule.get(rule, 0)
        bar   = "█" * min(count, 40)
        print(f"    {label:<26}  {count:>5,}   {bar}")

    # ── Top anomaly details (first 10) ─────────────────────────────────────
    print(f"\n{thin}")
    print("  Sample Anomalies  (first 10)")
    print(thin)
    for a in anomalies[:10]:
        icon = SEVERITY_ICON.get(a["severity"], " ")
        print(
            f"  {icon} [{a['severity']:<6}] "
            f"{a['timestamp'] or 'N/A':<22}  "
            f"IP: {a['ip'] or 'N/A':<20}  "
            f"User: {a['user'] or 'N/A':<12}"
        )
        print(f"           Rule: {a['rule']}  →  {a['detail']}")
        print()

    if len(anomalies) > 10:
        print(f"    … and {len(anomalies) - 10:,} more anomalies in anomalies.json")

    print(f"\n{div}")
    print(f"  Output file  :  {OUTPUT_FILE}")
    print(f"{div}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\n{'=' * 66}")
    print("  FORENSIC ANOMALY DETECTOR")
    print(f"{'=' * 66}\n")

    # Step 1 — Load
    print(f"Step 1 — Loading logs …")
    try:
        events = load_logs(JSON_INPUT, CSV_INPUT)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        sys.exit(1)
    print(f"         {len(events):,} events loaded.\n")

    # Step 2 — Detect
    print(f"Step 2 — Running detection rules …\n")
    anomalies = detect_anomalies(events)

    # Step 3 — Export
    print(f"\nStep 3 — Exporting anomalies to:\n  {OUTPUT_FILE}\n")
    export_anomalies(anomalies, OUTPUT_FILE)

    # Step 4 — Report
    print_anomaly_report(anomalies)