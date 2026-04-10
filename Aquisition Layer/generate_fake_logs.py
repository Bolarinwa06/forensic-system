"""
generate_fake_logs.py
---------------------
Generates realistic fake cybersecurity logs simulating normal and malicious
network activity. Outputs a CSV file named 'raw_logs.csv'.
"""

import csv
import random
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_FILE = "raw_logs.csv"
TOTAL_LOGS = 600
FIELDNAMES = ["timestamp", "event", "user", "ip", "status", "label"]

# Realistic usernames
USERNAMES = [
    "alice", "bob", "carol", "dave", "eve", "frank", "grace", "henry",
    "irene", "jack", "karen", "leo", "mia", "nathan", "olivia", "peter",
    "quinn", "rachel", "steve", "tina", "ursula", "victor", "wendy",
    "xander", "yara", "zack", "admin", "root", "sysadmin", "guest",
]

# Internal / trusted IP ranges
INTERNAL_IPS = [f"192.168.1.{i}" for i in range(1, 50)]
TRUSTED_IPS  = [f"10.0.0.{i}"   for i in range(1, 30)]

# Known suspicious / blacklisted IPs
SUSPICIOUS_IPS = [
    "45.33.32.156", "185.220.101.45", "198.51.100.77", "203.0.113.99",
    "91.108.4.200",  "77.88.55.60",   "5.188.206.14",  "109.70.100.22",
    "193.32.127.245","31.220.16.38",  "162.247.74.7",  "171.25.193.20",
]

# Files that might be modified
SENSITIVE_FILES = [
    "/etc/passwd", "/etc/shadow", "/var/log/auth.log",
    "/home/admin/.ssh/authorized_keys", "/etc/hosts",
    "/var/www/html/index.php", "/opt/app/config.yaml",
    "C:\\Windows\\System32\\drivers\\etc\\hosts",
    "C:\\Users\\Admin\\Documents\\credentials.txt",
]

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def random_ip(pool: list[str]) -> str:
    """Return a random IP from a given pool."""
    return random.choice(pool)


def random_timestamp(start: datetime, end: datetime) -> datetime:
    """Return a random datetime between *start* and *end*."""
    delta = end - start
    offset = random.randint(0, int(delta.total_seconds()))
    return start + timedelta(seconds=offset)


def midnight_timestamp(base_date: datetime) -> datetime:
    """Return a timestamp between 00:00 and 01:30 on *base_date*."""
    return base_date.replace(
        hour=random.randint(0, 1),
        minute=random.randint(0, 59),
        second=random.randint(0, 59),
    )


def fmt(ts: datetime) -> str:
    """Format a datetime as an ISO-8601 string."""
    return ts.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Log-generation functions
# ---------------------------------------------------------------------------

def generate_normal_login(base_time: datetime) -> dict:
    """Successful login from a trusted internal IP during business hours."""
    ts = random_timestamp(
        base_time.replace(hour=8, minute=0, second=0),
        base_time.replace(hour=18, minute=0, second=0),
    )
    return {
        "timestamp": fmt(ts),
        "event":     "login_attempt",
        "user":      random.choice(USERNAMES),
        "ip":        random_ip(INTERNAL_IPS + TRUSTED_IPS),
        "status":    "success",
        "label":     "normal",
    }


def generate_failed_login(base_time: datetime) -> dict:
    """Single failed login — could be a forgotten password."""
    ts = random_timestamp(
        base_time.replace(hour=0,  minute=0, second=0),
        base_time.replace(hour=23, minute=59, second=59),
    )
    return {
        "timestamp": fmt(ts),
        "event":     "login_attempt",
        "user":      random.choice(USERNAMES),
        "ip":        random_ip(INTERNAL_IPS + TRUSTED_IPS + SUSPICIOUS_IPS),
        "status":    "failure",
        "label":     "failed_login",
    }


def generate_brute_force_burst(base_time: datetime) -> list[dict]:
    """
    A rapid sequence of failed logins from the same IP targeting the same user,
    followed by an optional successful login — classic brute-force pattern.
    """
    attacker_ip  = random_ip(SUSPICIOUS_IPS)
    target_user  = random.choice(USERNAMES)
    burst_count  = random.randint(8, 20)
    start_ts     = random_timestamp(
        base_time.replace(hour=0,  minute=0, second=0),
        base_time.replace(hour=23, minute=0, second=0),
    )

    logs = []
    current_ts = start_ts
    for _ in range(burst_count):
        logs.append({
            "timestamp": fmt(current_ts),
            "event":     "login_attempt",
            "user":      target_user,
            "ip":        attacker_ip,
            "status":    "failure",
            "label":     "brute_force",
        })
        current_ts += timedelta(seconds=random.randint(1, 4))

    # Occasionally the attacker succeeds
    if random.random() < 0.25:
        logs.append({
            "timestamp": fmt(current_ts),
            "event":     "login_attempt",
            "user":      target_user,
            "ip":        attacker_ip,
            "status":    "success",
            "label":     "brute_force",
        })

    return logs


def generate_suspicious_ip_login(base_time: datetime) -> dict:
    """Successful or failed login originating from a known-bad IP."""
    ts = random_timestamp(
        base_time.replace(hour=0,  minute=0, second=0),
        base_time.replace(hour=23, minute=59, second=59),
    )
    return {
        "timestamp": fmt(ts),
        "event":     "login_attempt",
        "user":      random.choice(USERNAMES),
        "ip":        random_ip(SUSPICIOUS_IPS),
        "status":    random.choice(["success", "failure"]),
        "label":     "suspicious_ip",
    }


def generate_unusual_time_login(base_time: datetime) -> dict:
    """Login at an unusual hour (midnight window), from any IP."""
    ts = midnight_timestamp(base_time)
    ip_pool = INTERNAL_IPS + TRUSTED_IPS + SUSPICIOUS_IPS
    return {
        "timestamp": fmt(ts),
        "event":     "login_attempt",
        "user":      random.choice(USERNAMES),
        "ip":        random_ip(ip_pool),
        "status":    random.choice(["success", "failure", "success"]),  # weighted
        "label":     "unusual_time",
    }


def generate_file_modification(base_time: datetime) -> dict:
    """A file-modification event — benign during the day, suspicious at night."""
    hour   = random.randint(0, 23)
    ts     = base_time.replace(
        hour=hour,
        minute=random.randint(0, 59),
        second=random.randint(0, 59),
    )
    is_odd_hour = hour < 6 or hour > 22
    ip_pool     = SUSPICIOUS_IPS if is_odd_hour else INTERNAL_IPS + TRUSTED_IPS
    label       = "suspicious_file_modification" if is_odd_hour else "normal_file_modification"

    return {
        "timestamp": fmt(ts),
        "event":     f"file_modified:{random.choice(SENSITIVE_FILES)}",
        "user":      random.choice(USERNAMES),
        "ip":        random_ip(ip_pool),
        "status":    "success",
        "label":     label,
    }


# ---------------------------------------------------------------------------
# Distribution planner
# ---------------------------------------------------------------------------

def build_log_distribution(total: int) -> list[str]:
    """
    Return a shuffled list of event-type tokens that sum to *total*.
    Adjust percentages here to change the dataset balance.
    """
    dist = {
        "normal":        int(total * 0.40),   # 40 % — healthy baseline
        "failed":        int(total * 0.15),   # 15 % — minor failed logins
        "brute_force":   int(total * 0.15),   # 15 % — brute-force bursts
        "suspicious_ip": int(total * 0.12),   # 12 % — bad-IP logins
        "unusual_time":  int(total * 0.10),   # 10 % — midnight logins
        "file_mod":      int(total * 0.08),   # 8  % — file modifications
    }
    tokens = [k for k, v in dist.items() for _ in range(v)]
    # Top up to exactly *total* with normal events
    while len(tokens) < total:
        tokens.append("normal")
    random.shuffle(tokens)
    return tokens


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def generate_logs(total: int = TOTAL_LOGS) -> list[dict]:
    """Generate *total* log entries and return them as a list of dicts."""
    base_date  = datetime(2024, 6, 1)
    date_range = 30          # spread logs across 30 days
    all_logs   = []
    tokens     = build_log_distribution(total)

    for token in tokens:
        # Pick a random day in the range
        day_offset = random.randint(0, date_range - 1)
        day        = base_date + timedelta(days=day_offset)

        if token == "normal":
            all_logs.append(generate_normal_login(day))

        elif token == "failed":
            all_logs.append(generate_failed_login(day))

        elif token == "brute_force":
            all_logs.extend(generate_brute_force_burst(day))

        elif token == "suspicious_ip":
            all_logs.append(generate_suspicious_ip_login(day))

        elif token == "unusual_time":
            all_logs.append(generate_unusual_time_login(day))

        elif token == "file_mod":
            all_logs.append(generate_file_modification(day))

    # Sort chronologically for realism
    all_logs.sort(key=lambda x: x["timestamp"])
    return all_logs


def save_to_csv(logs: list[dict], filepath: str = OUTPUT_FILE) -> None:
    """Write a list of log dicts to a CSV file."""
    with open(filepath, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(logs)


def print_summary(logs: list[dict]) -> None:
    """Print a short breakdown of label counts to stdout."""
    from collections import Counter
    counts = Counter(entry["label"] for entry in logs)
    print(f"\n{'=' * 46}")
    print(f"  raw_logs.csv generated  —  {len(logs):,} total entries")
    print(f"{'=' * 46}")
    for label, count in sorted(counts.items(), key=lambda x: -x[1]):
        bar   = "█" * (count // 10)
        pct   = count / len(logs) * 100
        print(f"  {label:<32} {count:>4}  ({pct:5.1f}%)  {bar}")
    print(f"{'=' * 46}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    random.seed(42)          # reproducible output; remove for different data each run

    print("Generating cybersecurity logs …")
    logs = generate_logs(TOTAL_LOGS)

    save_to_csv(logs, OUTPUT_FILE)
    print_summary(logs)
    print(f"  Saved → {OUTPUT_FILE}")