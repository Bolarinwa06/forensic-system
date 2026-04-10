"""
nmap_scanner.py — analysis_layer
A safe, structured wrapper around system nmap with JSON output.
"""

import subprocess
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALLOWED_SCAN_TYPES = {"-sV", "-A", "-Pn"}

SCAN_LABELS = {
    "-sV": "Service/Version Detection",
    "-A":  "Aggressive (OS + Version + Scripts + Traceroute)",
    "-Pn": "No-Ping (Skip Host Discovery)",
}

# Strict allowlist: only printable ASCII chars that are valid in hostnames /
# IPv4 / IPv6 addresses.  No shell metacharacters can pass this filter.
_TARGET_RE = re.compile(
    r'^('
    r'(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)*'   # hostname labels
    r'[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?'           # TLD / single label
    r'|'
    r'(?:\d{1,3}\.){3}\d{1,3}'                                    # IPv4
    r'|'
    r'\[?[0-9a-fA-F:]+\]?'                                        # IPv6
    r')$'
)

# Regex patterns for parsing nmap plain-text output
_PORT_RE   = re.compile(
    r'^(\d+)/(tcp|udp)\s+(open|closed|filtered)\s+(\S+)(?:\s+(.*))?$'
)
_OS_RE     = re.compile(r'^OS details:\s+(.+)$')
_HOST_RE   = re.compile(r'^Nmap scan report for\s+(.+)$')
_LATENCY_RE = re.compile(r'^Host is up \((.+) latency\)')


# ---------------------------------------------------------------------------
# 1. sanitize_target
# ---------------------------------------------------------------------------

def sanitize_target(target: str) -> str:
    """
    Validate and return a safe target string (IP address or hostname).

    Raises
    ------
    ValueError
        If the target contains characters that could enable command injection
        or does not match a valid IP / hostname pattern.
    """
    target = target.strip()

    if not target:
        raise ValueError("Target must not be empty.")

    if len(target) > 253:
        raise ValueError("Target string exceeds maximum length (253 chars).")

    if not _TARGET_RE.match(target):
        raise ValueError(
            f"Invalid target '{target}'. "
            "Only valid IPv4, IPv6, or hostname characters are accepted."
        )

    return target


# ---------------------------------------------------------------------------
# 2. run_nmap
# ---------------------------------------------------------------------------

def run_nmap(target: str, scan_type: str) -> str:
    """
    Execute nmap against *target* using the given *scan_type* flag.

    Parameters
    ----------
    target    : Validated IP address or hostname (run through sanitize_target).
    scan_type : One of ALLOWED_SCAN_TYPES ("-sV", "-A", "-Pn").

    Returns
    -------
    Raw nmap stdout as a string.

    Raises
    ------
    EnvironmentError : nmap is not installed / not on PATH.
    ValueError       : target or scan_type validation fails.
    RuntimeError     : nmap exited with a non-zero return code.
    """
    # --- guard: nmap present? ---
    if shutil.which("nmap") is None:
        raise EnvironmentError(
            "nmap is not installed or not found on PATH.\n"
            "  • Debian/Ubuntu : sudo apt install nmap\n"
            "  • RHEL/Fedora   : sudo dnf install nmap\n"
            "  • macOS         : brew install nmap\n"
            "  • Windows       : https://nmap.org/download.html"
        )

    # --- guard: allowed scan types only ---
    if scan_type not in ALLOWED_SCAN_TYPES:
        raise ValueError(
            f"Unsupported scan type '{scan_type}'. "
            f"Allowed values: {sorted(ALLOWED_SCAN_TYPES)}"
        )

    # --- guard: validate target (no shell expansion, no metacharacters) ---
    safe_target = sanitize_target(target)

    # Build command as a list — subprocess never passes this through a shell,
    # so no shell injection is possible regardless of argument content.
    cmd = ["nmap", scan_type, "-oN", "-", safe_target]

    print(f"\n[*] Starting scan  : {SCAN_LABELS[scan_type]}")
    print(f"[*] Target         : {safe_target}")
    print(f"[*] Command        : {' '.join(cmd)}\n")

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        shell=False,          # IMPORTANT: never set shell=True
        timeout=300,          # 5-minute hard cap
    )

    if result.returncode != 0:
        err_msg = result.stderr.strip() or "(no stderr)"
        raise RuntimeError(
            f"nmap exited with code {result.returncode}.\nstderr: {err_msg}"
        )

    return result.stdout


# ---------------------------------------------------------------------------
# 3. parse_output
# ---------------------------------------------------------------------------

def parse_output(raw_output: str) -> dict:
    """
    Parse nmap plain-text (-oN) output into a structured dictionary.

    Returns
    -------
    {
        "host"     : str,
        "latency"  : str | None,
        "os"       : str | None,
        "ports"    : [
            {
                "port"     : int,
                "protocol" : str,
                "state"    : str,
                "service"  : str,
                "version"  : str,
            },
            ...
        ],
        "raw_lines": int,     # total lines in output (sanity check)
    }
    """
    parsed: dict = {
        "host":      None,
        "latency":   None,
        "os":        None,
        "ports":     [],
        "raw_lines": 0,
    }

    lines = raw_output.splitlines()
    parsed["raw_lines"] = len(lines)

    for line in lines:
        line = line.rstrip()

        host_match = _HOST_RE.match(line)
        if host_match:
            parsed["host"] = host_match.group(1).strip()
            continue

        latency_match = _LATENCY_RE.match(line)
        if latency_match:
            parsed["latency"] = latency_match.group(1).strip()
            continue

        port_match = _PORT_RE.match(line)
        if port_match:
            port_num, proto, state, service, version = port_match.groups()
            parsed["ports"].append({
                "port":     int(port_num),
                "protocol": proto,
                "state":    state,
                "service":  service,
                "version":  (version or "").strip(),
            })
            continue

        os_match = _OS_RE.match(line)
        if os_match:
            parsed["os"] = os_match.group(1).strip()

    return parsed


# ---------------------------------------------------------------------------
# 4. save_results
# ---------------------------------------------------------------------------

def save_results(
    parsed_data: dict,
    raw_output: str,
    output_dir: str = "scan_results",
) -> Path:
    """
    Persist scan results (parsed + raw) to a timestamped JSON file.

    Parameters
    ----------
    parsed_data : Structured dict from parse_output().
    raw_output  : Original nmap stdout string.
    output_dir  : Directory to write results into (created if absent).

    Returns
    -------
    pathlib.Path pointing to the written file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    host_slug = re.sub(r"[^a-zA-Z0-9._-]", "_", parsed_data.get("host") or "unknown")
    filename  = out_dir / f"scan_{host_slug}_{timestamp}.json"

    payload = {
        "meta": {
            "scanned_at": timestamp,
            "layer":      "analysis_layer",
            "scanner":    "nmap_scanner.py",
        },
        "summary": parsed_data,
        "raw_output": raw_output,
    }

    with filename.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    return filename


# ---------------------------------------------------------------------------
# 5. Pretty console output
# ---------------------------------------------------------------------------

def print_summary(parsed: dict) -> None:
    """Render a readable summary table to stdout."""
    sep = "─" * 68

    print(sep)
    print(f"  HOST     : {parsed.get('host', 'N/A')}")
    print(f"  LATENCY  : {parsed.get('latency', 'N/A')}")
    print(f"  OS       : {parsed.get('os', 'N/A')}")
    print(sep)

    ports = parsed.get("ports", [])
    if not ports:
        print("  No open ports detected.")
    else:
        header = f"  {'PORT':<8} {'PROTO':<6} {'STATE':<10} {'SERVICE':<16} VERSION"
        print(header)
        print("  " + "·" * 64)
        for p in ports:
            print(
                f"  {p['port']:<8} {p['protocol']:<6} {p['state']:<10} "
                f"{p['service']:<16} {p['version']}"
            )

    print(sep)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="analysis_layer — safe nmap wrapper with JSON output",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Allowed scan types: {sorted(ALLOWED_SCAN_TYPES)}",
    )
    parser.add_argument("target",    help="IP address or hostname to scan")
    parser.add_argument(
        "--scan-type",
        default="-sV",
        choices=sorted(ALLOWED_SCAN_TYPES),
        help="nmap scan flag (default: -sV)",
    )
    parser.add_argument(
        "--output-dir",
        default="scan_results",
        help="Directory for JSON result files (default: scan_results/)",
    )
    args = parser.parse_args()

    try:
        raw    = run_nmap(args.target, args.scan_type)
        parsed = parse_output(raw)
        print_summary(parsed)
        saved  = save_results(parsed, raw, args.output_dir)
        print(f"\n[✓] Results saved → {saved}\n")

    except EnvironmentError as exc:
        print(f"\n[!] Environment error:\n    {exc}\n", file=sys.stderr)
        sys.exit(2)

    except ValueError as exc:
        print(f"\n[!] Input validation error:\n    {exc}\n", file=sys.stderr)
        sys.exit(1)

    except RuntimeError as exc:
        print(f"\n[!] nmap error:\n    {exc}\n", file=sys.stderr)
        sys.exit(3)

    except subprocess.TimeoutExpired:
        print("\n[!] Scan timed out after 300 seconds.\n", file=sys.stderr)
        sys.exit(4)

    except KeyboardInterrupt:
        print("\n[!] Scan interrupted by user.\n", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()