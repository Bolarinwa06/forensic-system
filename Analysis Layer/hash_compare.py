"""
hash_compare.py — analysis_layer
Evidence integrity verifier using SHA-256 hashing.
No external dependencies — stdlib only.
"""

import hashlib
import json
import sys
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HASH_ALGORITHM   = "sha256"
CHUNK_SIZE       = 65_536          # 64 KB read chunks — memory-safe for large files
REPORT_FILENAME  = "integrity_report.json"
COL_WIDTHS       = (6, 52, 16, 64)  # STATUS | PATH | SIZE | HASH columns

STATUS_OK        = "OK"
STATUS_TAMPERED  = "TAMPERED"
STATUS_MISSING   = "MISSING"       # in baseline but absent on disk
STATUS_NEW       = "NEW"           # on disk but absent in baseline
STATUS_ERROR     = "ERROR"         # could not read file

_STATUS_STYLE = {
    STATUS_OK:       "✓",
    STATUS_TAMPERED: "✗",
    STATUS_MISSING:  "?",
    STATUS_NEW:      "+",
    STATUS_ERROR:    "!",
}


# ---------------------------------------------------------------------------
# 1. compute_hash
# ---------------------------------------------------------------------------

def compute_hash(path: str | Path) -> str:
    """
    Return the lowercase hex SHA-256 digest of the file at *path*.

    Reads in fixed-size chunks so arbitrarily large evidence files are
    handled without loading them fully into memory.

    Raises
    ------
    FileNotFoundError : path does not exist.
    IsADirectoryError : path is a directory, not a file.
    PermissionError   : insufficient read permissions.
    OSError           : any other I/O problem.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Path is a directory, not a file: {path}")

    hasher = hashlib.new(HASH_ALGORITHM)
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            hasher.update(chunk)

    return hasher.hexdigest()


def _iter_files(root: Path) -> Iterator[Path]:
    """Yield every regular file under *root*, recursively, sorted for determinism."""
    for entry in sorted(root.rglob("*")):
        if entry.is_file():
            yield entry


# ---------------------------------------------------------------------------
# 2. load_baseline
# ---------------------------------------------------------------------------

def load_baseline(ledger_path: str | Path) -> dict[str, str]:
    """
    Load a JSON hash ledger and return it as ``{relative_path: sha256_hex}``.

    Expected ledger format (produced by export_results or hand-crafted):
    ::

        {
          "files": {
            "evidence/image.dd":  "aabbcc...",
            "logs/auth.log":      "112233..."
          }
        }

    A flat ``{"path": "hash", ...}`` mapping is also accepted for
    compatibility with simple ledgers.

    Raises
    ------
    FileNotFoundError : ledger file does not exist.
    ValueError        : file is not valid JSON or has an unexpected schema.
    """
    ledger_path = Path(ledger_path)

    if not ledger_path.exists():
        raise FileNotFoundError(f"Ledger not found: {ledger_path}")

    with ledger_path.open("r", encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Ledger is not valid JSON: {exc}") from exc

    if isinstance(data, dict):
        # Nested format: {"files": { ... }}
        if "files" in data and isinstance(data["files"], dict):
            return {k: v for k, v in data["files"].items()}
        # Flat format: { "path": "hash", ... }
        # Filter out metadata keys that aren't hash strings (64 hex chars)
        _hex64 = lambda v: isinstance(v, str) and len(v) == 64
        flat = {k: v for k, v in data.items() if _hex64(v)}
        if flat:
            return flat

    raise ValueError(
        "Unrecognised ledger schema. Expected "
        '{"files": {"<path>": "<sha256>"}} or a flat {"<path>": "<sha256>"} mapping.'
    )


# ---------------------------------------------------------------------------
# 3. compare_hashes
# ---------------------------------------------------------------------------

def compare_hashes(
    target: str | Path,
    baseline: dict[str, str],
) -> list[dict]:
    """
    Compare files under *target* against *baseline* hashes.

    *target* may be a single file or a directory (scanned recursively).
    Paths in the baseline are treated as relative to *target* when *target*
    is a directory, or as the bare filename when *target* is a single file.

    Returns
    -------
    A list of result dicts, one per file involved, each with keys:
    ``path``, ``status``, ``expected_hash``, ``actual_hash``, ``size_bytes``.
    """
    target = Path(target)
    results: list[dict] = []
    visited: set[str] = set()          # relative paths already processed

    def _make_result(rel_key, status, expected, actual, size) -> dict:
        return {
            "path":          rel_key,
            "status":        status,
            "expected_hash": expected,
            "actual_hash":   actual,
            "size_bytes":    size,
        }

    # --- scan files on disk ---
    if target.is_file():
        candidates = [(target.name, target)]
    elif target.is_dir():
        candidates = [
            (str(f.relative_to(target)), f)
            for f in _iter_files(target)
        ]
    else:
        raise FileNotFoundError(f"Target does not exist: {target}")

    for rel_key, abs_path in candidates:
        visited.add(rel_key)
        expected = baseline.get(rel_key)

        try:
            actual = compute_hash(abs_path)
            size   = abs_path.stat().st_size
        except OSError as exc:
            results.append(_make_result(rel_key, STATUS_ERROR, expected, str(exc), None))
            continue

        if expected is None:
            status = STATUS_NEW
        elif actual.lower() == expected.lower():
            status = STATUS_OK
        else:
            status = STATUS_TAMPERED

        results.append(_make_result(rel_key, status, expected, actual, size))

    # --- files in baseline but missing from disk ---
    for rel_key, expected in baseline.items():
        if rel_key not in visited:
            results.append(_make_result(rel_key, STATUS_MISSING, expected, None, None))

    # Deterministic ordering: severity first, then path
    _severity = {STATUS_TAMPERED: 0, STATUS_MISSING: 1, STATUS_ERROR: 2,
                 STATUS_NEW: 3, STATUS_OK: 4}
    results.sort(key=lambda r: (_severity.get(r["status"], 9), r["path"]))

    return results


# ---------------------------------------------------------------------------
# 4. print_integrity_status
# ---------------------------------------------------------------------------

def print_integrity_status(results: list[dict]) -> None:
    """
    Render a formatted integrity table to stdout.

    Columns: FLAG | PATH | SIZE | SHA-256
    Truncates long paths/hashes gracefully so the table stays readable
    in standard 132-char terminals.
    """
    if not results:
        print("  (no results to display)")
        return

    s_w, p_w, z_w, h_w = COL_WIDTHS

    def _row(flag, path, size, digest):
        flag_col   = f"{flag:<{s_w}}"
        path_col   = _trunc(str(path), p_w)
        size_col   = f"{str(size):>{z_w}}"
        digest_col = _trunc(str(digest), h_w)
        return f"  {flag_col}{path_col}  {size_col}  {digest_col}"

    def _trunc(text: str, width: int) -> str:
        if len(text) <= width:
            return f"{text:<{width}}"
        return text[:width - 1] + "…"

    sep = "  " + "─" * (s_w + p_w + z_w + h_w + 6)

    # Header
    print()
    print(_row("FLAG", "PATH", "SIZE (B)", "SHA-256"))
    print(sep)

    # Rows
    for r in results:
        icon   = _STATUS_STYLE.get(r["status"], "?") + " " + r["status"]
        path   = r["path"]
        size   = r["size_bytes"] if r["size_bytes"] is not None else "—"
        digest = r["actual_hash"] or r["expected_hash"] or "—"
        print(_row(icon, path, size, digest))

    print(sep)

    # Summary counts
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    total = len(results)
    ok    = counts.get(STATUS_OK, 0)

    print(f"\n  Total files checked : {total}")
    print(f"  {_STATUS_STYLE[STATUS_OK]}  Intact              : {ok}")
    for status in (STATUS_TAMPERED, STATUS_MISSING, STATUS_NEW, STATUS_ERROR):
        n = counts.get(status, 0)
        if n:
            print(f"  {_STATUS_STYLE[status]}  {status:<20}: {n}")

    verdict = "PASS — all files intact." if ok == total else "FAIL — integrity violations detected."
    print(f"\n  Verdict: {verdict}\n")


# ---------------------------------------------------------------------------
# 5. export_results
# ---------------------------------------------------------------------------

def export_results(
    results: list[dict],
    target: str | Path,
    ledger_path: str | Path,
    output_path: str | Path = REPORT_FILENAME,
) -> Path:
    """
    Write a structured integrity report to *output_path* (JSON).

    The report contains full metadata, a per-file breakdown, and a summary
    suitable for chain-of-custody documentation.

    Returns
    -------
    pathlib.Path of the written report file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    total = len(results)
    ok    = counts.get(STATUS_OK, 0)

    report = {
        "meta": {
            "generated_at":  datetime.now(timezone.utc).isoformat(),
            "layer":         "analysis_layer",
            "tool":          "hash_compare.py",
            "hash_algorithm": HASH_ALGORITHM,
            "target":        str(Path(target).resolve()),
            "ledger":        str(Path(ledger_path).resolve()),
        },
        "summary": {
            "total_files":    total,
            "intact":         ok,
            "tampered":       counts.get(STATUS_TAMPERED, 0),
            "missing":        counts.get(STATUS_MISSING,  0),
            "new_untracked":  counts.get(STATUS_NEW,      0),
            "errors":         counts.get(STATUS_ERROR,    0),
            "verdict":        "PASS" if ok == total else "FAIL",
        },
        "files": results,
    }

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    return output_path


# ---------------------------------------------------------------------------
# Baseline generation helper (convenience, not part of core spec)
# ---------------------------------------------------------------------------

def generate_baseline(
    target: str | Path,
    output_path: str | Path = "baseline_ledger.json",
) -> Path:
    """
    Walk *target* and write a fresh baseline ledger (JSON) to *output_path*.

    Useful for establishing an initial known-good state before evidence
    is stored / transferred.
    """
    target      = Path(target)
    output_path = Path(output_path)

    files: dict[str, str] = {}

    candidates = [target] if target.is_file() else list(_iter_files(target))
    for abs_path in candidates:
        rel_key = (
            target.name if target.is_file()
            else str(abs_path.relative_to(target))
        )
        try:
            files[rel_key] = compute_hash(abs_path)
        except OSError as exc:
            print(f"[!] Skipping {abs_path}: {exc}", file=sys.stderr)

    ledger = {
        "meta": {
            "created_at":     datetime.now(timezone.utc).isoformat(),
            "hash_algorithm": HASH_ALGORITHM,
            "source":         str(target.resolve()),
        },
        "files": files,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2, ensure_ascii=False)

    print(f"[✓] Baseline written → {output_path}  ({len(files)} files)")
    return output_path


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="analysis_layer — evidence integrity verifier (SHA-256)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Verify a directory against a ledger\n"
            "  python hash_compare.py verify ./evidence baseline_ledger.json\n\n"
            "  # Generate a fresh baseline ledger\n"
            "  python hash_compare.py baseline ./evidence\n\n"
            "  # Hash a single file\n"
            "  python hash_compare.py hash ./evidence/image.dd\n"
        ),
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # --- verify ---
    p_verify = sub.add_parser("verify", help="Compare files against a baseline ledger")
    p_verify.add_argument("target",  help="File or directory to verify")
    p_verify.add_argument("ledger",  help="Path to baseline JSON ledger")
    p_verify.add_argument(
        "--report",
        default=REPORT_FILENAME,
        help=f"Output report path (default: {REPORT_FILENAME})",
    )
    p_verify.add_argument(
        "--no-export",
        action="store_true",
        help="Skip writing the JSON report",
    )

    # --- baseline ---
    p_base = sub.add_parser("baseline", help="Generate a baseline ledger for a target")
    p_base.add_argument("target", help="File or directory to hash")
    p_base.add_argument(
        "--output",
        default="baseline_ledger.json",
        help="Output ledger path (default: baseline_ledger.json)",
    )

    # --- hash ---
    p_hash = sub.add_parser("hash", help="Print the SHA-256 hash of a single file")
    p_hash.add_argument("file", help="Path to file")

    args = parser.parse_args()

    # ── hash ──────────────────────────────────────────────────────────────
    if args.command == "hash":
        try:
            digest = compute_hash(args.file)
            size   = Path(args.file).stat().st_size
            print(f"\n  File   : {args.file}")
            print(f"  Size   : {size:,} bytes")
            print(f"  SHA-256: {digest}\n")
        except OSError as exc:
            print(f"[!] {exc}", file=sys.stderr)
            sys.exit(1)

    # ── baseline ──────────────────────────────────────────────────────────
    elif args.command == "baseline":
        try:
            generate_baseline(args.target, args.output)
        except OSError as exc:
            print(f"[!] {exc}", file=sys.stderr)
            sys.exit(1)

    # ── verify ────────────────────────────────────────────────────────────
    elif args.command == "verify":
        try:
            baseline = load_baseline(args.ledger)
            print(f"[*] Ledger loaded   : {len(baseline)} entries from '{args.ledger}'")
            print(f"[*] Target          : {args.target}")

            results = compare_hashes(args.target, baseline)
            print_integrity_status(results)

            if not args.no_export:
                report_path = export_results(results, args.target, args.ledger, args.report)
                print(f"[✓] Report saved    → {report_path}\n")

            # Non-zero exit if any violation found
            bad = any(r["status"] != STATUS_OK for r in results)
            sys.exit(1 if bad else 0)

        except (FileNotFoundError, ValueError) as exc:
            print(f"[!] {exc}", file=sys.stderr)
            sys.exit(2)
        except KeyboardInterrupt:
            print("\n[!] Interrupted.\n", file=sys.stderr)
            sys.exit(130)


if __name__ == "__main__":
    main()