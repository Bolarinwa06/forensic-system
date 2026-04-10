"""
preprocess.py — analysis_layer
Preprocesses raw log data from dataset/raw_logs.csv into numeric features
suitable for anomaly detection and machine learning pipelines.

Pipeline
--------
1. Load  : dataset/raw_logs.csv
2. Transf
   - timestamp      → hour_of_day (0–23)
   - event          → event_encoded  (LabelEncoder)
   - user           → user_encoded   (LabelEncoder)
   - ip             → ip_int         (dotted-quad → 32-bit integer)
   - status         → failed_login_flag, success_login_flag (binary flags)
   - label          → anomaly_flag   (1 if label != 'normal')
3. Save  : dataset/processed_features.csv
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INPUT_PATH  = Path("AI Model/Dataset/raw_logs.csv")
OUTPUT_PATH = Path("AI Model/Dataset/processed_features.csv")

REQUIRED_COLUMNS = {"timestamp", "event", "user", "ip", "status", "label"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ip_to_int(ip_str: str) -> int:
    """
    Convert a dotted-quad IPv4 string to a 32-bit unsigned integer.

    Example: '192.168.1.1' → 3232235777

    Malformed or non-IPv4 values are coerced to 0 with a warning printed
    to stderr so the rest of the row is still usable.
    """
    try:
        parts = str(ip_str).strip().split(".")
        if len(parts) != 4:
            raise ValueError(f"Expected 4 octets, got {len(parts)}")
        octets = [int(p) for p in parts]
        if any(o < 0 or o > 255 for o in octets):
            raise ValueError("Octet out of 0–255 range")
        return (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3]
    except Exception as exc:                          # noqa: BLE001
        print(f"  [!] Could not parse IP '{ip_str}': {exc} — defaulting to 0",
              file=sys.stderr)
        return 0


def _encode_column(series: pd.Series, name: str) -> tuple[pd.Series, LabelEncoder]:
    """
    Fit a LabelEncoder on *series*, print its class mapping, and return
    the encoded Series alongside the fitted encoder.
    """
    le = LabelEncoder()
    encoded = le.fit_transform(series.astype(str).str.strip().str.lower())
    mapping = {cls: idx for idx, cls in enumerate(le.classes_)}
    print(f"  {name} encoding : {mapping}")
    return pd.Series(encoded, index=series.index, name=name), le


# ---------------------------------------------------------------------------
# Core preprocessing function
# ---------------------------------------------------------------------------

def preprocess(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """
    Load, transform, and save the log dataset.

    Parameters
    ----------
    input_path  : Path to raw_logs.csv
    output_path : Destination for processed_features.csv

    Returns
    -------
    The processed DataFrame (also saved to output_path).
    """

    # ── 1. Load ────────────────────────────────────────────────────────────
    print(f"\n[1/4] Loading raw logs from '{input_path}' …")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}\n"
            "Make sure dataset/raw_logs.csv exists before running this script."
        )

    df = pd.read_csv(input_path)
    print(f"      Loaded {len(df):,} rows × {len(df.columns)} columns")

    # Validate columns
    missing_cols = REQUIRED_COLUMNS - set(df.columns.str.strip().str.lower())
    if missing_cols:
        raise ValueError(
            f"CSV is missing required columns: {missing_cols}\n"
            f"Found columns: {list(df.columns)}"
        )

    # Normalise column names to lowercase / stripped
    df.columns = df.columns.str.strip().str.lower()

    # ── 2. Transform ───────────────────────────────────────────────────────
    print("\n[2/4] Transforming features …")

    # -- timestamp → hour_of_day (0–23) ------------------------------------
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    nat_count = df["timestamp"].isna().sum()
    if nat_count:
        print(f"  [!] {nat_count} timestamp(s) could not be parsed — hour set to -1")
    df["hour_of_day"] = df["timestamp"].dt.hour.fillna(-1).astype(int)
    print(f"  hour_of_day      : min={df['hour_of_day'].min()}  "
          f"max={df['hour_of_day'].max()}")

    # -- event → event_encoded ---------------------------------------------
    df["event_encoded"], _event_le = _encode_column(df["event"], "event_encoded")

    # -- user → user_encoded -----------------------------------------------
    df["user_encoded"], _user_le = _encode_column(df["user"], "user_encoded")

    # -- ip → ip_int (split-and-calculate, no socket module) ---------------
    df["ip_int"] = df["ip"].apply(_ip_to_int)
    print(f"  ip_int           : sample → {df['ip_int'].iloc[0]:,}")

    # -- status flags -------------------------------------------------------
    status_norm = df["status"].astype(str).str.strip().str.lower()
    df["failed_login_flag"]  = (status_norm == "failed").astype(int)
    df["success_login_flag"] = (status_norm == "success").astype(int)
    print(f"  failed_login_flag : {df['failed_login_flag'].sum():,} rows flagged")
    print(f"  success_login_flag: {df['success_login_flag'].sum():,} rows flagged")

    # -- anomaly_flag -------------------------------------------------------
    label_norm = df["label"].astype(str).str.strip().str.lower()
    df["anomaly_flag"] = (label_norm != "normal").astype(int)
    n_anomaly = df["anomaly_flag"].sum()
    print(f"  anomaly_flag     : {n_anomaly:,} anomalies "
          f"({n_anomaly / len(df) * 100:.1f} % of dataset)")

    # ── 3. Assemble output columns ─────────────────────────────────────────
    print("\n[3/4] Assembling processed feature set …")

    output_cols = [
        "hour_of_day",
        "event_encoded",
        "user_encoded",
        "ip_int",
        "failed_login_flag",
        "success_login_flag",
        "anomaly_flag",
    ]

    processed_df = df[output_cols].copy()
    print(f"      Output shape : {processed_df.shape[0]:,} rows × "
          f"{processed_df.shape[1]} columns")
    print(f"      Columns      : {output_cols}")

    # ── 4. Save ────────────────────────────────────────────────────────────
    print(f"\n[4/4] Saving to '{output_path}' …")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(output_path, index=False)

    return processed_df


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        preprocess()
        print("\nPreprocessing complete. Saved processed_features.csv\n")
    except FileNotFoundError as exc:
        print(f"\n[!] File error: {exc}\n", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"\n[!] Data error: {exc}\n", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:                          # noqa: BLE001
        print(f"\n[!] Unexpected error: {exc}\n", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()