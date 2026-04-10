"""
predict.py — analysis_layer
Loads a trained RandomForestClassifier (model.pkl), preprocesses new log
events from dataset/new_logs.csv using the SAME feature pipeline as
preprocess.py, runs inference, and writes predictions to
dataset/predictions.csv.

Output columns
--------------
timestamp  | original timestamp string
event      | original event string
ip         | original IP string
prediction | 0 = normal, 1 = anomaly
confidence | probability of the predicted class (0.00 – 1.00)
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants — must match preprocess.py exactly
# ---------------------------------------------------------------------------

MODEL_PATH   = Path("AI Model/model.pkl")
INPUT_PATH   = Path("AI Model/Dataset/raw_logs.csv")
OUTPUT_PATH  = Path("AI Model/Dataset/predictions.csv")

# Columns expected in new_logs.csv
REQUIRED_INPUT_COLS = {"timestamp", "event", "user", "ip", "status"}

# Feature columns the model was trained on (same order as processed_features.csv)
FEATURE_COLUMNS = [
    "hour_of_day",
    "event_encoded",
    "user_encoded",
    "ip_int",
    "failed_login_flag",
    "success_login_flag",
]

LABEL_NAMES = {0: "normal", 1: "anomaly"}


# ---------------------------------------------------------------------------
# Preprocessing helpers  (mirrored 1-to-1 from preprocess.py)
# ---------------------------------------------------------------------------

def _ip_to_int(ip_str: str) -> int:
    """
    Convert dotted-quad IPv4 string to a 32-bit unsigned integer.
    Malformed values default to 0 (matching preprocess.py behaviour).
    """
    try:
        parts = str(ip_str).strip().split(".")
        if len(parts) != 4:
            raise ValueError(f"Expected 4 octets, got {len(parts)}")
        octets = [int(p) for p in parts]
        if any(o < 0 or o > 255 for o in octets):
            raise ValueError("Octet out of 0–255 range")
        return (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3]
    except Exception:                           # noqa: BLE001
        return 0


def _encode_with_fallback(
    series: pd.Series,
    known_classes: np.ndarray,
    col_name: str,
) -> pd.Series:
    """
    Encode *series* using a fixed mapping derived from *known_classes*
    (the LabelEncoder.classes_ array stored inside the model bundle).

    Unseen values (labels the model was never trained on) are mapped to -1
    rather than crashing.  The model will still produce a prediction; the
    unusual encoding acts as an implicit "unknown" signal.
    """
    mapping = {cls: idx for idx, cls in enumerate(known_classes)}
    encoded = (
        series.astype(str).str.strip().str.lower()
              .map(mapping)
              .fillna(-1)
              .astype(int)
    )

    unseen = series[encoded == -1].unique()
    if len(unseen):
        print(
            f"  [!] '{col_name}': {len(unseen)} unseen value(s) mapped to -1 → "
            + ", ".join(str(v) for v in unseen[:5])
            + (" …" if len(unseen) > 5 else ""),
            file=sys.stderr,
        )

    return encoded


def preprocess_new_logs(df_raw: pd.DataFrame, model_meta: dict) -> pd.DataFrame:
    """
    Apply the same feature-engineering steps used in preprocess.py.

    Parameters
    ----------
    df_raw     : Raw DataFrame from new_logs.csv (columns normalised to
                 lower-case, stripped).
    model_meta : Metadata bundle stored alongside the model, containing
                 the original LabelEncoder class arrays so unseen values
                 are handled gracefully.

    Returns
    -------
    DataFrame with exactly the columns in FEATURE_COLUMNS, in that order.
    """
    df = df_raw.copy()

    # -- timestamp → hour_of_day -------------------------------------------
    df["timestamp_parsed"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )
    nat_count = df["timestamp_parsed"].isna().sum()
    if nat_count:
        print(
            f"  [!] {nat_count} timestamp(s) could not be parsed — hour set to -1",
            file=sys.stderr,
        )
    df["hour_of_day"] = df["timestamp_parsed"].dt.hour.fillna(-1).astype(int)

    # -- event → event_encoded (using training-time classes) ---------------
    df["event_encoded"] = _encode_with_fallback(
        df["event"], model_meta["event_classes"], "event"
    )

    # -- user → user_encoded -----------------------------------------------
    df["user_encoded"] = _encode_with_fallback(
        df["user"], model_meta["user_classes"], "user"
    )

    # -- ip → ip_int -------------------------------------------------------
    df["ip_int"] = df["ip"].apply(_ip_to_int)

    # -- status flags -------------------------------------------------------
    status_norm = df["status"].astype(str).str.strip().str.lower()
    df["failed_login_flag"]  = (status_norm == "failed").astype(int)
    df["success_login_flag"] = (status_norm == "success").astype(int)

    # Return exactly the columns the model expects, in training order
    return df[FEATURE_COLUMNS].copy()


# ---------------------------------------------------------------------------
# Step 1 — Load model
# ---------------------------------------------------------------------------

def load_model(path: Path) -> tuple:
    """
    Load the joblib bundle from *path*.

    The bundle may be either:
      • A raw sklearn estimator  (legacy — no metadata)
      • A dict  {"model": clf, "meta": {...}}  (preferred — includes encoder info)

    Returns
    -------
    (clf, model_meta)   where model_meta may be an empty dict for legacy bundles.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Run train_model.py first to produce model.pkl."
        )

    bundle = joblib.load(path)

    if isinstance(bundle, dict) and "model" in bundle:
        clf        = bundle["model"]
        model_meta = bundle.get("meta", {})
    else:
        # Legacy raw-estimator bundle — derive minimal metadata from the
        # estimator itself (classes only; no encoder info available).
        clf        = bundle
        model_meta = {}
        print(
            "  [!] model.pkl contains a raw estimator without encoder metadata.\n"
            "      Unseen event/user values cannot be matched to training classes.\n"
            "      Re-run train_model.py with the updated bundle format for best results.",
            file=sys.stderr,
        )

    # Provide safe fallbacks when metadata is absent
    model_meta.setdefault("event_classes", np.array([], dtype=object))
    model_meta.setdefault("user_classes",  np.array([], dtype=object))

    return clf, model_meta


# ---------------------------------------------------------------------------
# Step 2 — Load new logs
# ---------------------------------------------------------------------------

def load_new_logs(path: Path) -> pd.DataFrame:
    """
    Load new_logs.csv, validate columns, and normalise column names.

    Raises
    ------
    FileNotFoundError : CSV missing.
    ValueError        : Required columns absent or file is empty.
    """
    if not path.exists():
        raise FileNotFoundError(f"New-log file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"No records found in {path}")

    df.columns = df.columns.str.strip().str.lower()

    missing = REQUIRED_INPUT_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"new_logs.csv is missing required columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )

    return df


# ---------------------------------------------------------------------------
# Step 3 — Run inference
# ---------------------------------------------------------------------------

def run_inference(
    clf,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run predict() and predict_proba(), returning (predictions, confidences).

    confidence = probability of the *predicted* class (not always class-1),
    giving an intuitive measure of how certain the model is about each row.
    """
    predictions = clf.predict(X)
    probabilities = clf.predict_proba(X)          # shape (n, n_classes)

    # Confidence = probability of the class that was actually predicted
    predicted_class_idx = predictions.astype(int)
    confidences = probabilities[np.arange(len(predictions)), predicted_class_idx]

    return predictions, confidences


# ---------------------------------------------------------------------------
# Step 4 — Build and save output
# ---------------------------------------------------------------------------

def build_output(
    df_raw: pd.DataFrame,
    predictions: np.ndarray,
    confidences: np.ndarray,
) -> pd.DataFrame:
    """
    Assemble the final output DataFrame with the required columns.
    """
    out = pd.DataFrame({
        "timestamp":  df_raw["timestamp"].values,
        "event":      df_raw["event"].values,
        "ip":         df_raw["ip"].values,
        "prediction": predictions,
        "confidence": np.round(confidences, 6),
    })

    # Human-readable label alongside numeric prediction
    out.insert(4, "prediction_label", out["prediction"].map(LABEL_NAMES))

    return out


def save_output(df_out: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(path, index=False)
    return path.resolve()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    sep = "─" * 62

    # ── 1. Load model ───────────────────────────────────────────────────────
    print(f"\n[1/4] Loading model from '{MODEL_PATH}' …")
    clf, model_meta = load_model(MODEL_PATH)
    n_features = clf.n_features_in_
    n_classes  = len(clf.classes_)
    print(f"      Estimator  : {type(clf).__name__}")
    print(f"      Features   : {n_features}  |  Classes: {n_classes}  "
          f"({[LABEL_NAMES.get(c, c) for c in clf.classes_]})")

    # ── 2. Load new logs ────────────────────────────────────────────────────
    print(f"\n[2/4] Loading new logs from '{INPUT_PATH}' …")
    df_raw = load_new_logs(INPUT_PATH)
    print(f"      {len(df_raw):,} records loaded  |  "
          f"Columns: {list(df_raw.columns)}")

    # ── 3. Preprocess ───────────────────────────────────────────────────────
    print(f"\n[3/4] Preprocessing with training-time feature pipeline …")
    X = preprocess_new_logs(df_raw, model_meta)
    print(f"      Feature matrix : {X.shape[0]:,} rows × {X.shape[1]} columns")
    print(f"      Columns        : {list(X.columns)}")

    # ── 4. Predict ──────────────────────────────────────────────────────────
    print(f"\n[4/4] Running inference …")
    predictions, confidences = run_inference(clf, X)

    n_total    = len(predictions)
    n_anomaly  = int((predictions == 1).sum())
    n_normal   = n_total - n_anomaly
    avg_conf   = float(confidences.mean())

    df_out = build_output(df_raw, predictions, confidences)
    saved_path = save_output(df_out, OUTPUT_PATH)

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n  {sep}")
    print(f"  {'PREDICTION SUMMARY':^60}")
    print(f"  {sep}")
    print(f"  Records processed  : {n_total:,}")
    print(f"  Anomalies detected : {n_anomaly:,}  "
          f"({n_anomaly / n_total * 100:.1f} %)")
    print(f"  Normal events      : {n_normal:,}  "
          f"({n_normal / n_total * 100:.1f} %)")
    print(f"  Avg. confidence    : {avg_conf:.4f}")
    print(f"  {sep}")

    # Top anomalous rows by confidence
    anomalies = df_out[df_out["prediction"] == 1].nlargest(5, "confidence")
    if not anomalies.empty:
        print(f"\n  Top anomalies by confidence:")
        for _, row in anomalies.iterrows():
            print(f"    [{row['confidence']:.4f}]  {row['event']:<20}  "
                  f"{row['ip']:<18}  {row['timestamp']}")

    print(f"\n  Output file: {saved_path}")
    print(f"  {sep}\n")


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        run_pipeline()
    except FileNotFoundError as exc:
        print(f"\n[!] File error: {exc}\n", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"\n[!] Data error: {exc}\n", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:                    # noqa: BLE001
        print(f"\n[!] Unexpected error: {exc}\n", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()