"""
train_model.py — analysis_layer
Trains a RandomForestClassifier on preprocessed log features, evaluates it,
and persists the fitted model as model.pkl.

Pipeline
--------
1. Load   : dataset/processed_features.csv
2. Split  : X (features) / y (anomaly_flag label), then train/test split
3. Train  : RandomForestClassifier(n_estimators=200, random_state=42)
4. Evaluate: accuracy score + full classification report
5. Save   : model.pkl  (via joblib.dump)
"""

import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INPUT_PATH  = Path("AI Model/Dataset/processed_features.csv")
MODEL_PATH  = Path("AI Model/Model/model.pkl")

LABEL_COLUMN   = "anomaly_flag"
TEST_SIZE      = 0.2        # 80 / 20 train-test split
RANDOM_STATE   = 42
N_ESTIMATORS   = 200

# Human-readable class names for the classification report
TARGET_NAMES = ["normal (0)", "anomaly (1)"]


# ---------------------------------------------------------------------------
# Step 1 — Load
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> pd.DataFrame:
    """
    Load the processed feature CSV and validate its contents.

    Raises
    ------
    FileNotFoundError : CSV does not exist.
    ValueError        : Label column is missing or dataset is empty.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}\n"
            "Run preprocess.py first to generate the feature CSV."
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Label column '{LABEL_COLUMN}' not found in {path}.\n"
            f"Available columns: {list(df.columns)}"
        )

    return df


# ---------------------------------------------------------------------------
# Step 2 — Split
# ---------------------------------------------------------------------------

def split_features_labels(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Separate feature matrix X from label vector y, then apply a
    stratified 80/20 train-test split.

    Stratification preserves the anomaly ratio in both partitions,
    which matters for imbalanced security log datasets.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[LABEL_COLUMN])
    y = df[LABEL_COLUMN]

    # Stratify only when both classes are present
    stratify = y if y.nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Step 3 — Train
# ---------------------------------------------------------------------------

def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """
    Fit a RandomForestClassifier with the required hyperparameters.

    class_weight='balanced' compensates for skewed anomaly ratios without
    requiring manual oversampling.

    Returns
    -------
    Fitted RandomForestClassifier.
    """
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        class_weight="balanced",    # handles anomaly class imbalance gracefully
        n_jobs=-1,                  # use all available CPU cores
    )

    clf.fit(X_train, y_train)
    return clf


# ---------------------------------------------------------------------------
# Step 4 — Evaluate
# ---------------------------------------------------------------------------

def evaluate(
    clf: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
) -> float:
    """
    Print accuracy, a full classification report, and the top feature
    importances derived from the forest.

    Returns
    -------
    Accuracy score (float, 0–1).
    """
    y_pred   = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(
        y_test, y_pred,
        target_names=TARGET_NAMES,
        zero_division=0,
    )

    sep = "─" * 62

    print(f"\n  {sep}")
    print(f"  {'EVALUATION RESULTS':^60}")
    print(f"  {sep}")
    print(f"  Test samples     : {len(y_test):,}")
    print(f"  Accuracy         : {accuracy:.4f}  ({accuracy * 100:.2f} %)")
    print(f"  {sep}")
    print(f"  Classification Report\n")
    for line in report.splitlines():
        print(f"    {line}")

    # Feature importances (top 5)
    importances = sorted(
        zip(feature_names, clf.feature_importances_),
        key=lambda t: t[1],
        reverse=True,
    )
    print(f"\n  Top feature importances:")
    for rank, (feat, imp) in enumerate(importances[:5], 1):
        bar = "█" * int(imp * 40)
        print(f"    {rank}. {feat:<22} {imp:.4f}  {bar}")

    print(f"  {sep}\n")

    return accuracy


# ---------------------------------------------------------------------------
# Step 5 — Save
# ---------------------------------------------------------------------------

def save_model(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
    return path.resolve()
    """
    Persist the fitted classifier to *path* using joblib compression.

    joblib is preferred over pickle for sklearn estimators because it
    handles large NumPy arrays (the forest's node arrays) efficiently.

    Returns
    -------
    Resolved absolute path of the saved file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, path, compress=3)   # compress=3 → good size/speed balance
    return path.resolve()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    """Execute the full load → split → train → evaluate → save pipeline."""

    # ── 1. Load ─────────────────────────────────────────────────────────────
    print(f"\n[1/5] Loading dataset from '{INPUT_PATH}' …")
    df = load_dataset(INPUT_PATH)
    print(f"      {len(df):,} rows × {len(df.columns)} columns loaded")

    label_counts = df[LABEL_COLUMN].value_counts().to_dict()
    print(f"      Label distribution: normal={label_counts.get(0, 0):,}  "
          f"anomaly={label_counts.get(1, 0):,}")

    # ── 2. Split ─────────────────────────────────────────────────────────────
    print(f"\n[2/5] Splitting into train / test sets  "
          f"({int((1 - TEST_SIZE)*100)} / {int(TEST_SIZE*100)}) …")
    X_train, X_test, y_train, y_test = split_features_labels(df)
    print(f"      Train : {len(X_train):,} samples")
    print(f"      Test  : {len(X_test):,} samples")
    print(f"      Features used: {list(X_train.columns)}")

    # ── 3. Train ─────────────────────────────────────────────────────────────
    print(f"\n[3/5] Training RandomForestClassifier  "
          f"(n_estimators={N_ESTIMATORS}, random_state={RANDOM_STATE}) …")
    t0  = time.perf_counter()
    clf = train(X_train, y_train)
    elapsed = time.perf_counter() - t0
    print(f"      Training complete in {elapsed:.2f}s  "
          f"({N_ESTIMATORS} trees across {clf.n_features_in_} features)")

    # ── 4. Evaluate ───────────────────────────────────────────────────────────
    print(f"\n[4/5] Evaluating on held-out test set …")
    accuracy = evaluate(clf, X_test, y_test, list(X_train.columns))

    # ── 5. Save ───────────────────────────────────────────────────────────────
    print(f"[5/5] Saving model to '{MODEL_PATH}' …")

    raw_df = pd.read_csv(Path("AI Model/Dataset/raw_logs.csv"))
    raw_df.columns = raw_df.columns.str.strip().str.lower()

    model_bundle = {
        "model": clf,
        "meta": {
            "event_classes": LabelEncoder().fit(
                raw_df["event"].astype(str).str.strip().str.lower()
            ).classes_,
            "user_classes": LabelEncoder().fit(
                raw_df["user"].astype(str).str.strip().str.lower()
            ).classes_,
        }
    }

    saved_path = save_model(model_bundle, MODEL_PATH)
    size_kb    = saved_path.stat().st_size / 1024

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'═' * 62}")
    print(f"  Model training complete")
    print(f"  Accuracy  : {accuracy:.4f}  ({accuracy * 100:.2f} %)")
    print(f"  Model path: {saved_path}  ({size_kb:.1f} KB)")
    print(f"{'═' * 62}\n")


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