"""
get_predictions.py
------------------
Flask API endpoint that accepts log data and returns attack prediction results.
Loads model.pkl and delegates preprocessing/prediction to sibling modules
located in ../ai_model/.
"""

import sys
import os
import importlib.util
import logging
from pathlib import Path

import pickle
from flask import Flask, request, jsonify

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path setup – resolve ../ai_model/ relative to this file
# ---------------------------------------------------------------------------
AI_MODEL_DIR = Path(__file__).resolve().parent.parent / "ai_model"

def _load_module(name: str, filepath: Path):
    """Dynamically import a module from an arbitrary filesystem path."""
    spec = importlib.util.spec_from_file_location(name, filepath)
    if spec is None:
        raise ImportError(f"Cannot create module spec for '{filepath}'")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _bootstrap():
    """Load model, preprocess, and predict modules once at startup."""
    model_path = AI_MODEL_DIR / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"model.pkl not found at {model_path}")

    with open(model_path, "rb") as fh:
        model = pickle.load(fh)
    logger.info("model.pkl loaded successfully from %s", model_path)

    preprocess = _load_module("preprocess", AI_MODEL_DIR / "preprocess.py")
    predict_mod = _load_module("predict", AI_MODEL_DIR / "predict.py")

    return model, preprocess, predict_mod


try:
    MODEL, PREPROCESS_MODULE, PREDICT_MODULE = _bootstrap()
    STARTUP_ERROR: Exception | None = None
except Exception as exc:
    MODEL = PREPROCESS_MODULE = PREDICT_MODULE = None  # type: ignore[assignment]
    STARTUP_ERROR = exc
    logger.error("Startup failed: %s", exc)

# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------
app = Flask(__name__)

# Required fields for a valid log entry
REQUIRED_FIELDS = {"timestamp", "event", "user", "ip", "status"}

# Risk-level bucketing – adjust thresholds to match your model's semantics
RISK_THRESHOLDS = {
    "critical": 0.90,
    "high":     0.70,
    "medium":   0.40,
    "low":      0.0,
}


def _confidence_to_risk(confidence: float) -> str:
    """Map a confidence score to a human-readable risk level."""
    for level, threshold in RISK_THRESHOLDS.items():
        if confidence >= threshold:
            return level
    return "low"


@app.route("/predict", methods=["POST"])
def get_predictions():
    """
    POST /predict
    Body (JSON):
        {
          "timestamp": "2025-01-15T12:34:56Z",
          "event":     "login_failure",
          "user":      "alice",
          "ip":        "192.168.1.42",
          "status":    "403"
        }
    Returns:
        {
          "prediction":  "suspicious",
          "confidence":  0.93,
          "risk_level":  "high"
        }
    """
    # ------------------------------------------------------------------
    # 1. Guard: model must have loaded successfully
    # ------------------------------------------------------------------
    if STARTUP_ERROR is not None:
        logger.error("Request rejected – model unavailable: %s", STARTUP_ERROR)
        return jsonify({
            "error": "Model not available",
            "detail": str(STARTUP_ERROR),
        }), 503

    # ------------------------------------------------------------------
    # 2. Parse and validate request body
    # ------------------------------------------------------------------
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    try:
        payload = request.get_json(force=True, silent=False)
    except Exception:
        return jsonify({"error": "Malformed JSON in request body"}), 400

    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    missing = REQUIRED_FIELDS - payload.keys()
    if missing:
        return jsonify({
            "error": "Missing required fields",
            "missing_fields": sorted(missing),
        }), 422

    # ------------------------------------------------------------------
    # 3. Preprocess – delegate to ../ai_model/preprocess.py
    #    Expected contract:  features = preprocess.preprocess(log: dict) -> Any
    # ------------------------------------------------------------------
    try:
        features = PREPROCESS_MODULE.preprocess(payload)
    except AttributeError:
        logger.exception("preprocess.py must expose a 'preprocess(log)' function")
        return jsonify({"error": "Preprocessing module misconfigured"}), 500
    except Exception as exc:
        logger.exception("Preprocessing failed for payload %s", payload)
        return jsonify({"error": "Preprocessing failed", "detail": str(exc)}), 500

    # ------------------------------------------------------------------
    # 4. Predict – delegate to ../ai_model/predict.py
    #    Expected contract:
    #      result = predict.predict(model, features) -> {"label": str, "confidence": float}
    # ------------------------------------------------------------------
    try:
        result = PREDICT_MODULE.predict(MODEL, features)
    except AttributeError:
        logger.exception("predict.py must expose a 'predict(model, features)' function")
        return jsonify({"error": "Prediction module misconfigured"}), 500
    except Exception as exc:
        logger.exception("Prediction failed for features %s", features)
        return jsonify({"error": "Prediction failed", "detail": str(exc)}), 500

    # ------------------------------------------------------------------
    # 5. Validate prediction result structure
    # ------------------------------------------------------------------
    if not isinstance(result, dict) or "label" not in result or "confidence" not in result:
        logger.error("predict() returned unexpected structure: %s", result)
        return jsonify({"error": "Prediction result has unexpected structure"}), 500

    label: str = str(result["label"])
    try:
        confidence: float = float(result["confidence"])
    except (TypeError, ValueError):
        logger.error("Non-numeric confidence value: %s", result.get("confidence"))
        return jsonify({"error": "Confidence score must be numeric"}), 500

    if not 0.0 <= confidence <= 1.0:
        logger.warning("Confidence %s outside [0, 1] – clamping", confidence)
        confidence = max(0.0, min(1.0, confidence))

    risk_level = _confidence_to_risk(confidence)

    logger.info(
        "Prediction complete | label=%s confidence=%.4f risk=%s ip=%s",
        label, confidence, risk_level, payload.get("ip"),
    )

    return jsonify({
        "prediction": label,
        "confidence": round(confidence, 4),
        "risk_level": risk_level,
    }), 200


# ---------------------------------------------------------------------------
# Health-check (optional but useful for orchestration/load balancers)
# ---------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    if STARTUP_ERROR:
        return jsonify({"status": "unhealthy", "detail": str(STARTUP_ERROR)}), 503
    return jsonify({"status": "ok"}), 200


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)