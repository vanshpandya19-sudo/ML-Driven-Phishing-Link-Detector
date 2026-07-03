"""
src/predictor.py
----------------
Loads the saved model + scaler and exposes a simple predict() function
that is used by the Flask API.
"""

import os
import pickle
import numpy as np

from src.feature_extractor import extract_features

# Resolve paths relative to project root
_BASE   = os.path.dirname(os.path.dirname(__file__))
_MODELS = os.path.join(_BASE, "models")


def _load_artifacts():
    """Load model, scaler, and metadata from disk (lazy-loaded once)."""
    model_path  = os.path.join(_MODELS, "best_model.pkl")
    scaler_path = os.path.join(_MODELS, "scaler.pkl")
    meta_path   = os.path.join(_MODELS, "model_meta.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model not found. Run 'python src/train_model.py' first."
        )

    with open(model_path,  "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(meta_path,   "rb") as f:
        meta = pickle.load(f)

    return model, scaler, meta


# ── Module-level cache so we only load from disk once ─────────────────────────
_model  = None
_scaler = None
_meta   = None


def _ensure_loaded():
    global _model, _scaler, _meta
    if _model is None:
        _model, _scaler, _meta = _load_artifacts()


def predict(url: str) -> dict:
    """
    Predict whether a URL is phishing or legitimate.

    Parameters
    ----------
    url : str

    Returns
    -------
    dict with keys:
        url        – original URL
        prediction – 'Phishing' or 'Legitimate'
        confidence – probability of the predicted class (0–1)
        model_used – name of the model that made the prediction
    """
    _ensure_loaded()

    features   = extract_features(url).reshape(1, -1)

    # Logistic Regression requires scaled input
    model_name = _meta.get("best_model_name", "Unknown")
    if "Logistic" in model_name:
        features = _scaler.transform(features)

    proba      = _model.predict_proba(features)[0]  # [P(legit), P(phishing)]
    pred_class = int(np.argmax(proba))               # 0 = legit, 1 = phishing
    confidence = float(proba[pred_class])

    label = "Phishing" if pred_class == 1 else "Legitimate"

    return {
        "url"       : url,
        "prediction": label,
        "confidence": round(confidence, 4),
        "model_used": model_name,
    }
