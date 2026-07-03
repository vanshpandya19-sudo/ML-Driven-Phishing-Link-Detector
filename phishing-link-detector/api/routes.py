"""
api/routes.py
-------------
Flask blueprint containing all API endpoints.
Imported by app.py.
"""

from flask import Blueprint, request, jsonify
from src.predictor import predict
from src.database  import save_prediction, get_recent_predictions, get_stats

api = Blueprint("api", __name__)


# ── Health check ──────────────────────────────────────────────────────────────
@api.route("/health", methods=["GET"])
def health():
    """Simple liveness probe."""
    return jsonify({"status": "ok", "message": "Phishing Detector API is running"})


# ── Main prediction endpoint ──────────────────────────────────────────────────
@api.route("/predict", methods=["POST"])
def predict_url():
    """
    Accepts a JSON body:  { "url": "https://example.com" }
    Returns:
        {
          "url"        : "https://example.com",
          "prediction" : "Legitimate",
          "confidence" : 0.9821,
          "model_used" : "Random Forest",
          "is_phishing": false
        }
    """
    data = request.get_json(silent=True)

    # ── Input validation ──
    if not data or "url" not in data:
        return jsonify({
            "error": "Missing 'url' in request body. "
                     "Send JSON: { \"url\": \"https://example.com\" }"
        }), 400

    url = str(data["url"]).strip()
    if not url:
        return jsonify({"error": "URL cannot be empty."}), 400

    # ── Predict ──
    try:
        result = predict(url)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    # ── Persist to database ──
    save_prediction(
        url        = result["url"],
        prediction = result["prediction"],
        confidence = result["confidence"],
        model_used = result["model_used"],
    )

    result["is_phishing"] = result["prediction"] == "Phishing"
    return jsonify(result), 200


# ── Batch prediction endpoint ─────────────────────────────────────────────────
@api.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Accepts:  { "urls": ["url1", "url2", ...] }
    Returns a list of prediction objects (same format as /predict).
    """
    data = request.get_json(silent=True)

    if not data or "urls" not in data or not isinstance(data["urls"], list):
        return jsonify({
            "error": "Send JSON: { \"urls\": [\"url1\", \"url2\", ...] }"
        }), 400

    urls = [str(u).strip() for u in data["urls"] if str(u).strip()]
    if not urls:
        return jsonify({"error": "urls list is empty."}), 400

    results = []
    for url in urls:
        try:
            r = predict(url)
            r["is_phishing"] = r["prediction"] == "Phishing"
            save_prediction(r["url"], r["prediction"],
                            r["confidence"], r["model_used"])
            results.append(r)
        except Exception as e:
            results.append({"url": url, "error": str(e)})

    return jsonify({"results": results, "count": len(results)}), 200


# ── History endpoint ──────────────────────────────────────────────────────────
@api.route("/history", methods=["GET"])
def history():
    """Return the last N predictions (default 20, max 100)."""
    limit = min(int(request.args.get("limit", 20)), 100)
    rows  = get_recent_predictions(limit)
    return jsonify({"predictions": rows, "count": len(rows)}), 200


# ── Stats endpoint ────────────────────────────────────────────────────────────
@api.route("/stats", methods=["GET"])
def stats():
    """Return aggregate statistics about predictions made so far."""
    return jsonify(get_stats()), 200
