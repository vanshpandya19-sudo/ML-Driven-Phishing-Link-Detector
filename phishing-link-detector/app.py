"""
app.py
------
Entry point for the Phishing Link Detector Flask API.

Usage
-----
    python app.py

Then test with:
    curl -X POST http://127.0.0.1:5000/predict \
         -H "Content-Type: application/json" \
         -d '{"url": "http://secure-login.paypal.tk/verify/account"}'
"""

import os
import sys

# Ensure project root is on PYTHONPATH
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, jsonify
from api.routes import api
from src.database import init_db

# ── App factory ───────────────────────────────────────────────────────────────

def create_app():
    app = Flask(__name__)

    # Initialise database (creates table if absent)
    init_db()

    # Register API blueprint
    app.register_blueprint(api)

    # ── Root route — quick reference ──────────────────────────────────────────
    @app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "project"  : "Phishing Link Detector",
            "version"  : "1.0.0",
            "endpoints": {
                "GET  /health"         : "API liveness check",
                "POST /predict"        : "Predict single URL",
                "POST /predict/batch"  : "Predict multiple URLs",
                "GET  /history"        : "View recent predictions",
                "GET  /stats"          : "Aggregate statistics",
            },
            "example_request": {
                "method" : "POST",
                "url"    : "/predict",
                "body"   : {"url": "https://google.com"},
            }
        })

    # ── Generic error handlers ────────────────────────────────────────────────
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": "Method not allowed"}), 405

    return app


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀  Phishing Detector API running → http://127.0.0.1:{port}")
    app.run(debug=False, host="0.0.0.0", port=port)
