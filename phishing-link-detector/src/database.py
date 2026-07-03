"""
src/database.py
---------------
SQLite helper — stores every prediction the Flask API makes.
The database file is created automatically on first use.
"""

import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                       "phishing_history.db")


def get_connection():
    """Return a new connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # allows dict-like access
    return conn


def init_db():
    """Create the predictions table if it does not already exist."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            url         TEXT    NOT NULL,
            prediction  TEXT    NOT NULL,   -- 'Phishing' or 'Legitimate'
            confidence  REAL    NOT NULL,   -- 0.0 – 1.0
            model_used  TEXT    NOT NULL,
            timestamp   TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    print(f"✅  Database ready at {DB_PATH}")


def save_prediction(url: str, prediction: str,
                    confidence: float, model_used: str):
    """Insert a new prediction record."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO predictions (url, prediction, confidence, model_used, timestamp)
           VALUES (?, ?, ?, ?, ?)""",
        (url, prediction, confidence, model_used,
         datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()


def get_recent_predictions(limit: int = 20) -> list:
    """Return the most recent predictions as a list of dicts."""
    conn = get_connection()
    cursor = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_stats() -> dict:
    """Return basic statistics about stored predictions."""
    conn = get_connection()
    total    = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    phishing = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE prediction='Phishing'"
    ).fetchone()[0]
    legit    = total - phishing
    conn.close()
    return {"total": total, "phishing": phishing, "legitimate": legit}
