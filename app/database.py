import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parent.parent / "history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            prediction TEXT,
            confidence REAL
        )
    """)
    conn.commit()
    conn.close()

def log_prediction(prediction: str, confidence: float):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO predictions (timestamp, prediction, confidence) VALUES (?, ?, ?)",
        (datetime.now().isoformat(), prediction, confidence)
    )
    conn.commit()
    conn.close()

def get_history_counts():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT prediction, COUNT(*) FROM predictions GROUP BY prediction").fetchall()
    conn.close()
    return dict(rows)