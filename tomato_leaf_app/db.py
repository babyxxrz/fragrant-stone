import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY,
                image_name TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                score REAL NOT NULL CHECK (score >= 0 AND score <= 1),
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()


def save_prediction(
    path: Path, image_name: str, model_id: str, model_name: str, predicted_label: str, score: float
) -> dict:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(sqlite3.connect(path)) as connection:
        cursor = connection.execute("""
            INSERT INTO predictions (image_name, model_id, model_name, predicted_label, score, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (image_name, model_id, model_name, predicted_label, score, created_at))
        connection.commit()

    return {
        "id": cursor.lastrowid,
        "image_name": image_name,
        "model_id": model_id,
        "model_name": model_name,
        "predicted_label": predicted_label,
        "score": score,
        "created_at": created_at,
    }


def recent_predictions(path: Path, limit: int) -> list[dict]:
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]
