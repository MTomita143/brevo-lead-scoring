"""
save scoring at SQLite
"""


import os
import sqlite3

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.schemas import Lead, ScoreResult


DB_PATH = Path(
    os.getenv("SCORE_DB_PATH", "outputs/scores.db")
)


@contextmanager
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id TEXT NOT NULL,
                score INTEGER NOT NULL
                    CHECK(score BETWEEN 1 AND 100),
                rationale TEXT NOT NULL,
                score_version TEXT NOT NULL,
                scored_at TEXT NOT NULL,
                input_snapshot TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_scores_lead_id
            ON scores (lead_id, id DESC)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS deal_mapping (
                lead_id TEXT PRIMARY KEY,
                crm_deal_id TEXT NOT NULL UNIQUE,
                synced_score_id INTEGER
            )
        """)


def save_score(
    lead: Lead,
    result: ScoreResult,
) -> int:

    timestamp = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO scores (
                lead_id,
                score,
                rationale,
                score_version,
                scored_at,
                input_snapshot
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            lead.lead_id,
            result.score,
            result.rationale,
            result.score_version,
            timestamp,
            lead.model_dump_json(),
        ))

        return cursor.lastrowid


def get_latest_score(lead_id: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("""
            SELECT *
            FROM scores
            WHERE lead_id = ?
            ORDER BY id DESC
            LIMIT 1
        """, (lead_id,)).fetchone()

        return dict(row) if row else None


def get_latest_scores() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM scores
            WHERE id IN (
                SELECT MAX(id)
                FROM scores
                GROUP BY lead_id
            )
            ORDER BY lead_id
        """).fetchall()

        return [dict(row) for row in rows]
