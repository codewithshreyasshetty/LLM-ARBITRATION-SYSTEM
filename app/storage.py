"""SQLite-backed audit trail for every arbitration run."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from app.models import Verdict

DB_PATH = os.environ.get("ARBITRATION_DB_PATH", os.path.join(os.path.dirname(__file__), "..", "arbitration.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS arbitrations (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    output_text TEXT NOT NULL,
    original_prompt TEXT,
    overall_score REAL NOT NULL,
    confidence REAL NOT NULL,
    verdict_json TEXT NOT NULL
);
"""


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _conn() as conn:
        conn.execute(_SCHEMA)


def save_verdict(verdict: Verdict, output_text: str, original_prompt: str | None) -> None:
    with _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO arbitrations "
            "(id, created_at, output_text, original_prompt, overall_score, confidence, verdict_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                verdict.id,
                verdict.created_at.isoformat(),
                output_text,
                original_prompt,
                verdict.overall_score,
                verdict.confidence,
                verdict.model_dump_json(),
            ),
        )


def get_verdict(arbitration_id: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT verdict_json FROM arbitrations WHERE id = ?", (arbitration_id,)).fetchone()
        return json.loads(row["verdict_json"]) if row else None


def list_verdicts(limit: int = 100) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, created_at, output_text, overall_score, confidence "
            "FROM arbitrations ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def all_verdicts_full() -> list[dict]:
    with _conn() as conn:
        rows = conn.execute("SELECT verdict_json FROM arbitrations").fetchall()
        return [json.loads(r["verdict_json"]) for r in rows]
