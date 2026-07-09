"""
app/services/audit_log.py

Every verification attempt — granted or denied — gets one row here. This
is what turns the kiosk from a stateless "yes/no" endpoint into something
that could actually run a physical access point: you can answer "who
tried to get in at 3am and was denied?" after the fact.

SQLite is deliberately the whole dependency here — this is a single-kiosk
demo. A real multi-kiosk deployment would point these same three
functions at a shared Postgres/MySQL instance instead; nothing outside
this file would need to change.
"""

import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from app.core.config import DB_PATH

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS verification_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    access_point_id TEXT NOT NULL,
    member_id       TEXT NOT NULL,
    member_name     TEXT NOT NULL,
    state           TEXT NOT NULL,
    face_score      REAL NOT NULL,
    granted         INTEGER NOT NULL,
    message         TEXT NOT NULL
);
"""


@contextmanager
def _connection():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_audit_log() -> None:
    with _connection() as conn:
        conn.execute(_SCHEMA)
    logger.info("Audit log ready at %s", DB_PATH)


def log_verification_event(
    access_point_id: str,
    member_id: str,
    member_name: str,
    state: str,
    face_score: float,
    granted: bool,
    message: str,
) -> None:
    with _connection() as conn:
        conn.execute(
            "INSERT INTO verification_events "
            "(timestamp, access_point_id, member_id, member_name, state, face_score, granted, message) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                time.strftime("%Y-%m-%d %H:%M:%S"),
                access_point_id,
                member_id,
                member_name,
                state,
                round(face_score, 4),
                int(granted),
                message,
            ),
        )
    logger.debug("Audit event logged: member_id=%s state=%s granted=%s", member_id, state, granted)


def fetch_recent_events(limit: int = 25) -> list[dict]:
    with _connection() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM verification_events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
