"""SQLite connection helper and tables."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,             -- same work = same id, so duplicates are dropped
    topic TEXT NOT NULL,
    job_id TEXT NOT NULL,
    status TEXT NOT NULL,            -- queued, processing, done, dead
    attempts INTEGER NOT NULL DEFAULT 0,
    available_at REAL NOT NULL,
    lease_until REAL,
    lease_token TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS events_ready ON events(topic, status, available_at);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    input_key TEXT NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    voice TEXT,
    keep_background INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,            -- queued, running, done, failed
    detected TEXT,
    duration REAL,
    error TEXT,
    warnings TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS stages (
    job_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,            -- waiting, running, retrying, done, failed, skipped
    progress REAL NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    started_at REAL,
    finished_at REAL,
    PRIMARY KEY (job_id, stage)
);
"""


class Database:
    def __init__(self, path: Path = config.DB_PATH):
        self.path = str(path)
        con = self._open()
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)
        finally:
            con.close()

    def _open(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        return con

    @contextmanager
    def tx(self):
        """One all-or-nothing write transaction."""
        con = self._open()
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def query(self, sql: str, args=()) -> list[dict]:
        con = self._open()
        try:
            return [dict(r) for r in con.execute(sql, args).fetchall()]
        finally:
            con.close()
