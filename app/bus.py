"""Event queue behind a small interface.

Delivery is "at least once": after a crash an event is delivered again, so
workers must be safe to repeat (see worker.py). A Redis Streams version maps
directly: publish=XADD, claim=XREADGROUP/XAUTOCLAIM, ack=XACK.
"""
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass

from . import config
from .db import Database


@dataclass(frozen=True)
class Event:
    id: str
    topic: str
    job_id: str
    attempts: int
    token: str      # proves which delivery this is; stale workers are ignored


class EventBus(ABC):
    @abstractmethod
    def publish(self, topic: str, job_id: str) -> bool:
        """Queue work. Returns False if the same event already exists."""

    @abstractmethod
    def claim(self, topic: str) -> Event | None: ...

    @abstractmethod
    def heartbeat(self, event: Event) -> bool:
        """Extend the lease. False means this worker no longer owns the event."""

    @abstractmethod
    def ack(self, event: Event) -> bool: ...

    @abstractmethod
    def fail(self, event: Event, error: str, retry: bool = True) -> str:
        """Returns 'retry', 'dead' or 'lost'."""

    @abstractmethod
    def expire(self) -> list[tuple[str, str]]:
        """Dead-letter events whose worker crashed on the last attempt.
        Returns their (topic, job_id)."""

    @abstractmethod
    def requeue_dead(self, job_id: str) -> str | None:
        """Give a job's dead event fresh attempts. Returns its topic."""

    @abstractmethod
    def release_all(self) -> int:
        """At startup: hand back events held by workers from a previous run."""

    @abstractmethod
    def dead_letters(self) -> list[dict]: ...

    @abstractmethod
    def delete_job(self, job_id: str) -> None: ...


CRASH_ERROR = "The worker stopped unexpectedly (it may have run out of memory)."


class SQLiteEventBus(EventBus):
    def __init__(self, db: Database, lease: float = config.LEASE_SECONDS,
                 max_attempts: int = config.MAX_ATTEMPTS,
                 delays: list[float] = config.RETRY_DELAYS):
        self.db, self.lease = db, lease
        self.max_attempts, self.delays = max_attempts, delays

    def publish(self, topic, job_id):
        now = time.time()
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO events(id,topic,job_id,status,available_at,created_at,updated_at)"
                " VALUES(?,?,?,'queued',?,?,?)",
                (f"{job_id}:{topic}", topic, job_id, now, now, now))
            return cur.rowcount == 1

    def claim(self, topic):
        now = time.time()
        with self.db.tx() as c:
            row = c.execute(
                "SELECT * FROM events WHERE topic=? AND attempts<? AND ("
                " (status='queued' AND available_at<=?) OR"
                " (status='processing' AND lease_until<?))"
                " ORDER BY created_at LIMIT 1",
                (topic, self.max_attempts, now, now)).fetchone()
            if row is None:
                return None
            token = uuid.uuid4().hex
            c.execute(
                "UPDATE events SET status='processing', attempts=attempts+1,"
                " lease_until=?, lease_token=?, updated_at=? WHERE id=?",
                (now + self.lease, token, now, row["id"]))
            return Event(row["id"], topic, row["job_id"], row["attempts"] + 1, token)

    def _owned(self, event, sql, args) -> bool:
        with self.db.tx() as c:
            cur = c.execute(
                f"UPDATE events SET {sql}, updated_at=? WHERE id=? AND lease_token=?"
                " AND status='processing'",
                (*args, time.time(), event.id, event.token))
            return cur.rowcount == 1

    def heartbeat(self, event):
        return self._owned(event, "lease_until=?", (time.time() + self.lease,))

    def ack(self, event):
        return self._owned(event, "status='done', error=NULL", ())

    def fail(self, event, error, retry=True):
        if retry and event.attempts < self.max_attempts:
            delay = self.delays[min(event.attempts - 1, len(self.delays) - 1)]
            ok = self._owned(event, "status='queued', available_at=?, error=?",
                             (time.time() + delay, error))
            return "retry" if ok else "lost"
        ok = self._owned(event, "status='dead', error=?", (error,))
        return "dead" if ok else "lost"

    def expire(self):
        now = time.time()
        with self.db.tx() as c:
            rows = c.execute(
                "SELECT id,topic,job_id FROM events WHERE attempts>=? AND"
                " ((status='processing' AND lease_until<?) OR status='queued')",
                (self.max_attempts, now)).fetchall()
            for r in rows:
                c.execute("UPDATE events SET status='dead', error=?, updated_at=? WHERE id=?",
                          (CRASH_ERROR, now, r["id"]))
            return [(r["topic"], r["job_id"]) for r in rows]

    def requeue_dead(self, job_id):
        with self.db.tx() as c:
            row = c.execute("SELECT id,topic FROM events WHERE job_id=? AND status='dead'",
                            (job_id,)).fetchone()
            if row is None:
                return None
            c.execute("UPDATE events SET status='queued', attempts=0, available_at=?,"
                      " lease_token=NULL, error=NULL WHERE id=?", (time.time(), row["id"]))
            return row["topic"]

    def release_all(self):
        with self.db.tx() as c:
            return c.execute("UPDATE events SET status='queued', available_at=?, lease_token=NULL"
                             " WHERE status='processing'", (time.time(),)).rowcount

    def dead_letters(self):
        return self.db.query("SELECT id, topic, job_id, attempts, error, updated_at"
                             " FROM events WHERE status='dead' ORDER BY updated_at DESC")

    def delete_job(self, job_id):
        with self.db.tx() as c:
            c.execute("DELETE FROM events WHERE job_id=?", (job_id,))


def get_bus(db: Database | None = None) -> EventBus:
    return SQLiteEventBus(db or Database())
