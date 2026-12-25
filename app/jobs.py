"""What the web page shows: jobs and the progress of each stage."""
import json
import time
import uuid

from .db import Database

STAGES = ["extract", "transcribe", "translate", "synthesize", "align", "merge"]
DUB_ONLY = {"synthesize", "align"}


def next_stage(stage: str, dubbing: bool) -> str | None:
    """Subtitles-only jobs jump from translate straight to merge."""
    for s in STAGES[STAGES.index(stage) + 1:]:
        if dubbing or s not in DUB_ONLY:
            return s
    return None


class JobStore:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def create(self, job_id, filename, input_key, source, target, voice):
        now = time.time()
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO jobs(id,filename,input_key,source,target,voice,"
                "status,created_at,updated_at) VALUES(?,?,?,?,?,?,'queued',?,?)",
                (job_id, filename, input_key, source, target, voice, now, now))
            for s in STAGES:
                skipped = voice is None and s in DUB_ONLY
                c.execute("INSERT INTO stages(job_id,stage,status) VALUES(?,?,?)",
                          (job_id, s, "skipped" if skipped else "waiting"))

    def get(self, job_id) -> dict | None:
        rows = self.db.query("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not rows:
            return None
        job = rows[0]
        job["warnings"] = json.loads(job["warnings"])
        stages = {r["stage"]: r for r in
                  self.db.query("SELECT * FROM stages WHERE job_id=?", (job_id,))}
        job["stages"] = [stages[s] for s in STAGES if s in stages]
        return job

    def list(self) -> list[dict]:
        return self.db.query("SELECT id,filename,source,target,voice,detected,status,error,"
                             "created_at FROM jobs ORDER BY created_at DESC LIMIT 100")

    def update(self, job_id, **fields):
        allowed = {"status", "detected", "duration", "error"}
        assert set(fields) <= allowed
        sets = ",".join(f"{k}=?" for k in fields)
        with self.db.tx() as c:
            c.execute(f"UPDATE jobs SET {sets}, updated_at=? WHERE id=?",
                      (*fields.values(), time.time(), job_id))

    def add_warning(self, job_id, text):
        with self.db.tx() as c:
            row = c.execute("SELECT warnings FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return
            items = json.loads(row["warnings"])
            if text not in items:
                items.append(text)
                c.execute("UPDATE jobs SET warnings=? WHERE id=?",
                          (json.dumps(items, ensure_ascii=False), job_id))

    def stage_status(self, job_id, stage) -> str | None:
        r = self.db.query("SELECT status FROM stages WHERE job_id=? AND stage=?", (job_id, stage))
        return r[0]["status"] if r else None

    def set_stage(self, job_id, stage, status, progress=None, message=""):
        now = time.time()
        with self.db.tx() as c:
            c.execute(
                "UPDATE stages SET status=?, message=?, progress=COALESCE(?,progress),"
                " started_at=CASE WHEN ?='running' THEN ? ELSE started_at END,"
                " finished_at=CASE WHEN ? IN ('done','failed') THEN ? ELSE NULL END"
                " WHERE job_id=? AND stage=?",
                (status, message, progress, status, now, status, now, job_id, stage))

    def progress(self, job_id, stage, value, message=""):
        with self.db.tx() as c:
            c.execute("UPDATE stages SET progress=?, message=? WHERE job_id=? AND stage=?"
                      " AND status='running'",
                      (max(0.0, min(1.0, value)), message, job_id, stage))

    def delete(self, job_id):
        with self.db.tx() as c:
            c.execute("DELETE FROM stages WHERE job_id=?", (job_id,))
            c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
