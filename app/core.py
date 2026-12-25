"""Shared by the worker loop and the stages. Kept apart from worker.py, which runs
as a script: a class defined there would exist twice and never match."""
import time
from pathlib import Path

from .jobs import JobStore
from .storage import Storage


class PipelineError(Exception):
    """A problem that trying again will not fix. The text is shown to the user."""


class JobGone(Exception):
    """The job was deleted, or another worker took over the event."""


class Context:
    """Everything a stage handler needs."""

    def __init__(self, job: dict, stage: str, jobs: JobStore, storage: Storage, tmp: Path,
                 lost, still_owner):
        self.job, self.stage, self.jobs, self.storage, self.tmp = job, stage, jobs, storage, tmp
        self._lost, self._still_owner, self._last = lost, still_owner, 0.0

    def key(self, name: str) -> str:
        return f"{self.job['id']}/{name}"

    def fetch(self, name: str) -> Path:
        return self.storage.fetch(self.key(name))

    def publish(self, local: Path, name: str) -> None:
        self.check()
        if not self._still_owner():      # e.g. deleted a moment ago
            raise JobGone()
        self.storage.publish(local, self.key(name))

    def check(self) -> None:
        if self._lost.is_set():
            raise JobGone()

    def progress(self, value: float, message: str = "") -> None:
        self.check()
        if time.time() - self._last > 0.3:
            self._last = time.time()
            self.jobs.progress(self.job["id"], self.stage, value, message)

    def warn(self, text: str) -> None:
        self.jobs.add_warning(self.job["id"], text)
