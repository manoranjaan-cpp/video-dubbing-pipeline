"""One worker process per stage:  python -m app.worker <stage> <parent pid>"""
import logging
import logging.handlers
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import config
from .bus import CRASH_ERROR, EventBus, get_bus
from .core import Context, JobGone, PipelineError
from .db import Database
from .jobs import STAGES, JobStore, next_stage
from .storage import Storage, get_storage

log = logging.getLogger("worker")


def process_one(stage: str, handler, bus: EventBus, jobs: JobStore, storage: Storage) -> bool:
    """Handle one event. Returns False when there was nothing to do."""
    event = bus.claim(stage)
    if event is None:
        return False
    job = jobs.get(event.job_id)
    if job is None:
        bus.ack(event)
        return True

    def finish():
        # Order matters. If we crash between these steps the event is delivered
        # again, the stage is seen as done, and only the missing steps repeat.
        following = next_stage(stage, job["voice"] is not None)
        if following:
            bus.publish(following, job["id"])
        else:
            jobs.update(job["id"], status="done", error=None)
        bus.ack(event)

    if jobs.stage_status(job["id"], stage) == "done":
        log.info("job=%s duplicate event ignored, stage already done", job["id"])
        finish()
        return True

    log.info("job=%s start attempt=%d", job["id"], event.attempts)
    started = time.time()
    lost, stop = threading.Event(), threading.Event()

    def beat():
        while not stop.wait(config.HEARTBEAT_SECONDS):
            try:
                if not bus.heartbeat(event):
                    lost.set()
                    return
            except Exception:
                log.exception("heartbeat failed")

    threading.Thread(target=beat, daemon=True).start()
    tmp = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=config.TMP_DIR))
    try:
        jobs.update(job["id"], status="running", error=None)
        jobs.set_stage(job["id"], stage, "running", 0.0)
        ctx = Context(job, stage, jobs, storage, tmp, lost, lambda: bus.heartbeat(event))
        handler(ctx)
        ctx.check()
        jobs.set_stage(job["id"], stage, "done", 1.0)
        finish()
        log.info("job=%s done in %.1fs", job["id"], time.time() - started)
    except JobGone:
        log.warning("job=%s cancelled (deleted or taken over)", job["id"])
    except Exception as e:
        permanent = isinstance(e, PipelineError)
        if permanent:
            log.error("job=%s failed: %s", job["id"], e)
        else:
            log.exception("job=%s failed attempt=%d", job["id"], event.attempts)
        text = str(e) if permanent else f"{type(e).__name__}: {e}"
        outcome = bus.fail(event, text, retry=not permanent)
        if outcome == "retry":
            jobs.set_stage(job["id"], stage, "retrying", None,
                           f"Attempt {event.attempts} failed, trying again. ({text[:300]})")
        elif outcome == "dead":
            jobs.set_stage(job["id"], stage, "failed", None, text)
            jobs.update(job["id"], status="failed", error=text)
            log.error("job=%s moved to dead letters", job["id"])
    finally:
        stop.set()
        shutil.rmtree(tmp, ignore_errors=True)
    return True


def reap(bus: EventBus, jobs: JobStore) -> None:
    for topic, job_id in bus.expire():
        jobs.set_stage(job_id, topic, "failed", None, CRASH_ERROR)
        jobs.update(job_id, status="failed", error=CRASH_ERROR)
        log.error("job=%s stage=%s dead-lettered after repeated crashes", job_id, topic)


def setup_logging(name: str) -> None:
    fmt = logging.Formatter(f"%(asctime)s %(levelname)s [{name}] %(message)s")
    file = logging.handlers.RotatingFileHandler(
        config.LOG_DIR / f"{name}.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    console = logging.StreamHandler()
    for h in (file, console):
        h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[file, console], force=True)
    for noisy in ("httpx", "httpcore", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def exit_with_parent(pid: int) -> None:
    """Never leave a worker running after the app is closed."""
    def watch():
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.OpenProcess.restype = wintypes.HANDLE
            k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            handle = k.OpenProcess(0x00100000, False, pid)   # SYNCHRONIZE
            if handle:
                k.WaitForSingleObject(handle, 0xFFFFFFFF)
        else:
            while os.getppid() == pid:
                time.sleep(1)
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()


def main() -> None:
    stage = sys.argv[1]
    assert stage in STAGES
    setup_logging(stage)
    if len(sys.argv) > 2:
        exit_with_parent(int(sys.argv[2]))
    from . import engines
    from .stages import HANDLERS
    db = Database()
    bus, jobs, storage = get_bus(db), JobStore(db), get_storage()
    log.info("ready")
    idle_since = time.time()
    while True:
        try:
            if stage == STAGES[0]:
                reap(bus, jobs)
            busy = process_one(stage, HANDLERS[stage], bus, jobs, storage)
        except Exception:
            log.exception("queue error")
            busy = False
        if busy:
            idle_since = time.time()
            continue
        if time.time() - idle_since > config.MODEL_IDLE_SECONDS:
            engines.unload()
        time.sleep(config.POLL_SECONDS)


if __name__ == "__main__":
    main()
