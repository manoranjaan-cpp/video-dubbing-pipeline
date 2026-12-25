"""Queue, retry, dead-letter, duplicate and crash-recovery behaviour."""
import threading
import time

import pytest

from app import worker
from app.bus import SQLiteEventBus
from app.db import Database
from app.jobs import JobStore
from app.storage import LocalStorage
from app.core import PipelineError
from app.worker import process_one


@pytest.fixture
def env(tmp_path):
    db = Database(tmp_path / "t.db")
    bus = SQLiteEventBus(db, lease=0.3, max_attempts=3, delays=[0, 0])
    return bus, JobStore(db), LocalStorage(tmp_path / "files")


def add_job(jobs, voice="v"):
    jobs.create("j1", "a.mp4", "j1/input.mp4", "en", "es", voice)


def test_duplicate_publish_is_dropped(env):
    bus, _, _ = env
    assert bus.publish("extract", "j1") is True
    assert bus.publish("extract", "j1") is False
    assert bus.claim("extract") and bus.claim("extract") is None


def test_only_one_of_many_workers_gets_an_event(env):
    bus, _, _ = env
    bus.publish("extract", "j1")
    got = []
    ts = [threading.Thread(target=lambda: got.append(bus.claim("extract"))) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len([g for g in got if g]) == 1


def test_retry_then_success(env):
    bus, jobs, st = env
    add_job(jobs)
    bus.publish("extract", "j1")
    calls = []

    def flaky(ctx):
        calls.append(1)
        if len(calls) < 3:
            raise OSError("temporary")
    for _ in range(3):
        assert process_one("extract", flaky, bus, jobs, st)
    assert len(calls) == 3
    assert jobs.stage_status("j1", "extract") == "done"
    assert bus.claim("transcribe").job_id == "j1"


def test_dead_letter_after_three_attempts_and_manual_retry(env):
    bus, jobs, st = env
    add_job(jobs)
    bus.publish("extract", "j1")

    def broken(ctx):
        raise OSError("disk trouble")
    for _ in range(3):
        process_one("extract", broken, bus, jobs, st)
    assert process_one("extract", broken, bus, jobs, st) is False
    assert jobs.get("j1")["status"] == "failed"
    assert "disk trouble" in bus.dead_letters()[0]["error"]
    assert bus.requeue_dead("j1") == "extract"
    process_one("extract", lambda ctx: None, bus, jobs, st)
    assert jobs.stage_status("j1", "extract") == "done"
    assert bus.dead_letters() == []


def test_permanent_error_is_not_retried(env):
    bus, jobs, st = env
    add_job(jobs)
    bus.publish("extract", "j1")

    def bad(ctx):
        raise PipelineError("No sound in this video")
    process_one("extract", bad, bus, jobs, st)
    assert jobs.get("j1")["error"] == "No sound in this video"
    assert bus.dead_letters()[0]["attempts"] == 1


def test_crashed_worker_is_replaced_and_its_late_ack_ignored(env):
    bus, _, _ = env
    bus.publish("extract", "j1")
    first = bus.claim("extract")
    time.sleep(0.4)
    second = bus.claim("extract")
    assert second and second.token != first.token
    assert bus.ack(first) is False and bus.heartbeat(first) is False
    assert bus.fail(first, "x") == "lost"
    assert bus.ack(second) is True


def test_repeated_crashes_are_dead_lettered(env):
    bus, jobs, _ = env
    add_job(jobs)
    bus.publish("extract", "j1")
    for _ in range(3):
        assert bus.claim("extract")
        time.sleep(0.35)
    assert bus.claim("extract") is None
    worker.reap(bus, jobs)
    assert jobs.get("j1")["status"] == "failed"


def test_crash_after_done_before_publish_does_not_redo_work(env):
    bus, jobs, st = env
    add_job(jobs)
    bus.publish("extract", "j1")
    jobs.set_stage("j1", "extract", "done", 1.0)      # crashed right after this

    def must_not_run(ctx):
        raise AssertionError("work was repeated")
    process_one("extract", must_not_run, bus, jobs, st)
    assert bus.claim("transcribe")


def test_subtitles_only_skips_speech_stages(env):
    bus, jobs, st = env
    add_job(jobs, voice=None)
    bus.publish("translate", "j1")
    process_one("translate", lambda c: None, bus, jobs, st)
    assert bus.claim("synthesize") is None
    assert bus.claim("merge")


def test_deleted_job_is_dropped(env):
    bus, jobs, st = env
    bus.publish("extract", "ghost")
    assert process_one("extract", lambda c: 1 / 0, bus, jobs, st)
    assert bus.dead_letters() == []


def test_storage_rejects_escaping_paths(env):
    _, _, st = env
    for bad in ("../x", "a/../../x", "", "C:/x", "a\\b", "."):
        with pytest.raises(ValueError):
            st.fetch(bad)


def test_real_worker_process_does_not_retry_permanent_errors(tmp_path):
    """Runs the worker the way the app does, as its own process."""
    import os
    import subprocess
    import sys
    from app import config
    db = Database(tmp_path / "pipeline.db")
    bus, jobs, st = SQLiteEventBus(db), JobStore(db), LocalStorage(tmp_path / "files")
    bad = tmp_path / "x"
    bad.write_bytes(b"this is not a video")
    st.publish(bad, "j1/input.mp4")
    add_job(jobs)
    bus.publish("extract", "j1")
    p = subprocess.Popen([sys.executable, "-m", "app.worker", "extract"], cwd=config.ROOT,
                         env={**os.environ, "DUB_DATA_DIR": str(tmp_path)})
    try:
        for _ in range(100):
            if bus.dead_letters():
                break
            time.sleep(0.2)
    finally:
        p.kill()
    assert bus.dead_letters()[0]["attempts"] == 1
    assert "could not be read as a video" in jobs.get("j1")["error"]
