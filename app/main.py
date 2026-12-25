"""Starts everything:  python -m app.main"""
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser

from . import config
from .bus import get_bus
from .db import Database
from .jobs import STAGES, JobStore
from .storage import get_storage
from .worker import setup_logging

log = logging.getLogger("main")


def start_worker(stage: str) -> subprocess.Popen:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen([sys.executable, "-m", "app.worker", stage, str(os.getpid())],
                            cwd=config.ROOT, env=env, stdin=subprocess.DEVNULL)


def supervise(workers: dict, stop: threading.Event) -> None:
    while not stop.wait(2):
        for stage, p in workers.items():
            if p.poll() is not None:
                log.error("worker %s stopped (code %s), restarting it", stage, p.returncode)
                workers[stage] = start_worker(stage)


def main() -> int:
    setup_logging("server")
    url = f"http://{config.HOST}:{config.PORT}"
    sock = socket.socket()
    if sys.platform == "win32":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        sock.bind((config.HOST, config.PORT))
    except OSError:
        print(f"\nPort {config.PORT} is already in use. The app may already be running: {url}\n"
              "Close the other window first.")
        return 1

    # We hold the port, so no other copy is running: tidy up after a crash.
    db = Database()
    released = get_bus(db).release_all()
    if released:
        log.info("resuming %d interrupted step(s)", released)
    for item in config.TMP_DIR.iterdir():
        shutil.rmtree(item, ignore_errors=True) if item.is_dir() else item.unlink(missing_ok=True)
    known, storage = {j["id"] for j in db.query("SELECT id FROM jobs")}, get_storage()
    for prefix in storage.list_prefixes():
        if prefix not in known:
            storage.delete_prefix(prefix)

    import uvicorn
    from .server import create_app
    workers = {s: start_worker(s) for s in STAGES}
    stop = threading.Event()
    threading.Thread(target=supervise, args=(workers, stop), daemon=True).start()
    print(f"\n  The app is running at {url}\n  Keep this window open. Close it to stop.\n")
    if not os.environ.get("DUB_NO_BROWSER"):
        threading.Timer(1.5, webbrowser.open, [url]).start()
    try:
        uvicorn.Server(uvicorn.Config(create_app(), log_level="warning")).run(sockets=[sock])
    finally:
        stop.set()
        time.sleep(0.1)
        for p in workers.values():
            p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
