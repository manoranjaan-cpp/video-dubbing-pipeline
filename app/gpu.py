"""One GPU user at a time. The speech model and the translator do not fit in a
6 GB graphics card together, and they run in separate processes."""
import contextlib
import os
import time

from . import config

LOCK_FILE = config.CACHE_DIR / "gpu.lock"


def _try_lock(f) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


@contextlib.contextmanager
def turn(progress):
    """Wait for the GPU. The system frees the lock by itself if a worker crashes."""
    with open(LOCK_FILE, "a+b") as f:
        while not _try_lock(f):
            progress(0, "Waiting for another video's step to finish")
            time.sleep(0.3)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
