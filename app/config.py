"""Paths and settings. Import this before any AI library: it keeps every cache
inside the project folder so nothing large lands on the C: drive."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DUB_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.environ.get("DUB_MODELS_DIR", ROOT / "models"))
CACHE_DIR = ROOT / ".cache"
LOG_DIR = DATA_DIR / "logs"
DB_PATH = DATA_DIR / "pipeline.db"
STORAGE_DIR = DATA_DIR / "files"
TMP_DIR = DATA_DIR / "tmp"

for _d in (DATA_DIR, MODELS_DIR, CACHE_DIR, LOG_DIR, STORAGE_DIR, TMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TEMP"] = os.environ["TMP"] = str(TMP_DIR)

HOST = "127.0.0.1"
PORT = int(os.environ.get("DUB_PORT", "8000"))

# Queue behaviour
MAX_ATTEMPTS = int(os.environ.get("DUB_MAX_ATTEMPTS", "3"))
RETRY_DELAYS = [3, 15]          # seconds before the 2nd and 3rd attempt
LEASE_SECONDS = 30              # a worker silent for this long is presumed dead
HEARTBEAT_SECONDS = 10
POLL_SECONDS = 0.5
MODEL_IDLE_SECONDS = 180        # free model memory after this long with no work

# Models, pinned to exact versions
WHISPER_REPO = "Systran/faster-whisper-large-v3"
WHISPER_REV = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
M2M_REPO = "michaelfeil/ct2fast-m2m100_1.2B"
M2M_REV = "081c9b82953d4eeb2309daabf2951e395c5dc979"
MADLAD_REPO = "Nextcloud-AI/madlad400-3b-mt-ct2-int8_float32"
MADLAD_REV = "b8da9b9ff845763271d2d494128daf27de122ed3"
INDIC_REPO = "zaidwhys/indictrans2-en-indic-dist-200M-ct2-int8"
INDIC_REV = "abf8512c45febe9cc9fbb30ee781bb3be4f18956"
PIPER_REPO = "rhasspy/piper-voices"
PIPER_REV = "6f75de497640247e030d7607ac2a5fe335b6f8e9"

DEVICE = os.environ.get("DUB_DEVICE", "auto")   # auto, cuda or cpu

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".wmv",
                    ".flv", ".mpg", ".mpeg", ".ts", ".3gp"}


def add_gpu_libraries() -> None:
    """Let CTranslate2 find the NVIDIA DLLs that pip installed in the venv."""
    base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for d in base.glob("*/bin"):
        os.environ["PATH"] = f"{d}{os.pathsep}{os.environ['PATH']}"
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(d))
