"""Downloads a model the first time it is needed: resumable, checked, on E:."""
import hashlib
import json
import logging
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import config

log = logging.getLogger("download")


class DownloadError(Exception):
    pass


def _open(url: str, start: int = 0):
    req = urllib.request.Request(url, headers={"User-Agent": "local-dubbing-app"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    try:
        return urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        raise DownloadError(f"The model server answered with error {e.code} for {url}") from e
    except OSError as e:
        raise DownloadError("Could not reach huggingface.co to download a model. "
                            "Check your internet connection.") from e


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def ensure(repo: str, rev: str, files: list[str], folder: str, label: str, progress) -> Path:
    """Return the local folder holding `files`, downloading what is missing.
    progress(fraction, message) is called while downloading."""
    dest = config.MODELS_DIR / folder
    names = {f: dest / f.rsplit("/", 1)[-1] for f in files}
    if all(p.is_file() for p in names.values()):
        return dest           # files only get their final name after verification
    dest.mkdir(parents=True, exist_ok=True)
    parents = {f.rsplit("/", 1)[0] if "/" in f else "" for f in files}
    info = {}
    for parent in parents:
        url = f"https://huggingface.co/api/models/{repo}/tree/{rev}/{urllib.parse.quote(parent)}"
        with _open(url.rstrip("/")) as r:
            info.update({x["path"]: x for x in json.load(r)})
    missing = [f for f in files if f not in info]
    if missing:
        raise DownloadError(f"Model files not found on the server: {missing}")
    todo = [f for f in files if not names[f].is_file()]
    total = sum(info[f]["size"] for f in todo)
    if shutil.disk_usage(dest).free < total + 500_000_000:
        raise DownloadError(f"Not enough disk space to download {label} ({total / 1e6:.0f} MB).")
    log.info("downloading %s (%.0f MB)", label, total / 1e6)
    finished = 0
    for f in todo:
        size, part = info[f]["size"], names[f].with_name(names[f].name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(f)}"
            try:
                with _open(url, have) as r:
                    if have and r.status != 206:
                        have = 0
                    with open(part, "ab" if have else "wb") as out:
                        while block := r.read(1 << 20):
                            out.write(block)
                            have += len(block)
                            done = finished + have
                            progress(done / total, f"First use: downloading {label} "
                                     f"({done / 1e6:.0f} of {total / 1e6:.0f} MB)")
            except OSError as e:
                raise DownloadError(f"The download of {label} was interrupted. "
                                    "It will continue where it stopped.") from e
        if part.stat().st_size != size:
            raise DownloadError(f"The download of {label} is incomplete.")
        expected = (info[f].get("lfs") or {}).get("oid")
        if expected and _sha256(part) != expected:
            part.unlink()
            raise DownloadError(f"The download of {label} was damaged and was discarded.")
        os.replace(part, names[f])
        finished += size
    log.info("downloaded %s", label)
    return dest
