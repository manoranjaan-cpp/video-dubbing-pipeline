"""File storage behind a small interface.

Stages only ever use `fetch` (give me a local copy of this key) and `publish`
(store this finished local file under this key). A MinIO version implements the
same methods: fetch = download to a temp file, publish = upload.
"""
import os
import re
import shutil
from abc import ABC, abstractmethod
from pathlib import Path

from . import config


class Storage(ABC):
    @abstractmethod
    def fetch(self, key: str) -> Path: ...

    @abstractmethod
    def publish(self, local: Path, key: str) -> None: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> None: ...

    @abstractmethod
    def list_prefixes(self) -> list[str]:
        """Top-level folders (one per job)."""


class LocalStorage(Storage):
    def __init__(self, root: Path = config.STORAGE_DIR):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        if not key or not re.fullmatch(r"[A-Za-z0-9_./-]+", key):
            raise ValueError(f"Invalid storage key: {key!r}")
        path = (self.root / key).resolve()
        if path == self.root or self.root not in path.parents:
            raise ValueError(f"Invalid storage key: {key!r}")
        return path

    def fetch(self, key: str) -> Path:
        path = self._path(key)
        if not path.is_file():
            raise FileNotFoundError(f"Stored file is missing: {key}")
        return path

    def publish(self, local: Path, key: str) -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Same drive, so this is atomic: readers never see a half-written file.
        os.replace(local, dest)

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete_prefix(self, prefix: str) -> None:
        path = self._path(prefix)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)   # leftovers are removed at startup

    def list_prefixes(self) -> list[str]:
        return [p.name for p in self.root.iterdir() if p.is_dir()]


def get_storage() -> Storage:
    return LocalStorage()
