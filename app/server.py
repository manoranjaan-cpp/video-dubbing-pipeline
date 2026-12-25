"""Web API and page. It only stores files and publishes events; all heavy work
happens in the workers."""
import logging
import shutil
import tempfile
import urllib.parse
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import config, languages, media
from .bus import get_bus
from .db import Database
from .jobs import STAGES, JobStore
from .storage import get_storage

log = logging.getLogger("server")
STATIC = Path(__file__).parent / "static"
FILES = {"output.mp4": "video/mp4", "translated.srt": "application/x-subrip",
         "original.srt": "application/x-subrip", "translated.vtt": "text/vtt"}


def create_app() -> FastAPI:
    app = FastAPI(title="Local video dubbing", docs_url=None, redoc_url=None, openapi_url=None)
    db = Database()
    bus, jobs, storage = get_bus(db), JobStore(db), get_storage()
    # Only this computer may use the app, and other websites may not drive it.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and origin and \
                urllib.parse.urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Requests from other websites are not allowed."}, 403)
        return await call_next(request)

    def job_or_404(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "This job no longer exists.")
        return job

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/languages")
    def get_languages():
        return {"languages": languages.LANGUAGES,
                "formats": sorted(config.VIDEO_EXTENSIONS),
                "missing_tools": media.missing_tools()}

    @app.post("/api/jobs", status_code=201)
    async def create_job(request: Request, source: str, target: str, voice: str = ""):
        name = urllib.parse.unquote(request.headers.get("x-filename", ""))
        name = name.replace("\\", "/").rsplit("/", 1)[-1][:200]
        ext = Path(name).suffix.lower()
        if ext not in config.VIDEO_EXTENSIONS:
            raise HTTPException(400, f"'{ext or name}' files are not supported. Use one of: "
                                + ", ".join(sorted(config.VIDEO_EXTENSIONS)))
        if source != "auto" and not languages.BY_CODE.get(source, {}).get("source"):
            raise HTTPException(400, "That source language is not supported.")
        if target not in languages.BY_CODE:
            raise HTTPException(400, "That target language is not supported.")
        if voice and not languages.find_voice(target, voice):
            raise HTTPException(400, "That voice does not belong to the target language.")
        if missing := media.missing_tools():
            raise HTTPException(503, f"{' and '.join(missing)} is not installed. See the README.")
        size = int(request.headers.get("content-length") or 0)
        if shutil.disk_usage(config.DATA_DIR).free < size * 3 + 1_000_000_000:
            raise HTTPException(507, "There is not enough free disk space for this video.")
        job_id = jobs.new_id()
        folder = Path(tempfile.mkdtemp(prefix="upload-", dir=config.TMP_DIR))
        try:
            part, got = folder / "input", 0
            with open(part, "wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
                    got += len(chunk)
            if got == 0:
                raise HTTPException(400, "The uploaded file is empty.")
            key = f"{job_id}/input{ext}"
            storage.publish(part, key)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        jobs.create(job_id, name, key, source, target, voice or None)
        bus.publish(STAGES[0], job_id)
        log.info("job=%s created %s->%s voice=%s", job_id, source, target, voice or "none")
        return {"id": job_id}

    @app.get("/api/jobs")
    def list_jobs():
        return jobs.list()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = job_or_404(job_id)
        job["files"] = [n for n in FILES if storage.exists(f"{job['id']}/{n}")]
        return job

    @app.post("/api/jobs/{job_id}/retry")
    def retry(job_id: str):
        job = job_or_404(job_id)
        # Set the page state first, so a fast worker's updates are not overwritten.
        if job["status"] != "failed":
            raise HTTPException(409, "Only failed jobs can be retried.")
        stage = next((s["stage"] for s in job["stages"] if s["status"] == "failed"), None)
        if stage:
            jobs.set_stage(job_id, stage, "waiting", 0.0)
        jobs.update(job_id, status="queued", error=None)
        if bus.requeue_dead(job_id) is None:
            raise HTTPException(409, "There is nothing to retry.")
        return {"ok": True}

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str):
        job_or_404(job_id)
        bus.delete_job(job_id)
        jobs.delete(job_id)
        storage.delete_prefix(job_id)
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/files/{name}")
    def get_file(job_id: str, name: str, download: bool = False):
        job = job_or_404(job_id)
        if name not in FILES or not storage.exists(f"{job['id']}/{name}"):
            raise HTTPException(404, "This file is not ready.")
        path = storage.fetch(f"{job['id']}/{name}")
        if not download:
            return FileResponse(path, media_type=FILES[name])
        lang = job["detected"] if name == "original.srt" else job["target"]
        kind = "dubbed" if job["voice"] else "video"
        ext = f".{kind}.mp4" if name == "output.mp4" else Path(name).suffix
        return FileResponse(path, media_type=FILES[name],
                            filename=f"{Path(job['filename']).stem}.{lang}{ext}")

    @app.get("/api/dead-letters")
    def dead_letters():
        return bus.dead_letters()

    return app
