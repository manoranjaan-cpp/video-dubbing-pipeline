"""FFmpeg helpers."""
import json
import shutil
import subprocess
import tempfile

import numpy as np

# Uploaded files are untrusted: only plain media containers and local files, so
# a crafted playlist cannot make FFmpeg open other files or websites.
SAFE_INPUT = ["-protocol_whitelist", "file,pipe", "-format_whitelist",
              "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,asf,flv,mpeg,mpegts,mpegvideo"]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class MediaError(Exception):
    pass


def missing_tools() -> list[str]:
    return [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]


def probe(path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", *SAFE_INPUT, "-show_format", "-show_streams",
                        "-of", "json", str(path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    if p.returncode:
        raise MediaError(p.stderr.strip()[-400:] or "unreadable file")
    data = json.loads(p.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    durations = [data.get("format", {}).get("duration")] + \
                [s.get("duration") for s in (video, audio) if s]
    duration = next((float(d) for d in durations if d and d != "N/A"), 0.0)
    return {"video": video, "audio": audio, "duration": duration}


def ffmpeg(args: list[str], duration: float = 0, progress=None) -> None:
    """Run FFmpeg, reporting progress from 0 to 1."""
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error",
           "-progress", "pipe:1", "-nostats", *args]
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                             text=True, encoding="utf-8", creationflags=NO_WINDOW)
        try:
            for line in p.stdout:
                k, _, v = line.strip().partition("=")
                if k == "out_time_us" and v.isdigit() and duration and progress:
                    progress(min(1.0, int(v) / 1e6 / duration))
            code = p.wait()
        except BaseException:
            p.kill()
            p.wait()
            raise
        if code:
            err.seek(0)
            raise MediaError(err.read().decode("utf-8", "replace").strip()[-600:] or f"code {code}")


def change_speed(audio: np.ndarray, rate: int, speed: float) -> np.ndarray:
    """Speed up speech without changing its pitch."""
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1",
         "-i", "pipe:0", "-af", f"atempo={speed:.4f}", "-f", "s16le", "pipe:1"],
        input=audio.astype("<i2").tobytes(), capture_output=True, creationflags=NO_WINDOW)
    if p.returncode:
        raise MediaError(p.stderr.decode("utf-8", "replace")[-400:])
    return np.frombuffer(p.stdout, "<i2")
