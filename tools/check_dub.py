"""Lets Whisper listen to finished dubbed videos and compares what it hears with
the translated text and its timing.  python -m tools.check_dub"""
import difflib
import json

from app import engines
from app.db import Database
from app.jobs import JobStore
from app.storage import get_storage
from tools.check_voices import letters

jobs, st = JobStore(Database()), get_storage()
model = engines.whisper(lambda *a: None)
for j in reversed(jobs.list()):
    if j["status"] != "done" or not j["voice"]:
        continue
    seg, info = model.transcribe(str(st.fetch(j["id"] + "/output.mp4")), beam_size=5, vad_filter=True,
                                 word_timestamps=True, language=None, condition_on_previous_text=False,
                                 compression_ratio_threshold=engines.repetition_limit(j["target"]))
    seg = list(seg)
    lines = json.loads(st.fetch(j["id"] + "/translation.json").read_text("utf-8"))["lines"]
    want, got = "".join(l["text"] for l in lines), "".join(s.text for s in seg)
    m = difflib.SequenceMatcher(None, letters(want), letters(got), autojunk=False).ratio()
    print(f"{j['filename']:22} {j['detected']}->{j['target']} heard={info.language} "
          f"({info.language_probability:.2f}) match={m:.2f} first line at {lines[0]['start']:.1f}s, "
          f"heard at {seg[0].words[0].start:.1f}s; last ends {seg[-1].end:.1f}s of {jobs.get(j['id'])['duration']:.1f}s")
