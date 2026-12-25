"""Prints every job with its text, timing and warnings.  python -m tools.show_results"""
import json

from app import media
from app.db import Database
from app.jobs import JobStore
from app.storage import get_storage

jobs, st = JobStore(Database()), get_storage()
for j in reversed(jobs.list()):
    j = jobs.get(j["id"])
    print("\n==", j["id"][:8], j["filename"], j["source"], j["detected"], "->", j["target"], j["status"], j["error"] or "")
    print("   ", {s["stage"]: s["status"] for s in j["stages"]})
    for w in j["warnings"]:
        print("   warning:", w)
    if st.exists(j["id"] + "/output.mp4"):
        i = media.probe(st.fetch(j["id"] + "/output.mp4"))
        print("    video", i["video"]["codec_name"], "audio", i["audio"]["codec_name"], i["duration"], "original", j["duration"])
    if st.exists(j["id"] + "/translation.json"):
        lines = json.loads(st.fetch(j["id"] + "/translation.json").read_text("utf-8"))["lines"]
        plan = json.loads(st.fetch(j["id"] + "/timing.json").read_text("utf-8")) if st.exists(j["id"] + "/timing.json") else [{}] * len(lines)
        for l, p in zip(lines, plan):
            print(f"    {l['start']:6.1f}-{l['end']:5.1f} x{p.get('speed', 0):.2f}", l["original"], "=>", l["text"])
