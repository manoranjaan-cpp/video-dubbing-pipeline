"""Tests what the app really does for every target language: competing translators,
line by line choice, extra attempts and lines left out. Writes tools/final_check.json.
Scores are round trips, not a fluent speaker's opinion.
python -m tools.check_final [language codes]"""
import json
import sys

from app import config, engines, languages
from app.textutil import lost
from tools.compare_translators import TEXTS

FILE = config.ROOT / "tools" / "final_check.json"


def main():
    out = json.loads(FILE.read_text("utf-8")) if sys.argv[1:] else {}
    codes = sys.argv[1:] or [l["code"] for l in languages.LANGUAGES if l["code"] != "en"]
    codes.sort(key=lambda c: languages.translators_for("en", c))       # fewer model changes
    with engines.gpu_turn(lambda *a: None):
        for c in codes:
            rows = engines.translate_scored(TEXTS, "en", c, lambda *a: None)
            out[c] = {"score": round(sum(s for _, s in rows) / len(rows), 3),
                      "left_out": sum(lost(x, s) for x, (_, s) in zip(TEXTS, rows)),
                      "doubtful": sum(s < 0.45 for _, s in rows),
                      "lines": [{"en": x, "text": t, "score": round(s, 2)}
                                for x, (t, s) in zip(TEXTS, rows)]}
            r = out[c]
            print(f"{c:4}{languages.name(c)[:16]:17}score={r['score']:.2f} "
                  f"doubtful={r['doubtful']} left_out={r['left_out']}", flush=True)
    FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
