"""Compares the two translators on every language, on the same English sentences.

Each translation is turned back into English by BOTH models and the scores are
averaged, so neither model only marks its own work. Losing the meaning is a strong
sign of trouble; passing does not prove that a fluent speaker would be happy.
Writes tools/translator_comparison.json.  python -m tools.compare_translators [language codes]
"""
import json
import sys

from app import config, engines, languages
from app.textutil import chrf
from tools.check_translation import SENTENCES

TALK = [
    "Hello everyone, welcome back to my channel.",
    "Can you really make money with this machine?",
    "Wait, I will show you how it works.",
    "This one is much better than the cheap one.",
    "If you like this video, tell your friends about it.",
    "I live in the capital with my wife and two daughters.",
    "First wash the rice, then add salt and hot water.",
    "Don't worry, everything will be fine tomorrow.",
    "We use this phone every day at the office.",
    "Thank you very much for watching.",
]
TEXTS = SENTENCES + TALK
KNOWS = {"m2m": lambda c: c not in {"te"}, "madlad": lambda c: c not in {"ast"}}


def run(name, pairs):
    """pairs: (text, source, target), one language after another."""
    model, out = engines.translator(name, lambda *a: None), []
    for i in range(0, len(pairs), len(TEXTS)):
        part = pairs[i:i + len(TEXTS)]
        out += model.translate([p[0] for p in part], part[0][1], part[0][2])
    return out


def main():
    file = config.ROOT / "tools" / "translator_comparison.json"
    out = json.loads(file.read_text("utf-8")) if sys.argv[1:] else {}
    codes = sys.argv[1:] or [l["code"] for l in languages.LANGUAGES if l["code"] != "en"]
    fwd = {m: [(x, "en", c) for c in codes if knows(c) for x in TEXTS] for m, knows in KNOWS.items()}
    there, back = {}, {}
    for m in KNOWS:
        there[m] = run(m, fwd[m])
    for marker, knows in KNOWS.items():
        for m in KNOWS:
            todo = [i for i, p in enumerate(fwd[m]) if knows(p[2])]
            texts = run(marker, [(there[m][i], fwd[m][i][2], "en") for i in todo])
            back[m, marker] = dict(zip(todo, texts))
    for m in KNOWS:
        for start in range(0, len(fwd[m]), len(TEXTS)):
            rows, c = range(start, start + len(TEXTS)), fwd[m][start][2]
            marks = {k: sum(chrf(fwd[m][i][0], back[m, k][i]) for i in rows) / len(TEXTS)
                     for k in KNOWS if start in back[m, k]}
            out.setdefault(c, {})[m] = {
                "score": round(sum(marks.values()) / len(marks), 3),
                **{f"back_{k}": round(v, 3) for k, v in marks.items()},
                "untranslated": sum(chrf(fwd[m][i][0], there[m][i]) > 0.6 for i in rows),
                "example": there[m][start + 1], "own_back": back[m, m][start + 1]}
    file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in codes:
        print(c, out[c])


if __name__ == "__main__":
    main()
