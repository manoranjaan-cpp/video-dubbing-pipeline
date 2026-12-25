"""Finds target languages the translator handles badly.

Translates ordinary English sentences into each language and back. Losing the
meaning on the round trip is a strong sign of trouble. (Passing is only a weak sign
of quality: it does not prove that a fluent speaker would be happy.)
Writes tools/translation_check.json.  python -m tools.check_translation
"""
import json

from app import config, engines, languages
from app.textutil import chrf

SENTENCES = [
    "Good morning, today we are going to visit the old city.",
    "My brother works in a hospital near the river.",
    "The children are playing football in the park.",
    "I bought three books yesterday because they were cheap.",
    "Please close the door, it is very cold outside.",
    "She learned to cook from her grandmother.",
    "We do not have enough water for the plants.",
    "How much does this train ticket cost?",
    "The meeting starts at nine and ends before lunch.",
    "He was tired, but he finished his work.",
]


def main():
    t = engines.translator("m2m", lambda *a: None)
    out = {}
    for l in languages.LANGUAGES:
        code = l["code"]
        if code == "en":
            continue
        there = t.translate(SENTENCES, "en", code)
        back = t.translate(there, code, "en")
        copied = sum(chrf(s, x) > 0.6 for s, x in zip(SENTENCES, there))
        score = sum(chrf(s, b) for s, b in zip(SENTENCES, back)) / len(back)
        out[code] = {"score": round(score, 2), "untranslated": copied, "example": there[1], "back": back[1]}
    (config.ROOT / "tools" / "translation_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for c, r in sorted(out.items(), key=lambda x: x[1]["score"]):
        print(c, r["score"], r["untranslated"], "|", r["back"][:70])


if __name__ == "__main__":
    main()
