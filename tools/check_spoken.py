"""The strictest automatic check: translate English, speak it aloud, and let Whisper (a
different model that played no part in the translation) say in English what it heard.
python -m tools.check_spoken <language codes>    Writes tools/spoken_check.json"""
import json
import sys
import tempfile
import wave
from pathlib import Path

from app import config, engines, languages
from app.textutil import chrf
from tools.compare_translators import TEXTS

FILE = config.ROOT / "tools" / "spoken_check.json"


def main():
    quiet, codes = lambda *a: None, sys.argv[1:]
    out = json.loads(FILE.read_text("utf-8")) if FILE.exists() else {}
    codes.sort(key=lambda c: languages.translators_for("en", c))
    with tempfile.TemporaryDirectory(dir=config.TMP_DIR) as tmp, engines.gpu_turn(quiet):
        said = {c: engines.translate_best(TEXTS, "en", c, quiet) for c in codes}
        engines.unload()
        for c in codes:
            voice = engines.voice(languages.BY_CODE[c]["voices"][0], quiet)
            for i, text in enumerate(said[c]):
                with wave.open(str(Path(tmp) / f"{c}{i}.wav"), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(voice.rate)
                    w.writeframes(voice.say(text).astype("<i2").tobytes() if text else b"")
        engines.unload()
        model = engines.whisper(quiet)
        for c in codes:
            lines = []
            for i, (text, spoken) in enumerate(zip(TEXTS, said[c])):
                heard = "" if not spoken else " ".join(s.text.strip() for s in model.transcribe(
                    str(Path(tmp) / f"{c}{i}.wav"), language=languages.to_whisper(c),
                    task="translate", beam_size=5, condition_on_previous_text=False)[0])
                lines.append({"en": text, "spoken": spoken, "heard": heard,
                              "score": round(chrf(text, heard), 2)})
            score = sum(l["score"] for l in lines) / len(lines)
            out[c] = {"score": round(score, 3), "lines": lines}
            print(f"### {languages.name(c)} {score:.2f} | " + " / ".join(l["heard"] for l in lines[:20]), flush=True)
    FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
