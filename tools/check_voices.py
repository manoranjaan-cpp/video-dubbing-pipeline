"""Really tests the default voice of every dubbing language.

Translates one sentence, speaks it, then lets Whisper listen to the result and
compares what it heard with the text. Results: tools/voice_check.json.
The voices go to a temporary folder which can be deleted afterwards.
Run:  .venv\\Scripts\\python -m tools.check_voices
"""
import difflib
import json
import sys
import traceback
import unicodedata
import wave
from concurrent.futures import ThreadPoolExecutor

from app import config, engines, languages
from app.download import ensure
from faster_whisper.tokenizer import _LANGUAGE_CODES

SENTENCE = "Good morning. Today we are going to visit the old city and drink coffee by the river."
TEST_DIR = config.CACHE_DIR / "voicetest"


def quiet(*_):
    pass


def letters(t):
    return "".join(c for c in unicodedata.normalize("NFKC", t).lower() if c.isalnum())


def fetch(lang):
    v = lang["voices"][0]
    for attempt in range(4):
        try:
            ensure(config.PIPER_REPO, config.PIPER_REV, [v["path"], v["path"] + ".json"],
                   f"piper/{v['id']}", v["id"], quiet)
            return
        except Exception as e:
            err = e
    print("download failed", v["id"], err, flush=True)


def main():
    langs = [l for l in languages.LANGUAGES if l["voices"]]
    real = config.MODELS_DIR
    config.MODELS_DIR = TEST_DIR
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(fetch, langs))
    print("voices downloaded", flush=True)
    config.MODELS_DIR = real
    if "download" in sys.argv:
        return
    tr, wh = engines.translator(quiet), engines.whisper(quiet)
    results = {}
    for l in langs:
        code, v = l["code"], l["voices"][0]
        r = results[code] = {"voice": v["id"]}
        try:
            text = SENTENCE if code == "en" else tr.translate([SENTENCE], "en", code)[0]
            r["text"] = text
            config.MODELS_DIR = TEST_DIR
            voice = engines.voice(v, quiet)
            audio = voice.say(text)
            r["seconds"] = round(len(audio) / voice.rate, 1)
            wav = TEST_DIR / f"{code}.wav"
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(voice.rate)
                w.writeframes(audio.tobytes())
            wc = languages.to_whisper(code)
            if wc in _LANGUAGE_CODES:
                heard = " ".join(s.text for s in wh.transcribe(str(wav), language=wc)[0])
                r["heard"] = heard.strip()
                r["match"] = round(difflib.SequenceMatcher(None, letters(text), letters(heard),
                                                           autojunk=False).ratio(), 2)
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            config.MODELS_DIR = real
        print(code, r.get("match"), r.get("seconds"), r.get("error", ""), flush=True)
    (config.ROOT / "tools" / "voice_check.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
