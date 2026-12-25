"""Supported languages, loaded from the generated languages.json."""
import json
from pathlib import Path

LANGUAGES = json.loads((Path(__file__).parent / "languages.json").read_text("utf-8"))
BY_CODE = {l["code"]: l for l in LANGUAGES}

# Below this score, Whisper's own speech-to-English beats translating the written text.
# Seen on Tamil (0.76) and Hindi (0.86). For French and Spanish (0.90) the text route
# did as well or better.
HEAR_ENGLISH_BELOW = 0.87

# Whisper uses a few different codes from the translator.
_WHISPER_TO_OURS = {"jw": "jv", "nn": "no"}
_OURS_TO_WHISPER = {"jv": "jw"}


def from_whisper(code: str) -> str:
    return _WHISPER_TO_OURS.get(code, code)


def to_whisper(code: str) -> str:
    return _OURS_TO_WHISPER.get(code, code)


def name(code: str) -> str:
    return BY_CODE[code]["name"] if code in BY_CODE else code


def find_voice(code: str, voice_id: str) -> dict | None:
    return next((v for v in BY_CODE[code]["voices"] if v["id"] == voice_id), None)


def _score(engine: str, code: str) -> float:
    return 1.0 if code == "en" else BY_CODE[code]["scores"].get(engine, 0.0)


def hear_english(code: str) -> bool:
    """Should this speech be turned into English directly from the sound?"""
    return max(_score("m2m", code), _score("madlad", code)) < HEAR_ENGLISH_BELOW


# English into these goes to IndicTrans2 first, because its sentences were more complete
# and correct. For Hindi, Bengali, Urdu and Malayalam it showed no clear gain.
INDIC = {"gu", "kn", "mr", "ne", "or", "pa", "ta", "te"}


def translators_for(source: str, target: str) -> list[str]:
    """Translators for this pair, best first. A weaker one may only compete when it is
    good too: at Tamil (0.63), M2M100 sometimes answers with unrelated junk."""
    scores = {e: min(_score(e, source), _score(e, target)) for e in ("m2m", "madlad")}
    ranked = sorted((e for e in scores if scores[e] > 0), key=scores.get, reverse=True)
    return ranked[:1] + [e for e in ranked[1:] if scores[e] >= 0.7]
