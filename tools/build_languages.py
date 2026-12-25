"""Builds app/languages.json from what the models really support.

Sources: Whisper's language codes, the translators' scores, and the Piper voice
list with each voice's own model card (for its license).
Run:  .venv\\Scripts\\python -m tools.build_languages
"""
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from app import config
from faster_whisper.tokenizer import _LANGUAGE_CODES

NAMES = dict(p.split("=") for p in """af=Afrikaans|am=Amharic|ar=Arabic|ast=Asturian|az=Azerbaijani|ba=Bashkir|be=Belarusian|bg=Bulgarian|bn=Bengali|br=Breton|bs=Bosnian|ca=Catalan|ceb=Cebuano|cs=Czech|cy=Welsh|da=Danish|de=German|el=Greek|en=English|es=Spanish|et=Estonian|fa=Persian|ff=Fulah|fi=Finnish|fr=French|fy=Western Frisian|ga=Irish|gd=Scottish Gaelic|gl=Galician|gu=Gujarati|ha=Hausa|he=Hebrew|hi=Hindi|hr=Croatian|ht=Haitian Creole|hu=Hungarian|hy=Armenian|id=Indonesian|ig=Igbo|ilo=Iloko|is=Icelandic|it=Italian|ja=Japanese|jv=Javanese|ka=Georgian|kk=Kazakh|km=Khmer|kn=Kannada|ko=Korean|lb=Luxembourgish|lg=Ganda|ln=Lingala|lo=Lao|lt=Lithuanian|lv=Latvian|mg=Malagasy|mk=Macedonian|ml=Malayalam|mn=Mongolian|mr=Marathi|ms=Malay|my=Burmese|ne=Nepali|nl=Dutch|no=Norwegian|ns=Northern Sotho|oc=Occitan|or=Odia|pa=Punjabi|pl=Polish|ps=Pashto|pt=Portuguese|ro=Romanian|ru=Russian|sd=Sindhi|si=Sinhala|sk=Slovak|sl=Slovenian|so=Somali|sq=Albanian|sr=Serbian|ss=Swati|su=Sundanese|sv=Swedish|sw=Swahili|ta=Tamil|te=Telugu|th=Thai|tl=Tagalog|tn=Tswana|tr=Turkish|uk=Ukrainian|ur=Urdu|uz=Uzbek|vi=Vietnamese|wo=Wolof|xh=Xhosa|yi=Yiddish|yo=Yoruba|zh=Chinese|zu=Zulu""".split("|"))

WHISPER_TO_M2M = {"jw": "jv", "nn": "no"}
QUALITY = {"high": 0, "medium": 0, "low": 1, "x_low": 2}
PREFERRED = {"en": "en_US-bryce-medium", "es": "es_ES-davefx-medium", "de": "de_DE-thorsten-medium",
             "fr": "fr_FR-siwis-medium", "pt": "pt_BR-faber-medium", "it": "it_IT-paola-medium",
             "nl": "nl_NL-alex-medium"}


def get(repo, rev, path):
    url = f"https://huggingface.co/{repo}/raw/{rev}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def classify(text):
    t = text.lower()
    if re.search(r"by-nc|non-?commercial|\bnc\b", t):
        return "non-commercial"
    if re.search(r"cc0|public domain|cc[- ]?by|attribution|apache|^mit$|unlicense|"
                 r"creativecommons.org/licenses/by|gpl", t):
        return "open"
    return "unclear"


def level(score):
    return "poor" if score < 0.5 else "weak" if score < 0.65 else "good"


def judge(code, r):
    """Score per engine (both engines mark each result) and an overall level."""
    scores = {e: r[e]["score"] for e in r}
    alone = False
    if scores.get("m2m", 0) < 0.5 and "madlad" in r:
        # M2M100 cannot read this language, so its marks mean nothing. MADLAD then
        # only marks its own work, which is weaker proof: never call that "good".
        scores["madlad"], alone = r["madlad"]["back_madlad"], True
    if code == "ln":         # MADLAD answers in French instead of Lingala
        return scores, "poor"
    best = max(scores, key=scores.get)
    result = level(scores[best])
    return scores, "weak" if alone and best == "madlad" and result == "good" else result


def after_final_check(code, quality, final):
    """Lower the level when the app's full method still struggles (tools/check_final.py)."""
    if code in {"ln", "su"} or final["score"] < 0.6 or final["doubtful"] >= 6:
        return "poor"            # ln comes out as French and su partly as Javanese
    if quality == "good" and (final["score"] < 0.75 or final["doubtful"] >= 2):
        return "weak"
    return quality


def after_spoken_check(quality, spoken):
    """Use tools/check_spoken.py, where a separate model listens to the finished speech.
    It understands small languages poorly, so only clear results change the level."""
    bad = sum(l["score"] < 0.4 for l in spoken["lines"])
    if quality == "weak":
        if spoken["score"] >= 0.75 and bad == 0:
            return "good"
        if spoken["score"] < 0.4:
            return "poor"
    return "weak" if quality == "good" and spoken["score"] < 0.5 else quality


def voice_info(v):
    card_path = next(f for f in v["files"] if f.endswith("MODEL_CARD"))
    card = get(config.PIPER_REPO, config.PIPER_REV, card_path)
    m = re.search(r"(?im)^\W*license:[ \t]*(\S.*)$", card)
    text = m.group(1).strip() if m else "Not stated"
    onnx = next(f for f in v["files"] if f.endswith(".onnx"))
    return {"id": v["key"], "path": onnx, "quality": v["quality"], "license": text,
            "license_class": classify(text), "mb": round(v["files"][onnx]["size_bytes"] / 1e6),
            "family": v["language"]["family"]}


def main():
    m2m = set(re.findall(r"^__([a-z]+)__$", get(config.M2M_REPO, config.M2M_REV,
                                              "shared_vocabulary.txt"), re.M))
    assert m2m | {"te"} == set(NAMES), m2m ^ set(NAMES)       # Telugu: only MADLAD knows it
    whisper = {WHISPER_TO_M2M.get(c, c) for c in _LANGUAGE_CODES}
    # Measured by tools/compare_translators.py (round trip from English).
    measured = json.loads((config.ROOT / "tools" / "translator_comparison.json").read_text("utf-8"))
    final = json.loads((config.ROOT / "tools" / "final_check.json").read_text("utf-8"))
    spoken = json.loads((config.ROOT / "tools" / "spoken_check.json").read_text("utf-8"))
    voices = json.loads(get(config.PIPER_REPO, config.PIPER_REV, "voices.json"))
    with ThreadPoolExecutor(8) as ex:
        infos = list(ex.map(voice_info, voices.values()))
    order = {"open": 0, "unclear": 1, "non-commercial": 2}
    out = []
    for code, name in sorted(NAMES.items(), key=lambda x: x[1]):
        vs = [v for v in infos if v["family"] == code]
        vs.sort(key=lambda v: (v["id"] != PREFERRED.get(code), order[v["license_class"]],
                               QUALITY[v["quality"]], v["id"]))
        scores, quality = judge(code, measured[code]) if code != "en" else ({}, "good")
        if code in final:
            quality = after_final_check(code, quality, final[code])
        if code in spoken:
            quality = after_spoken_check(quality, spoken[code])
        out.append({"code": code, "name": name, "source": code in whisper,
                    "translation": quality, "scores": scores,
                    "voices": [{k: x for k, x in v.items() if k != "family"} for v in vs]})
    (config.ROOT / "app" / "languages.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("translate:", len(out), "source:", sum(l["source"] for l in out),
          "dub:", sum(bool(l["voices"]) for l in out))
    print("source not translatable:", sorted(whisper - set(NAMES)))
    for l in out:
        if l["voices"]:
            v = l["voices"][0]
            print(l["code"], v["id"], v["license_class"], "|", v["license"][:60])


if __name__ == "__main__":
    main()
