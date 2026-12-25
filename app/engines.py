"""Loads the AI models, on the GPU when possible and on the processor otherwise."""
import contextlib
import gc
import html
import logging
import re
import unicodedata

import numpy as np

from . import config, gpu, languages
from .download import ensure
from .textutil import lost, pick_best, split_sentences

log = logging.getLogger("engines")

_models: dict = {}
_device: str | None = None


def device() -> str:
    global _device
    if _device is None:
        _device = config.DEVICE
        if _device == "auto":
            config.add_gpu_libraries()
            import ctranslate2
            _device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        elif _device == "cuda":
            config.add_gpu_libraries()
        log.info("using %s", _device)
    return _device


def compute_type() -> str:
    return "int8_float16" if device() == "cuda" else "int8"


def unload() -> None:
    if _models:
        _models.clear()
        gc.collect()
        log.info("models unloaded")


@contextlib.contextmanager
def gpu_turn(progress):
    """Hold the GPU for one step, then free its memory for the next one."""
    if device() != "cuda":
        yield
        return
    with gpu.turn(progress):
        try:
            yield
        finally:
            unload()


def with_fallback(run, warn):
    """Run on the GPU; if the GPU fails (e.g. out of memory), redo on the CPU."""
    global _device
    try:
        return run()
    except RuntimeError as e:
        if device() != "cuda":
            raise
        log.exception("GPU failed, switching to the processor")
        warn(f"The graphics card could not be used ({str(e)[:120]}). "
             "The slower processor was used instead.")
        _models.clear()
        gc.collect()
        _device = "cpu"
        return run()


def whisper(progress):
    if "whisper" not in _models:
        path = ensure(config.WHISPER_REPO, config.WHISPER_REV,
                      ["config.json", "preprocessor_config.json", "tokenizer.json",
                       "vocabulary.json", "model.bin"],
                      "whisper-large-v3", "the speech recognition model", progress)
        device()
        from faster_whisper import WhisperModel
        _models["whisper"] = WhisperModel(str(path), device=device(), compute_type=compute_type())
    return _models["whisper"]


def detect_language(model, path: str) -> tuple[str, float]:
    from faster_whisper.audio import decode_audio
    lang, sure, _ = model.detect_language(decode_audio(path), vad_filter=True,
                                          language_detection_segments=3)
    return lang, sure


# Languages where one sentence takes Whisper far more tokens than usual (measured).
TOKEN_HEAVY = set("my ml gu lo ka km pa te kn am bn si hy ta as bo".split())
THREE_BYTE = set("hi mr ne sa bn as gu pa ta te kn ml si th lo my km ka am bo".split())
TWO_BYTE = set("ru uk be bg sr mk kk ba mn tg tt ar fa ur ps sd he yi el hy".split())


def repetition_limit(lang: str) -> float:
    """Whisper rejects text that compresses too well, as a sign of looping, and
    then guesses randomly. It measures bytes, so scripts that need 2 or 3 bytes
    per letter look repetitive when they are not, and need a higher limit."""
    return 4.2 if lang in THREE_BYTE else 3.2 if lang in TWO_BYTE else 2.4


def piece_seconds(lang: str) -> int:
    """How much sound Whisper hears at once. It can only write a limited number of
    tokens per piece, and scripts such as Tamil need so many that the end of a full
    30-second piece goes missing."""
    return 20 if lang in TOKEN_HEAVY else 30


def _tidy(text: str) -> str:
    text = re.sub(r"\s+'(?=(?:s|ve|re|m|ll|d|t)\b)", "'", html.unescape(text))      # "It 's"
    text = re.sub(r"\s+([.,!?।])(?=\s|$)", r"\1", text)          # "thanks to ." -> "thanks to."
    return re.sub(r"\s+", " ", text).strip()


DOUBTFUL = 0.5          # below this score a line gets more attempts
ATTEMPTS = 8


class M2M100:
    def __init__(self, path):
        device()
        import ctranslate2
        import sentencepiece
        self.sp = sentencepiece.SentencePieceProcessor(
            model_file=str(path / "sentencepiece.bpe.model"))
        self.ct = ctranslate2.Translator(str(path), device=device(), compute_type=compute_type())

    def alternatives(self, texts: list[str], source: str, target: str) -> list[list[str]]:
        return self._run(texts, source, target, ATTEMPTS, ATTEMPTS)

    def translate(self, texts: list[str], source: str, target: str) -> list[str]:
        return [x[0] for x in self._run(texts, source, target, 5, 1)]

    def _run(self, texts, source, target, beams, count):
        batch = [[f"__{source}__", *self.sp.encode(t, out_type=str), "</s>"] for t in texts]
        results = self.ct.translate_batch(
            batch, target_prefix=[[f"__{target}__"]] * len(batch), beam_size=beams,
            num_hypotheses=count, max_batch_size=16 if count == 1 else 4,
            repetition_penalty=1.1, no_repeat_ngram_size=5, max_decoding_length=300)
        return [[_tidy(self.sp.decode([t for t in h[1:] if t not in ("</s>", "<unk>")]))
                 for h in r.hypotheses] for r in results]


class Madlad:
    CODES = {"ns": "nso", "tl": "fil"}

    def __init__(self, path):
        device()
        import ctranslate2
        import sentencepiece
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(path / "spiece.model"))
        self.ct = ctranslate2.Translator(str(path), device=device(), compute_type=compute_type())

    def translate(self, texts: list[str], source: str, target: str) -> list[str]:
        """The model finds the source language by itself. It drops sentences when
        given several at once, so each one is translated separately."""
        parts = [split_sentences(t) for t in texts]
        done = (x[0] for x in self._run([s for p in parts for s in p], target, 4, 1))
        glue = "" if target in ("zh", "ja") else " "
        return [glue.join(next(done) for _ in p).strip() for p in parts]

    def alternatives(self, texts: list[str], source: str, target: str) -> list[list[str]]:
        return self._run(texts, target, ATTEMPTS, ATTEMPTS)

    def _run(self, texts, target, beams, count):
        if not texts:
            return []
        tag = f"<2{self.CODES.get(target, target)}>"
        results = self.ct.translate_batch(
            [[*self.sp.encode(f"{tag} {s}", out_type=str), "</s>"] for s in texts],
            beam_size=beams, num_hypotheses=count, max_batch_size=32 if count == 1 else 4,
            repetition_penalty=1.1, no_repeat_ngram_size=5, max_decoding_length=256)
        out = [[_tidy(self.sp.decode(h)) for h in r.hypotheses] for r in results]
        if target == "te":      # stray invisible joiners inside words confuse the voice
            out = [[t.replace("\u200c", "") for t in x] for x in out]
        return out


class Indic:
    """IndicTrans2: English into Indian languages. Small, so it runs on the processor."""
    TAGS = {"hi": "hin_Deva", "mr": "mar_Deva", "ne": "npi_Deva", "bn": "ben_Beng",
            "gu": "guj_Gujr", "kn": "kan_Knda", "ml": "mal_Mlym", "or": "ory_Orya",
            "pa": "pan_Guru", "ta": "tam_Taml", "te": "tel_Telu", "ur": "urd_Arab"}
    # The model writes most languages in Hindi letters. The Indian scripts share one
    # layout in Unicode, so each letter only has to move to its own script's block.
    BLOCKS = {"bn": 0x980, "pa": 0xA00, "gu": 0xA80, "or": 0xB00, "ta": 0xB80, "te": 0xC00,
              "kn": 0xC80, "ml": 0xD00}

    def __init__(self, path):
        import ctranslate2
        import sentencepiece
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(path / "model.SRC"))
        self.ct = ctranslate2.Translator(str(path), device="cpu", compute_type="int8")

    def translate(self, texts: list[str], source: str, target: str) -> list[str]:
        parts = [split_sentences(t) for t in texts]
        batch = [["eng_Latn", self.TAGS[target], *self.sp.encode(self._spaced(s), out_type=str)]
                 for p in parts for s in p]
        if not batch:
            return ["" for _ in texts]
        results = self.ct.translate_batch(batch, beam_size=5, max_batch_size=16,
                                          max_decoding_length=256)
        done = iter(self._native("".join(r.hypotheses[0]).replace("▁", " "), target)
                    for r in results)
        return [" ".join(next(done) for _ in p).strip() for p in parts]

    @staticmethod
    def _spaced(text: str) -> str:
        """The model expects spaces around punctuation, but not inside 6:45 or 3.5."""
        text = re.sub(r'(?<!\d)[.,!?;:"()]|[.,!?;:"()](?!\d)', lambda m: f" {m[0]} ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _native(cls, text: str, target: str) -> str:
        if target in cls.BLOCKS:
            out = []
            for ch in text:
                at = ord(ch) - 0x900
                moved = chr(cls.BLOCKS[target] + at) if 0 <= at < 0x70 else ch
                keep = ch in "।॥" or unicodedata.category(moved) == "Cn"
                out.append(ch if keep else moved)
            text = "".join(out)
        return _tidy(re.sub(r"\s+([;:)۔؟،])", r"\1", text))


def indic(progress) -> Indic:
    if "indic" not in _models:
        _models["indic"] = Indic(ensure(
            config.INDIC_REPO, config.INDIC_REV, ["config.json", "model.SRC", "model.bin",
                                                  "source_vocabulary.json", "target_vocabulary.json"],
            "indictrans2-en-indic-200m", "the translator for Indian languages", progress))
    return _models["indic"]


def translator(name: str, progress):
    """name: "m2m" or "madlad". Only one is kept in memory."""
    if name not in _models:
        for other in ("m2m", "madlad"):
            _models.pop(other, None)
        gc.collect()
        if name == "madlad":
            _models[name] = Madlad(ensure(
                config.MADLAD_REPO, config.MADLAD_REV,
                ["config.json", "shared_vocabulary.json", "spiece.model", "model.bin"],
                "madlad400-3b", "the main translation model", progress))
        else:
            _models[name] = M2M100(ensure(
                config.M2M_REPO, config.M2M_REV,
                ["config.json", "shared_vocabulary.txt", "sentencepiece.bpe.model", "model.bin"],
                "m2m100-1.2b", "the second translation model", progress))
    return _models[name]


def translate_best(texts: list[str], source: str, target: str, progress) -> list[str]:
    """Translate every line; a line whose meaning was lost comes back empty."""
    out = []
    for i, (text, (best, score)) in enumerate(
            zip(texts, translate_scored(texts, source, target, progress)), 1):
        if score is not None and lost(text, score):
            log.warning("line %d left out, its meaning was lost", i)
            best = ""
        out.append(best)
    return out


def translate_scored(texts: list[str], source: str, target: str, progress) -> list[tuple]:
    """Translate every line in several ways, translate the results back, and keep the
    version of each line that kept its meaning best. Doubtful lines get more attempts.
    Returns (translation, score); the score is None when nothing could be checked."""
    names = languages.translators_for(source, target)
    through_english = "en" not in (source, target)
    use_indic = target in languages.INDIC
    ways = len(names) + through_english + use_indic
    runs = len(names) + 2 * through_english + len(names) * ways + 1
    # Clumsy word-for-word output translates back neatly, so it may only replace
    # IndicTrans2's natural sentences when those clearly went wrong.
    margin = 0.3 if use_indic else 0.02
    finished = 0

    def run(name, lines, s, t, message="Translating"):
        nonlocal finished
        out = []
        for i in range(0, len(lines), 32):
            out += translator(name, progress).translate(lines[i:i + 32], s, t)
            progress(min(1.0, (finished + len(out) / len(lines)) / runs), message)
        finished += 1
        return out

    versions = [run(n, texts, source, target) for n in names]
    if through_english:
        english = run(languages.translators_for(source, "en")[0], texts, source, "en")
        versions.append(run(languages.translators_for("en", target)[0], english, "en", target))
    if use_indic:
        versions.insert(0, indic(progress).translate(english if through_english else texts,
                                                     "en", target))
    if not names:                      # no translator knows both, so nothing can be checked
        return [(t, None) for t in versions[0]]
    marks = [[run(n, v, target, source, "Checking the translation") for v in versions]
             for n in reversed(names)]
    result = []
    for i, text in enumerate(texts):
        best, score = pick_best(text, [v[i] for v in versions],
                                [[m[k][i] for m in marks] for k in range(ways)], margin)
        result.append((versions[best][i], score))

    doubtful = [i for i, (_, score) in enumerate(result) if score < DOUBTFUL]
    if doubtful:
        progress(0.95, "Improving difficult lines")
        more = translator(names[0], progress).alternatives([texts[i] for i in doubtful],
                                                           source, target)
        flat = [t for x in more for t in x]
        checks = [run(n, flat, target, source, "Improving difficult lines") for n in names]
        at = 0
        for i, tries in zip(doubtful, more):
            backs = [[c[at + k] for c in checks] for k in range(len(tries))]
            at += len(tries)
            best, score = pick_best(texts[i], tries, backs)
            if score > result[i][1] + margin:
                result[i] = (tries[best], score)
    return result


class Voice:
    def __init__(self, voice: dict, progress):
        name = voice["path"].rsplit("/", 1)[-1]
        folder = ensure(config.PIPER_REPO, config.PIPER_REV,
                        [voice["path"], voice["path"] + ".json"], f"piper/{voice['id']}",
                        f"the voice {voice['id']}", progress)
        from piper_tts import PiperVoice
        self.piper = PiperVoice.load(folder / name, download_dir=config.MODELS_DIR / "piper-extras")
        self.rate = self.piper.config.sample_rate

    def say(self, text: str) -> np.ndarray:
        """Speak text. Returns mono int16 audio without silence at the ends."""
        # "[[...]]" is Piper syntax for raw phonemes, never wanted from subtitles.
        text = text.replace("[[", " ").replace("]]", " ")
        gap = np.zeros(int(self.rate * 0.12), np.int16)
        parts = []
        for chunk in self.piper.synthesize(text):
            if parts:
                parts.append(gap)
            parts.append(chunk.audio_int16_array)
        if not parts:
            return np.zeros(0, np.int16)
        audio = np.concatenate(parts)
        loud = np.flatnonzero(np.abs(audio.astype(np.int32)) > 300)
        if not len(loud):
            return np.zeros(0, np.int16)
        pad = int(self.rate * 0.03)
        return audio[max(0, loud[0] - pad): loud[-1] + pad]


def voice(info: dict, progress) -> Voice:
    if _models.get("voice_id") != info["id"]:
        _models.pop("voice", None)
        _models["voice"] = Voice(info, progress)
        _models["voice_id"] = info["id"]
    return _models["voice"]
