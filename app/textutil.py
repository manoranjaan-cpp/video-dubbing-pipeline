"""Pure functions: sentence grouping, speech timing and subtitle files."""
import re
import textwrap
from collections import Counter

SENTENCE_END = tuple(".?!…。？！।॥؟۔")
CLOSERS = "\"'”’»)]」』"
MAX_LINE_SECONDS = 12.0
COMMAS = (",", ";", ":", "،", "、", "，")
MAX_GAP = 0.9
CUE_CHARS = 84
ROW_CHARS = 42
SPEED_STEPS = (1.0, 1.15, 1.3, 1.45, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0)
COMFORT_SPEED = 1.45
MAX_DRIFT = 1.0


def chrf(ref: str, hyp: str) -> float:
    """Character overlap (F2 over 1 to 6 letter pieces), 0 to 1."""
    ref, hyp, scores = ref.lower(), hyp.lower(), []
    for n in range(1, 7):
        a = Counter(ref[i:i + n] for i in range(len(ref) - n + 1))
        b = Counter(hyp[i:i + n] for i in range(len(hyp) - n + 1))
        same = sum((a & b).values())
        p, r = same / max(1, sum(b.values())), same / max(1, sum(a.values()))
        scores.append(5 * p * r / (4 * p + r) if p + r else 0)
    return sum(scores) / 6


LOST_MEANING = 0.25


def pick_best(source: str, versions: list[str], backs: list[list[str]],
              margin: float = 0.02) -> tuple[int, float]:
    """Which translation of a line to keep, and its score from 0 to 1. backs[i] holds
    version i translated back into the source language: the closer to the original, the
    better. Version 0 is the preferred one: others must beat it by `margin`."""
    most_words = max(len(v.split()) for v in versions)
    best, best_rank, top, first = 0, 0.0, 0.0, 0.0
    for i, (text, back) in enumerate(zip(versions, backs)):
        score = sum(chrf(source, b) for b in back) / len(back) if text else 0.0
        stuck = most_words >= 4 and len(text.split()) < 0.7 * most_words
        rank = score - (0.08 if stuck else 0)          # words stuck together
        if i == 0:
            best_rank, top, first = rank, score, rank
        elif rank > best_rank and rank > first + margin:
            best, best_rank, top = i, rank, score
    return best, top


def lost(source: str, score: float) -> bool:
    """The translation of a longer line says something else. Saying nothing is better
    than saying something invented. Short lines cannot be judged this way."""
    return score < LOST_MEANING and len(source) >= 25


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!…؟۔।॥])\s+(?=\S)|(?<=[。？！])", text)
    return [p.strip() for p in parts if any(c.isalnum() for c in p)]


def end_sentences(segments: list[list[dict]]) -> list[dict]:
    """Join segments of words. Whisper's English translations often lack full stops,
    so add one where the next segment starts with a capital letter."""
    words = []
    for seg in segments:
        if not seg:
            continue
        if words and seg[0]["word"].strip()[:1].isupper():
            last = words[-1]["word"].rstrip()
            if last and last[-1].isalnum():
                words[-1] = {**words[-1], "word": last + "."}
        words += seg
    return words


def group_words(words: list[dict]) -> list[dict]:
    """Join timed words into sentence-like lines, which translate much better
    than Whisper's raw segments because those often stop mid-sentence."""
    groups, cur = [], []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] > MAX_GAP:
            groups.append(cur)
            cur = []
        cur.append(w)
        if w["word"].strip().rstrip(CLOSERS).endswith(SENTENCE_END) and \
                w["end"] - cur[0]["start"] > 0.8:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    lines = []
    for g in (part for g in groups for part in _split_long(g)):
        text = "".join(w["word"] for w in g).strip()
        if text:
            lines.append({"start": g[0]["start"], "end": g[-1]["end"], "text": text})
    return lines


def _split_long(g: list[dict]) -> list[list[dict]]:
    """Cut an over-long line at its best pause: long silence, comma, near the middle."""
    start, end = g[0]["start"], g[-1]["end"]
    if end - start <= MAX_LINE_SECONDS or len(g) < 4:
        return [g]
    best, best_score = len(g) // 2, float("-inf")
    for i in range(1, len(g)):
        at = g[i]["start"]
        if at - start < 2 or end - at < 2:
            continue
        score = (g[i]["start"] - g[i - 1]["end"]
                 + (0.4 if g[i - 1]["word"].strip().endswith(COMMAS) else 0)
                 + (0.4 if g[i - 1].get("cut") else 0)       # Whisper ended a segment here
                 - 0.3 * abs((at - start) / (end - start) - 0.5))
        if score > best_score:
            best, best_score = i, score
    return _split_long(g[:best]) + _split_long(g[best:])


def schedule(starts: list[float], lengths: list[float], total: float) -> tuple[list[dict], bool]:
    """Decide when each spoken line starts and how much to speed it up.

    Each line may run into the silence before the next one. Speech is sped up
    only as much as needed, and a line may start slightly late if the one before
    ran over. Returns (plan, fits); fits=False means the end had to be cut.
    """
    plan = []
    for cap in SPEED_STEPS:
        plan, cursor, ok = [], 0.0, True
        for i, (start, length) in enumerate(zip(starts, lengths)):
            begin = max(start, cursor)
            limit = starts[i + 1] if i + 1 < len(starts) else total
            room = max(0.05, limit - begin - 0.05)
            speed = min(cap, max(1.0, length / room))
            cursor = begin + length / speed + (0.05 if length else 0.0)
            plan.append({"start": begin, "speed": speed})
            if begin - start > MAX_DRIFT or cursor - 0.05 > total:
                ok = False
        if ok:
            return plan, True
    return plan, False


def split_cues(lines: list[dict]) -> list[dict]:
    """Break long lines into readable cues, sharing time by text length."""
    cues = []
    for l in lines:
        text = " ".join(l["text"].split())
        if not text:
            continue
        if len(text) <= CUE_CHARS:
            parts = [text]
        else:
            count = -(-len(text) // CUE_CHARS)
            width = min(CUE_CHARS, max(20, int(len(text) / count * 1.15)))
            parts = textwrap.wrap(text, width, break_on_hyphens=False)
        total = sum(map(len, parts))
        t, span = l["start"], max(0.3, l["end"] - l["start"])
        for p in parts:
            end = t + span * len(p) / total
            cues.append({"start": t, "end": end, "text": p})
            t = end
    for a, b in zip(cues, cues[1:]):       # cues must never overlap
        a["end"] = max(a["start"] + 0.05, min(a["end"], b["start"]))
    return cues


def _stamp(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{sep}{ms % 1000:03}"


def _rows(text: str) -> str:
    if len(text) <= ROW_CHARS:
        return text
    return "\n".join(textwrap.wrap(text, max(ROW_CHARS, len(text) // 2 + 6),
                                   break_on_hyphens=False))


def to_srt(lines: list[dict]) -> str:
    return "\n".join(
        f"{i}\n{_stamp(c['start'], ',')} --> {_stamp(c['end'], ',')}\n{_rows(c['text'])}\n"
        for i, c in enumerate(split_cues(lines), 1))


def to_vtt(lines: list[dict]) -> str:
    def esc(t):
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return "WEBVTT\n\n" + "\n".join(
        f"{_stamp(c['start'], '.')} --> {_stamp(c['end'], '.')}\n{esc(_rows(c['text']))}\n"
        for c in split_cues(lines))
