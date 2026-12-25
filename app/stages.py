"""The six stages. Each reads its inputs from storage and publishes its outputs,
so running one twice simply produces the same files again."""
import json
import logging
import wave

import numpy as np

from . import engines, languages, media
from .core import Context, PipelineError
from .textutil import COMFORT_SPEED, end_sentences, group_words, schedule, to_srt, to_vtt

log = logging.getLogger("stages")


def _save_text(ctx: Context, name: str, text: str) -> None:
    p = ctx.tmp / name
    p.write_text(text, encoding="utf-8", newline="\n")
    ctx.publish(p, name)


def _save_json(ctx, name, data):
    _save_text(ctx, name, json.dumps(data, ensure_ascii=False, indent=1))


def _load_json(ctx, name):
    return json.loads(ctx.fetch(name).read_text("utf-8"))


def _input(ctx):
    return ctx.storage.fetch(ctx.job["input_key"])


def extract(ctx: Context) -> None:
    src = _input(ctx)
    try:
        info = media.probe(src)
    except media.MediaError as e:
        log.error("unreadable video: %s", e)
        raise PipelineError("This file could not be read as a video. It may be damaged or in an "
                            "unsupported format.")
    if not info["video"]:
        raise PipelineError("This file has no video track.")
    if not info["audio"]:
        raise PipelineError("This video has no sound, so there is nothing to translate.")
    out = ctx.tmp / "audio.wav"
    try:
        # first_pts=0 keeps timing right when the sound starts later than the picture.
        media.ffmpeg([*media.SAFE_INPUT, "-i", str(src), "-map", f"0:{info['audio']['index']}",
                      "-af", "aresample=16000:async=1:first_pts=0", "-ac", "1",
                      "-c:a", "pcm_s16le", str(out)],
                     info["duration"], lambda p: ctx.progress(p, "Extracting sound"))
    except media.MediaError as e:
        log.error("extraction failed: %s", e)
        raise PipelineError("The sound could not be extracted. The video file may be damaged.")
    with wave.open(str(out)) as w:
        seconds = w.getnframes() / w.getframerate()
    if seconds < 0.2:
        raise PipelineError("This video's sound track is empty.")
    ctx.jobs.update(ctx.job["id"], duration=info["duration"] or seconds)
    ctx.publish(out, "audio.wav")


def _listen(ctx, model, audio, lang, task, message):
    """Returns Whisper's words per segment and the share of speech it had to guess."""
    segments, info = model.transcribe(
        audio, language=lang, task=task, beam_size=5, vad_filter=True, word_timestamps=True,
        condition_on_previous_text=False,
        chunk_length=30 if task == "translate" else engines.piece_seconds(lang),
        compression_ratio_threshold=2.4 if task == "translate" else engines.repetition_limit(lang))
    out, guessed, heard = [], 0.0, 0.0
    for s in segments:
        heard += s.end - s.start
        if s.temperature >= 0.6 or s.avg_logprob < -1.0:
            guessed += s.end - s.start
        out.append([{"start": w.start, "end": w.end, "word": w.word} for w in s.words or []])
        if out[-1]:
            out[-1][-1]["cut"] = True
        ctx.progress(s.end / max(info.duration, 0.1), message)
    return out, guessed / max(heard, 0.1)


def transcribe(ctx: Context) -> None:
    audio = str(ctx.fetch("audio.wav"))
    source, target = ctx.job["source"], ctx.job["target"]
    code = None if source == "auto" else languages.to_whisper(source)

    def run():
        model = engines.whisper(ctx.progress)
        ctx.progress(0, "Listening to the speech")
        lang, sure = code, 1.0
        if lang is None:
            lang, sure = engines.detect_language(model, audio)
        segments, unclear = _listen(ctx, model, audio, lang, "transcribe", "Listening to the speech")
        ours = source if source != "auto" else languages.from_whisper(lang)
        english = None
        if any(segments) and ours in languages.BY_CODE and ours not in ("en", target) \
                and languages.hear_english(ours):
            direct, vague = _listen(ctx, model, audio, lang, "translate",
                                    "Understanding the speech in English")
            if any(direct) and vague < 0.25:
                english, unclear = group_words(end_sentences(direct)), vague
        lines = group_words([w for s in segments for w in s])
        return lines, english, ours, sure, unclear

    with engines.gpu_turn(ctx.progress):
        lines, english, lang, sure, unclear = engines.with_fallback(run, ctx.warn)
    if not lines:
        raise PipelineError("No speech was found in this video.")
    ctx.jobs.update(ctx.job["id"], detected=lang)
    if source == "auto" and sure < 0.6:
        ctx.warn(f"The spoken language was detected as {languages.name(lang)}, but with low "
                 "confidence. If that is wrong, start again and choose the language yourself.")
    if unclear >= 0.25:
        ctx.warn(f"About {round(unclear * 100)}% of the speech could not be understood clearly, so "
                 "expect wrong or meaningless sentences. Clearer speech without music helps.")
    _save_text(ctx, "original.srt", to_srt(lines))
    _save_json(ctx, "transcript.json", {"language": lang, "lines": lines, "english": english})
    if lang not in languages.BY_CODE:
        raise PipelineError(f"The spoken language was detected as '{lang}', which the translation "
                            "model does not support. If that is wrong, choose the language yourself.")


def translate(ctx: Context) -> None:
    data = _load_json(ctx, "transcript.json")
    lines, source, target = data["lines"], data["language"], ctx.job["target"]
    if data.get("english"):          # already turned into English while listening
        lines, source = data["english"], "en"
    for code in sorted({source, target}) if source != target else ():
        if languages.BY_CODE[code]["translation"] != "good":
            ctx.warn(f"Translation involving {languages.name(code)} did badly in testing. "
                     "Expect wrong or missing meaning, and have a speaker check it.")
    texts = [l["text"] for l in lines]
    if source == target:
        if data["language"] == target:
            ctx.warn("The video is already in the chosen language, so the text was not translated.")
    else:
        originals = texts
        with engines.gpu_turn(ctx.progress):
            texts = engines.with_fallback(
                lambda: engines.translate_best(originals, source, target, ctx.progress), ctx.warn)
    result = [{**l, "text": t, "original": l["text"]} for l, t in zip(lines, texts)]
    empty = sum(not t for t in texts)
    if empty == len(texts):
        raise PipelineError("The translation came back empty.")
    if empty:
        ctx.warn(f"{empty} of {len(texts)} lines could not be translated and were left out.")
    _save_text(ctx, "translated.srt", to_srt(result))
    _save_text(ctx, "translated.vtt", to_vtt(result))
    _save_json(ctx, "translation.json", {"language": target, "lines": result})


def synthesize(ctx: Context) -> None:
    lines = _load_json(ctx, "translation.json")["lines"]
    info = languages.find_voice(ctx.job["target"], ctx.job["voice"])
    if info is None:
        raise PipelineError("The chosen voice is no longer available.")
    voice = engines.voice(info, ctx.progress)
    out, clips, pos = ctx.tmp / "speech.wav", [], 0
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(voice.rate)
        for i, l in enumerate(lines):
            audio = voice.say(l["text"]) if any(c.isalnum() for c in l["text"]) \
                else np.zeros(0, np.int16)
            w.writeframes(audio.astype("<i2").tobytes())
            clips.append({"offset": pos, "samples": len(audio), "start": l["start"]})
            pos += len(audio)
            ctx.progress((i + 1) / len(lines), f"Speaking line {i + 1} of {len(lines)}")
    if pos == 0:
        raise PipelineError("The voice produced no sound for this text.")
    silent = sum(c["samples"] == 0 for c in clips)
    if silent:
        ctx.warn(f"{silent} of {len(clips)} lines produced no speech.")
    ctx.publish(out, "speech.wav")
    _save_json(ctx, "speech.json", {"rate": voice.rate, "clips": clips})


def align(ctx: Context) -> None:
    meta = _load_json(ctx, "speech.json")
    rate, clips = meta["rate"], meta["clips"]
    total = ctx.job["duration"]
    with wave.open(str(ctx.fetch("speech.wav"))) as w:
        speech = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    plan, fits = schedule([c["start"] for c in clips], [c["samples"] / rate for c in clips], total)
    track = np.zeros(int(total * rate) + 1, np.int16)
    for i, (c, p) in enumerate(zip(clips, plan)):
        audio = speech[c["offset"]:c["offset"] + c["samples"]]
        if len(audio) and p["speed"] > 1.01:
            audio = media.change_speed(audio, rate, p["speed"])
        at = int(p["start"] * rate)
        audio = audio[:max(0, len(track) - at)]
        track[at:at + len(audio)] = np.clip(
            track[at:at + len(audio)].astype(np.int32) + audio, -32768, 32767)
        ctx.progress((i + 1) / len(clips), f"Fitting line {i + 1} of {len(clips)}")
    fast = sum(p["speed"] > COMFORT_SPEED for p in plan)
    if fast:
        ctx.warn(f"{fast} of {len(plan)} lines had to be spoken noticeably faster to fit.")
    if not fits:
        ctx.warn("The translated speech is much longer than the original. Some lines are late "
                 "or cut off at the end.")
    out = ctx.tmp / "dub.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(track.tobytes())
    _save_json(ctx, "timing.json", plan)
    ctx.publish(out, "dub.wav")


def merge(ctx: Context) -> None:
    src, dubbing = _input(ctx), ctx.job["voice"] is not None
    info = media.probe(src)
    v, total = info["video"], ctx.job["duration"]
    args = [*media.SAFE_INPUT, "-i", str(src)]
    original = f"[0:{info['audio']['index']}]"
    end = "aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo"
    if dubbing:
        args += ["-i", str(ctx.fetch("dub.wav"))]
        # Only the new voice: the original sound track is replaced completely.
        graph = f"[1:a]loudnorm=I=-16:TP=-1.5:LRA=11,{end}[a]"
    else:
        graph = f"{original}{end}[a]"
    args += ["-filter_complex", graph, "-map", f"0:{v['index']}", "-map", "[a]"]
    if v["codec_name"] == "h264" and v.get("pix_fmt") in ("yuv420p", "yuvj420p"):
        args += ["-c:v", "copy"]
        note = "Building the video"
    else:
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                 "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
        note = "Converting the video"
    out = ctx.tmp / "output.mp4"
    args += ["-c:a", "aac", "-b:a", "160k", "-t", f"{total:.3f}", "-map_metadata", "-1",
             "-movflags", "+faststart", str(out)]
    media.ffmpeg(args, total, lambda p: ctx.progress(p, note))
    check = media.probe(out)
    if not check["video"] or not check["audio"]:
        raise RuntimeError("The finished video is missing its picture or sound")
    ctx.publish(out, "output.mp4")


HANDLERS = {"extract": extract, "transcribe": transcribe, "translate": translate,
            "synthesize": synthesize, "align": align, "merge": merge}
