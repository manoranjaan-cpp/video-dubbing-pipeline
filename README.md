# Local AI video dubbing pipeline

Upload a video, choose a language, and get back a dubbed video and subtitle files.
Everything runs on your own computer: videos are never sent to a cloud service. The
internet is only used to download packages and models the first time they are needed.

**Python, FastAPI, SQLite, FFmpeg, faster-whisper, CTranslate2, Piper**

![A finished English to Spanish dub](docs/result.png)

## Highlights

- **Event-driven:** six separate worker processes connected by a persistent queue.
- **Recovers from failures:** retries, dead letters, duplicate protection, and restart
  of crashed workers.
- **101 languages** for subtitles, 56 of them with a voice.
- **Checks its own translations:** up to three models translate a line, the results are
  translated back, and the version that kept its meaning best is used.
- **Fits a 6 GB graphics card:** the workers take turns using it.

## Architecture

```mermaid
flowchart LR
    UI[Web page] --> API[FastAPI server]
    API --> Q[(SQLite event queue)]
    Q <--> E[1 Extract<br/>FFmpeg]
    Q <--> T[2 Transcribe<br/>Whisper]
    Q <--> L[3 Translate<br/>MADLAD, M2M100, IndicTrans2]
    Q <--> S[4 Synthesize<br/>Piper]
    Q <--> A[5 Align<br/>timing]
    Q <--> M[6 Merge<br/>FFmpeg]
    E & T & L & S & A & M <--> F[(File storage)]
    Q -. failed for good .-> D[Dead letters]
```

![The six steps while a video is being dubbed](docs/progress.png)

## Test results

`tools/check_spoken.py` translates 20 English sentences, speaks them, listens to the
speech with Whisper, and compares what it heard with the original (1.0 is identical):

| Spanish | German | Hindi | Telugu | Tamil | Georgian |
|---|---|---|---|---|---|
| 0.94 | 0.91 | 0.86 | 0.78 | 0.66 | 0.29 |

The score includes mistakes made by the voice and by the listening model. Of the 56
languages with a voice, the automatic checks rate 46 good, 8 weak and 2 poor. The page
warns about the weak and poor ones. These are automatic checks on a small set of
sentences, not a review by fluent speakers.

**Not tested:** long videos, several speakers, loud background music, and computers
other than Windows 11 with an NVIDIA RTX 4050 (6 GB).

## What you need

- Windows, Python 3.11 and [FFmpeg](https://ffmpeg.org) (`winget install Gyan.FFmpeg`)
- About 12 GB of free disk space for packages and models
- An NVIDIA graphics card is recommended. Without one, the slower processor is used.

## Start the app

1. Download or clone this repository, then double-click **`start.bat`**.
2. Wait until your browser opens <http://127.0.0.1:8000>.
3. Keep the black window open while you use the app. Close it to stop.

If you close it in the middle of a video, the app continues where it stopped next time.

## Dub a video

1. Choose a video, or drop it on the page.
2. Choose the language spoken in it. Leave **Auto-detect** if you are not sure.
3. Choose the language to translate into, and a voice.
4. Press **Start dubbing** and watch the six steps.
5. Watch the result, then download the video or the subtitles (`.srt`).

Languages under **Subtitles only** have no free local voice. You get translated
subtitles, and the video keeps its original sound.

In a dubbed video, the new voice replaces the whole original sound track, so music
and background noise are removed too.

## The first run is slower

These are downloaded once, into the `models` folder:

| What | Size | When |
|---|---|---|
| Speech recognition (Whisper large-v3) | 3.1 GB | First video |
| Main translator (MADLAD-400 3B) | 3.0 GB | First translation |
| Second translator (M2M100 1.2B) | 2.5 GB | First translation, for most languages |
| Translator for Indian languages (IndicTrans2) | 0.2 GB | First translation into Gujarati, Kannada, Marathi, Nepali, Odia, Punjabi, Tamil or Telugu |
| A voice (Piper) | usually 60 to 120 MB | First use of that voice |
| Chinese pronunciation helper | extra download | First Chinese dub |

## What to expect

- Translations contain mistakes. **Ask someone who speaks the language to check
  anything important.** Hindi speech was clearly weaker than English, Spanish and
  French in testing. Very short lines such as "Thank you." can also come out oddly.
- **Some languages are listed as "Unreliable translation".** Sentences
  translated there and back lost meaning in testing, or could not be checked properly.
  Results are in `tools/final_check.json` and `tools/spoken_check.json`.
- There is one voice for the whole video, even if several people speak. It does not
  copy the original voice, and lips will not match.
- When a translation is longer than the original, the speech is sped up. The page
  tells you when this is noticeable.

## If something goes wrong

| Problem | What to do |
|---|---|
| "Port 8000 is already in use" | The app is already open in another window. Close that one. |
| "Missing program: ffmpeg" | In PowerShell run `winget install Gyan.FFmpeg`, then restart the app. |
| A model download fails | Check your internet and press **Try again**. It continues where it stopped. |
| "The graphics card could not be used" | The app used the slower processor instead. Close games or other heavy programs. |
| The wrong language was detected | Start again and choose the language yourself. |
| A step failed | Read the message and press **Try again**. Details are in `data\logs`. |

Each step is tried up to 3 times. Problems that cannot fix themselves, such as a video
without sound, stop at once.

## Where things are

| Folder | Contents | Safe to delete? |
|---|---|---|
| `data\files` | Your videos and results | Use **Delete** on the page instead |
| `data\logs` | One log per step | Yes, while the app is closed |
| `models` | Downloaded models | Yes, they download again when needed |
| `.cache` | Temporary downloads | Yes, while the app is closed |
| `.venv` | Python packages | Yes, but `start.bat` must reinstall them |

## Licenses

This project is under the [GPL-3.0](LICENSE), because it uses Piper, which is too.
The models and voices are downloaded separately and keep their own licenses.

| Part | License |
|---|---|
| faster-whisper and the Whisper model | MIT |
| MADLAD-400 translation model | Apache 2.0 |
| M2M100 translation model | MIT |
| IndicTrans2 translation model | MIT |
| Piper speech program | GPL-3.0 |
| Voices | **Each has its own.** The page shows it under the voice. |

Some voices are for **non-commercial use only** or have unclear terms. Check this before
you publish or sell a video. This is a summary, not legal advice.

## How it works (for the curious)

```
page -> extract -> transcribe -> translate -> synthesize -> align -> merge
```

Each line is translated by every model that handles the language well enough. The app translates
the results back and keeps the version that kept its meaning best. For some
spoken languages, such as Tamil, it turns the speech straight into English first, because
that was more accurate than translating the written text.

Each step is a separate worker process. When one finishes, it puts an event in a queue
for the next.

| File | Job |
|---|---|
| `app/main.py` | Starts the page and workers, restarts a worker that crashes |
| `app/bus.py` | The event queue: retries, dead letters, duplicate protection |
| `app/storage.py` | Saves and loads files |
| `app/worker.py` | The loop every worker runs |
| `app/stages.py` | The six steps |
| `app/languages.json` | Languages, voices and licenses, generated by `tools/build_languages.py` |

- **Duplicates:** an event's id is the job plus the step, so the same work is never queued
  twice. A repeated delivery of a finished step is ignored.
- **Crashes:** a worker must report in every 10 seconds. After 30 seconds of silence its
  event is handed out again, and a late answer from the old worker is refused.
- **Dead letters:** events that failed for good stay listed at `/api/dead-letters`.
- **Redis and MinIO later:** write a class with the same methods as `EventBus` in
  `bus.py` or `Storage` in `storage.py`, and return it from `get_bus` or `get_storage`.
  Job status would stay in SQLite.

Run the automatic tests:

```powershell
.venv\Scripts\python -m pytest tests
```
