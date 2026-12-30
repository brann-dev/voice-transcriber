"""Meeting & audio transcription session engine, Markdown storage, renaming, and voice saving."""
from __future__ import annotations

import collections
import datetime
import errno
import math
import os
import queue
import re
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from . import asr, capture, catalog, diarize, llm, paths

RATE = 16000
FRAME = RATE // 10
QUIET = 250
AIM_SECONDS = 15
LONGEST_SECONDS = 28
PAUSE_TENTHS = 5
TURN_TENTHS = 8
SPOKEN_RE = re.compile(r"^\*\*\[([\d:]+)\] (.+?):\*\* (.*)$", re.M)
STAMP_RE = re.compile(r"(\d{4})-(\d\d)-(\d\d)_(\d\d)(\d\d)")
_TRANSCRIPT_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}

NOTHING_HEARD = "Nothing was said, so no transcript was saved."
NOTHING_IN_FILE = "No speech was found in this recording, so no transcript was saved."
UNREADABLE = "This file could not be read. It may be damaged, or have no sound in it."
NO_COMPUTER_SOUND = ("No sound has come from the computer for a few minutes. If you switched headphones or speakers, "
                     "stop and start the recording so it follows them.")
SOURCE_NAMES = {"mic": "microphone", "speakers": "computer audio"}
DETAILS = "\n\nDetails:\n"  # what follows it is for whoever helps: the page folds it away
QUEUE_ROOM = 4          # pieces of a recording that may wait for the speech model before reading pauses
SILENT_AFTER = 150      # tenths of a second of pure digital silence before the microphone hint
SPEAKERS_SILENT_AFTER = 1800    # the same for the computer's sound, while the microphone does hear something
LONG_GAP = 30.0         # seconds without any sound data that are no hiccup: the computer was asleep


def write_text_safely(path: Path, text: str) -> None:
    """Replace a file in one step, so a crash or a full disk never leaves half a transcript."""
    spare = path.with_name(f".{path.name}.tmp")
    try:
        spare.write_text(text, encoding="utf-8")
    except OSError:
        try:
            spare.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        os.replace(spare, path)
    except PermissionError:             # Windows, while another program has the transcript open
        path.write_text(text, encoding="utf-8")
        try:
            spare.unlink()
        except OSError:
            pass


def clock(seconds: float) -> str:
    """A place in a recording, written as in its transcript: 01:02:03."""
    whole = int(seconds)
    return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}"


def level_of(rms: float) -> float:
    """Loudness for a meter, 0 to 1: -60 dB and quieter is 0, as loud as it goes is 1."""
    if rms < 1.0:
        return 0.0
    return round(max(0.0, min(1.0, 1.0 + 20.0 * math.log10(rms / 32768.0) / 60.0)), 3)


def started_at(name: str, fallback: float) -> float:
    """When a meeting began, from its file's name: the file's own date moves with every rename and summary."""
    match = STAMP_RE.match(name)
    if match:
        try:
            return datetime.datetime(*(int(part) for part in match.groups())).timestamp()
        except (ValueError, OverflowError, OSError):
            pass
    return fallback


def tidy_generated(text: str) -> str:
    """A model's writing as it goes into a transcript: its own big headings would read as new sections."""
    return "\n".join(re.sub(r"^#{1,2}(?=\s)", "###", line.rstrip()) for line in text.strip().splitlines())


def fit_bytes(text: str, most: int, *, keep_end: bool = False) -> str:
    """Cut a text for use in a file name: Linux counts 255 bytes, and a Chinese character takes three."""
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) <= most:
        return text
    return (raw[-most:] if keep_end else raw[:most]).decode("utf-8", errors="ignore")


def disk_trouble(err: BaseException) -> str:
    """Why something could not be saved, in a few plain words."""
    if isinstance(err, OSError):
        if err.errno == errno.ENOSPC or getattr(err, "winerror", None) == 112:
            return "the disk is full"
        if isinstance(err, PermissionError):
            return "the app may not write in its folder, or another program is using the file"
        if isinstance(err, FileNotFoundError):
            return "the folder is gone"
    return str(err) or err.__class__.__name__


def split_details(text: str) -> tuple[str, str]:
    """An error's plain sentence, and its technical lines."""
    plain, _, details = text.partition(DETAILS)
    return plain.strip(), details.strip()


def safe_file_stem(name: str) -> str:
    """A person's name as a file name every system accepts."""
    stem = fit_bytes(re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:80], 200)
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", stem):
        stem += "_"
    return stem


def _unique_transcript_path(folder: Path, stem: str) -> Path:
    candidate = folder / f"{stem}.md"
    idx = 2
    while candidate.exists():
        candidate = folder / f"{stem}-{idx}.md"
        idx += 1
    return candidate


def save_wav(path: Path, audio: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(audio)


def loudness(frame: bytes) -> float:
    n = len(frame) // 2
    if n <= 0:
        return 0.0
    samples = struct.unpack_from(f"<{n}h", frame)
    return (sum(s * s for s in samples) / n) ** 0.5


def read_transcript(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    body, *sections = re.split(r"\n(?=## )", raw)
    title = body.strip().splitlines()[0].lstrip("# ").strip() if body.strip() else path.stem
    lines = [{"time": at, "who": who, "text": text} for at, who, text in SPOKEN_RE.findall(body)]
    sec_map = {sec.partition("\n")[0][3:].strip(): sec.partition("\n")[2].strip() for sec in sections}
    people = list(dict.fromkeys(line["who"] for line in lines))
    return {
        "file": path.name,
        "path": str(path),
        "title": title,
        "body": body.rstrip(),
        "lines": lines,
        "sections": sec_map,
        "people": people,
    }


def list_transcripts(root: Path | None = None, query: str = "", limit: int = 120) -> list[dict[str, Any]]:
    folder = paths.meetings_dir(root)
    kept: set[str] = set()
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return []
    for entry in entries:
        match = re.fullmatch(r"(.+)-\d{6}-.+-\d+\.wav", entry.name)
        if match:
            kept.add(match.group(1))
    q = query.strip().lower()
    items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for entry in entries:
        if not entry.name.endswith(".md") or entry.name.startswith(".") or not entry.is_file():
            continue
        try:
            st = entry.stat()
            ckey = (entry.path, st.st_mtime_ns, st.st_size)
            seen_keys.add(ckey)
            parsed = _TRANSCRIPT_CACHE.get(ckey)
            if parsed is None:
                parsed = read_transcript(Path(entry.path))
                _TRANSCRIPT_CACHE[ckey] = parsed
        except OSError:
            continue
        if q:
            haystack = (parsed["title"] + " " + " ".join(parsed["people"]) + " " + parsed["body"]).lower()
            if q not in haystack:
                continue
        began = started_at(entry.name, st.st_mtime)
        items.append({
            "file": entry.name,
            "title": parsed["title"],
            "lines": len(parsed["lines"]),
            "people": parsed["people"],
            "notes": "Status notes" in parsed["sections"],
            "summary": "Summary" in parsed["sections"],
            "audio": Path(entry.name).stem in kept,
            "changed": began,
            "when": time.strftime("%d %b %Y, %H:%M", time.localtime(began)),
        })
    if len(_TRANSCRIPT_CACHE) > 500:
        for stale in [k for k in _TRANSCRIPT_CACHE if k not in seen_keys]:
            _TRANSCRIPT_CACHE.pop(stale, None)
    items.sort(key=lambda item: (item["changed"], item["file"]), reverse=True)
    return items[:limit]


def safe_transcript_path(filename: str, root: Path | None = None) -> Path:
    if not re.fullmatch(r"[^/\\\x00]+\.md", filename or "") or filename.startswith("."):
        raise ValueError("Invalid transcript filename.")
    folder = paths.meetings_dir(root).resolve()
    target = (folder / filename).resolve()
    if target.parent != folder or not target.is_file() or target.is_symlink():
        raise FileNotFoundError(f"Transcript not found: {filename}")
    return target


def rename_speakers(filename: str, mapping: dict[str, str], root: Path | None = None) -> dict[str, int]:
    path = safe_transcript_path(filename, root)
    clean_map: dict[str, str] = {}
    for old, new in mapping.items():
        old_s = str(old).strip()
        new_s = re.sub(r"[\x00-\x1f\x7f]", " ", str(new)).strip()[:80]
        if old_s and new_s and old_s != new_s:
            clean_map[old_s] = new_s
    if not clean_map:
        raise ValueError("Provide at least one new speaker name.")

    counts: collections.Counter[str] = collections.Counter()

    def repl(match: re.Match[str]) -> str:
        who = match.group(2)
        if who in clean_map:
            counts[who] += 1
            return match.group(1) + clean_map[who] + ":**"
        return match.group(0)

    text = path.read_text(encoding="utf-8")
    updated = re.sub(r"^(\*\*\[[\d:]+\] )(.+?):\*\*", repl, text, flags=re.M)
    write_text_safely(path, updated)
    return dict(counts)


def rename_title(filename: str, title: str, root: Path | None = None) -> str:
    """Give a meeting a name of the user's own: the first line of its transcript."""
    path = safe_transcript_path(filename, root)
    clean = re.sub(r"[\x00-\x1f\x7f]", " ", str(title)).strip().lstrip("#").strip()[:120]
    if not clean:
        raise ValueError("Give the meeting a name.")
    raw = path.read_text(encoding="utf-8")
    first, newline, rest = raw.partition("\n")
    write_text_safely(path, f"# {clean}{newline}{rest}" if first.startswith("#") else f"# {clean}\n\n{raw}")
    return clean


def add_llm_section(
    filename: str,
    heading: str,
    prompt: str,
    model_id: str,
    *,
    root: Path | None = None,
    on_status: Callable[[str], None] | None = None,
) -> str:
    path = safe_transcript_path(filename, root)
    parsed = read_transcript(path)
    text = tidy_generated(llm.generate_section(parsed["body"], prompt, model_id, root=root, on_status=on_status))
    raw = path.read_text(encoding="utf-8")      # read again: a rename may have happened while the model wrote
    body, *sections = re.split(r"\n(?=## )", raw)
    kept = [sec.rstrip() for sec in sections if not sec.startswith(f"## {heading}\n")]
    write_text_safely(path, "\n\n".join([body.rstrip(), *kept, f"## {heading}\n\n{text}"]) + "\n")
    return text


def save_voices_from_transcript(filename: str, root: Path | None = None) -> list[str]:
    """Extract 3-10 s clean voice prints from kept audio for every named speaker."""
    path = safe_transcript_path(filename, root)
    folder = path.parent
    vdir = paths.voices_dir(root)
    kept: dict[str, list[tuple[str, Path]]] = collections.defaultdict(list)
    for wav_file in folder.glob("*.wav"):
        match = re.fullmatch(re.escape(path.stem) + r"-(\d{6})-(.+)-\d+\.wav", wav_file.name)
        if match:
            kept[match.group(1)].append((match.group(2), wav_file))
    if not kept:
        raise RuntimeError("No audio clips were kept for this transcript. Enable 'Keep audio clips' before recording.")

    lines_by_clock: dict[str, list[str]] = collections.defaultdict(list)
    for clock, label in re.findall(r"^\*\*\[([\d:]+)\] (.+?):\*\*", path.read_text(encoding="utf-8"), re.M):
        lines_by_clock[clock.replace(":", "")].append(label)

    spoken: dict[str, list[Path]] = collections.defaultdict(list)
    for clock, labels in lines_by_clock.items():
        if len(labels) == 1 and len(kept[clock]) == 1 and kept[clock][0][0] != "me":
            spoken[labels[0]].append(kept[clock][0][1])

    people: list[tuple[str, bytes]] = []
    for name in sorted(spoken):
        if re.fullmatch(r"Me|Them|Speaker \d+|.+ or .+", name) or "/" in name or "\\" in name:
            continue
        clips: list[bytes] = []
        for wav_file in spoken[name]:
            with wave.open(str(wav_file), "rb") as w:
                clips.append(w.readframes(w.getnframes()))
        longest = b""
        for clip in sorted(clips, key=len, reverse=True):
            if len(clip) >= 2 * RATE * 2 and len(longest) < 40 * RATE * 2:
                longest += clip
        if longest:
            people.append((name, longest))

    if not people:
        raise RuntimeError("Rename speakers (e.g. Speaker 1 -> Alice) before saving their voices.")

    messages: list[str] = []
    worker = diarize.Diarizer(people, root=root)
    try:
        if not worker.failed:
            worker.hear(bytes(3 * RATE * 2))
    finally:
        worker.finish()
    if worker.failed or len(worker.ahead) < worker.lead:
        raise RuntimeError(f"Could not isolate clear speech: {worker.failed or 'diarizer did not complete'}")

    for (name, s0, s1), (_, audio) in zip(worker.spans, people):
        speech = diarize.clear_speech(audio, worker.ahead[s0:s1], diarize.SAMPLE_SECONDS)
        if len(speech) < diarize.LEAST_SECONDS * RATE * 2:
            messages.append(f"{name}: skipped (needs at least {diarize.LEAST_SECONDS} s of clear solo speech).")
            continue
        dest = vdir / f"{safe_file_stem(name) or 'voice'}.wav"
        save_wav(dest, speech)
        messages.append(f"{name}: saved {len(speech) / (RATE * 2):.0f} s voice sample.")
    return messages


class _Stopped(Exception):
    """Stop was pressed before the meeting had begun."""


class _Source:
    """One thing a meeting listens to: the microphone, the computer's sound, or a recording."""

    def __init__(self, kind: str, who: str, stream: capture.AudioStream,
                 origin: datetime.datetime | None, voices: diarize.Diarizer | None):
        self.kind = kind            # mic | speakers | file
        self.who = who
        self.stream = stream
        self.origin = origin        # None for live sound: the clock on the wall
        self.voices = voices
        self.lost = False           # it stopped in the middle of a meeting and did not come back


class MeetingSession:
    """Runs one live meeting or audio-file transcription job in background threads."""

    _seq = 0

    def __init__(
        self,
        *,
        asr_model: str,
        listen_mode: str = "both",
        file_path: Path | None = None,
        display_name: str = "",
        delete_file_after: bool = False,
        clean_mode: bool = False,
        language: str = "",
        context_prompt: str = "",
        enable_diarize: bool = True,
        keep_audio: bool = False,
        mic_device: str = "",
        speaker_device: str = "",
        my_name: str = "",
        root: Path | None = None,
        on_change: Callable[[], None] | None = None,
        on_live: Callable[[dict[str, Any]], None] | None = None,
        on_levels: Callable[[dict[str, Any]], None] | None = None,
        asr_server_factory: Callable[[], Any] | None = None,
    ):
        MeetingSession._seq += 1
        self.id = MeetingSession._seq
        self.root = root
        self.asr_model = asr_model
        self.listen_mode = listen_mode
        self.file_path = file_path
        self.kind = "file" if file_path else "live"
        self.display_name = display_name.strip() or (file_path.name if file_path else "")
        self.delete_file_after = delete_file_after
        self.clean_mode = clean_mode
        self.language = language
        self.context_prompt = context_prompt
        self.enable_diarize = enable_diarize
        self.keep_audio = keep_audio
        self.mic_device = mic_device
        self.speaker_device = speaker_device
        self.my_name = my_name.strip()
        self._on_change = on_change
        self._on_live = on_live
        self._on_levels = on_levels
        self._asr_server_factory = asr_server_factory

        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._pieces: queue.Queue[tuple[datetime.datetime, str, bytes] | None] = queue.Queue()
        self.began = time.time()
        self.ended: float | None = None
        self.phase = "starting"      # starting | listening | stopping | done | error
        self.lines: list[dict[str, str]] = []
        self._whens: list[datetime.datetime] = []       # when each line was said, for their order
        self.messages: list[str] = []
        self.error = ""
        self.transcript_path: Path | None = None
        self.title = ""
        self.total_seconds = 0.0     # a recording's length, 0 when unknown
        self.audio_seconds = 0.0     # how far into the recording the writing has come
        self._pending = 0            # pieces of speech waiting for the speech model
        self._levels: dict[str, float | None] = {"mic": None, "speakers": None}
        self._asr_server: Any = None
        self._loading = False
        self._length_known = False      # total_seconds is what the file says, not a guess
        self._trouble = ""              # why a recording could not be read, or not to its end
        self._said: set[str] = set()    # troubles that were told of already
        self._mic_heard = 0             # tenths of a second in which the microphone heard something
        self._unwritten = 0.0           # seconds of sound that gave no words, while no line is written yet
        self._stopping_early = False    # Stop was pressed, as against a recording that came to its end
        self._sources: list[_Source] = []
        self._streams: list[capture.AudioStream] = []
        self._diarizers: list[diarize.Diarizer] = []

        spec = catalog.MODEL_BY_ID[asr_model]
        if spec.family == "tinyasr":
            # A pack writes in exactly one of its languages: the one chosen, else its first.
            self.language = language = catalog.pack_language(spec, language)
        bits = [spec.name]
        if clean_mode and spec.supports_clean:
            bits.append("clean")
        if language:
            bits.append(dict(spec.language_options).get(language, language))
        if self.file_path:
            bits.append(self.display_name)
        else:
            bits.append({"both": "mic + speakers", "speakers": "speakers only", "mic": "mic only"}.get(listen_mode, listen_mode))
        if keep_audio:
            bits.append("audio kept")
        self.about = " · ".join(bits)

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def running(self) -> bool:
        with self._lock:
            return self.phase not in ("done", "error")

    def stop(self) -> None:
        with self._lock:
            if self.phase in ("done", "error"):
                return
            self.phase = "stopping"
            loading = self._asr_server if self._loading else None
        self._stopping.set()
        for stream in list(self._streams):
            stream.close()
        if loading is not None:         # the speech model is still loading: nobody needs it any more
            try:
                loading.close()
            except Exception:
                pass
        self._notify()

    def work_left(self) -> tuple[int, int]:
        """Something that keeps changing for as long as what was heard is still being worked through."""
        with self._lock:
            pending = self._pending
        return pending, sum(len(diar.labels) for diar in list(self._diarizers))

    def _notify(self) -> None:
        if self._on_change:
            self._on_change()

    def _notify_live(self, new_lines: int = 0) -> None:
        """Tell the page what was added, so it need not ask for everything again."""
        if self._on_live:
            with self._lock:
                since = len(self.lines) - new_lines
            self._on_live(self.snapshot(since=since))
        else:
            self._notify()

    def _add_message(self, text: str) -> None:
        with self._lock:
            self.messages.append(text)
        self._notify_live()

    def _say_once(self, about: str, text: str) -> None:
        if about not in self._said:
            self._said.add(about)
            self._add_message(text)

    def _take_back(self, text: str) -> None:
        """Remove a message that is no longer true."""
        with self._lock:
            if text not in self.messages:
                return
            self.messages.remove(text)
        self._notify_live()

    def _set_level(self, kind: str, level: float | None) -> None:
        if kind not in self._levels or self._levels[kind] == level:
            return
        self._levels[kind] = level
        if self._on_levels:
            self._on_levels(dict(self._levels))

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            total = len(self.lines)
            start_at = max(0, min(since, total))
            return {
                "id": self.id,
                "kind": self.kind,
                "phase": self.phase,
                "about": self.about,
                "began": self.began,
                "seconds": round((self.ended or time.time()) - self.began),
                "file": self.transcript_path.name if self.transcript_path else "",
                "transcript": str(self.transcript_path) if self.transcript_path else "",
                "title": self.title,
                "count": total,
                "from": start_at,
                "lines": list(self.lines[start_at:]),
                "messages": list(self.messages),
                "error": self.error,
                "pending": self._pending,
                "audio_seconds": round(self.audio_seconds, 1),
                "total_seconds": round(self.total_seconds, 1),
                "levels": dict(self._levels),
            }

    def _write_markdown(self) -> None:
        if not self.transcript_path:
            return
        with self._lock:
            # By the moment it was said, not by the clock's digits: a meeting may run past midnight.
            ordered = [line for _, _, line in sorted(zip(self._whens, range(len(self.lines)), self.lines))]
            body = "\n".join(f"**[{line['time']}] {line['who']}:** {line['text']}\n" for line in ordered)
        write_text_safely(self.transcript_path, f"{self.title}\n\n{body}")

    def _check_stop(self) -> None:
        if self._stopping.is_set():
            raise _Stopped()

    def _run(self) -> None:
        try:
            try:
                self._open()
                self._listen()
            except _Stopped:
                pass
            error = self._trouble
        except Exception as err:
            with self._lock:
                nothing_yet = not self.lines
            # Stop pressed while the model loaded ends the loading with an error of its own making.
            error = "" if self._stopping.is_set() and nothing_yet else (str(err) or err.__class__.__name__)
        self._finish(error)

    def _clean_up(self) -> None:
        """Close the sound, the speaker model and the speech model, and remove the copy of an uploaded recording."""
        for stream in list(self._streams):
            try:
                stream.close()
            except Exception:
                pass
        for diar in list(self._diarizers):
            try:
                diar.finish()
            except Exception:
                pass
        if self._asr_server is not None:
            try:
                self._asr_server.close()
            except Exception:
                pass
        if self.delete_file_after and self.file_path is not None:
            try:
                self.file_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _finish(self, error: str) -> None:
        """Write the last of the transcript, or remove an empty one, clean up, and only then say how it ended."""
        with self._lock:
            empty = not self.lines
            path = self.transcript_path
        if path is not None and empty:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        elif path is not None:
            try:
                self._write_markdown()
            except OSError as err:
                error = error or f"The last part of the transcript could not be saved ({disk_trouble(err)}).{DETAILS}{err}"
        # Whoever sees "done" may start a summary, which needs the speech model's memory, or quit.
        self._clean_up()
        with self._lock:
            if empty:
                self.transcript_path = None
                if not error:
                    self.messages.append(NOTHING_IN_FILE if self.file_path else NOTHING_HEARD)
            elif self.file_path and not error and not self._stopping_early:
                self.audio_seconds = self.total_seconds or self.audio_seconds
            self._levels = {"mic": None, "speakers": None}
            self.ended = time.time()
            self.error = error
            self.phase = "error" if error else "done"
        self._notify()

    def _voices(self) -> diarize.Diarizer | None:
        if not self.enable_diarize:
            return None
        diar = diarize.Diarizer(diarize.load_voice_samples(paths.voices_dir(self.root)), root=self.root,
                                on_message=self._add_message)
        self._diarizers.append(diar)
        return diar

    def _open(self) -> None:
        """Everything before the first word: the transcript's name, the speech model, the sound."""
        started = datetime.datetime.now()
        mdir = paths.meetings_dir(self.root)
        if self.file_path:
            safe_stem = fit_bytes(re.sub(r"[^\w.-]+", "_", Path(self.display_name).stem)[:60], 120) or "audio"
            self.transcript_path = _unique_transcript_path(mdir, f"{started:%Y-%m-%d_%H%M}-{safe_stem}")
            self.title = f"# {self.display_name}"
        else:
            self.transcript_path = _unique_transcript_path(mdir, f"{started:%Y-%m-%d_%H%M}")
            self.title = f"# Meeting, {started:%d %B %Y, %H:%M}"

        # Whatever can be refused is refused before the minute of loading, not after it.
        asr.validate_language(self.asr_model, self.language)
        if self.file_path and not paths.find_ffmpeg(self.root):
            raise RuntimeError("Reading a recording needs FFmpeg, which is not installed yet. Add it under Setup.")

        # One warm speech model for the whole meeting or file.
        self._add_message(f"Loading {catalog.MODEL_BY_ID[self.asr_model].name}…")
        if self._asr_server_factory:
            self._asr_server = self._asr_server_factory()
        else:
            server = asr.open_server(self.asr_model, root=self.root)
            with self._lock:
                self._asr_server, self._loading = server, True
            self._check_stop()
            try:
                server.start()
            finally:
                with self._lock:
                    self._loading = False
            if server.note:
                self._add_message(server.note)
        self._check_stop()

        if self.file_path:
            self.total_seconds, self._length_known = capture.probe_length(self.file_path, self.root)
            stream = capture.open_file_stream(self.file_path, root=self.root)
            self._streams.append(stream)
            self._sources.append(_Source("file", "Them", stream, datetime.datetime(1, 1, 1), self._voices()))
            return

        wanted = [kind for kind in ("mic", "speakers") if self.listen_mode in ("both", kind)]
        refused: list[tuple[str, str]] = []
        for kind in wanted:
            device = self.mic_device if kind == "mic" else self.speaker_device
            try:
                stream = capture.open_live_stream(kind, device, root=self.root)
            except Exception as err:
                refused.append((kind, str(err) or err.__class__.__name__))
                continue
            self._streams.append(stream)
            if stream.note:
                self._add_message(stream.note)
            if kind == "mic":
                self._sources.append(_Source(kind, self.my_name or "Me", stream, None, None))
            else:
                self._sources.append(_Source(kind, "Them", stream, None, self._voices()))
        if not self._sources:
            said = [split_details(why) for _, why in refused]
            details = "\n".join(more for _, more in said if more)
            raise RuntimeError(" ".join(dict.fromkeys(plain for plain, _ in said)) + (DETAILS + details if details else ""))
        for kind, why in refused:       # one of the two is better than no meeting at all
            other = SOURCE_NAMES[self._sources[0].kind]
            plain = split_details(why)[0]
            if "could not be" not in plain:
                plain = f"The {SOURCE_NAMES[kind]} could not be opened: {plain}"
            self._add_message(f"{plain.rstrip('.')}. The recording goes on with the {other} only.")

    def _listen(self) -> None:
        self._write_markdown()
        self._check_stop()
        with self._lock:
            if self.phase == "starting":
                self.phase = "listening"
        self._add_message("Listening…" if not self.file_path else f"Transcribing {self.display_name}…")
        self._notify()

        listeners = [threading.Thread(target=self._listen_safely, args=(source,), daemon=True) for source in self._sources]
        worker = threading.Thread(target=self._transcribe_loop, daemon=True)
        for thread in listeners + [worker]:
            thread.start()

        while not self._stopping.is_set() and any(thread.is_alive() for thread in listeners):
            time.sleep(0.15)

        with self._lock:
            self._stopping_early = self._stopping.is_set()
            if self.phase == "listening":
                self.phase = "stopping"
        self._stopping.set()
        self._notify()

        for stream in list(self._streams):
            stream.close()
        # Each listener hands over its last piece as it ends; the worker must not be told "that was all" before.
        deadline = time.monotonic() + 600
        for thread in listeners:
            thread.join(timeout=max(1.0, deadline - time.monotonic()))
        self._pieces.put(None)
        worker.join()

    def _listen_safely(self, source: _Source) -> None:
        try:
            self._listen_loop(source)
        except Exception as err:
            details = DETAILS + (str(err) or err.__class__.__name__)
            if source.origin is not None:
                self._trouble = f"The recording could not be read to its end. Try it once more.{details}"
            elif not self._stopping.is_set():
                self._say_lost(source, details)
        finally:
            self._set_level(source.kind, None)

    def _say_lost(self, source: _Source, details: str = "") -> None:
        """One of the things a meeting listens to is gone for good: which, what goes on, and what helps."""
        source.lost = True
        name = SOURCE_NAMES[source.kind]
        others = [SOURCE_NAMES[other.kind] for other in self._sources if not other.lost]
        if others:
            self._add_message(f"The {name} stopped and could not be reconnected. The recording goes on with the "
                              f"{others[0]} only. To bring the {name} back, stop the recording and start it again.{details}")
        else:
            self._add_message(f"The {name} stopped and could not be reconnected. There is nothing left to listen to, "
                              f"so the recording ends here. Check the connection, then start a new one.{details}")

    def _check_reading(self, stream: capture.AudioStream, seconds: float) -> None:
        """Whether a recording was read to its end: a damaged one must not pass for a short one.

        FFmpeg's exit code says so only when it could not begin. When a file breaks off half way, it
        complains, ends as if all was well, and has given less sound than the file is long.
        """
        code, said = stream.ended()
        details = DETAILS + said if said else ""
        short = self._length_known and self.total_seconds - seconds > max(10.0, self.total_seconds * 0.05)
        if seconds <= 0:
            self._trouble = UNREADABLE + details
        elif code or (said and short) or "Error during demuxing" in said:
            self._trouble = (f"The recording could only be read up to {clock(seconds)}. The file seems to be damaged from "
                             f"there on. If you have another copy of it, try that one.{details}")
        elif short:
            self._add_message(f"The sound in this recording ends at {clock(seconds)}, but the file should be "
                              f"{clock(self.total_seconds)} long. If something is missing from the transcript, "
                              "the file may be incomplete.")

    def _reopen(self, source: _Source) -> capture.AudioStream | None:
        """A device went away in the middle of a meeting: carry on with whatever the default one is now."""
        name = SOURCE_NAMES[source.kind]
        self._add_message(f"The {name} stopped. Was it unplugged? Trying to reconnect…")
        source.stream.close()
        for wait in (1, 2, 4, 8):
            if self._stopping.wait(wait):
                return None
            try:
                fresh = capture.open_live_stream(source.kind, "", root=self.root)
            except Exception:
                continue
            if source.stream in self._streams:
                self._streams.remove(source.stream)
            self._streams.append(fresh)
            source.stream = fresh
            if self._stopping.is_set():
                fresh.close()
                return None
            self._add_message(f"Reconnected: now using the default {name}.")
            return fresh
        return None

    def _listen_loop(self, source: _Source) -> None:
        who, stream, voices = source.who, source.stream, source.voices
        live = source.origin is None
        # When the first tenth of a second was heard. After a long gap another start counts, from that tenth on.
        starts = [(0, source.origin or datetime.datetime.fromtimestamp(time.time()))]
        begun = opened = time.monotonic()
        short_lives = 0
        received = 0
        unread = bytearray()
        waiting: collections.deque[tuple[bytes, float]] = collections.deque()
        piece: list[tuple[bytes, bool]] = []
        taken = 0
        quiet_run = 0
        lead = 0
        rival = rival_at = rival_run = 0
        peak = loudest = 0.0
        hinted = False
        nothing_played = 0
        mic_heard_before = 0        # of the microphone, when the computer was last heard

        def said_at(tenth: int) -> datetime.datetime:
            start = [start for since, start in starts if since <= tenth][-1]
            return start + datetime.timedelta(seconds=tenth / 10.0)

        def skip_long_gap(arrived: int) -> None:
            """The computer was asleep: the clock moves on, and the gap is not filled with silence.

            Both clocks are looked at, because the one that only counts seconds stands still during
            sleep on some systems and runs on with others (Windows).
            """
            nonlocal begun
            heard = (received * FRAME * 2 + len(unread) + arrived) / (RATE * 2)
            gap = time.monotonic() - begun - heard
            if gap > LONG_GAP:
                begun += gap
            start = starts[-1][1]
            missed = (datetime.datetime.fromtimestamp(time.time()) - start).total_seconds() - heard
            if missed > LONG_GAP:
                starts.append((received, start + datetime.timedelta(seconds=missed)))

        def hand_over(upto: int | None = None) -> None:
            nonlocal piece
            ready, piece = (piece, []) if upto is None else (piece[:upto], piece[upto:])
            if sum(sound for _, sound in ready) >= 6:
                when = said_at(taken - len(piece) - len(ready))
                speaker_name = voices.name(lead) if (voices and not voices.failed and lead) else who
                if not live and self._pieces.qsize() >= QUEUE_ROOM:
                    # A recording is read much faster than it is written down: wait, so that hours of
                    # sound never sit in memory. The speaker model is not late meanwhile, only unasked.
                    while self._pieces.qsize() >= QUEUE_ROOM and not self._stopping.is_set():
                        time.sleep(0.05)
                    if voices:
                        voices.answered = time.monotonic()
                with self._lock:
                    self._pending += 1
                self._pieces.put((when, speaker_name, b"".join(audio for audio, _ in ready)))

        def take(audio: bytes, rms: float, speaker: int) -> None:
            nonlocal piece, taken, quiet_run, lead, rival, rival_at, rival_run
            if any(since == taken for since, _ in starts[1:]):
                hand_over()             # what was said before the computer slept is a line of its own
                lead = rival_run = 0
            sound = rms >= QUIET or bool(speaker)
            quiet_run = 0 if sound else quiet_run + 1
            if not sound and not any(had for _, had in piece):
                piece = piece[-2:]
            piece.append((audio, sound))
            taken += 1
            if speaker and not lead:
                lead = speaker
            elif speaker and speaker == lead:
                rival_run = 0
            elif speaker:
                if speaker != rival or not rival_run:
                    rival, rival_at, rival_run = speaker, len(piece) - 1, 0
                rival_run += 1
                if rival_run >= TURN_TENTHS:
                    if sum(had for _, had in piece[:rival_at]) >= 6:
                        hand_over(rival_at)
                    lead, rival_run = rival, 0
            seconds = len(piece) / 10.0
            if any(had for _, had in piece) and (
                (seconds >= AIM_SECONDS and quiet_run >= PAUSE_TENTHS)
                or seconds >= LONGEST_SECONDS
                or (quiet_run >= 30 and seconds >= 3.0)
            ):
                hand_over()
                lead = rival_run = 0

        def drain_waiting(at_all: bool = False) -> None:
            while waiting:
                speaker = voices.speaker(taken) if (voices and not voices.failed) else 0
                if speaker is None and not at_all:
                    return
                take(*waiting.popleft(), speaker or 0)

        last = False                # a recording's leftover was filled up to a whole frame: nothing follows it
        while not self._stopping.is_set():
            chunk = stream.read(timeout=0.3)
            if chunk is None:
                if self._stopping.is_set() or (not live and not unread):
                    break
                if not live:
                    # A recording seldom ends on a full tenth of a second. What is left over is heard too,
                    # filled up with silence: a word spoken right up to the end would lose its last sound,
                    # and a small speech model then leaves out the whole word.
                    chunk, last = bytes(FRAME * 2 - len(unread)), True
                else:
                    # A device that keeps dying the moment it is opened is not coming back.
                    short_lives = short_lives + 1 if time.monotonic() - opened < 10 else 1
                    fresh = self._reopen(source) if short_lives <= 3 else None
                    if fresh is None:
                        break
                    stream, opened, chunk = fresh, time.monotonic(), b""
            if live:
                skip_long_gap(len(chunk))
            if chunk:
                unread += chunk
            elif live:
                late = int((time.monotonic() - begun) * 10) - received - len(unread) // (FRAME * 2)
                if late > 5:
                    unread += bytes((late - 2) * FRAME * 2)
            while len(unread) >= FRAME * 2:
                frame = bytes(unread[:FRAME * 2])
                del unread[:FRAME * 2]
                received += 1
                rms = loudness(frame)
                waiting.append((frame, rms))
                if live:
                    peak = max(rms, peak * 0.6)
                    loudest = max(loudest, rms)
                    if received % 2 == 0:
                        self._set_level(source.kind, level_of(peak))
                    if source.kind == "mic":
                        self._mic_heard += rms >= QUIET
                        if not hinted and received >= SILENT_AFTER and loudest < 2:
                            hinted = True
                            self._add_message("Nothing is coming from the microphone. Is it muted, or is another one "
                                              "chosen under Audio Devices?")
                    elif rms >= 2:
                        nothing_played, mic_heard_before = 0, self._mic_heard
                        if hinted:
                            hinted = False
                            self._take_back(NO_COMPUTER_SOUND)
                    else:
                        nothing_played += 1
                        if (not hinted and nothing_played >= SPEAKERS_SILENT_AFTER
                                and self._mic_heard - mic_heard_before >= 10):
                            hinted = True
                            self._add_message(NO_COMPUTER_SOUND)
                if voices and not voices.failed:
                    voices.hear(frame)
                    voices.check(len(waiting), live)
                    while not live and len(waiting) > 100 and not voices.failed and not self._stopping.is_set():
                        time.sleep(0.05)
                        voices.check(len(waiting), live)
                        drain_waiting()
                drain_waiting()
            if last:
                break

        if not self._stopping.is_set():
            if live:
                self._take_back(NO_COMPUTER_SOUND)
                self._say_lost(source)
            else:
                self._check_reading(stream, received / 10.0)
        if voices:
            voices.finish()
        drain_waiting(at_all=True)
        hand_over()

    def _transcribe_loop(self) -> None:
        count = 0
        lang_seconds: collections.Counter[str] = collections.Counter()
        while True:
            item = self._pieces.get()
            if item is None:
                return
            count += 1
            added = 0
            try:
                added = self._transcribe_piece(item, count, lang_seconds)
            except Exception as err:    # a full disk, a folder that went away: say it once and keep listening
                self._say_once("transcript", f"The transcript could not be saved just now ({disk_trouble(err)}). "
                                             "Put that right while the recording runs: it is tried again with every new line.")
            finally:
                with self._lock:
                    self._pending -= 1
                self._notify_live(added)

    def _nothing_written(self, seconds: float) -> None:
        """A model that writes one language only writes nothing at all when another is spoken: say so, once."""
        spec = catalog.MODEL_BY_ID[self.asr_model]
        if spec.family != "tinyasr" or self.lines:
            return
        self._unwritten += seconds
        if self._unwritten >= 45.0:
            name = dict(spec.language_options).get(self.language, self.language)
            self._say_once("language", f"Nothing has been written down so far. TinyASR writes one language only, and "
                                       f"{name} is chosen. If another language is being spoken, stop, then choose it "
                                       "under Options or pick another speech model.")

    def _transcribe_piece(self, item: tuple[datetime.datetime, str, bytes], count: int,
                          lang_seconds: collections.Counter[str]) -> int:
        """Write one piece of speech down. Returns how many lines that added."""
        when, who, audio = item
        seconds = len(audio) / float(RATE * 2)
        if self.keep_audio and self.transcript_path:
            label = fit_bytes(re.sub(r"\W+", "", who.lower()), 60) or "speaker"
            clip_path = self.transcript_path.parent / f"{self.transcript_path.stem}-{when:%H%M%S}-{label}-{count:03d}.wav"
            try:
                save_wav(clip_path, audio)
            except Exception as err:    # the words matter more than the clip
                self._say_once("clips", f"The audio clips could not be saved ({disk_trouble(err)}). "
                                        "The transcript goes on without them.")
                try:
                    clip_path.unlink(missing_ok=True)       # half a clip
                except OSError:
                    pass
        try:
            text, detected = self._asr_server.transcribe_pcm(
                audio,
                language=self.language,
                clean=self.clean_mode,
                context_prompt=self.context_prompt,
                max_tokens=1000,
                timeout=180.0,
            )
        except Exception as err:
            why = (str(err) or err.__class__.__name__).splitlines()[0][:200]
            text, detected = f"(this part could not be transcribed: {why})", ""
        if self.file_path:
            with self._lock:
                self.audio_seconds = (when - datetime.datetime(1, 1, 1)).total_seconds() + seconds

        main_lang = max(lang_seconds, key=lang_seconds.get, default=detected)
        if detected and main_lang and detected != main_lang and seconds < 5.0 and lang_seconds[main_lang] >= 30.0:
            return 0
        if detected:
            lang_seconds[detected] += seconds
        text = " ".join(text.split())       # one line each: a line break would end the line in the file
        if not text:
            self._nothing_written(seconds)
            return 0
        with self._lock:
            self.lines.append({"time": f"{when:%H:%M:%S}", "who": who, "text": text})
            self._whens.append(when)
        self._write_markdown()
        return 1
