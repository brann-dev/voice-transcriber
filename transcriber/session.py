"""Meeting & audio transcription session engine, Markdown storage, renaming, and voice saving."""
from __future__ import annotations

import collections
import datetime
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
_TRANSCRIPT_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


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
        items.append({
            "file": entry.name,
            "title": parsed["title"],
            "lines": len(parsed["lines"]),
            "people": parsed["people"],
            "notes": "Status notes" in parsed["sections"],
            "summary": "Summary" in parsed["sections"],
            "audio": Path(entry.name).stem in kept,
            "changed": st.st_mtime,
            "when": time.strftime("%d %b %Y, %H:%M", time.localtime(st.st_mtime)),
        })
    if len(_TRANSCRIPT_CACHE) > 500:
        for stale in [k for k in _TRANSCRIPT_CACHE if k not in seen_keys]:
            _TRANSCRIPT_CACHE.pop(stale, None)
    items.sort(key=lambda item: item["changed"], reverse=True)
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
    path.write_text(updated, encoding="utf-8")
    return dict(counts)


def add_llm_section(
    filename: str,
    heading: str,
    prompt: str,
    model_id: str,
    *,
    root: Path | None = None,
) -> str:
    path = safe_transcript_path(filename, root)
    parsed = read_transcript(path)
    text = llm.generate_section(parsed["body"], prompt, model_id, root=root)
    raw = path.read_text(encoding="utf-8")
    body, *sections = re.split(r"\n(?=## )", raw)
    kept = [sec.rstrip() for sec in sections if not sec.startswith(f"## {heading}\n")]
    path.write_text("\n\n".join([body.rstrip(), *kept, f"## {heading}\n\n{text}"]) + "\n", encoding="utf-8")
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
        dest = vdir / f"{name}.wav"
        save_wav(dest, speech)
        messages.append(f"{name}: saved {len(speech) / (RATE * 2):.0f} s voice sample.")
    return messages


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
        asr_server_factory: Callable[[], Any] | None = None,
    ):
        MeetingSession._seq += 1
        self.id = MeetingSession._seq
        self.root = root
        self.asr_model = asr_model
        self.listen_mode = listen_mode
        self.file_path = file_path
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
        self._asr_server_factory = asr_server_factory

        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._pieces: queue.Queue[tuple[datetime.datetime, str, bytes] | None] = queue.Queue()
        self.began = time.time()
        self.ended: float | None = None
        self.phase = "starting"      # starting | listening | stopping | done | error
        self.lines: list[dict[str, str]] = []
        self.messages: list[str] = []
        self.error = ""
        self.transcript_path: Path | None = None
        self.title = ""
        self._asr_server: Any = None
        self._streams: list[capture.AudioStream] = []
        self._diarizers: list[diarize.Diarizer] = []

        spec = catalog.MODEL_BY_ID[asr_model]
        bits = [spec.name]
        if clean_mode and spec.supports_clean:
            bits.append("clean")
        if language:
            bits.append(language)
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
            if self.phase == "listening":
                self.phase = "stopping"
        self._stopping.set()
        for stream in list(self._streams):
            stream.close()
        self._notify()

    def _notify(self) -> None:
        if self._on_change:
            self._on_change()

    def _add_message(self, text: str) -> None:
        with self._lock:
            self.messages.append(text)
        self._notify()

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            total = len(self.lines)
            start_at = max(0, min(since, total))
            return {
                "id": self.id,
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
            }

    def _write_markdown(self) -> None:
        if not self.transcript_path:
            return
        with self._lock:
            ordered = sorted(self.lines, key=lambda item: item["time"])
            body = "\n".join(f"**[{line['time']}] {line['who']}:** {line['text']}\n" for line in ordered)
        self.transcript_path.write_text(f"{self.title}\n\n{body}", encoding="utf-8")

    def _run(self) -> None:
        try:
            started = datetime.datetime.now()
            mdir = paths.meetings_dir(self.root)
            if self.file_path:
                safe_stem = re.sub(r"[^\w.-]+", "_", Path(self.display_name).stem)[:60] or "audio"
                self.transcript_path = _unique_transcript_path(mdir, f"{started:%Y-%m-%d_%H%M}-{safe_stem}")
                self.title = f"# {self.display_name}"
            else:
                self.transcript_path = _unique_transcript_path(mdir, f"{started:%Y-%m-%d_%H%M}")
                self.title = f"# Meeting, {started:%d %B %Y, %H:%M}"

            # Validate language before loading ASR weights.
            asr.validate_language(self.asr_model, self.language)

            # Start warm ASR llama-server once for the entire meeting/file.
            self._add_message(f"Loading {catalog.MODEL_BY_ID[self.asr_model].name}…")
            if self._asr_server_factory:
                self._asr_server = self._asr_server_factory()
            else:
                self._asr_server = asr.ASRServer(self.asr_model, root=self.root).start()

            sources: list[tuple[str, capture.AudioStream, datetime.datetime | None, diarize.Diarizer | None]] = []
            me_label = self.my_name or "Me"
            if self.file_path:
                stream = capture.open_file_stream(self.file_path, root=self.root)
                self._streams.append(stream)
                diar = (
                    diarize.Diarizer(diarize.load_voice_samples(paths.voices_dir(self.root)), root=self.root, on_message=self._add_message)
                    if self.enable_diarize else None
                )
                if diar:
                    self._diarizers.append(diar)
                sources.append(("Them", stream, datetime.datetime(1, 1, 1), diar))
            else:
                if self.listen_mode in ("both", "mic"):
                    mic_stream = capture.open_live_stream("mic", self.mic_device, root=self.root)
                    self._streams.append(mic_stream)
                    sources.append((me_label, mic_stream, None, None))
                if self.listen_mode in ("both", "speakers"):
                    spk_stream = capture.open_live_stream("speakers", self.speaker_device, root=self.root)
                    self._streams.append(spk_stream)
                    diar = (
                        diarize.Diarizer(diarize.load_voice_samples(paths.voices_dir(self.root)), root=self.root, on_message=self._add_message)
                        if self.enable_diarize else None
                    )
                    if diar:
                        self._diarizers.append(diar)
                    sources.append(("Them", spk_stream, None, diar))

            self._write_markdown()

            with self._lock:
                self.phase = "listening"
            self._add_message("Listening…" if not self.file_path else f"Transcribing {self.display_name}…")

            listeners = [
                threading.Thread(target=self._listen_loop, args=(who, stream, origin, diar), daemon=True)
                for who, stream, origin, diar in sources
            ]
            worker = threading.Thread(target=self._transcribe_loop, daemon=True)
            for t in listeners + [worker]:
                t.start()

            while not self._stopping.is_set() and any(t.is_alive() for t in listeners):
                time.sleep(0.15)

            self._stopping.set()
            with self._lock:
                if self.phase == "listening":
                    self.phase = "stopping"
            self._notify()

            for stream in list(self._streams):
                stream.close()
            for t in listeners:
                t.join(timeout=60)
            self._pieces.put(None)
            worker.join()
            self._write_markdown()

            with self._lock:
                self.ended = time.time()
                self.phase = "done"
            self._notify()
        except Exception as err:
            with self._lock:
                self.ended = time.time()
                self.error = str(err)
                self.messages.append(f"Error: {err}")
                self.phase = "error"
            self._notify()
        finally:
            for stream in list(self._streams):
                stream.close()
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

    def _listen_loop(
        self,
        who: str,
        stream: capture.AudioStream,
        origin: datetime.datetime | None,
        voices: diarize.Diarizer | None,
    ) -> None:
        live = origin is None
        clock_origin = origin or datetime.datetime.now()
        begun = time.monotonic()
        received = 0
        unread = bytearray()
        waiting: collections.deque[bytes] = collections.deque()
        piece: list[tuple[bytes, bool]] = []
        taken = 0
        quiet_run = 0
        lead = 0
        rival = rival_at = rival_run = 0

        def hand_over(upto: int | None = None) -> None:
            nonlocal piece
            ready, piece = (piece, []) if upto is None else (piece[:upto], piece[upto:])
            if sum(sound for _, sound in ready) >= 6:
                when = clock_origin + datetime.timedelta(seconds=(taken - len(piece) - len(ready)) / 10.0)
                speaker_name = voices.name(lead) if (voices and not voices.failed and lead) else who
                self._pieces.put((when, speaker_name, b"".join(audio for audio, _ in ready)))

        def take(audio: bytes, speaker: int) -> None:
            nonlocal piece, taken, quiet_run, lead, rival, rival_at, rival_run
            sound = loudness(audio) >= QUIET or bool(speaker)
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
                take(waiting.popleft(), speaker or 0)

        while not self._stopping.is_set():
            chunk = stream.read(timeout=0.3)
            if chunk is None:
                break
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
                waiting.append(frame)
                if voices and not voices.failed:
                    voices.hear(frame)
                    voices.check(len(waiting), live)
                    while not live and len(waiting) > 100 and not voices.failed and not self._stopping.is_set():
                        time.sleep(0.05)
                        voices.check(len(waiting), live)
                        drain_waiting()
                drain_waiting()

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
            when, who, audio = item
            count += 1
            if self.keep_audio and self.transcript_path:
                label = re.sub(r"\W+", "", who.lower()) or "speaker"
                clip_path = self.transcript_path.parent / f"{self.transcript_path.stem}-{when:%H%M%S}-{label}-{count:03d}.wav"
                save_wav(clip_path, audio)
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
                text, detected = f"(this part could not be transcribed: {err})", ""

            seconds = len(audio) / float(RATE * 2)
            main_lang = max(lang_seconds, key=lang_seconds.get, default=detected)
            if detected and main_lang and detected != main_lang and seconds < 5.0 and lang_seconds[main_lang] >= 30.0:
                continue
            if detected:
                lang_seconds[detected] += seconds
            if text:
                with self._lock:
                    self.lines.append({"time": f"{when:%H:%M:%S}", "who": who, "text": text})
                self._write_markdown()
                self._notify()
