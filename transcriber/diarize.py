"""Cross-platform Nemotron 3 Diarization bridge and saved-voice recognition."""
from __future__ import annotations

import collections
import itertools
import os
import queue
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from . import asr, catalog, runtime

RATE = 16000
FRAME = RATE // 10
MOST = 8
SAMPLE_SECONDS = 10
LEAST_SECONDS = 3
SETTLE_SECONDS = 22
CALL_SECONDS = 3
PATIENCE = 90           # seconds without an answer before the speaker model counts as stuck


def load_voice_samples(folder: Path) -> list[tuple[str, bytes]]:
    """Load up to 8 saved 16 kHz mono 16-bit WAV voice prints from folder."""
    if not folder.is_dir():
        return []
    found: list[tuple[str, bytes]] = []
    for path in sorted(folder.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with wave.open(str(path), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                    continue
                found.append((path.stem, wav.readframes(wav.getnframes())))
        except (OSError, EOFError, wave.Error):
            continue
    return sorted(found[:MOST])


def clear_speech(audio: bytes, heard: bytes | bytearray, max_seconds: int = SAMPLE_SECONDS) -> bytes:
    """Extract the clearest stretches where only the primary speaker is heard."""
    numbers = collections.Counter(number for number in heard if number)
    main = numbers.most_common(1)[0][0] if numbers else None
    if not main:
        return b""
    stretches: list[tuple[int, int]] = []
    start: int | None = None
    last = 0
    for at, number in enumerate(bytes(heard) + b"\xff"):
        if number == main:
            start = at if start is None else start
            last = at
        elif start is not None and (number or at - last > 30):
            stretches.append((start, last + 1))
            start = None
    speech = bytearray()
    limit = max_seconds * RATE * 2
    for s0, s1 in sorted(stretches, key=lambda pair: pair[0] - pair[1]):
        if s1 - s0 < 100 or len(speech) >= limit:
            break
        speech += audio[s0 * 320:s1 * 320]
    return bytes(speech[:limit])


class Diarizer:
    """Streams audio to diarize_worker.py on CPU and tracks speaker IDs + saved voices."""

    def __init__(
        self,
        known: list[tuple[str, bytes]] = [],
        *,
        root: Path | None = None,
        on_message: Callable[[str], None] | None = None,
    ):
        self.labels = bytearray()
        self.outbox: queue.Queue[bytes | None] = queue.Queue()
        self.answered = self._looked = time.monotonic()
        self.finished = threading.Event()
        self.failed = ""
        self.names: dict[int, str] = {}
        self.others: dict[int, int] = {}
        self.spans: list[tuple[str, int, int]] = []
        self.calls: list[tuple[str, int, int]] = []
        self.ahead = bytearray()
        self._on_message = on_message
        self.helper: subprocess.Popen[bytes] | None = None
        self.lead = 0
        self._said: collections.deque[str] = collections.deque(maxlen=8)    # the helper's last error lines

        found = catalog.installed_files(catalog.DIARIZE_ID, root)
        cmd = runtime.worker_command(found["dir"], root) if found else None
        if cmd is None:
            self.give_up("Speaker Labels are not installed yet: add them under Setup")
            return

        samples = bytearray()
        for hearing, seconds in ((self.spans, None), (self.calls, CALL_SECONDS)) if known else ():
            for name, audio in known:
                clip_len = (seconds * RATE * 2 if seconds else len(audio)) // 320 * 320
                clip = audio[:clip_len]
                hearing.append((name, len(samples) // 320, (len(samples) + len(clip)) // 320))
                samples += clip + bytes(RATE)
            samples += bytes(SETTLE_SECONDS * RATE * 2 if hearing is self.spans else -len(samples) % (FRAME * 2))
        self.lead = len(samples) // 320

        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        if getattr(sys, "frozen", False) and cmd[0] == sys.executable:
            # The app starts itself once more, as the helper. It has taken its own library folder out of
            # the environment (see launcher.py), so the new copy must set that up again by itself.
            env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": env,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = asr.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        try:
            self.helper = subprocess.Popen(cmd, **kwargs)
        except OSError as err:
            self.give_up(f"its helper could not start: {err}")
            return
        if samples:
            self.outbox.put(bytes(samples))
        threading.Thread(target=self._send, daemon=True).start()
        threading.Thread(target=self._receive, daemon=True).start()
        threading.Thread(target=self._listen_for_errors, daemon=True).start()

    def _tell(self, message: str) -> None:
        if self._on_message:
            self._on_message(message)

    def give_up(self, why: str) -> None:
        if not self.failed:
            self.failed = why
            self._tell(f'Speaker labels unavailable ({why}). Recording continues with others marked "Them".')

    def _send(self) -> None:
        assert self.helper is not None and self.helper.stdin is not None
        try:
            while (audio := self.outbox.get()) is not None:
                self.helper.stdin.write(audio)
                self.helper.stdin.flush()
            self.helper.stdin.close()
        except OSError:
            try:
                self.helper.stdin.close()
            except OSError:
                pass

    def _receive(self) -> None:
        assert self.helper is not None and self.helper.stdout is not None
        try:
            for line in self.helper.stdout:
                self.answered = time.monotonic()
                stripped = line.strip()
                if stripped.isdigit():
                    heard = bytes(digit - 48 for digit in stripped)
                    if len(self.ahead) < self.lead:
                        take = self.lead - len(self.ahead)
                        self.ahead.extend(heard[:take])
                        heard = heard[take:]
                        if len(self.ahead) == self.lead:
                            self._recognise()
                    self.labels.extend(heard)
        finally:
            try:
                self.helper.stdout.close()
            except OSError:
                pass
            self.finished.set()

    def _listen_for_errors(self) -> None:
        """Keep the helper's last words, so that "it stopped" can say why."""
        assert self.helper is not None and self.helper.stderr is not None
        try:
            for raw in self.helper.stderr:
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._said.append(line)
        except (OSError, ValueError):
            pass
        finally:
            try:
                self.helper.stderr.close()
            except OSError:
                pass

    def _why_stopped(self) -> str:
        return f"the speaker model stopped: {self._said[-1][:200]}" if self._said else "the speaker model stopped"

    def _recognise(self) -> None:
        heard = [collections.Counter(n for n in self.ahead[s:e] if n) for _, s, e in self.calls]
        own = max(
            itertools.permutations(range(1, MOST + 1), len(heard)),
            key=lambda nums: sum(cnt[n] for cnt, n in zip(heard, nums)),
        )
        people: dict[int, list[str]] = collections.defaultdict(list)
        unheard: list[str] = []
        for (name, _, _), cnt, num in zip(self.calls, heard, own):
            if not cnt:
                unheard.append(name)
            elif cnt[num] * 5 >= sum(cnt.values()):
                people[num].append(name)
            else:
                people[cnt.most_common(1)[0][0]].append(name)
        self.names = {num: " or ".join(names) for num, names in people.items()}
        alone = sorted(names[0] for names in people.values() if len(names) == 1)
        if alone:
            self._tell("Recognized voices: " + ", ".join(alone) + ".")
        for name in unheard:
            self._tell(f"Could not hear clear speech in saved voice sample: {name}.")

    def name(self, number: int) -> str:
        return self.names.get(number) or f"Speaker {self.others.setdefault(number, len(self.others) + 1)}"

    def hear(self, audio: bytes) -> None:
        if not self.failed:
            self.outbox.put(audio)

    def speaker(self, tenth: int) -> int | None:
        labels = self.labels[tenth * 10:tenth * 10 + 10]
        if len(labels) < 10:
            return None
        voices = collections.Counter(label for label in labels if label)
        who, count = voices.most_common(1)[0] if voices else (0, 0)
        return who if count >= 4 else 0

    def _silent_for(self) -> float:
        """Seconds since the helper's last answer, leaving out any stretch in which nobody looked:
        the computer was asleep, and so was the helper."""
        now = time.monotonic()
        if now - self._looked > PATIENCE / 3:
            self.answered = min(now, self.answered + now - self._looked)
        self._looked = now
        return now - self.answered

    def check(self, behind: int, live: bool) -> None:
        if self.failed:
            return
        silent = self._silent_for()
        if self.finished.is_set():
            self.give_up(self._why_stopped())
        elif silent > PATIENCE:
            self.give_up("the speaker model stopped answering")
        elif live and behind > 600 + self.lead // 10:
            self.give_up("CPU is too busy to keep up with live speaker labeling")

    def finish(self) -> None:
        if self.helper is None:
            return
        self.outbox.put(None)
        if not self.failed:
            while not self.finished.wait(0.2):
                if self._silent_for() > PATIENCE:
                    self.give_up("the speaker model stopped answering")
                    break
        if self.helper.poll() is None:
            try:
                self.helper.terminate()
                self.helper.wait(timeout=3)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    self.helper.kill()
                    self.helper.wait(timeout=2)
                except (subprocess.TimeoutExpired, OSError):
                    pass
