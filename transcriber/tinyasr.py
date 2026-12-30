"""TinyASR, Telegram's tiny speech models, run by the vt-tinyasr program that comes with the app.

TinyASR needs no llama-server and no graphics card: a language pack is a download of some 35 MB
and is read by a small program of its own (native/tinyasr-runner), which the app starts for a
recording and talks to over its stdin and stdout. What goes over that pipe is described at the
top of native/tinyasr-runner/src/main.rs.
"""
from __future__ import annotations

import atexit
import collections
import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from . import catalog, engine, paths

PROTOCOL = 1
BEAM = 4                    # the width TinyASR's own figures were measured with
MOST_HINTS = 60
RATE = 16000
# TinyASR settles a word only once it has heard a little past it. A piece that ends right on a word
# (the end of a file, a cut in the middle of a long speech) would lose that word: this much silence
# follows every piece. Tried: with none the last word is dropped, with 0.3 s and more it is kept.
TAIL_SILENCE = bytes(int(0.5 * RATE) * 2)
# A piece of speech is seconds long and is written down in a fraction of that; on a computer
# that is busy with something else a first answer can still take its time.
STARTUP_SECONDS = 60.0

NOT_IN_THIS_COPY = (
    "This copy of the app cannot run TinyASR: the small program that reads its language packs is missing. "
    "Install the app again from the latest release, or choose another speech model."
)


def default_threads() -> int:
    """As many threads as help: TinyASR gains little beyond four, and the recording needs the rest."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def hint_lines(context_prompt: str) -> bytes:
    """Names and jargon as the user typed them ("Anirudh, Kubernetes; Q4 roadmap"), one to a line."""
    phrases: list[str] = []
    for phrase in re.split(r"[,;\n]+", context_prompt or ""):
        phrase = " ".join(phrase.split())
        if phrase and phrase not in phrases:
            phrases.append(phrase[:80])
    return "\n".join(phrases[:MOST_HINTS]).encode("utf-8")


class TinyASRServer:
    """One warm vt-tinyasr with one language pack loaded, for the length of a meeting or a file.

    Stands where asr.ASRServer stands for the models that llama-server runs: start, transcribe_pcm, close.
    """

    def __init__(
        self,
        model_id: str,
        *,
        root: Path | None = None,
        binary: Path | None = None,
        threads: int | None = None,
        startup_timeout: float = STARTUP_SECONDS,
    ):
        spec = catalog.MODEL_BY_ID.get(model_id)
        if not spec or spec.family != "tinyasr":
            raise ValueError(f"Unknown TinyASR model: {model_id}")
        self.spec = spec
        self.root = root
        self.binary = Path(binary) if binary else paths.find_tinyasr()
        self.threads = int(threads) if threads else default_threads()
        self.startup_timeout = float(startup_timeout)
        self.note = ""                  # nothing to tell: there is no graphics card to fall back from
        self.languages: list[str] = []  # the codes the loaded pack itself names
        self.tail: collections.deque[str] = collections.deque(maxlen=40)
        self._proc: subprocess.Popen[bytes] | None = None
        self._answers: queue.Queue[tuple[str, str, str] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._registered = False

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        return self._proc

    @property
    def what(self) -> str:
        return self.spec.name.split(" (")[0]

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ---- starting and stopping -----------------------------------------------------------------

    def start(self) -> TinyASRServer:
        if self.alive():
            return self
        if self._proc is not None:      # one that stopped by itself: let go of its pipes
            self._end(self._proc)
            self._proc = None
        if not self.binary or not self.binary.is_file():
            raise RuntimeError(NOT_IN_THIS_COPY)
        found = catalog.installed_files(self.spec.id, self.root)
        if not found:
            raise RuntimeError(f"{self.spec.name} is not downloaded yet. Download it under Setup.")
        cmd = self._command(found["model_file"], found["vad_file"])
        if sys.platform != "win32" and not os.access(self.binary, os.X_OK):
            # An archive unpacked by a tool that forgets "may be run" leaves the program a plain file.
            try:
                self.binary.chmod(self.binary.stat().st_mode | 0o755)
            except OSError:
                pass                    # starting it then says what is wrong
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": str(self.binary.parent),
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = engine.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        self.tail.clear()
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except OSError as err:
            raise RuntimeError(f"{self.what} could not be started on this computer.\n\nDetails:\n{err}") from err
        # Each start has its own queue: what a program that died still had to say is not an answer of the next.
        answers: queue.Queue[tuple[str, str, str] | None] = queue.Queue()
        self._proc, self._answers = proc, answers
        if not self._registered:
            atexit.register(self.close)
            self._registered = True
        threading.Thread(target=self._read_answers, args=(proc, answers), daemon=True).start()
        threading.Thread(target=self._drain, args=(proc.stderr,), daemon=True).start()
        try:
            self._wait_ready(proc, answers)
        except BaseException:
            self._end(proc)
            raise
        return self

    def _command(self, model_file: str, vad_file: str) -> list[str]:
        return [str(self.binary), "serve", model_file, vad_file, str(self.threads)]

    def _wait_ready(self, proc: subprocess.Popen[bytes], answers: queue.Queue[tuple[str, str, str] | None]) -> None:
        try:
            first = answers.get(timeout=self.startup_timeout)
        except queue.Empty:
            raise RuntimeError(f"{self.what} was still loading after {self.startup_timeout:.0f} seconds. Try once more.") from None
        if first is None:
            raise RuntimeError(self._why_it_stopped(proc))
        kind, _, body = first
        if kind == "failed":
            raise RuntimeError(f"The files of {self.what} could not be read. Remove it under Setup and download it again."
                               f"\n\nDetails:\n{body}")
        fields = body.split()
        if kind != "ready" or len(fields) < 3 or fields[0] != str(PROTOCOL):
            raise RuntimeError(f"{self.what} could not be started: the program that runs it is not the one this app "
                               f"came with.\n\nDetails:\n{kind} {body}"[:600])
        self.languages = [code for code in fields[2].split(",") if code]

    def _why_it_stopped(self, proc: subprocess.Popen[bytes]) -> str:
        try:
            code: int | None = proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            code = None
        details = "\n".join(list(self.tail)[-6:] + ([f"The program stopped with code {engine.unsigned_code(code)}."]
                                                    if code is not None else []))
        if engine.unsigned_code(code) == 0xC000001D or code in (-4, 132):      # an instruction the processor lacks
            plain = f"{self.what} cannot run on this computer: its processor is too old for it."
        else:
            plain = f"{self.what} could not be started. Try once more, or choose another speech model."
        return plain + (f"\n\nDetails:\n{details}" if details else "")

    def _read_answers(self, proc: subprocess.Popen[bytes], answers: queue.Queue[tuple[str, str, str] | None]) -> None:
        """Everything vt-tinyasr says, as (kind, language, text). None when it has stopped."""
        out = proc.stdout
        assert out is not None
        try:
            while True:
                line = out.readline()
                if not line:
                    break
                fields = line.decode("utf-8", errors="replace").split()
                if not fields:
                    continue
                if fields[0] in ("ok", "no") and fields[-1].isdigit():
                    body = out.read(int(fields[-1]))
                    out.read(1)         # the line end after it
                    answers.put((fields[0], fields[1] if len(fields) == 3 else "", body.decode("utf-8", errors="replace")))
                else:
                    answers.put((fields[0], "", " ".join(fields[1:])))
        except (OSError, ValueError):
            pass
        finally:
            answers.put(None)

    def _drain(self, pipe: Any) -> None:
        try:
            for raw in pipe:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self.tail.append(line)
        except (OSError, ValueError):
            pass
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def ensure_running(self) -> None:
        if not self.alive():
            self.start()

    @staticmethod
    def _end(proc: subprocess.Popen[bytes], ask: bool = False) -> None:
        if proc.poll() is None:
            try:
                if ask and proc.stdin:
                    proc.stdin.write(b"quit\n")
                    proc.stdin.flush()
                    proc.wait(timeout=2)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except OSError:
                pass
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe:
                    pipe.close()
            except OSError:
                pass

    def close(self) -> None:
        self._closed = True
        proc, self._proc = self._proc, None
        if proc is not None:
            # Asked to go only when it is not in the middle of an answer; otherwise simply ended.
            idle = self._lock.acquire(blocking=False)
            try:
                self._end(proc, ask=idle)
            finally:
                if idle:
                    self._lock.release()

    def __enter__(self) -> TinyASRServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ---- writing down --------------------------------------------------------------------------

    def _ask(self, lang: str, hints: bytes, pcm: bytes, timeout: float) -> tuple[str, str]:
        proc, answers = self._proc, self._answers
        if proc is None or proc.stdin is None:
            raise OSError("vt-tinyasr is not running")
        proc.stdin.write(f"transcribe {lang} {BEAM} {len(hints)} {len(pcm)}\n".encode("utf-8") + hints + pcm)
        proc.stdin.flush()
        try:
            answer = answers.get(timeout=timeout)
        except queue.Empty:
            self._end(proc)             # stuck: the next piece gets a fresh one
            raise RuntimeError(f"{self.what} did not answer within {timeout:.0f} seconds.") from None
        if answer is None:
            raise OSError("vt-tinyasr stopped")
        kind, code, body = answer
        if kind != "ok":
            raise RuntimeError(f"{self.what} could not write this down: {body[:300]}")
        return body, code

    def transcribe_pcm(
        self,
        pcm: bytes,
        *,
        language: str = "",
        clean: bool = False,            # TinyASR has no clean mode
        context_prompt: str = "",
        max_tokens: int = 1000,         # nor a length to set: it writes what it hears
        timeout: float = 180.0,
    ) -> tuple[str, str]:
        lang = catalog.pack_language(self.spec, language)
        pcm = pcm[:len(pcm) // 2 * 2]
        if len(pcm) < 1024:             # some 32 ms: holds no speech
            return "", lang
        pcm += TAIL_SILENCE
        hints = hint_lines(context_prompt) if self.spec.supports_context_prompt else b""
        with self._lock:
            if self._closed:
                raise RuntimeError(f"{self.what} was stopped.")
            self.ensure_running()
            try:
                text, code = self._ask(lang, hints, pcm, timeout)
            except OSError:
                # The program went away mid-meeting: start it again, once. Its last word can arrive a
                # moment before it has gone (on Windows it does), so it is ended for certain first:
                # a program that still counts as running would be asked again.
                if self._closed:
                    raise RuntimeError(f"{self.what} was stopped.") from None
                gone, self._proc = self._proc, None
                if gone is not None:
                    self._end(gone)
                self.start()
                try:
                    text, code = self._ask(lang, hints, pcm, timeout)
                except OSError:
                    raise RuntimeError(f"{self.what} stopped while it was writing this down.") from None
        # The language is the one that was asked for, in the app's own spelling of it: the session
        # counts seconds per language and must not see one language under two names.
        del code
        return text.strip(), lang
