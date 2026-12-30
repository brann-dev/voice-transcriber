"""Localhost-only HTTP + Server-Sent Events server for the Voice Transcriber web UI."""
from __future__ import annotations

import http.server
import json
import os
import queue
import re
import secrets
import shutil
import socket
import socketserver
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from . import __version__, capture, catalog, downloader, hardware, llm, paths, session, tinyasr

MAX_JSON_BYTES = 1_000_000
MAX_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024   # a long video call is several gigabytes
ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".mp4", ".mkv", ".mov", ".ogg", ".opus", ".flac", ".webm", ".aac", ".wma"}
# Said here and not asked of the system: Windows keeps its own list, and one that calls a script
# "text/plain" leaves the page blank.
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}
BUSY_RECORDING = "Wait until the recording has finished: this needs the memory the speech model is using."
STILL_WRITING = "This meeting is still being written down. Stop it, or wait until it has finished, then try again."
QUIT_PATIENCE = 60.0        # seconds that quitting waits for a transcript that makes no progress
QUIT_LONGEST = 600.0        # and at most, however slow the computer is


class EventBus:
    """Sends what changed to every open browser tab.

    An event is a name and a small piece of JSON. "update" means "ask for everything again"; the
    others ("download", "live", "levels") carry their news with them, so that a progress bar or a
    new line costs no second request.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: list[queue.Queue[tuple[str, str] | None]] = []

    def subscribe(self) -> queue.Queue[tuple[str, str] | None]:
        q: queue.Queue[tuple[str, str] | None] = queue.Queue(maxsize=256)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[tuple[str, str] | None]) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def publish(self, event: str = "update", data: Any = None) -> None:
        item = (event, "1" if data is None else json.dumps(data, ensure_ascii=False))
        with self._lock:
            targets = list(self._clients)
        for q in targets:
            try:
                q.put_nowait(item)
            except queue.Full:
                # A tab that reads this slowly has lost its place: forget what it missed and have
                # it ask for everything, so that it never sits on a stale "recording".
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(("update", "1"))
                except queue.Full:
                    pass

    def close_all(self) -> None:
        with self._lock:
            targets = list(self._clients)
            self._clients.clear()
        for q in targets:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass


class AppState:
    """Holds live session, download manager, and serialized post-meeting LLM/voice jobs."""

    def __init__(self, root: Path | None = None, asr_server_factory: Any = None):
        self.root = root
        self.asr_server_factory = asr_server_factory
        self.bus = EventBus()
        self.downloads = downloader.DownloadManager(
            root=root, on_change=self._ping, on_progress=lambda snap: self.bus.publish("download", snap))
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self.current_session: session.MeetingSession | None = None
        self._job_lock = threading.Lock()
        self.busy_job = ""
        self.on_quit: Callable[[], None] | None = None      # the launcher's; None when nothing can quit the app
        self._devices_cache: dict[str, Any] = {"at": 0.0, "data": {"mics": [], "speakers": [], "note": ""}}
        self._hw_base: dict[str, Any] | None = None
        self._metrics_cache: dict[str, Any] = {"at": 0.0, "disk_at": 0.0, "models_bytes": 0, "disk_free_bytes": 0, "data": None}
        self._clear_old_uploads()

    def _clear_old_uploads(self) -> None:
        """Recordings that a crash left behind in the drop folder; each is a copy of a file the user still has."""
        try:
            for entry in os.scandir(paths.uploads_dir(self.root)):
                if entry.is_file() and time.time() - entry.stat().st_mtime > 3600:
                    os.unlink(entry.path)
        except OSError:
            pass

    def _hardware(self) -> dict[str, Any]:
        # The card and the memory are asked for once (nvidia-smi is slow); what an install changes, every time.
        if self._hw_base is None:
            self._hw_base = hardware.detect_hardware(self.root)
        hw = dict(self._hw_base)
        llama_path = paths.find_llama_server(self.root)
        ffmpeg_path = paths.find_ffmpeg(self.root)
        hw["llama_server"] = str(llama_path) if llama_path else ""
        hw["ffmpeg"] = str(ffmpeg_path) if ffmpeg_path else ""
        hw["diarize_runtime"] = hardware.detect_diarize_runtime(self.root)
        return hw

    def _ping(self) -> None:
        self.bus.publish("update")

    def set_busy(self, label: str) -> None:
        self.busy_job = label
        self._ping()

    def devices(self, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if force or now - self._devices_cache["at"] > 15.0:
            self._devices_cache = {"at": now, "data": capture.list_audio_devices(self.root)}
        return self._devices_cache["data"]

    def metrics(self) -> dict[str, Any]:
        """Return live GPU VRAM, system RAM, storage footprint, and active engine status (TTL-cached)."""
        now = time.monotonic()
        cache = self._metrics_cache
        if cache["data"] is not None and now - cache["at"] < 2.5:
            out = dict(cache["data"])
            out["engine_status"] = self._engine_status()
            return out

        hw = self._hardware()
        ram = hardware.memory_usage()
        gpus = hardware.detect_nvidia_gpus() if hw["backend"] == "cuda" else []
        if now - cache["disk_at"] > 15.0 or cache["disk_at"] == 0.0:
            mdir = paths.models_dir(self.root)
            cache["models_bytes"] = hardware.folder_size_bytes(mdir)
            cache["disk_free_bytes"] = hardware.disk_free_bytes(mdir)
            cache["disk_at"] = now

        data = {
            "ram": ram,
            "gpus": gpus,
            "backend": hw["backend"],
            "models_bytes": cache["models_bytes"],
            "disk_free_bytes": cache["disk_free_bytes"],
            "engine_status": self._engine_status(),
        }
        cache["data"] = data
        cache["at"] = now
        return data

    def _engine_status(self) -> str:
        with self._lock:
            sess = self.current_session
        if sess and sess.running():
            spec = catalog.MODEL_BY_ID.get(sess.asr_model)
            label = spec.name.split(" (")[0] if spec else sess.asr_model
            return f"Transcribing ({label})"
        if self.busy_job:
            return self.busy_job.rstrip("…")
        dl = self.downloads.snapshot()
        if dl["active"]:
            return f"Downloading {dl['label']}"
        return "Idle (no model loaded in memory)"

    def saved_voices(self) -> list[str]:
        vdir = paths.voices_dir(self.root)
        return sorted(p.stem for p in vdir.glob("*.wav") if p.is_file())

    def snapshot(self) -> dict[str, Any]:
        hw = self._hardware()
        with self._lock:
            live = self.current_session.snapshot(since=0) if self.current_session else None
        return {
            "version": __version__,
            "hardware": hw,
            "catalog": catalog.catalog_status(hw, self.root),
            "quick_setup": catalog.quick_setup_plan(hw, self.root),
            "settings": paths.load_settings(self.root),
            "devices": self.devices(),
            "download": self.downloads.snapshot(),
            "live": live,
            "meetings": session.list_transcripts(self.root),
            "voices": self.saved_voices(),
            "notes_prompt": llm.get_notes_prompt(self.root),
            "busy": self.busy_job,
            "can_quit": self.on_quit is not None,
        }

    def is_running(self) -> bool:
        with self._lock:
            return bool(self.current_session and self.current_session.running())

    def running_model(self) -> str:
        with self._lock:
            sess = self.current_session
        return sess.asr_model if sess and sess.running() else ""

    def refuse_while_written(self, path: Path) -> None:
        """The session writes its whole transcript anew with every line, so a change made meanwhile would be lost."""
        with self._lock:
            sess = self.current_session
        writing = sess.transcript_path if sess and sess.running() else None
        # By name: the folder may be reached through a link, and the two paths then differ.
        if writing is not None and writing.name.casefold() == path.name.casefold():
            raise RuntimeError(STILL_WRITING)

    def _require_ready(self, asr_model: str) -> None:
        """Say what is missing in words that point at Setup, before anything is loaded."""
        name = catalog.MODEL_BY_ID[asr_model].name
        if catalog.MODEL_BY_ID[asr_model].family == "tinyasr":
            # TinyASR runs in the small program that comes with the app, and needs no engine.
            if not paths.find_tinyasr():
                raise RuntimeError(tinyasr.NOT_IN_THIS_COPY)
        elif self.downloads.busy_with("runtime:llama-server"):
            raise RuntimeError("The engine is still being installed. Wait until Setup has finished.")
        elif not paths.find_llama_server(self.root):
            raise RuntimeError("The engine is not installed yet. Open Setup and press Install.")
        if self.downloads.busy_with(f"model:{asr_model}"):
            raise RuntimeError(f"{name} is still downloading. Wait until Setup has finished.")
        if not catalog.installed_files(asr_model, self.root):
            raise RuntimeError(f"{name} is not downloaded yet. Open Setup to add it, or choose another speech model.")

    def start_session(
        self,
        body: dict[str, Any],
        *,
        file_path: Path | None = None,
        display_name: str = "",
        delete_file_after: bool = False,
    ) -> dict[str, Any]:
        # One at a time, start to finish: two presses of Start must not both find "nothing is running".
        with self._start_lock:
            if self.is_running():
                raise RuntimeError("A recording is already running. Stop it first.")
            if self.busy_job:
                raise RuntimeError(f"{self.busy_job.rstrip('…')} is still in progress. Wait until that has finished.")

            settings = paths.load_settings(self.root)
            asr_model = str(body.get("asr_model") or settings["asr_model"])
            if asr_model not in catalog.MODEL_BY_ID or catalog.MODEL_BY_ID[asr_model].kind != "asr":
                raise ValueError(f"Unknown speech model: {asr_model}")

            listen_mode = str(body.get("listen_mode") or settings["listen_mode"])
            if listen_mode not in paths.LISTEN_MODES:
                raise ValueError("Invalid listen_mode (use both, speakers, or mic).")

            clean_mode = bool(body.get("clean_mode", settings["clean_mode"]))
            language = str(body.get("language", settings["language"]) or "").strip().lower()
            if catalog.MODEL_BY_ID[asr_model].family == "tinyasr":
                # Remembered as the pack spells it ("zh-Hant"), so the page shows the same choice next time.
                language = catalog.pack_language(catalog.MODEL_BY_ID[asr_model], language)
            context_prompt = str(body.get("context_prompt", settings["context_prompt"]) or "").strip()[:500]
            enable_diarize = bool(body.get("diarize", settings["diarize"]))
            keep_audio = bool(body.get("keep_audio", settings["keep_audio"]))
            mic_device = str(body.get("mic_device", settings["mic_device"]) or "")
            speaker_device = str(body.get("speaker_device", settings["speaker_device"]) or "")
            my_name = str(body.get("my_name", settings["my_name"]) or "").strip()[:60]

            if self.asr_server_factory is None:
                self._require_ready(asr_model)

            remembered: dict[str, Any] = {
                "asr_model": asr_model,
                "clean_mode": clean_mode,
                "language": language,
                "context_prompt": context_prompt,
                "diarize": enable_diarize,
                "keep_audio": keep_audio,
            }
            if enable_diarize and not catalog.speaker_labels_ready(self.root):
                enable_diarize = False      # not set up: record without names, and without a warning each time
            if file_path is None:           # a dropped recording says nothing about how meetings are heard
                remembered.update(listen_mode=listen_mode, mic_device=mic_device,
                                  speaker_device=speaker_device, my_name=my_name)
            try:
                paths.save_settings(remembered, self.root)
            except RuntimeError:
                pass                    # the meeting matters more than remembering how it was set up

            sess = session.MeetingSession(
                asr_model=asr_model,
                listen_mode=listen_mode,
                file_path=file_path,
                display_name=display_name,
                delete_file_after=delete_file_after,
                clean_mode=clean_mode,
                language=language,
                context_prompt=context_prompt,
                enable_diarize=enable_diarize,
                keep_audio=keep_audio,
                mic_device=mic_device,
                speaker_device=speaker_device,
                my_name=my_name,
                root=self.root,
                on_change=self._ping,
                on_live=lambda delta: self.bus.publish("live", delta),
                on_levels=lambda levels: self.bus.publish("levels", levels),
                asr_server_factory=self.asr_server_factory,
            )
            with self._lock:
                self.current_session = sess
            sess.start()
        self._ping()
        return sess.snapshot()

    def stop_session(self) -> dict[str, Any]:
        with self._lock:
            sess = self.current_session
        if not sess or not sess.running():
            raise RuntimeError("No meeting is running right now.")
        sess.stop()
        return sess.snapshot()

    def run_job(self, label: str, fn: Callable[[], Any]) -> Any:
        """One summary, set of notes or voice saving at a time, and none beside a recording."""
        if self.is_running():
            raise RuntimeError(BUSY_RECORDING)
        if not self._job_lock.acquire(blocking=False):
            raise RuntimeError(f"{self.busy_job.rstrip('…') or 'Another job'} is still in progress. Wait until that has finished.")
        try:
            self.set_busy(label)
            return fn()
        finally:
            self.busy_job = ""
            self._job_lock.release()
            self._ping()

    def shutdown(self) -> None:
        self.downloads.cancel()
        with self._lock:
            sess = self.current_session
        if sess and sess.running():
            sess.stop()
            self._wait_until_written(sess)
        self.bus.close_all()

    @staticmethod
    def _wait_until_written(sess: session.MeetingSession) -> None:
        """What was heard is still written down before the app ends, for as long as that gets anywhere."""
        step = 0.1
        waited = stuck = 0.0            # counted in steps and not by the clock, which may run on while the computer sleeps
        left = sess.work_left()
        while sess.running() and stuck < QUIT_PATIENCE and waited < QUIT_LONGEST:
            time.sleep(step)
            waited += step
            stuck += step
            now_left = sess.work_left()
            if now_left != left:
                left, stuck = now_left, 0.0


def _is_loopback_host(host: str, port: int) -> bool:
    if not host:
        return True
    cleaned = host.strip().lower()
    return cleaned in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "127.0.0.1", "localhost")


def create_server(
    port: int = 0,
    *,
    root: Path | None = None,
    asr_server_factory: Any = None,
) -> tuple[http.server.ThreadingHTTPServer, AppState]:
    state = AppState(root=root, asr_server_factory=asr_server_factory)
    static_root = paths.static_dir().resolve()

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "VoiceTranscriber"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _port(self) -> int:
            return int(self.server.server_address[1])

        def _check_origin(self) -> bool:
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin", "")
            port_num = self._port()
            if not _is_loopback_host(host, port_num):
                self._refuse(403, "Refused: open Voice Transcriber on 127.0.0.1.")
                return False
            if origin:
                try:
                    parsed = urllib.parse.urlsplit(origin)
                    known = parsed.hostname in ("127.0.0.1", "localhost", "::1") and parsed.port in (port_num, 5173)
                except ValueError:      # a port that is no number
                    known = False
                if not known:
                    self._refuse(403, "Cross-origin requests are not allowed.")
                    return False
            return True

        def _require_csrf(self) -> bool:
            if self.headers.get("X-VT") != "1":
                self._refuse(403, "Missing X-VT header.")
                return False
            return True

        def _refuse(self, code: int, message: str) -> None:
            """An answer given without reading what was sent: the connection cannot be used again."""
            self.close_connection = True
            self._send_json(code, {"error": message})

        def _send_bytes(
            self,
            code: int,
            data: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            # Nothing is kept by the browser: the page's files keep their names from one version to the next.
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            if self.close_connection:
                self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _send_json(self, code: int, payload: Any) -> None:
            self._send_bytes(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length > MAX_JSON_BYTES:
                self.close_connection = True
                raise ValueError("Request body is too large.")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def _serve_static(self, req_path: str) -> None:
            rel = urllib.parse.unquote(req_path).lstrip("/") or "index.html"
            if any(sign in rel for sign in "\\:\0"):
                # Before the disk is touched: to Windows a path like \\server\share is another computer,
                # and only looking at it sends that computer the user's login.
                self._send_json(404, {"error": "Not found."})
                return
            candidate = (static_root / rel).resolve()
            if candidate != static_root and static_root not in candidate.parents:
                self._send_json(404, {"error": "Not found."})
                return
            if not candidate.is_file():
                if rel.startswith("assets/"):
                    # A tab from before an update asks for a script that is gone: the page in its
                    # place would be kept by the browser as that script.
                    self._send_json(404, {"error": "Not found."})
                    return
                candidate = static_root / "index.html"
            if not candidate.is_file():
                fallback = (
                    b"<!doctype html><html><body style='font-family:sans-serif;padding:2rem'>"
                    b"<h1>Voice Transcriber</h1><p>UI bundle not built yet. Run <code>cd ui &amp;&amp; npm run build</code>.</p>"
                    b"</body></html>"
                )
                self._send_bytes(200, fallback, "text/html; charset=utf-8")
                return
            headers = {}
            if candidate.name == "index.html":
                headers["Content-Security-Policy"] = (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; connect-src 'self'"
                )
            ctype = CONTENT_TYPES.get(candidate.suffix.lower(), "application/octet-stream")
            self._send_bytes(200, candidate.read_bytes(), ctype, headers)

        def _serve_sse(self) -> None:
            self.close_connection = True        # a stream has no length: nothing can follow it
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            q = state.bus.subscribe()
            try:
                self.wfile.write(b"event: update\ndata: 1\n\n")
                self.wfile.flush()
                while True:
                    try:
                        item = q.get(timeout=20.0)
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        break
                    event, data = item
                    self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                state.bus.unsubscribe(q)

        def do_GET(self) -> None:
            if not self._check_origin():
                return
            url = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(url.query)
            try:
                if url.path == "/api/ping":
                    # How a second start of the app finds the first. It tells nothing that the page does not.
                    self._send_json(200, {"app": "voice-transcriber", "version": __version__})
                elif url.path == "/api/state":
                    if not self._require_csrf():
                        return
                    self._send_json(200, state.snapshot())
                elif url.path == "/api/metrics":
                    if not self._require_csrf():
                        return
                    self._send_json(200, state.metrics())
                elif url.path == "/api/devices":
                    if not self._require_csrf():
                        return
                    self._send_json(200, state.devices(force=qs.get("refresh", [""])[0] == "1"))
                elif url.path == "/api/meetings":
                    if not self._require_csrf():
                        return
                    q = qs.get("q", [""])[0]
                    self._send_json(200, session.list_transcripts(state.root, query=q))
                elif url.path == "/api/meeting":
                    if not self._require_csrf():
                        return
                    fname = qs.get("file", [""])[0]
                    p = session.safe_transcript_path(fname, state.root)
                    parsed = session.read_transcript(p)
                    stem = re.escape(p.stem)
                    has_audio = any(re.fullmatch(stem + r"-\d{6}-.+-\d+\.wav", e.name) for e in os.scandir(p.parent))
                    parsed["audio"] = has_audio
                    self._send_json(200, parsed)
                elif url.path == "/api/meeting/export":
                    fname = qs.get("file", [""])[0]
                    fmt = qs.get("format", ["md"])[0]
                    p = session.safe_transcript_path(fname, state.root)
                    if fmt == "txt":
                        parsed = session.read_transcript(p)
                        lines = [f"[{ln['time']}] {ln['who']}: {ln['text']}" for ln in parsed["lines"]]
                        out = f"{parsed['title']}\n\n" + "\n".join(lines) + "\n"
                        for heading, text in parsed["sections"].items():
                            out += f"\n{heading}\n{'-' * len(heading)}\n{text}\n"
                        dl_name = f"{p.stem}.txt"
                    else:
                        out = p.read_text(encoding="utf-8", errors="replace")
                        dl_name = p.name
                    safe_dl = re.sub(r'["\r\n\\]', "_", dl_name).encode("ascii", "replace").decode("ascii")
                    self._send_bytes(
                        200,
                        out.encode("utf-8"),
                        "text/plain; charset=utf-8",
                        {"Content-Disposition": f'attachment; filename="{safe_dl}"'},
                    )
                elif url.path == "/api/events":
                    self._serve_sse()
                elif url.path.startswith("/api/"):
                    self._send_json(404, {"error": "Unknown endpoint."})
                else:
                    self._serve_static(url.path)
            except (ValueError, FileNotFoundError) as err:
                self._send_json(404, {"error": str(err)})
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as err:
                self._send_json(500, {"error": str(err)})

        def _discard_body(self) -> None:
            """Take in the rest of a request that is refused, so that the page can read why."""
            try:
                remaining = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                remaining = -1
            if remaining < 0 or remaining > 2 * MAX_UPLOAD_BYTES:
                self.close_connection = True
                return
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    self.close_connection = True
                    return
                remaining -= len(chunk)

        def _take_upload(self, qs: dict[str, list[str]]) -> None:
            """A recording dropped on the page: keep a copy, then transcribe it like a meeting."""
            try:
                if state.is_running():
                    raise RuntimeError("A recording is already running. Stop it first.")
                raw_name = urllib.parse.unquote(self.headers.get("X-VT-Filename") or "recording.wav")
                base = Path(raw_name.replace("\\", "/")).name or "recording"
                ext = Path(base).suffix.lower()
                if ext not in ALLOWED_EXTS:
                    raise ValueError(f"{ext or 'This kind of file'} is not a recording Voice Transcriber can read. "
                                     "Drop an audio or video file (MP3, WAV, M4A, MP4, MKV, MOV…).")
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0:
                    raise ValueError("That file is empty.")
                if length > MAX_UPLOAD_BYTES:
                    raise ValueError("That file is larger than 8 GB. Cut it into parts first.")
                if not paths.find_ffmpeg(state.root):
                    raise RuntimeError("Reading a recording needs FFmpeg, which is not installed yet. Add it under Setup.")
                folder = paths.uploads_dir(state.root)
                if shutil.disk_usage(folder).free < length + 200 * 1024 * 1024:
                    raise RuntimeError("There is not enough free disk space to take in this recording.")
            except Exception:
                self._discard_body()
                raise

            safe_base = session.fit_bytes(re.sub(r"[^\w.-]+", "_", base)[-100:], 200, keep_end=True)
            dest = folder / f"{int(time.time())}-{secrets.token_hex(6)}-{safe_base}"
            remaining = length
            try:
                with open(dest, "wb") as out:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        out.write(chunk)
                        remaining -= len(chunk)
                if remaining > 0:           # the tab was closed or the file moved while it was sent
                    self.close_connection = True
                    raise ValueError("The recording did not arrive completely. Try once more.")
                opts = {
                    "asr_model": qs.get("asr_model", [""])[0],
                    "clean_mode": qs.get("clean_mode", ["0"])[0] in ("1", "true"),
                    "language": qs.get("language", [""])[0],
                    "context_prompt": qs.get("context_prompt", [""])[0],
                    "diarize": qs.get("diarize", ["1"])[0] not in ("0", "false"),
                    "keep_audio": qs.get("keep_audio", ["0"])[0] in ("1", "true"),
                }
                started = state.start_session(opts, file_path=dest, display_name=base, delete_file_after=True)
            except BaseException:
                try:
                    dest.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            self._send_json(200, started)

        def _write_section(self, body: dict[str, Any], label: str, heading: str, prompt: str) -> None:
            fname = str(body.get("file") or "")
            session.safe_transcript_path(fname, state.root)
            model_id = str(body.get("llm_model") or paths.load_settings(state.root)["llm_model"])
            text = state.run_job(
                label,
                lambda: session.add_llm_section(fname, heading, prompt, model_id, root=state.root, on_status=state.set_busy),
            )
            self._send_json(200, {"text": text})

        def do_POST(self) -> None:
            if not self._check_origin() or not self._require_csrf():
                return
            url = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(url.query)
            try:
                if url.path == "/api/session/upload":
                    self._take_upload(qs)
                    return

                body = self._read_json()

                if url.path == "/api/session/start":
                    rec = str(body.get("file_path") or "").strip()
                    fp = Path(rec).expanduser() if rec else None
                    if fp is not None and not fp.is_file():
                        raise ValueError(f"File not found: {rec}")
                    self._send_json(200, state.start_session(body, file_path=fp))
                elif url.path == "/api/session/stop":
                    self._send_json(200, state.stop_session())
                elif url.path == "/api/meeting/rename":
                    fname = str(body.get("file") or "")
                    mapping = body.get("names") or {}
                    if not isinstance(mapping, dict):
                        raise ValueError("names must be an object.")
                    state.refuse_while_written(session.safe_transcript_path(fname, state.root))
                    changed = session.rename_speakers(fname, mapping, state.root)
                    state._ping()
                    self._send_json(200, {"changed": changed})
                elif url.path == "/api/meeting/title":
                    fname = str(body.get("file") or "")
                    state.refuse_while_written(session.safe_transcript_path(fname, state.root))
                    title = session.rename_title(fname, str(body.get("title") or ""), state.root)
                    state._ping()
                    self._send_json(200, {"title": title})
                elif url.path == "/api/meeting/summarize":
                    self._write_section(body, "Writing summary…", "Summary", llm.SUMMARY_PROMPT)
                elif url.path == "/api/meeting/notes":
                    self._write_section(body, "Writing notes…", "Status notes", llm.get_notes_prompt(state.root))
                elif url.path == "/api/meeting/save-voices":
                    fname = str(body.get("file") or "")
                    msgs = state.run_job(
                        "Saving speaker voices…",
                        lambda: session.save_voices_from_transcript(fname, root=state.root),
                    )
                    self._send_json(200, {"messages": msgs, "voices": state.saved_voices()})
                elif url.path == "/api/meeting/delete":
                    fname = str(body.get("file") or "")
                    p = session.safe_transcript_path(fname, state.root)
                    state.refuse_while_written(p)
                    clip_pat = re.compile(re.escape(p.stem) + r"-\d{6}-.+-\d+\.wav")
                    p.unlink()
                    for entry in os.scandir(p.parent):
                        if entry.is_file() and clip_pat.fullmatch(entry.name):
                            Path(entry.path).unlink(missing_ok=True)
                    state._ping()
                    self._send_json(200, {"deleted": fname})
                elif url.path == "/api/setup/quick":
                    include = body.get("include") or []
                    if not isinstance(include, list):
                        raise ValueError("include must be a list.")
                    self._send_json(200, state.downloads.start_quick_setup([str(item) for item in include]))
                elif url.path == "/api/models/download":
                    self._send_json(200, state.downloads.start_model(str(body.get("model_id") or "")))
                elif url.path == "/api/models/delete":
                    model_id = str(body.get("model_id") or "")
                    spec = catalog.MODEL_BY_ID.get(model_id)
                    if state.is_running() and spec and (model_id == state.running_model() or spec.kind == "diarize"):
                        raise RuntimeError("This is in use by the recording that is running. Stop it first.")
                    if state.busy_job:
                        raise RuntimeError(f"{state.busy_job.rstrip('…')} is still in progress. Wait until that has finished.")
                    state.downloads.delete_model(model_id)
                    self._send_json(200, {"ok": True})
                elif url.path == "/api/runtime/install":
                    which = str(body.get("runtime") or "")
                    if which == "llama-server":
                        if state.is_running() or state.busy_job:
                            raise RuntimeError("The engine is in use right now. Update it when nothing is being transcribed or written.")
                        self._send_json(200, state.downloads.start_llama_server())
                    elif which == "ffmpeg":
                        self._send_json(200, state.downloads.start_ffmpeg())
                    else:
                        raise ValueError(f"Unknown runtime: {which}")
                elif url.path == "/api/download/cancel":
                    self._send_json(200, {"cancelled": state.downloads.cancel()})
                elif url.path == "/api/settings":
                    if "notes_prompt" in body:
                        llm.save_notes_prompt(str(body.get("notes_prompt") or ""), state.root)
                    updated = paths.save_settings(body, state.root)
                    state._ping()
                    self._send_json(200, {"settings": updated, "notes_prompt": llm.get_notes_prompt(state.root)})
                elif url.path == "/api/voices/delete":
                    name = str(body.get("name") or "").strip()
                    if not name or "/" in name or "\\" in name or name.startswith("."):
                        raise ValueError("Invalid voice name.")
                    vdir = paths.voices_dir(state.root).resolve()
                    target = (vdir / f"{name}.wav").resolve()
                    if target.parent != vdir or not target.is_file():
                        raise FileNotFoundError(f"Voice not found: {name}")
                    target.unlink()
                    state._ping()
                    self._send_json(200, {"voices": state.saved_voices()})
                elif url.path == "/api/open-folder":
                    which = str(body.get("which") or "meetings")
                    folder = paths.models_dir(state.root) if which == "models" else paths.meetings_dir(state.root)
                    ok = paths.open_in_file_manager(folder)
                    self._send_json(200, {"opened": ok, "path": str(folder)})
                elif url.path == "/api/quit":
                    if state.on_quit is None:
                        raise RuntimeError("This copy is run from a terminal: stop it there with Ctrl+C.")
                    # "finishing": a transcript is still being written, and the app ends when that is done.
                    self._send_json(200, {"ok": True, "finishing": state.is_running()})
                    threading.Thread(target=state.on_quit, daemon=True).start()
                else:
                    self._send_json(404, {"error": "Unknown endpoint."})
            except (ValueError, FileNotFoundError) as err:
                self._send_json(400, {"error": str(err)})
            except RuntimeError as err:
                self._send_json(409, {"error": str(err)})
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as err:
                self._send_json(500, {"error": str(err) or err.__class__.__name__})

    class _HTTPServer(http.server.ThreadingHTTPServer):
        # On Windows "reuse" means a second program may take a port that is in use, and both then
        # answer on it by turns. Elsewhere it only spares the wait after a restart.
        allow_reuse_address = sys.platform != "win32"
        daemon_threads = True
        request_queue_size = 32

        def server_bind(self) -> None:
            # Python's own version also asks the network for this computer's full name, which the
            # app has no use for and which takes seconds on some networks: the app would open late.
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

        def handle_error(self, request: Any, client_address: Any) -> None:
            # A tab that closes in the middle of an answer is no news.
            if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
                super().handle_error(request, client_address)

    srv = _HTTPServer(("127.0.0.1", port), Handler)
    return srv, state


def pick_port(preferred: int = 9965) -> int:
    """The usual port when it is free, else any free one."""
    for candidate in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if sys.platform != "win32":
                    # As the server itself binds. Without it the port counts as taken for a minute
                    # after the app was closed, and a restart would move to another address, away
                    # from the tab that is still open.
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", candidate))
                return int(s.getsockname()[1])
        except OSError:
            continue
    return 0
