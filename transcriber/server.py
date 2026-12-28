"""Localhost-only HTTP + Server-Sent Events server for the Voice Transcriber web UI."""
from __future__ import annotations

import http.server
import json
import mimetypes
import os
import queue
import re
import secrets
import socket
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from . import capture, catalog, downloader, hardware, llm, paths, session

MAX_JSON_BYTES = 1_000_000
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024   # 2 GiB audio/video drop limit
ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".mp4", ".mkv", ".mov", ".ogg", ".opus", ".flac", ".webm", ".aac", ".wma"}


class EventBus:
    """Broadcasts lightweight state ticks to all connected SSE browser tabs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: list[queue.Queue[str | None]] = []

    def subscribe(self) -> queue.Queue[str | None]:
        q: queue.Queue[str | None] = queue.Queue(maxsize=32)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str | None]) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def publish(self, event: str = "update") -> None:
        with self._lock:
            targets = list(self._clients)
        for q in targets:
            try:
                q.put_nowait(event)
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
        self.downloads = downloader.DownloadManager(root=root, on_change=self._ping)
        self._lock = threading.Lock()
        self.current_session: session.MeetingSession | None = None
        self._job_lock = threading.Lock()
        self.busy_job = ""
        self._devices_cache: dict[str, Any] = {"at": 0.0, "data": {"mics": [], "speakers": [], "note": ""}}
        self._hw_base: dict[str, Any] | None = None
        self._metrics_cache: dict[str, Any] = {"at": 0.0, "disk_at": 0.0, "models_bytes": 0, "disk_free_bytes": 0, "data": None}

    def _hardware(self) -> dict[str, Any]:
        # Cache slow GPU/RAM probes (nvidia-smi) so SSE ticks never re-spawn nvidia-smi 4x/sec.
        if self._hw_base is None:
            self._hw_base = hardware.detect_hardware(self.root)
        hw = dict(self._hw_base)
        llama_path = paths.find_llama_server(self.root)
        ffmpeg_path = paths.find_ffmpeg(self.root)
        hw["llama_server"] = str(llama_path) if llama_path else ""
        hw["ffmpeg"] = str(ffmpeg_path) if ffmpeg_path else ""
        return hw

    def _ping(self) -> None:
        self.bus.publish("update")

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
            "hardware": hw,
            "catalog": catalog.catalog_status(hw, self.root),
            "settings": paths.load_settings(self.root),
            "devices": self.devices(),
            "download": self.downloads.snapshot(),
            "live": live,
            "meetings": session.list_transcripts(self.root),
            "voices": self.saved_voices(),
            "notes_prompt": llm.get_notes_prompt(self.root),
            "busy": self.busy_job,
        }

    def is_running(self) -> bool:
        with self._lock:
            return bool(self.current_session and self.current_session.running())

    def start_session(
        self,
        body: dict[str, Any],
        *,
        file_path: Path | None = None,
        display_name: str = "",
        delete_file_after: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self.current_session and self.current_session.running():
                raise RuntimeError("A transcription session is already running. Stop it first.")

        settings = paths.load_settings(self.root)
        asr_model = str(body.get("asr_model") or settings["asr_model"])
        if asr_model not in catalog.MODEL_BY_ID or catalog.MODEL_BY_ID[asr_model].kind != "asr":
            raise ValueError(f"Unknown speech model: {asr_model}")

        listen_mode = str(body.get("listen_mode") or settings["listen_mode"])
        if listen_mode not in ("both", "speakers", "mic"):
            raise ValueError("Invalid listen_mode (use both, speakers, or mic).")

        clean_mode = bool(body.get("clean_mode", settings["clean_mode"]))
        language = str(body.get("language", settings["language"]) or "").strip().lower()
        context_prompt = str(body.get("context_prompt", settings["context_prompt"]) or "").strip()[:500]
        enable_diarize = bool(body.get("diarize", settings["diarize"]))
        keep_audio = bool(body.get("keep_audio", settings["keep_audio"]))
        mic_device = str(body.get("mic_device", settings["mic_device"]) or "")
        speaker_device = str(body.get("speaker_device", settings["speaker_device"]) or "")
        my_name = str(body.get("my_name", settings["my_name"]) or "").strip()[:60]

        paths.save_settings({
            "asr_model": asr_model,
            "listen_mode": listen_mode,
            "clean_mode": clean_mode,
            "language": language,
            "context_prompt": context_prompt,
            "diarize": enable_diarize,
            "keep_audio": keep_audio,
            "mic_device": mic_device,
            "speaker_device": speaker_device,
            "my_name": my_name,
        }, self.root)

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

    def shutdown(self) -> None:
        self.downloads.cancel()
        with self._lock:
            sess = self.current_session
        if sess and sess.running():
            sess.stop()
            deadline = time.monotonic() + 15.0
            while sess.running() and time.monotonic() < deadline:
                time.sleep(0.15)
        self.bus.close_all()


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
                self._send_json(403, {"error": "Refused: open Voice Transcriber on 127.0.0.1."})
                return False
            if origin:
                parsed = urllib.parse.urlsplit(origin)
                if parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.port not in (port_num, 5173):
                    self._send_json(403, {"error": "Cross-origin requests are not allowed."})
                    return False
            return True

        def _require_csrf(self) -> bool:
            if self.headers.get("X-VT") != "1":
                self._send_json(403, {"error": "Missing X-VT header."})
                return False
            return True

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
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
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
                raise ValueError("Request body is too large.")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def _serve_static(self, req_path: str) -> None:
            rel = req_path.lstrip("/") or "index.html"
            candidate = (static_root / rel).resolve()
            if candidate != static_root and static_root not in candidate.parents:
                self._send_json(404, {"error": "Not found."})
                return
            if not candidate.is_file():
                candidate = static_root / "index.html"
            if not candidate.is_file():
                fallback = (
                    b"<!doctype html><html><body style='font-family:sans-serif;padding:2rem'>"
                    b"<h1>Voice Transcriber</h1><p>UI bundle not built yet. Run <code>cd ui &amp;&amp; npm run build</code>.</p>"
                    b"</body></html>"
                )
                self._send_bytes(200, fallback, "text/html; charset=utf-8")
                return
            ctype, _ = mimetypes.guess_type(str(candidate))
            headers = {}
            if candidate.name == "index.html":
                headers["Content-Security-Policy"] = (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; connect-src 'self'"
                )
            self._send_bytes(200, candidate.read_bytes(), ctype or "application/octet-stream", headers)

        def _serve_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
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
                    self.wfile.write(f"event: {item}\ndata: 1\n\n".encode("utf-8"))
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
                if url.path == "/api/state":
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
                        dl_name = f"{p.stem}.txt"
                    else:
                        out = p.read_text(encoding="utf-8", errors="replace")
                        dl_name = p.name
                    safe_dl = re.sub(r'["\r\n\\]', "_", dl_name)
                    self._send_bytes(
                        200,
                        out.encode("utf-8"),
                        "text/plain; charset=utf-8",
                        {"Content-Disposition": f'attachment; filename="{safe_dl}"'},
                    )
                elif url.path == "/api/events":
                    self._serve_sse()
                else:
                    self._serve_static(url.path)
            except (ValueError, FileNotFoundError) as err:
                self._send_json(404, {"error": str(err)})
            except Exception as err:
                self._send_json(500, {"error": str(err)})

        def _run_serialized_job(self, label: str, fn: Any) -> Any:
            if not state._job_lock.acquire(blocking=False):
                raise RuntimeError(f"Busy: {state.busy_job}. Wait a moment and try again.")
            try:
                state.busy_job = label
                state._ping()
                return fn()
            finally:
                state.busy_job = ""
                state._job_lock.release()
                state._ping()

        def do_POST(self) -> None:
            if not self._check_origin() or not self._require_csrf():
                return
            url = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(url.query)
            try:
                if url.path == "/api/session/upload":
                    if state.is_running():
                        raise RuntimeError("A transcription session is already running. Stop it first.")
                    raw_name = urllib.parse.unquote(self.headers.get("X-VT-Filename") or "recording.wav")
                    base = Path(raw_name).name
                    ext = Path(base).suffix.lower()
                    if ext not in ALLOWED_EXTS:
                        raise ValueError(f"Unsupported file type {ext or '(none)'}. Drop an audio or video file.")
                    length = int(self.headers.get("Content-Length") or "0")
                    if length <= 0 or length > MAX_UPLOAD_BYTES:
                        raise ValueError("Uploaded file is empty or exceeds the 2 GB limit.")
                    safe_base = re.sub(r"[^\w.-]+", "_", base)[:100]
                    dest = paths.uploads_dir(state.root) / f"{int(time.time())}-{secrets.token_hex(6)}-{safe_base}"
                    remaining = length
                    with open(dest, "wb") as out:
                        while remaining > 0:
                            chunk = self.rfile.read(min(256 * 1024, remaining))
                            if not chunk:
                                break
                            out.write(chunk)
                            remaining -= len(chunk)
                    opts = {
                        "asr_model": qs.get("asr_model", [""])[0],
                        "clean_mode": qs.get("clean_mode", ["0"])[0] in ("1", "true"),
                        "language": qs.get("language", [""])[0],
                        "context_prompt": qs.get("context_prompt", [""])[0],
                        "diarize": qs.get("diarize", ["1"])[0] not in ("0", "false"),
                        "keep_audio": qs.get("keep_audio", ["0"])[0] in ("1", "true"),
                    }
                    try:
                        self._send_json(
                            200,
                            state.start_session(opts, file_path=dest, display_name=base, delete_file_after=True),
                        )
                    except Exception:
                        dest.unlink(missing_ok=True)
                        raise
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
                    changed = session.rename_speakers(fname, mapping, state.root)
                    state._ping()
                    self._send_json(200, {"changed": changed})
                elif url.path == "/api/meeting/summarize":
                    fname = str(body.get("file") or "")
                    model_id = str(body.get("llm_model") or paths.load_settings(state.root)["llm_model"])
                    text = self._run_serialized_job(
                        "Writing summary…",
                        lambda: session.add_llm_section(fname, "Summary", llm.SUMMARY_PROMPT, model_id, root=state.root),
                    )
                    self._send_json(200, {"text": text})
                elif url.path == "/api/meeting/notes":
                    fname = str(body.get("file") or "")
                    model_id = str(body.get("llm_model") or paths.load_settings(state.root)["llm_model"])
                    prompt = llm.get_notes_prompt(state.root)
                    text = self._run_serialized_job(
                        "Writing standup notes…",
                        lambda: session.add_llm_section(fname, "Status notes", prompt, model_id, root=state.root),
                    )
                    self._send_json(200, {"text": text})
                elif url.path == "/api/meeting/save-voices":
                    fname = str(body.get("file") or "")
                    msgs = self._run_serialized_job(
                        "Saving speaker voices…",
                        lambda: session.save_voices_from_transcript(fname, root=state.root),
                    )
                    self._send_json(200, {"messages": msgs, "voices": state.saved_voices()})
                elif url.path == "/api/meeting/delete":
                    fname = str(body.get("file") or "")
                    p = session.safe_transcript_path(fname, state.root)
                    clip_pat = re.compile(re.escape(p.stem) + r"-\d{6}-.+-\d+\.wav")
                    p.unlink()
                    for entry in os.scandir(p.parent):
                        if entry.is_file() and clip_pat.fullmatch(entry.name):
                            Path(entry.path).unlink(missing_ok=True)
                    state._ping()
                    self._send_json(200, {"deleted": fname})
                elif url.path == "/api/models/download":
                    self._send_json(200, state.downloads.start_model(str(body.get("model_id") or "")))
                elif url.path == "/api/models/delete":
                    state.downloads.delete_model(str(body.get("model_id") or ""))
                    self._send_json(200, {"ok": True})
                elif url.path == "/api/runtime/install":
                    which = str(body.get("runtime") or "")
                    if which == "llama-server":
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
                else:
                    self._send_json(404, {"error": "Unknown endpoint."})
            except (ValueError, FileNotFoundError) as err:
                self._send_json(400, {"error": str(err)})
            except RuntimeError as err:
                self._send_json(409, {"error": str(err)})
            except Exception as err:
                self._send_json(500, {"error": str(err)})

    class _HTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _HTTPServer(("127.0.0.1", port), Handler)
    return srv, state


def pick_port(preferred: int = 9965) -> int:
    for candidate in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", candidate))
                return int(s.getsockname()[1])
        except OSError:
            continue
    return 0
