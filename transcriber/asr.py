"""Unified local llama-server ASR engine for Cohere Transcribe 2.0/Nano and Qwen3-ASR."""
from __future__ import annotations

import atexit
import base64
import collections
import io
import json
import os
import re
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

from . import catalog, paths

RATE = 16000
MAX_CHUNK_SECONDS = 28
SEARCH_SECONDS = 5
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def validate_language(model_id: str, code: str) -> str:
    code = (code or "").strip().lower()
    if not code:
        return ""
    spec = catalog.MODEL_BY_ID.get(model_id)
    if spec and spec.family == "cohere":
        if code not in catalog.COHERE_LANGUAGES:
            supported = ", ".join(sorted(catalog.COHERE_LANGUAGES))
            raise ValueError(f"Unsupported Cohere language code {code!r}. Supported: {supported}.")
        return code
    if not re.fullmatch(r"[a-z]{2,3}", code):
        raise ValueError(f"Invalid language code: {code!r}")
    return code


def pcm_to_wav_bytes(pcm: bytes, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def split_pcm_chunks(
    pcm: bytes,
    rate: int = RATE,
    max_seconds: int = MAX_CHUNK_SECONDS,
    search_seconds: int = SEARCH_SECONDS,
) -> list[bytes]:
    """Split raw 16-bit mono PCM into <=max_seconds chunks at the quietest 0.1 s window."""
    sample_bytes = 2
    n_samples = len(pcm) // sample_bytes
    if n_samples < 512:   # below n_fft=512 (~32 ms): holds no speech
        return []
    chunk_samples = int(max_seconds * rate)
    if n_samples <= chunk_samples:
        return [pcm[:n_samples * sample_bytes]]

    search_samples = min(int(search_seconds * rate), max(1, chunk_samples // 2))
    win = max(1, rate // 10)
    chunks: list[bytes] = []
    idx = 0
    while idx < n_samples:
        if idx + chunk_samples >= n_samples:
            chunks.append(pcm[idx * sample_bytes:n_samples * sample_bytes])
            break
        s0 = idx + chunk_samples - search_samples
        s1 = idx + chunk_samples
        split = (s0 + s1) // 2
        if s1 - s0 > win:
            min_energy = float("inf")
            for pos in range(s0, s1 - win + 1, win):
                window = struct.unpack_from(f"<{win}h", pcm, pos * sample_bytes)
                energy = sum(sample * sample for sample in window)
                if energy < min_energy:
                    min_energy = energy
                    split = pos
        split = max(idx + 1, min(split, n_samples))
        chunks.append(pcm[idx * sample_bytes:split * sample_bytes])
        idx = split
    return chunks


def multipart_form(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    data: bytes,
    content_type: str = "audio/wav",
) -> tuple[bytes, str]:
    boundary = "----VoiceTranscriber" + secrets.token_hex(12)
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _parse_qwen_output(text: str) -> tuple[str, str]:
    """Handle raw Qwen3-ASR 'language English<asr_text>...' if ever emitted unstripped."""
    match = re.search(r"language\s+(.*?)<asr_text>(.*)", text, re.S)
    if match:
        return match.group(2).strip(), match.group(1).strip()
    return text.strip(), ""


def transcribe_wav_via_server(
    base_url: str,
    wav_bytes: bytes,
    *,
    family: str,
    language: str = "",
    clean: bool = False,
    context_prompt: str = "",
    max_tokens: int = 1000,
    timeout: float = 180.0,
) -> tuple[str, str]:
    """Transcribe a single <=28 s WAV buffer via llama-server; returns (text, detected_lang)."""
    base = base_url.rstrip("/")
    if family == "cohere" and clean:
        lang_tag = language.lower() if language else "unklang"
        payload = {
            "messages": [
                {"role": "system", "content": f"<|clean|><|{lang_tag}|>"},
                {"role": "user", "content": [{
                    "type": "input_audio",
                    "input_audio": {
                        "data": base64.b64encode(wav_bytes).decode("ascii"),
                        "format": "wav",
                    },
                }]},
            ],
            "temperature": 0,
            "max_tokens": int(max_tokens),
        }
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = body.get("choices") or []
        content = (choices[0].get("message") or {}).get("content") if choices else ""
        return (content or "").strip(), language

    fields: dict[str, str] = {
        "response_format": "json",
        "temperature": "0",
        "max_tokens": str(int(max_tokens)),
    }
    if language:
        fields["language"] = language.lower()
    if family == "qwen_asr" and context_prompt.strip():
        fields["prompt"] = context_prompt.strip()
    data, ctype = multipart_form(fields, "file", "piece.wav", wav_bytes)
    req = urllib.request.Request(
        f"{base}/v1/audio/transcriptions",
        data=data,
        headers={"Content-Type": ctype},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    raw = (body.get("text") or "").strip()
    if family == "qwen_asr":
        text, detected = _parse_qwen_output(raw)
        return text, detected or language
    return raw, language


class ASRServer:
    """Lifecycle manager for one warm llama-server process serving any catalog ASR model."""

    def __init__(
        self,
        model_id: str,
        *,
        root: Path | None = None,
        binary: Path | None = None,
        model_file: Path | None = None,
        mmproj_file: Path | None = None,
        port: int | None = None,
        startup_timeout: float = 90.0,
    ):
        if model_id not in catalog.MODEL_BY_ID or catalog.MODEL_BY_ID[model_id].kind != "asr":
            raise ValueError(f"Unknown ASR model: {model_id}")
        self.spec = catalog.MODEL_BY_ID[model_id]
        self.root = root
        self.binary = Path(binary) if binary else paths.find_llama_server(root)
        if model_file is not None:
            self.model_file = Path(model_file)
            self.mmproj_file = Path(mmproj_file) if mmproj_file else None
        else:
            found = catalog.installed_files(model_id, root)
            if not found:
                raise RuntimeError(f"{self.spec.name} is not downloaded yet. Install it on the Models & Setup tab.")
            self.model_file = Path(found["model_file"])
            self.mmproj_file = Path(found["mmproj_file"]) if found.get("mmproj_file") else None

        self.port = int(port) if port else None
        self.startup_timeout = float(startup_timeout)
        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._registered = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw in pipe:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_tail.append(line)
        except OSError:
            pass
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def start(self) -> ASRServer:
        if self.proc is not None and self.proc.poll() is None:
            return self
        if not self.binary or not self.binary.is_file():
            raise RuntimeError("llama-server is not installed yet. Click 'Install llama.cpp' on the Models & Setup tab.")
        if not self.model_file.is_file():
            raise RuntimeError(f"Model file missing: {self.model_file}")
        if self.spec.needs_mmproj and (not self.mmproj_file or not self.mmproj_file.is_file()):
            raise RuntimeError(f"Audio projector (mmproj) file missing for {self.spec.name}.")

        if not self.port:
            self.port = _free_port()
        self._stderr_tail.clear()

        cmd = [
            str(self.binary),
            "-m", str(self.model_file),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-np", "1",
            "-ngl", "auto",
        ]
        if self.mmproj_file:
            cmd += ["--mmproj", str(self.mmproj_file)]

        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": str(self.binary.parent),
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True

        self.proc = subprocess.Popen(cmd, **kwargs)
        if not self._registered:
            atexit.register(self.close)
            self._registered = True
        threading.Thread(target=self._drain_stderr, args=(self.proc.stderr,), daemon=True).start()
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise
        return self

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self.proc is None or self.proc.poll() is not None:
                code = self.proc.returncode if self.proc else -1
                tail = "\n".join(self._stderr_tail)
                raise RuntimeError(
                    f"llama-server exited during startup (code {code})."
                    + (f"\n{tail}" if tail else "")
                )
            try:
                with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.1)
        self.close()
        tail = "\n".join(self._stderr_tail)
        raise RuntimeError(
            f"llama-server did not become ready within {self.startup_timeout:.0f} s."
            + (f"\n{tail}" if tail else "")
        )

    def ensure_running(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self.port = _free_port()
            self.start()

    def transcribe_pcm(
        self,
        pcm: bytes,
        *,
        language: str = "",
        clean: bool = False,
        context_prompt: str = "",
        max_tokens: int = 1000,
        timeout: float = 180.0,
    ) -> tuple[str, str]:
        lang = validate_language(self.spec.id, language)
        chunks = split_pcm_chunks(pcm)
        if not chunks:
            return "", lang
        self.ensure_running()
        texts: list[str] = []
        last_lang = lang
        for chunk in chunks:
            wav_bytes = pcm_to_wav_bytes(chunk)
            try:
                text, detected = transcribe_wav_via_server(
                    self.base_url,
                    wav_bytes,
                    family=self.spec.family,
                    language=lang,
                    clean=clean and self.spec.supports_clean,
                    context_prompt=context_prompt if self.spec.supports_context_prompt else "",
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
            except (urllib.error.URLError, OSError):
                if self.proc is not None and self.proc.poll() is not None:
                    self.ensure_running()
                    text, detected = transcribe_wav_via_server(
                        self.base_url,
                        wav_bytes,
                        family=self.spec.family,
                        language=lang,
                        clean=clean and self.spec.supports_clean,
                        context_prompt=context_prompt if self.spec.supports_context_prompt else "",
                        max_tokens=max_tokens,
                        timeout=timeout,
                    )
                else:
                    raise
            if text:
                texts.append(text)
            if detected:
                last_lang = detected
        return " ".join(texts), last_lang

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except OSError:
                    pass
            except OSError:
                pass

    def __enter__(self) -> ASRServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()
