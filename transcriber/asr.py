"""Unified local llama-server ASR engine for Cohere Transcribe 2.0/Nano and Qwen3-ASR.

TinyASR runs in a program of its own (tinyasr.py); open_server gives the right one for a model."""
from __future__ import annotations

import base64
import io
import json
import re
import secrets
import struct
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

from . import catalog, engine, paths, tinyasr

RATE = 16000
MAX_CHUNK_SECONDS = 28
SEARCH_SECONDS = 5
CREATE_NO_WINDOW = engine.CREATE_NO_WINDOW
# Nothing at all on the graphics card: "-ngl 0" alone would still leave the model's audio reader there.
ON_THE_PROCESSOR = ["-ngl", "0", "--device", "none", "--no-mmproj-offload"]
NO_GRAPHICS_CARD = (
    "The graphics card could not be used, so the speech model runs on the processor this time. That is slower, "
    "but everything is still written down. If it happens every time, update the driver of your graphics card."
)


def validate_language(model_id: str, code: str) -> str:
    code = (code or "").strip().lower()
    spec = catalog.MODEL_BY_ID.get(model_id)
    if spec and spec.family == "tinyasr":
        return catalog.pack_language(spec, code)      # never "detect it": a pack writes in one language
    if not code:
        return ""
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


_free_port = engine.free_port


def _post(url: str, data: bytes, content_type: str, api_key: str, timeout: float) -> Any:
    headers = {"Content-Type": content_type}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with engine.LOCAL.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as err:
        raise RuntimeError(engine.read_error(err)) from err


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
    api_key: str = "",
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
        body = _post(f"{base}/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                     "application/json", api_key, timeout)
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
    body = _post(f"{base}/v1/audio/transcriptions", data, ctype, api_key, timeout)
    raw = (body.get("text") or "").strip()
    if family == "qwen_asr":
        text, detected = _parse_qwen_output(raw)
        return text, detected or language
    return raw, language


def open_server(model_id: str, *, root: Path | None = None) -> Any:
    """The engine that runs a speech model, not started yet: vt-tinyasr for TinyASR, llama-server for the rest."""
    spec = catalog.MODEL_BY_ID.get(model_id)
    if spec and spec.family == "tinyasr":
        return tinyasr.TinyASRServer(model_id, root=root)
    return ASRServer(model_id, root=root)


class ASRServer:
    """One warm llama-server serving a catalog speech model for the length of a meeting or a file."""

    def __init__(
        self,
        model_id: str,
        *,
        root: Path | None = None,
        binary: Path | None = None,
        model_file: Path | None = None,
        mmproj_file: Path | None = None,
        port: int | None = None,
        startup_timeout: float = 180.0,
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
                raise RuntimeError(f"{self.spec.name} is not downloaded yet. Download it under Setup.")
            self.model_file = Path(found["model_file"])
            self.mmproj_file = Path(found["mmproj_file"]) if found.get("mmproj_file") else None
        self._port = int(port) if port else None
        self.startup_timeout = float(startup_timeout)
        self._server: engine.LlamaServer | None = None
        self._closed = False
        self.note = ""                  # something the user should know about how it was started

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        return self._server.proc if self._server else None

    @property
    def port(self) -> int | None:
        return self._server.port if self._server else self._port

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> ASRServer:
        if self._server is not None and self._server.alive():
            return self
        if not self.binary or not self.binary.is_file():
            raise RuntimeError("The engine is not installed yet. Install it under Setup, step 1.")
        if not self.model_file.is_file():
            raise RuntimeError(f"The files of {self.spec.name} are missing. Download it again under Setup.")
        if self.spec.needs_mmproj and (not self.mmproj_file or not self.mmproj_file.is_file()):
            raise RuntimeError(f"A file of {self.spec.name} is missing (its audio reader). Download it again under Setup.")
        self._server = self._engine(["-ngl", "auto"])
        self._port = None               # a restart takes a fresh port
        begun = time.monotonic()
        try:
            self._server.start()
        except RuntimeError as err:
            # The graphics driver may be what failed: once more without it. Not after a Stop, and not
            # when the time ran out, which would only make the user wait as long again.
            if self._closed or time.monotonic() - begun >= self.startup_timeout:
                raise
            self._server = self._engine(ON_THE_PROCESSOR)
            try:
                self._server.start()
            except RuntimeError:
                raise err from None
            self.note = NO_GRAPHICS_CARD
        return self

    def _engine(self, where: list[str]) -> engine.LlamaServer:
        assert self.binary is not None
        args = ["-m", str(self.model_file), "-np", "1", *where]
        if self.mmproj_file:
            args += ["--mmproj", str(self.mmproj_file)]
        return engine.LlamaServer(
            self.binary, args, what=self.spec.name.split(" (")[0],
            startup_timeout=self.startup_timeout, port=self._port,
        )

    def ensure_running(self) -> None:
        if self._server is None:
            self.start()
        elif not self._server.alive():
            self._server.restart()

    def _transcribe_chunk(self, wav_bytes: bytes, lang: str, clean: bool, context_prompt: str,
                          max_tokens: int, timeout: float) -> tuple[str, str]:
        assert self._server is not None
        return transcribe_wav_via_server(
            self._server.base_url,
            wav_bytes,
            family=self.spec.family,
            language=lang,
            clean=clean and self.spec.supports_clean,
            context_prompt=context_prompt if self.spec.supports_context_prompt else "",
            max_tokens=max_tokens,
            timeout=timeout,
            api_key=self._server.api_key,
        )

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
                text, detected = self._transcribe_chunk(wav_bytes, lang, clean, context_prompt, max_tokens, timeout)
            except (urllib.error.URLError, OSError):
                # The engine went away mid-meeting (a driver hiccup, memory): start it again, once.
                if self._server is not None and self._server.alive():
                    raise
                self.ensure_running()
                text, detected = self._transcribe_chunk(wav_bytes, lang, clean, context_prompt, max_tokens, timeout)
            if text:
                texts.append(text)
            if detected:
                last_lang = detected
        return " ".join(texts), last_lang

    def close(self) -> None:
        self._closed = True
        if self._server is not None:
            self._server.close()

    def __enter__(self) -> ASRServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()
