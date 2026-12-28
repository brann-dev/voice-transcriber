"""On-demand local LLM runner for meeting summaries and standup notes.

Spins up llama-server only after a meeting ends (so it never competes with ASR for VRAM),
runs one completion, and immediately releases memory when done.
"""
from __future__ import annotations

import collections
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import asr, catalog, hardware, paths

READER_SYSTEM = (
    "You write up meeting transcripts. The transcript was made by a machine and may have small mistakes: "
    "leave out what is unclear, and invent nothing."
)

SUMMARY_PROMPT = (
    "Summarise this meeting: a few sentences on what it was about, then the decisions made, then the action "
    'items with who owns each if it was said. "Me" is the person who recorded it. "Speaker 1", '
    '"Speaker 2" and so on are the others, told apart by voice; "Them" is an unidentified speaker. '
    "Use short bullet lists."
)

DEFAULT_NOTES_PROMPT = """Write the team's status notes from this standup. Answer in plain text in this shape:

*Standup, <day and month from the first line of the transcript; leave them out if it has none>*

*<name>*
• Done: <what they finished or worked on>
• Next: <what they will do next>
• Blocked: <what is in their way, or who they are waiting for>

One block for each person who gave an update, in the order they first spoke. Keep each bullet to one line, \
and omit any bullet the person did not mention. Then, only if there were any:

*Decisions*
• <one per line>

*Follow-ups*
• <who will do what, one per line>

Use the speaker labels from the transcript. Ignore lines marked "Them". Use only what was said."""


def get_notes_prompt(root: Path | None = None) -> str:
    custom = paths.notes_format_file(root)
    if custom.is_file():
        text = custom.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            return text
    return DEFAULT_NOTES_PROMPT


def save_notes_prompt(text: str, root: Path | None = None) -> None:
    custom = paths.notes_format_file(root)
    cleaned = text.strip()
    if not cleaned:
        custom.unlink(missing_ok=True)
    else:
        custom.write_text(cleaned + "\n", encoding="utf-8")


def generate_section(
    transcript_body: str,
    prompt: str,
    model_id: str,
    *,
    root: Path | None = None,
    binary: Path | None = None,
    model_file: Path | None = None,
    max_tokens: int = 1500,
    startup_timeout: float = 90.0,
) -> str:
    """Start llama-server with the chosen local LLM, generate summary/notes, and shut it down."""
    if model_id not in catalog.MODEL_BY_ID or catalog.MODEL_BY_ID[model_id].kind != "llm":
        raise ValueError(f"Unknown summary LLM: {model_id}")
    spec = catalog.MODEL_BY_ID[model_id]
    srv_bin = Path(binary) if binary else paths.find_llama_server(root)
    if not srv_bin or not srv_bin.is_file():
        raise RuntimeError("llama-server is not installed yet. Install it on the Models & Setup tab.")
    if model_file is None:
        found = catalog.installed_files(model_id, root)
        if not found:
            raise RuntimeError(f"{spec.name} is not downloaded yet. Install it on the Models & Setup tab, or use Copy transcript.")
        model_file = Path(found["model_file"])

    port = asr._free_port()
    hw = hardware.detect_hardware(root)
    ngl = "all" if hw["backend"] in ("cuda", "metal") else "0"
    cmd = [
        str(srv_bin),
        "-m", str(model_file),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-np", "1",
        "-c", "16384",
        "-ngl", ngl,
    ]
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "cwd": str(srv_bin.parent),
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = asr.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **kwargs)
    tail: collections.deque[str] = collections.deque(maxlen=40)

    def drain() -> None:
        try:
            assert proc.stderr is not None
            for raw in proc.stderr:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    tail.append(line)
        except OSError:
            pass
        finally:
            try:
                if proc.stderr is not None:
                    proc.stderr.close()
            except OSError:
                pass

    threading.Thread(target=drain, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Summary LLM exited during startup (code {proc.returncode}).\n" + "\n".join(tail))
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.15)
        else:
            raise RuntimeError(f"Summary LLM did not become ready within {startup_timeout:.0f} s.")

        # Trim very long transcripts gently only if needed so 16k context stays reliable.
        trimmed = transcript_body.strip()
        if len(trimmed) > 48000:
            trimmed = trimmed[:24000] + "\n\n[... middle truncated for context length ...]\n\n" + trimmed[-22000:]

        payload = {
            "messages": [
                {"role": "system", "content": READER_SYSTEM},
                {"role": "user", "content": trimmed + "\n\n" + prompt},
            ],
            "temperature": 0.3,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
        }
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = data.get("choices") or []
        content = (choices[0].get("message") or {}).get("content") if choices else ""
        text = (content or "").strip()
        if not text:
            raise RuntimeError("The local summary model returned empty text.")
        return text
    finally:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
            except OSError:
                pass
