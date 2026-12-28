"""Cross-platform application directories and persistent settings storage."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

APP_NAME = "VoiceTranscriber"


def data_dir() -> Path:
    """User-writable root directory for transcripts, downloaded models, binaries, and settings."""
    override = os.environ.get("VT_DATA_DIR", "").strip()
    if override:
        root = Path(override).expanduser().resolve()
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        root = base / APP_NAME
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        root = base / "voice-transcriber"
    root.mkdir(parents=True, exist_ok=True)
    return root


def meetings_dir(root: Path | None = None) -> Path:
    path = (root or data_dir()) / "meetings"
    path.mkdir(parents=True, exist_ok=True)
    return path


def voices_dir(root: Path | None = None) -> Path:
    path = meetings_dir(root) / "voices"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(root: Path | None = None) -> Path:
    path = (root or data_dir()) / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def bin_dir(root: Path | None = None) -> Path:
    path = (root or data_dir()) / "bin"
    path.mkdir(parents=True, exist_ok=True)
    return path


def llama_bin_dir(root: Path | None = None) -> Path:
    path = bin_dir(root) / "llama"
    path.mkdir(parents=True, exist_ok=True)
    return path


def ffmpeg_bin_dir(root: Path | None = None) -> Path:
    path = bin_dir(root) / "ffmpeg"
    path.mkdir(parents=True, exist_ok=True)
    return path


def uploads_dir(root: Path | None = None) -> Path:
    path = (root or data_dir()) / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_file(root: Path | None = None) -> Path:
    return (root or data_dir()) / "settings.json"


def notes_format_file(root: Path | None = None) -> Path:
    return meetings_dir(root) / "notes-format.txt"


def static_dir() -> Path:
    """Built React UI assets (works both from source and inside a PyInstaller bundle)."""
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        candidate = Path(frozen) / "transcriber" / "static"
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parent / "static"


def find_llama_server(root: Path | None = None) -> Path | None:
    """Locate llama-server executable: override env -> app bin/llama -> PATH."""
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    override = os.environ.get("VT_LLAMA_SERVER", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    local_dir = llama_bin_dir(root)
    for candidate in (local_dir / exe, *local_dir.rglob(exe)):
        if candidate.is_file():
            return candidate
    on_path = shutil.which(exe) or shutil.which("llama-server")
    return Path(on_path) if on_path else None


def find_ffmpeg(root: Path | None = None) -> Path | None:
    """Locate ffmpeg executable: override env -> app bin/ffmpeg -> PATH."""
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    override = os.environ.get("VT_FFMPEG", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    local_dir = ffmpeg_bin_dir(root)
    for candidate in (local_dir / exe, *local_dir.rglob(exe)):
        if candidate.is_file():
            return candidate
    on_path = shutil.which(exe) or shutil.which("ffmpeg")
    return Path(on_path) if on_path else None


DEFAULT_SETTINGS: dict[str, object] = {
    "asr_model": "cohere-2.0",
    "llm_model": "qwen3.5-4b",
    "clean_mode": False,
    "language": "",
    "context_prompt": "",
    "listen_mode": "both",      # both | speakers | mic
    "diarize": True,
    "keep_audio": False,
    "mic_device": "",
    "speaker_device": "",
    "my_name": "",
}


def load_settings(root: Path | None = None) -> dict[str, object]:
    path = settings_file(root)
    merged = dict(DEFAULT_SETTINGS)
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                merged.update(saved)
        except (OSError, ValueError):
            pass
    return merged


def save_settings(updates: dict[str, object], root: Path | None = None) -> dict[str, object]:
    current = load_settings(root)
    for key, value in updates.items():
        if key in DEFAULT_SETTINGS:
            current[key] = value
    path = settings_file(root)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return current


def open_in_file_manager(folder: Path) -> bool:
    """Open a local folder in Windows Explorer, macOS Finder, or Linux file manager."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def platform_tag() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows":
        return "windows-arm64" if "arm" in machine else "windows-x64"
    if system == "darwin":
        return "macos-arm64" if "arm" in machine else "macos-x64"
    return "linux-arm64" if "aarch64" in machine or "arm" in machine else "linux-x64"
