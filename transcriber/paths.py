"""Cross-platform application directories and persistent settings storage."""
from __future__ import annotations

import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

APP_NAME = "VoiceTranscriber"
# Where Homebrew puts programs. An app opened from Finder does not have these on its PATH.
MAC_TOOL_FOLDERS = ("/opt/homebrew/bin", "/usr/local/bin")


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


def runtime_dir(root: Path | None = None) -> Path:
    """Where the app keeps what it fetches to run add-ons (the speaker-labels Python environment)."""
    path = (root or data_dir()) / "runtime"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_file(root: Path | None = None) -> Path:
    return (root or data_dir()) / "settings.json"


def instance_file(root: Path | None = None) -> Path:
    """Written while the app runs, so a second launch can find the first and open it."""
    return (root or data_dir()) / "instance.json"


def notes_format_file(root: Path | None = None) -> Path:
    return meetings_dir(root) / "notes-format.txt"


def static_dir() -> Path:
    """Built React UI assets (works both from source and inside a PyInstaller bundle)."""
    override = os.environ.get("VT_STATIC_DIR")     # for trying a build of the page before it replaces the real one
    if override:
        return Path(override).expanduser()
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


def find_tinyasr() -> Path | None:
    """Locate vt-tinyasr, the program that runs TinyASR: override env -> inside the installed app -> built from the sources -> PATH.

    It comes with the app and is not downloaded: TinyASR publishes no programs, so each build of
    the app makes its own (packaging/build_tinyasr.py).
    """
    exe = "vt-tinyasr.exe" if sys.platform == "win32" else "vt-tinyasr"
    override = os.environ.get("VT_TINYASR", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    candidates: list[Path] = []
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        candidates.append(Path(frozen) / "tinyasr" / exe)
    candidates.append(Path(__file__).resolve().parent.parent / ".build-assets" / "tinyasr" / exe)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    on_path = shutil.which(exe)
    return Path(on_path) if on_path else None


def find_ffmpeg(root: Path | None = None) -> Path | None:
    """Locate ffmpeg executable: override env -> app bin/ffmpeg -> PATH -> Homebrew's folders on a Mac."""
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    override = os.environ.get("VT_FFMPEG", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    local_dir = ffmpeg_bin_dir(root)
    for candidate in (local_dir / exe, *local_dir.rglob(exe)):
        if candidate.is_file():
            return candidate
    on_path = shutil.which(exe) or shutil.which("ffmpeg")
    if on_path:
        return Path(on_path)
    if sys.platform == "darwin":
        for folder in MAC_TOOL_FOLDERS:
            candidate = Path(folder) / exe
            if candidate.is_file():
                return candidate
    return None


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


LISTEN_MODES = ("both", "speakers", "mic")

# One request at a time reads or writes the settings: two quick changes must not undo each other.
_SETTINGS_LOCK = threading.RLock()


def _clean_setting(key: str, value: object) -> object:
    """A stored or posted value in the type its default has; the default when it cannot be."""
    default = DEFAULT_SETTINGS[key]
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if not isinstance(value, str):
        return default
    if key == "listen_mode":
        return value if value in LISTEN_MODES else default
    return value[:500]


def load_settings(root: Path | None = None) -> dict[str, object]:
    path = settings_file(root)
    merged = dict(DEFAULT_SETTINGS)
    with _SETTINGS_LOCK:
        if path.is_file():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    for key in DEFAULT_SETTINGS:
                        if key in saved:
                            merged[key] = _clean_setting(key, saved[key])
            except (OSError, ValueError):
                pass
    return merged


def replace_patiently(new: Path, path: Path, seconds: float = 2.0) -> None:
    """os.replace, tried again for a moment: Windows refuses it while any program has the old file open."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            os.replace(new, path)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def save_settings(updates: dict[str, object], root: Path | None = None) -> dict[str, object]:
    """Change the named settings and leave the others as they are."""
    path = settings_file(root)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    with _SETTINGS_LOCK:
        current = load_settings(root)
        for key, value in updates.items():
            if key in DEFAULT_SETTINGS:
                current[key] = _clean_setting(key, value)
        try:
            tmp.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            replace_patiently(tmp, path)
        except OSError as err:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError("The settings could not be saved. Check that the disk is not full, then try again."
                               f"\n\nDetails:\n{err}") from err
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


def library_env(binary: Path) -> dict[str, str]:
    """The environment for a downloaded program that keeps its libraries beside itself."""
    env = dict(os.environ)
    folder = str(Path(binary).parent)
    if sys.platform == "win32":
        return env                      # Windows looks beside the program first
    name = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    env[name] = folder + (os.pathsep + env[name] if env.get(name) else "")
    return env
