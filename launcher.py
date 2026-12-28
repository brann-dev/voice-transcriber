#!/usr/bin/env python3
"""Double-click desktop launcher for Voice Transcriber.

Starts the localhost web server, opens the app in the user's browser, and sits quietly
in the system tray so closing the browser tab never interrupts an active meeting recording.
Started a second time, it opens the copy that is already running.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from transcriber import paths, server

_KEEP: list[object] = []        # the signal sockets, which must outlive the function that made them


def _open_browser(url: str) -> None:
    """Open url in the default browser without leaking browser stderr into the terminal."""
    if sys.platform.startswith("linux") and shutil.which("xdg-open"):
        try:
            subprocess.Popen(
                ["xdg-open", url],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


def _answers_as_app(port: int) -> bool:
    """Whether a Voice Transcriber is answering on that port."""
    try:
        # Asked directly: a system-wide proxy has no business with this computer's own address.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/ping", timeout=1.5) as resp:
            answer = json.loads(resp.read(2000).decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        return False
    return isinstance(answer, dict) and answer.get("app") == "voice-transcriber"


def running_instance(root: Path | None, preferred_port: int) -> str:
    """The address of a copy that is already running, or "" when this is the only one."""
    ports: list[int] = []
    try:
        ports.append(int(json.loads(paths.instance_file(root).read_text(encoding="utf-8"))["port"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if preferred_port and preferred_port not in ports:
        ports.append(preferred_port)
    for port in ports:
        if _answers_as_app(port):
            return f"http://127.0.0.1:{port}"
    return ""


def _note_instance(root: Path | None, port: int) -> None:
    try:
        paths.instance_file(root).write_text(json.dumps({"port": port, "pid": os.getpid()}), encoding="utf-8")
    except OSError:
        pass


def _forget_instance(root: Path | None, port: int) -> None:
    try:
        target = paths.instance_file(root)
        if json.loads(target.read_text(encoding="utf-8")).get("port") == port:
            target.unlink()
    except (OSError, ValueError, AttributeError):
        pass


def _restore_library_path() -> None:
    """Let the programs this app starts use the system's own libraries (Linux, built with PyInstaller).

    The built app points LD_LIBRARY_PATH at its own folder, and every program it starts would inherit
    that: the browser, FFmpeg or parecord could then load libraries of another system than theirs.
    The app itself is not affected: Linux reads this variable once, when a program starts.
    """
    if not (getattr(sys, "frozen", False) and sys.platform.startswith("linux")):
        return
    before = os.environ.get("LD_LIBRARY_PATH_ORIG")
    if before:
        os.environ["LD_LIBRARY_PATH"] = before
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)


def _quiet_windows_errors() -> None:
    """No system pop-ups for a helper program that cannot start; the app says it in its own words.

    Without this, an engine build made for a graphics driver that is not there stops at a dialog
    about a missing DLL, and the try of the next build waits behind it.
    """
    try:
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)   # type: ignore[attr-defined]
    except Exception:
        pass


def _name_for_the_installer() -> None:
    """A named mark that the app is running, which the Windows installer looks for (AppMutex in
    packaging/installer.iss): an update then asks to close the app first instead of failing on files in use."""
    try:
        import ctypes

        _KEEP.append(ctypes.windll.kernel32.CreateMutexW(None, False, "VoiceTranscriberIsRunning"))   # type: ignore[attr-defined]
    except Exception:
        pass


def watch_signals(stop_event: threading.Event) -> None:
    """Ctrl+C and a polite kill end the app, also while the tray's own loop holds the main thread."""

    def handler(*_args: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handler)
    # A handler runs only when the main thread is back in Python, and inside the tray's loop it
    # never is. The arrival of a signal is also written to a socket, at once, which a thread reads.
    try:
        reader, writer = socket.socketpair()
        writer.setblocking(False)
        signal.set_wakeup_fd(writer.fileno(), warn_on_full_buffer=False)
    except (OSError, ValueError):
        return
    _KEEP.extend((reader, writer))
    wanted = {int(signal.SIGINT)} | ({int(signal.SIGTERM)} if hasattr(signal, "SIGTERM") else set())

    def wait() -> None:
        while True:
            try:
                got = reader.recv(16)
            except OSError:
                return
            if not got:
                return
            if wanted & set(got):
                stop_event.set()

    threading.Thread(target=wait, daemon=True).start()


def _make_tray_icon(recording: bool = False):
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = (220, 38, 38, 255) if recording else (37, 99, 235, 255)
    draw.ellipse((4, 4, size - 4, size - 4), fill=bg)
    # Simple white microphone glyph
    draw.rounded_rectangle((24, 14, 40, 38), radius=8, fill=(255, 255, 255, 255))
    draw.arc((18, 24, 46, 46), start=0, end=180, fill=(255, 255, 255, 255), width=4)
    draw.line((32, 46, 32, 54), fill=(255, 255, 255, 255), width=4)
    draw.line((23, 54, 41, 54), fill=(255, 255, 255, 255), width=4)
    return img


def run_tray(url: str, state: server.AppState, root: Path | None, stop_event: threading.Event) -> bool:
    """Sit in the system tray until the app is to end. False when this desktop has no tray to sit in."""
    try:
        import pystray  # type: ignore[import-not-found]

        icons = {False: _make_tray_icon(False), True: _make_tray_icon(True)}
    except Exception:           # not installed, or no tray on this desktop: pystray says so when it is loaded
        return False

    def on_open(_icon, _item=None) -> None:
        _open_browser(url)

    def on_folder(_icon, _item=None) -> None:
        paths.open_in_file_manager(paths.meetings_dir(root))

    def on_quit(_icon, _item=None) -> None:
        stop_event.set()

    menu = pystray.Menu(
        pystray.MenuItem("Open Voice Transcriber", on_open, default=True),
        pystray.MenuItem("Open Transcripts Folder", on_folder),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", on_quit),
    )
    icon = pystray.Icon("VoiceTranscriber", icons[False], "Voice Transcriber", menu)

    def watch() -> None:
        # Red while a meeting is recorded, so that a closed browser tab does not hide it.
        shown = False
        while not stop_event.wait(1.0):
            recording = state.is_running()
            if recording != shown:
                shown = recording
                try:
                    icon.icon = icons[recording]
                    icon.title = "Voice Transcriber (recording)" if recording else "Voice Transcriber"
                except Exception:
                    pass
        try:
            icon.stop()
        except Exception:
            pass

    threading.Thread(target=watch, daemon=True).start()
    try:
        icon.run()
    except Exception:
        pass
    # A tray that ended by itself is no wish to quit: the app goes on without one.
    return stop_event.is_set()


def main(argv: list[str] | None = None) -> None:
    _restore_library_path()
    raw_argv = sys.argv[1:] if argv is None else argv
    # Internal worker mode so PyInstaller-frozen executables can spawn CPU diarization cleanly.
    if len(raw_argv) >= 2 and raw_argv[0] == "--diarize-worker":
        from transcriber import diarize_worker

        sys.argv = ["diarize_worker", *raw_argv[1:]]
        diarize_worker.main()
        return

    parser = argparse.ArgumentParser(description="Voice Transcriber — local private meeting transcriber.")
    parser.add_argument("--port", type=int, default=9965, help="Local port (default: 9965)")
    parser.add_argument("--data-dir", default="", help="Override folder for transcripts, models, and settings")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab automatically")
    parser.add_argument("--no-tray", action="store_true", help="Run in terminal mode without a system tray icon")
    args = parser.parse_args(raw_argv)

    root = Path(args.data_dir).expanduser().resolve() if args.data_dir else None
    if root:
        os.environ["VT_DATA_DIR"] = str(root)
    if sys.platform == "win32":
        _quiet_windows_errors()
        _name_for_the_installer()

    def hand_over(address: str) -> None:
        print(f"Voice Transcriber is already running at {address}", flush=True)
        if not args.no_browser:
            _open_browser(address)

    # One copy at a time: two would record over each other's settings and fight for the memory.
    already = running_instance(root, args.port)
    if already:
        hand_over(already)
        return
    try:
        httpd, state = server.create_server(port=args.port, root=root)
    except OSError:
        # The usual port is taken. By a copy that is starting this very moment (a double double-click)?
        time.sleep(1.0)
        already = running_instance(root, args.port)
        if already:
            hand_over(already)
            return
        httpd, state = server.create_server(port=0, root=root)      # by something else: any free port
    actual_port = httpd.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"

    stop_event = threading.Event()
    state.on_quit = stop_event.set
    watch_signals(stop_event)

    serve_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    serve_thread.start()
    _note_instance(root, actual_port)
    print(f"Voice Transcriber is running at {url}", flush=True)

    if not args.no_browser:
        threading.Timer(0.35, lambda: _open_browser(url)).start()

    try:
        if args.no_tray or not run_tray(url, state, root, stop_event):
            print("Press Ctrl+C to quit.", flush=True)
            while not stop_event.wait(0.5):
                pass
    finally:
        if state.is_running():
            # What was heard is still being written down, which can take minutes on a slow computer.
            print("Finishing the transcript… Press Ctrl+C again to quit without waiting for it.", flush=True)
            signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            state.shutdown()
        except KeyboardInterrupt:
            pass
        # Only now: until here a second start of the app must still find this one.
        _forget_instance(root, actual_port)
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
