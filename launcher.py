#!/usr/bin/env python3
"""Double-click desktop launcher for Voice Transcriber.

Starts the localhost web server, opens the app in the user's browser, and sits quietly
in the system tray so closing the browser tab never interrupts an active meeting recording.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from transcriber import paths, server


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


def run_tray(url: str, httpd, state: server.AppState, root: Path | None) -> bool:
    """Run a system-tray icon if pystray + Pillow are available. Returns False if unavailable."""
    try:
        import pystray  # type: ignore[import-not-found]
    except ImportError:
        return False

    try:
        icon_idle = _make_tray_icon(False)
    except ImportError:
        return False

    def on_open(_icon, _item=None) -> None:
        _open_browser(url)

    def on_folder(_icon, _item=None) -> None:
        paths.open_in_file_manager(paths.meetings_dir(root))

    def on_quit(icon, _item=None) -> None:
        state.shutdown()
        httpd.shutdown()
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Open Voice Transcriber", on_open, default=True),
        pystray.MenuItem("Open Transcripts Folder", on_folder),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", on_quit),
    )
    icon = pystray.Icon("VoiceTranscriber", icon_idle, "Voice Transcriber (Local)", menu)
    icon.run()
    return True


def main(argv: list[str] | None = None) -> None:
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

    port = server.pick_port(args.port)
    httpd, state = server.create_server(port=port, root=root)
    actual_port = httpd.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"

    serve_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    serve_thread.start()
    print(f"Voice Transcriber is running at {url}", flush=True)

    if not args.no_browser:
        threading.Timer(0.35, lambda: _open_browser(url)).start()

    stop_event = threading.Event()

    def handle_signal(*_args) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_signal)

    try:
        if not args.no_tray and run_tray(url, httpd, state, root):
            return
        print("Press Ctrl+C to quit.", flush=True)
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        state.shutdown()
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
