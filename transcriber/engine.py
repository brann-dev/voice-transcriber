"""One llama-server process: started, waited for, asked, stopped. Shared by speech and summaries."""
from __future__ import annotations

import atexit
import collections
import json
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import paths

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

# Windows exit codes of a program that could not even begin.
_WINDOWS_CANNOT_START = {
    0xC000007B: "it was built for another kind of processor",
    0xC000001D: "this computer's processor is too old for it",   # illegal instruction
    0xC0000142: "Windows could not load it",
}
# A library is missing, or is there in a version from before the function that is asked of it.
_LIBRARY_MISSING = (0xC0000135, 0xC0000139)

# Microsoft's own runtime for C++ programs. The engine and the speaker software are built on it,
# and a fresh Windows does not have it; most computers got it with some other program.
MICROSOFT_LINK = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
MICROSOFT_LINK_ARM = "https://aka.ms/vs/17/release/vc_redist.arm64.exe"


def microsoft_link() -> str:
    return MICROSOFT_LINK_ARM if paths.platform_tag().endswith("arm64") else MICROSOFT_LINK


def microsoft_part_missing(details: str = "") -> str:
    """What to tell someone whose Windows lacks that runtime when the app could not add it itself."""
    return (f"A free Microsoft component that this app needs is missing on this computer. Download it from {microsoft_link()} "
            "and open the file, choosing Yes when Windows asks for permission. Then press Try again."
            + (f"\n\nDetails:\n{details}" if details else ""))


def unsigned_code(code: int | None) -> int | None:
    """An exit code the way Windows writes it: 0xC0000135, and not -1073741515."""
    return code + (1 << 32) if isinstance(code, int) and code < 0 else code


class DoesNotStart(RuntimeError):
    """A program that was installed and that this computer cannot run."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code

    @property
    def crashed(self) -> bool:
        """An access violation at the very start is what an outdated Microsoft runtime does to a newer program."""
        return unsigned_code(self.code) == 0xC0000005

    @property
    def lacks_microsoft_part(self) -> bool:
        """Whether it looks like Microsoft's runtime is what is missing."""
        return unsigned_code(self.code) in _LIBRARY_MISSING or bool(
            re.search(r"WinError (?:126|127|1114)\b|DLL load failed|Visual C\+\+ Redistributable", str(self)))


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def explain_failure(code: int | None, tail: list[str], what: str) -> str:
    """Say in plain words why the engine stopped, with its own last lines underneath for whoever helps."""
    text = "\n".join(tail).lower()
    unsigned = unsigned_code(code)
    details = "\n".join(tail[-6:] + ([f"The engine stopped with code {code}."] if code is not None else []))

    if any(key in text for key in ("out of memory", "failed to allocate", "unable to allocate", "cudamalloc",
                                   "insufficient memory", "outofdevicememory", "bad_alloc", "not enough memory")):
        plain = (f"{what} does not fit in the memory that is free right now. Close other heavy programs "
                 "(games, video editors) and try again, or choose a lighter model under Setup.")
    elif any(key in text for key in ("unknown model architecture", "unknown architecture", "unsupported model",
                                     "unknown projector type", "unsupported projector")):
        plain = f"The engine is older than {what} needs. Under Setup, step 1, press Reinstall / Update, then try again."
    elif any(key in text for key in ("invalid magic", "end of file", "not within the file bounds", "corrupt",
                                     "failed to read")):
        plain = f"The files of {what} look damaged. Remove it under Setup and download it again."
    elif unsigned in _LIBRARY_MISSING:
        plain = ("The engine cannot start on this computer: a free Microsoft component it needs seems to be missing. "
                 "Under Setup, step 1, press Reinstall / Update, which adds it too. Choose Yes if Windows asks for permission.")
    elif unsigned in _WINDOWS_CANNOT_START:
        plain = (f"The engine cannot start on this computer ({_WINDOWS_CANNOT_START[unsigned]}). "
                 "Under Setup, step 1, press Reinstall / Update.")
    else:
        plain = (f"{what} could not be started. Try once more. If it happens again, press Reinstall / Update "
                 "under Setup, step 1.")
    return plain + (f"\n\nDetails:\n{details}" if details else "")


# Requests to this computer's own address go there directly. Python would otherwise hand them to
# a proxy that the system has set (a work laptop's, say), which cannot reach a program on this machine.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LlamaServer:
    """Lifecycle of one llama-server on a free local port, reachable only with the key made here."""

    def __init__(self, binary: Path, args: list[str], *, what: str, startup_timeout: float = 180.0, port: int | None = None):
        self.binary = Path(binary)
        self.args = list(args)
        self.what = what
        self.startup_timeout = float(startup_timeout)
        self.port = int(port) if port else None
        self.proc: subprocess.Popen[bytes] | None = None
        self.api_key = secrets.token_urlsafe(24)
        self.tail: collections.deque[str] = collections.deque(maxlen=40)
        self._registered = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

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

    def start(self) -> LlamaServer:
        if self.alive():
            return self
        if not self.binary.is_file():
            raise RuntimeError("The engine is not installed yet. Install it under Setup, step 1.")
        self.port = self.port or free_port()
        self.tail.clear()
        cmd = [str(self.binary), *self.args, "--host", "127.0.0.1", "--port", str(self.port)]
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": str(self.binary.parent),
            # The key goes in the environment, not on the command line where other programs could read it.
            "env": {**paths.library_env(self.binary), "LLAMA_API_KEY": self.api_key},
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(cmd, **kwargs)
        except OSError as err:
            raise RuntimeError("The engine could not be started. Under Setup, step 1, press Reinstall / Update."
                               f"\n\nDetails:\n{err}") from err
        if not self._registered:
            atexit.register(self.close)
            self._registered = True
        threading.Thread(target=self._drain, args=(self.proc.stderr,), daemon=True).start()
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise
        return self

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc is None or self.proc.poll() is not None:
                code = self.proc.returncode if self.proc else None
                time.sleep(0.1)         # let the reader take the last lines
                raise RuntimeError(explain_failure(code, list(self.tail), self.what))
            try:
                with LOCAL.open(f"{self.base_url}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass                    # 503 while the model loads
            time.sleep(0.1)
        raise RuntimeError(
            f"{self.what} was still loading after {self.startup_timeout:.0f} seconds. "
            "On a slow disk the first start can take long: try once more, or choose a lighter model under Setup."
        )

    def restart(self) -> None:
        self.close()
        self.port = None
        self.start()

    def request(self, path: str, data: bytes, content_type: str, timeout: float) -> Any:
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data,
            headers={"Content-Type": content_type, "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with LOCAL.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as err:
            raise RuntimeError(read_error(err)) from err

    def post_json(self, path: str, payload: dict[str, Any], timeout: float) -> Any:
        return self.request(path, json.dumps(payload).encode("utf-8"), "application/json", timeout)

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass


def read_error(err: urllib.error.HTTPError) -> str:
    """What llama-server said in an error answer: its message, not "HTTP Error 400"."""
    try:
        body = json.loads(err.read().decode("utf-8", errors="replace"))
        message = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else body.get("error")
        if message:
            return f"The engine refused the request: {str(message)[:300]}"
    except (OSError, ValueError, AttributeError):
        pass
    return f"The engine answered with error {err.code}."
