"""The Python environment that speaker labels run in, fetched by the app when it is first wanted.

The app itself needs only Python's standard library. Telling voices apart runs a PyTorch model,
so "Speaker Labels" comes with an environment of its own: the app downloads `uv` (one program),
lets it fetch a private Python, and installs the pinned packages below into
<data>/runtime/speaker. Nothing is installed into the user's own Python, and nobody is asked to
run pip.

A copy of the app that already has the packages (a source checkout with requirements-diarize.txt
installed, or an installer built with them inside) uses those and fetches nothing.

On Windows both this software and the engine need Microsoft's runtime for C++ programs. The last part
of this file finds out whether it is there and runs Microsoft's installer for it, after its signature
was checked; downloader.py decides when.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from . import engine, paths

UV_VERSION = "0.14.0"
UV_RELEASE_API = f"https://api.github.com/repos/astral-sh/uv/releases/tags/{UV_VERSION}"
SPEAKER_PYTHON = "3.13"
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

# What the speaker model was tried with (Nemotron 3 Diarization needs Transformers 5). Made with
# `uv pip compile --universal --python-version 3.13 --torch-backend cpu`: PyTorch for the
# processor only, which is a tenth of the size of the build for graphics cards.
SPEAKER_REQUIREMENTS = """\
annotated-doc==0.0.6
annotated-types==0.8.0
anyio==4.16.0
click==8.5.1
colorama==0.4.6 ; sys_platform == 'win32'
filelock==4.2.4
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.0 ; platform_machine == 'AMD64' or platform_machine == 'ARM64' or platform_machine == 'aarch64' or platform_machine == 'amd64' or platform_machine == 'arm64' or platform_machine == 'x86_64'
httpcore2==2.16.0
httpx2==2.16.0
huggingface-hub==2.4.0
idna==3.20
jinja2==3.1.6
markdown-it-py==4.3.0
markupsafe==3.0.3
mdurl==0.1.2
mpmath==1.3.0
networkx==3.7
numpy==2.5.4
packaging==26.3
pydantic==2.14.3
pydantic-core==2.50.4
pygments==2.21.0
pyyaml==6.0.3
regex==2026.11.9
rich==15.0.0
safetensors==0.8.0
setuptools==78.1.0
shellingham==1.5.4
sympy==1.14.0
tokenizers==0.23.3
torch==2.15.0 ; sys_platform == 'darwin'
torch==2.15.0+cpu ; sys_platform != 'darwin'
tqdm==4.70.1
transformers==5.23.0
truststore==0.10.5
typer==0.29.1
typing-extensions==4.16.0
typing-inspection==0.4.5
"""

SMOKE_TEST = (
    "import numpy, torch\n"
    "from transformers import AutoModelForAudioFrameClassification, AutoProcessor\n"
    "print(torch.__version__)\n"
)

_UV_TRIPLES = {
    "windows-x64": "x86_64-pc-windows-msvc",
    "windows-arm64": "aarch64-pc-windows-msvc",
    "macos-arm64": "aarch64-apple-darwin",
    "macos-x64": "x86_64-apple-darwin",
    "linux-x64": "x86_64-unknown-linux-gnu",
    "linux-arm64": "aarch64-unknown-linux-gnu",
}

_bundled: dict[str, Any] | None = None


def speaker_env_dir(root: Path | None = None) -> Path:
    return paths.runtime_dir(root) / "speaker"


def speaker_python(root: Path | None = None) -> Path:
    env = speaker_env_dir(root)
    return env / "Scripts" / "python.exe" if sys.platform == "win32" else env / "bin" / "python"


def ready_file(root: Path | None = None) -> Path:
    return speaker_env_dir(root) / "ready.json"


def uv_dir(root: Path | None = None) -> Path:
    return paths.runtime_dir(root) / "uv"


def find_uv(root: Path | None = None) -> Path | None:
    """The app's own copy of uv (or the one VT_UV names). A uv on PATH is some other version."""
    override = os.environ.get("VT_UV", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    local = uv_dir(root) / ("uv.exe" if sys.platform == "win32" else "uv")
    return local if local.is_file() else None


def select_uv_asset(assets: list[dict[str, Any]], platform_tag: str) -> dict[str, Any]:
    triple = _UV_TRIPLES.get(platform_tag)
    for asset in assets:
        name = str(asset.get("name", ""))
        if triple and name in (f"uv-{triple}.zip", f"uv-{triple}.tar.gz") and asset.get("browser_download_url"):
            return asset
    raise RuntimeError(f"Speaker labels are not available for this kind of computer yet.\n\nDetails:\n{platform_tag}")


def _bundled_packages() -> dict[str, Any]:
    """Whether this copy of the app can import the packages itself. It cannot change while it runs."""
    global _bundled
    if _bundled is None:
        missing = [pkg for pkg in ("torch", "transformers", "numpy") if importlib.util.find_spec(pkg) is None]
        _bundled = {"available": not missing, "missing": missing}
    return _bundled


def speaker_runtime_status(root: Path | None = None) -> dict[str, Any]:
    """Where speaker labels can run: the app's own environment, this copy's packages, or nowhere yet."""
    python = speaker_python(root)
    if ready_file(root).is_file() and python.is_file():
        return {"available": True, "source": "app", "python": str(python), "missing": []}
    bundled = _bundled_packages()
    if bundled["available"]:
        return {"available": True, "source": "bundled", "python": sys.executable, "missing": []}
    return {"available": False, "source": "", "python": "", "missing": list(bundled["missing"])}


def worker_command(model_dir: str, root: Path | None = None) -> list[str] | None:
    """The command that starts the speaker model's helper, or None when there is no runtime."""
    status = speaker_runtime_status(root)
    if not status["available"]:
        return None
    if status["source"] == "bundled" and getattr(sys, "frozen", False):
        return [sys.executable, "--diarize-worker", model_dir]
    script = Path(__file__).resolve().parent / "diarize_worker.py"
    return [status["python"], "-I", str(script), model_dir]


def uv_environment(root: Path | None = None) -> dict[str, str]:
    """uv keeps its Python, its downloads and its settings inside the app's folder."""
    base = paths.runtime_dir(root)
    env = dict(os.environ)
    for name in [key for key in env if key.startswith(("UV_", "PIP_", "VIRTUAL_ENV", "CONDA_", "PYTHONPATH", "PYTHONHOME"))]:
        env.pop(name, None)
    env.update({
        "UV_PYTHON_INSTALL_DIR": str(base / "python"),
        "UV_CACHE_DIR": str(base / "uv-cache"),
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_PYTHON_DOWNLOADS": "automatic",
        "UV_LINK_MODE": "copy",
        "UV_NO_CONFIG": "1",
        "UV_NO_PROGRESS": "1",
    })
    return env


def install_commands(uv: Path, root: Path | None = None) -> list[tuple[str, list[str]]]:
    """The steps that build the environment, each with what to tell the user while it runs."""
    env_dir = speaker_env_dir(root)
    requirements = paths.runtime_dir(root) / "speaker-requirements.txt"
    return [
        ("Preparing the voice-recognition software…",
         [str(uv), "venv", "--python", SPEAKER_PYTHON, "--no-project", str(env_dir)]),
        ("Downloading the voice-recognition software (about 300 MB)…",
         [str(uv), "pip", "install", "--python", str(speaker_python(root)), "--torch-backend", "cpu",
          "-r", str(requirements)]),
    ]


def write_requirements(root: Path | None = None) -> Path:
    path = paths.runtime_dir(root) / "speaker-requirements.txt"
    path.write_text(SPEAKER_REQUIREMENTS, encoding="utf-8")
    return path


def smoke_test(root: Path | None = None, timeout: float = 600.0) -> str:
    """Import what the helper imports. The first import also writes the bytecode, so a meeting starts fast."""
    kwargs: dict[str, Any] = {"capture_output": True, "text": True, "errors": "replace", "timeout": timeout,
                              "stdin": subprocess.DEVNULL}
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    plain = "The voice-recognition software was installed but does not start on this computer. Press Try again."
    try:
        done = subprocess.run([str(speaker_python(root)), "-I", "-c", SMOKE_TEST], **kwargs)
    except (OSError, subprocess.SubprocessError) as err:
        raise engine.DoesNotStart(f"{plain}\n\nDetails:\n{err}") from err
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-6:]
        raise engine.DoesNotStart(
            f"{plain}\n\nDetails:\n" + "\n".join([*tail, f"It stopped with code {done.returncode}."]), done.returncode)
    return done.stdout.strip()


def mark_ready(torch_version: str, root: Path | None = None) -> None:
    """That the file is there is the message; what it says is for whoever looks into a problem."""
    note = {"python": SPEAKER_PYTHON, "torch": torch_version, "installed_at": time.time()}
    ready_file(root).write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")


# ---- Microsoft's runtime for C++ programs (Windows) ------------------------------------------------

# What the programs load by name. PyTorch wants one more, which came years after the others: a
# computer can have an old version of the runtime that the engine is content with and PyTorch is not.
ENGINE_NEEDS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
SPEAKER_SOFTWARE_NEEDS = (*ENGINE_NEEDS, "msvcp140_atomic_wait.dll")
MICROSOFT_RESTART = 3010                       # done, but for what waits for the next start of Windows
MICROSOFT_INSTALLER_FINE = (0, 1638, MICROSOFT_RESTART)     # 1638: a newer one is there already


def microsoft_files_missing(needed: tuple[str, ...], folder: Path | None = None) -> list[str]:
    """Which of these files of Microsoft's runtime this Windows lacks; none on other systems.

    VT_ASSUME_NO_VC_RUNTIME=1 says "all of them", so that the real installer can be tried on a computer
    that has it already.
    """
    if sys.platform != "win32":
        return []
    # Programs for ARM processors do without vcruntime140_1.dll.
    wanted = [name for name in needed if name != "vcruntime140_1.dll" or not paths.platform_tag().endswith("arm64")]
    if os.environ.get("VT_ASSUME_NO_VC_RUNTIME", "").strip() == "1":
        return wanted
    folder = folder or Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32"
    return [name for name in wanted if not (folder / name).is_file()]


def signature_problem(installer: Path, run: Callable[..., Any] = subprocess.run) -> str:
    """"" when Windows confirms that Microsoft signed this file and nobody changed it since; else what is wrong."""
    powershell = (Path(os.environ.get("SystemRoot") or r"C:\Windows")
                  / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
    # PSModulePath left out: started from a newer PowerShell, this one would look for its own commands
    # in the newer one's folders and not find them.
    env = {key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"}
    env["VT_FILE_TO_CHECK"] = str(installer)        # no quoting: a user's name may hold any character
    script = ("$s = Get-AuthenticodeSignature -LiteralPath $env:VT_FILE_TO_CHECK; "
              "Write-Output ('Status: ' + $s.Status); "
              "if ($s.SignerCertificate) { Write-Output ('Signer: ' + $s.SignerCertificate.Subject) }")
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "capture_output": True, "text": True, "errors": "replace",
                              "timeout": 120, "env": env}
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    try:
        done = run([str(powershell), "-NoProfile", "-NonInteractive", "-Command", script], **kwargs)
    except (OSError, subprocess.SubprocessError) as err:
        return f"The signature of Microsoft's installer could not be checked: {err}"
    said = done.stdout or ""
    status = re.search(r"^Status: *(\S+)", said, re.M)
    signer = re.search(r"^Signer: *(.+?)\s*$", said, re.M)
    if not status:
        return "The signature of Microsoft's installer could not be checked: " + " ".join((done.stderr or "").split())[:300]
    # A quoted part could hold a comma and a made-up name behind it; Microsoft's own has none.
    names = [part.strip() for part in signer.group(1).split(",")] if signer and '"' not in signer.group(1) else []
    if status.group(1) != "Valid" or not {"CN=Microsoft Corporation", "O=Microsoft Corporation"} <= set(names):
        return (f"The downloaded installer is not signed by Microsoft (status {status.group(1)}, "
                f"signer {signer.group(1) if signer else 'none'}), so it was not opened.")
    return ""


def run_microsoft_installer(installer: Path, cancelled: Callable[[], bool], patience: float = 1200.0,
                            popen: Callable[..., Any] = subprocess.Popen) -> int:
    """Run it with a progress window and no questions of its own; Windows asks for permission. Returns its exit code."""
    proc = popen([str(installer), "/install", "/passive", "/norestart"],
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + patience
    while proc.poll() is None:
        # Not ended by force: an installer that is stopped half way leaves more trouble than one that finishes.
        if cancelled():
            raise InterruptedError("Download cancelled.")
        if time.monotonic() > deadline:
            raise RuntimeError(f"Microsoft's installer did not finish within {patience / 60:.0f} minutes.")
        time.sleep(0.2)
    return int(engine.unsigned_code(proc.returncode) or 0)
