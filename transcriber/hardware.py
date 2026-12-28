"""Hardware detection for OS, GPU/VRAM, RAM, and installed runtime binaries."""
from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import paths


def _windows_ram_gb() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(stat)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
        return round(stat.ullTotalPhys / (1024 ** 3), 1)
    return 0.0


def total_ram_gb() -> float:
    try:
        if sys.platform == "win32":
            return _windows_ram_gb()
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return round(int(out) / (1024 ** 3), 1)
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 ** 2), 1)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return 0.0


def detect_nvidia_gpus() -> list[dict[str, Any]]:
    """Query nvidia-smi for installed NVIDIA GPUs and VRAM in MiB."""
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        for candidate in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if candidate.is_file():
                exe = str(candidate)
                break
    if not exe:
        return []
    kwargs: dict[str, Any] = {"text": True, "stderr": subprocess.DEVNULL, "timeout": 5}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[dict[str, Any]] = []
    for raw in out.splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "vram_gb": round(float(parts[2]) / 1024.0, 1),
                "free_gb": round(float(parts[3]) / 1024.0, 1),
            })
        except ValueError:
            continue
    return gpus


def detect_diarize_runtime() -> dict[str, Any]:
    """Check whether PyTorch + transformers + numpy are importable for Nemotron 3 Diarization."""
    required = ("torch", "transformers", "numpy")
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    return {"available": not missing, "missing": missing}


def detect_windows_loopback_runtime() -> bool:
    return importlib.util.find_spec("pyaudiowpatch") is not None


def detect_hardware(root: Path | None = None) -> dict[str, Any]:
    """Summarize OS, CPU, RAM, GPU acceleration tier, and installed tools."""
    system = platform.system()
    machine = platform.machine().lower()
    ram_gb = total_ram_gb()
    cpus = os.cpu_count() or 1
    nvidia = detect_nvidia_gpus()
    is_apple_silicon = system == "Darwin" and "arm" in machine

    if nvidia:
        best = max(nvidia, key=lambda g: g["vram_gb"])
        backend = "cuda"
        gpu_label = f"{best['name']} ({best['vram_gb']:.0f} GB VRAM)"
        vram_gb = best["vram_gb"]
    elif is_apple_silicon:
        backend = "metal"
        gpu_label = f"Apple Silicon ({ram_gb:.0f} GB unified memory)" if ram_gb else "Apple Silicon (Metal)"
        vram_gb = ram_gb
    else:
        backend = "cpu"
        gpu_label = "No NVIDIA / Apple GPU detected (CPU / Vulkan mode)"
        vram_gb = 0.0

    # Hardware tier drives model recommendations in the Setup UI.
    if (backend == "cuda" and vram_gb >= 6.0) or (backend == "metal" and ram_gb >= 16.0):
        tier = "gpu_full"
    elif backend == "cuda" and vram_gb >= 3.5:
        tier = "gpu_compact"
    else:
        tier = "cpu_light"

    llama_path = paths.find_llama_server(root)
    ffmpeg_path = paths.find_ffmpeg(root)
    diarize_rt = detect_diarize_runtime()

    return {
        "os": system,
        "platform_tag": paths.platform_tag(),
        "arch": machine,
        "cpu_cores": cpus,
        "ram_gb": ram_gb,
        "backend": backend,
        "tier": tier,
        "gpu_label": gpu_label,
        "vram_gb": vram_gb,
        "nvidia_gpus": nvidia,
        "llama_server": str(llama_path) if llama_path else "",
        "ffmpeg": str(ffmpeg_path) if ffmpeg_path else "",
        "diarize_runtime": diarize_rt,
        "windows_loopback_ready": detect_windows_loopback_runtime() if sys.platform == "win32" else True,
        "data_dir": str(root or paths.data_dir()),
    }
