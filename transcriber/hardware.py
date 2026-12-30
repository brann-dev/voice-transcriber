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

from . import paths, runtime


def _windows_memory() -> dict[str, float]:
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
        total = stat.ullTotalPhys / (1024 ** 3)
        free = stat.ullAvailPhys / (1024 ** 3)
        used = max(0.0, total - free)
        pct = round(100.0 * used / total, 1) if total > 0 else 0.0
        return {"used_gb": round(used, 1), "total_gb": round(total, 1), "free_gb": round(free, 1), "percent": pct}
    return {"used_gb": 0.0, "total_gb": 0.0, "free_gb": 0.0, "percent": 0.0}


def memory_usage() -> dict[str, float]:
    """Return current system RAM used/total/free in GiB (cross-platform, stdlib only)."""
    try:
        if sys.platform == "win32":
            return _windows_memory()
        if sys.platform == "darwin":
            total_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip())
            total = total_b / (1024 ** 3)
            vm = subprocess.check_output(["vm_stat"], text=True, timeout=3)
            page_size = 4096
            for line in vm.splitlines():
                if "page size of" in line:
                    for tok in line.split():
                        if tok.isdigit():
                            page_size = int(tok)
                            break
            pages: dict[str, int] = {}
            for line in vm.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    v = v.strip().rstrip(".")
                    if v.isdigit():
                        pages[k.strip()] = int(v)
            avail_pages = pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)
            free = (avail_pages * page_size) / (1024 ** 3)
            used = max(0.0, total - free)
            pct = round(100.0 * used / total, 1) if total > 0 else 0.0
            return {"used_gb": round(used, 1), "total_gb": round(total, 1), "free_gb": round(free, 1), "percent": pct}
        mem: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(("MemTotal:", "MemAvailable:", "MemFree:")):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        mem[parts[0].rstrip(":")] = int(parts[1])
        total_kb = mem.get("MemTotal", 0)
        avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0))
        if total_kb > 0:
            total = total_kb / (1024 ** 2)
            free = avail_kb / (1024 ** 2)
            used = max(0.0, total - free)
            pct = round(100.0 * used / total, 1)
            return {"used_gb": round(used, 1), "total_gb": round(total, 1), "free_gb": round(free, 1), "percent": pct}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {"used_gb": 0.0, "total_gb": 0.0, "free_gb": 0.0, "percent": 0.0}


def total_ram_gb() -> float:
    return memory_usage()["total_gb"]


def _nvidia_smi_path() -> str:
    exe = shutil.which("nvidia-smi") or ""
    if not exe and sys.platform == "win32":
        for candidate in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    return exe


def detect_nvidia_gpus() -> list[dict[str, Any]]:
    """Query nvidia-smi for installed NVIDIA GPUs, VRAM usage, utilization, and temperature."""
    exe = _nvidia_smi_path()
    if not exe:
        return []
    kwargs: dict[str, Any] = {"text": True, "stdin": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "timeout": 5}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[dict[str, Any]] = []
    for raw in out.splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 5:
            continue
        try:
            used_gb = round(float(parts[2]) / 1024.0, 1)
            total_gb = round(float(parts[3]) / 1024.0, 1)
            free_gb = round(float(parts[4]) / 1024.0, 1)
            util = int(float(parts[5])) if len(parts) > 5 and parts[5] not in ("", "[N/A]", "N/A") else None
            temp = int(float(parts[6])) if len(parts) > 6 and parts[6] not in ("", "[N/A]", "N/A") else None
            pct = round(100.0 * used_gb / total_gb, 1) if total_gb > 0 else 0.0
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "used_gb": used_gb,
                "vram_gb": total_gb,
                "total_gb": total_gb,
                "free_gb": free_gb,
                "percent": pct,
                "util_pct": util,
                "temp_c": temp,
            })
        except ValueError:
            continue
    return gpus


def folder_size_bytes(folder: Path) -> int:
    total = 0
    if not folder.is_dir():
        return 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                p = Path(root) / name
                if not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                continue
    return total


def disk_free_bytes(folder: Path) -> int:
    try:
        return int(shutil.disk_usage(folder).free)
    except OSError:
        return 0


def detect_diarize_runtime(root: Path | None = None) -> dict[str, Any]:
    """Whether speaker labels have something to run in: the app's own environment or this copy's packages."""
    status = runtime.speaker_runtime_status(root)
    return {"available": status["available"], "source": status["source"], "missing": status["missing"]}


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
    tinyasr_path = paths.find_tinyasr()
    diarize_rt = detect_diarize_runtime(root)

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
        "tinyasr": str(tinyasr_path) if tinyasr_path else "",
        "diarize_runtime": diarize_rt,
        "windows_loopback_ready": detect_windows_loopback_runtime() if sys.platform == "win32" else True,
        "data_dir": str(root or paths.data_dir()),
    }
