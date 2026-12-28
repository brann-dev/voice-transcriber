"""Background downloader & installer for GGUF models, llama-server binaries, and ffmpeg."""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from . import catalog, hardware, paths

USER_AGENT = "VoiceTranscriber/0.1 (+https://github.com/ggml-org/llama.cpp)"
HF_API = "https://huggingface.co/api/models"
HF_RESOLVE = "https://huggingface.co"
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
FFMPEG_WIN_RELEASES_API = "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest"


def _http_json(url: str, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def select_hf_files(spec: catalog.ModelSpec, tree: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str]:
    """Pick the exact files to download from a Hugging Face repo tree response.

    Returns (file_entries, model_filename, mmproj_filename).
    """
    files = [item for item in tree if item.get("type") == "file" and item.get("path")]
    if spec.kind == "diarize":
        keep = [
            f for f in files
            if not f["path"].startswith(".")
            and (
                f["path"].endswith((".json", ".safetensors", ".txt", ".py", ".model", ".yaml"))
                or f["path"] in ("LICENSE", "README.md")
            )
        ]
        if not any(f["path"].endswith(".safetensors") for f in keep):
            raise RuntimeError(f"No .safetensors weights found in {spec.repo_id}.")
        return keep, "", ""

    ggufs = [f for f in files if f["path"].lower().endswith(".gguf")]
    mmprojs = [f for f in ggufs if Path(f["path"]).name.lower().startswith("mmproj")]
    mains = [f for f in ggufs if not Path(f["path"]).name.lower().startswith("mmproj")]
    if not mains:
        raise RuntimeError(f"No GGUF model files found in {spec.repo_id}.")

    def pick(candidates: list[dict[str, Any]], prefs: tuple[str, ...]) -> dict[str, Any]:
        for pref in prefs:
            for item in candidates:
                if pref.lower() in item["path"].lower():
                    return item
        return candidates[0]

    main_prefs = tuple(p for p in (spec.quant_hint, "Q8_0", "Q4_K_M", "F16", "BF16") if p)
    chosen_main = pick(mains, main_prefs)
    chosen = [chosen_main]
    mmproj_path = ""
    if spec.needs_mmproj:
        if not mmprojs:
            raise RuntimeError(f"Expected an mmproj GGUF file in {spec.repo_id}, found none.")
        chosen_mm = pick(mmprojs, (spec.quant_hint, "Q8_0", "F16", "BF16"))
        chosen.append(chosen_mm)
        mmproj_path = chosen_mm["path"]
    return chosen, chosen_main["path"], mmproj_path


def select_llama_release_assets(assets: list[dict[str, Any]], platform_tag: str, backend: str) -> list[dict[str, Any]]:
    """Choose the best ggml-org/llama.cpp release archive(s) for this OS & GPU backend."""
    names = [(a, str(a.get("name", "")).lower()) for a in assets if a.get("browser_download_url")]

    def first_matching(*patterns: str) -> dict[str, Any] | None:
        for pat in patterns:
            for asset, lower in names:
                if pat in lower and (lower.endswith(".zip") or lower.endswith(".tar.gz")):
                    return asset
        return None

    if platform_tag.startswith("windows"):
        arch = "arm64" if "arm64" in platform_tag else "x64"
        if backend == "cuda" and arch == "x64":
            # Prefer CUDA 12.4+ x64 binary + matching cudart runtime archive when shipped separately.
            primary = first_matching("bin-win-cuda-12.4-x64", "bin-win-cuda-13", "bin-win-cuda-12", "bin-win-cuda-")
            if primary:
                picked = [primary]
                pname = str(primary["name"]).lower()
                # Match cudart archive with the same cuda version tag if present.
                for ver in ("13.1", "13.0", "12.8", "12.6", "12.4", "12.2", "12"):
                    if f"cuda-{ver}" in pname:
                        cudart = first_matching(f"cudart-llama-bin-win-cuda-{ver}-x64")
                        if cudart and cudart not in picked:
                            picked.append(cudart)
                        break
                return picked
        if arch == "x64":
            primary = first_matching("bin-win-vulkan-x64", "bin-win-cpu-x64")
        else:
            primary = first_matching("bin-win-cpu-arm64", "bin-win-llvm-arm64")
        if primary:
            return [primary]
    elif platform_tag.startswith("macos"):
        primary = first_matching("bin-macos-arm64") if "arm64" in platform_tag else first_matching("bin-macos-x64")
        if primary:
            return [primary]
    else:
        if backend == "cuda":
            primary = first_matching("bin-ubuntu-cuda-x64", "bin-ubuntu-vulkan-x64", "bin-ubuntu-x64")
        else:
            primary = first_matching("bin-ubuntu-vulkan-x64", "bin-ubuntu-x64")
        if primary:
            return [primary]

    raise RuntimeError(f"Could not find a llama.cpp binary archive for {platform_tag} ({backend}).")


def select_ffmpeg_windows_asset(assets: list[dict[str, Any]]) -> dict[str, Any]:
    for asset in assets:
        name = str(asset.get("name", "")).lower()
        if "win64-gpl" in name and "shared" not in name and name.endswith(".zip"):
            return asset
    for asset in assets:
        name = str(asset.get("name", "")).lower()
        if "win64" in name and name.endswith(".zip"):
            return asset
    raise RuntimeError("Could not find a Windows 64-bit ffmpeg zip in release assets.")


def _safe_extract_archive(archive: Path, dest: Path) -> None:
    """Extract .zip or .tar.gz safely into dest, rejecting any path traversal entries."""
    dest_resolved = dest.resolve()
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                target = (dest / member.filename).resolve()
                if target != dest_resolved and dest_resolved not in target.parents:
                    raise RuntimeError(f"Refusing unsafe zip member: {member.filename}")
                zf.extract(member, dest)
    elif archive.name.lower().endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                target = (dest / member.name).resolve()
                if target != dest_resolved and dest_resolved not in target.parents:
                    raise RuntimeError(f"Refusing unsafe tar member: {member.name}")
                if member.issym():
                    link = Path(member.linkname)
                    if link.is_absolute():
                        raise RuntimeError(f"Refusing absolute symlink in archive: {member.name} -> {member.linkname}")
                    resolved_link = (target.parent / link).resolve()
                    if resolved_link != dest_resolved and dest_resolved not in resolved_link.parents:
                        raise RuntimeError(f"Refusing escaping symlink in archive: {member.name} -> {member.linkname}")
                elif member.islnk():
                    continue
                tf.extract(member, dest)
    else:
        raise RuntimeError(f"Unsupported archive format: {archive.name}")


def download_file(
    url: str,
    dest: Path,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    timeout: float = 60.0,
) -> int:
    """Stream-download a file with resume support (.part) and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as err:
        if err.code == 416 and existing > 0:
            # Range unsatisfiable: start fresh.
            part.unlink(missing_ok=True)
            existing = 0
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            resp = urllib.request.urlopen(req, timeout=timeout)
        else:
            raise

    with resp:
        status = getattr(resp, "status", 200)
        if status == 206:
            mode = "ab"
            content_len = int(resp.headers.get("Content-Length") or 0)
            total = existing + content_len if content_len else 0
            done = existing
        else:
            mode = "wb"
            done = 0
            total = int(resp.headers.get("Content-Length") or 0)

        with open(part, mode) as fh:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Download cancelled.")
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if on_progress:
                    on_progress(done, total)

    os.replace(part, dest)
    return done


class DownloadManager:
    """Coordinates one background download/install job at a time and emits live progress."""

    def __init__(self, root: Path | None = None, on_change: Callable[[], None] | None = None):
        self.root = root
        self._on_change = on_change
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "active": False,
            "target": "",
            "label": "",
            "phase": "idle",       # idle | downloading | extracting | done | error | cancelled
            "file": "",
            "downloaded": 0,
            "total": 0,
            "percent": 0.0,
            "message": "",
            "error": "",
            "updated": 0.0,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def _update(self, **fields: Any) -> None:
        with self._lock:
            self._state.update(fields)
            self._state["updated"] = time.time()
        if self._on_change:
            self._on_change()

    def cancel(self) -> bool:
        with self._lock:
            if not self._state["active"]:
                return False
            self._cancel.set()
            return True

    def start_model(self, model_id: str) -> dict[str, Any]:
        if model_id not in catalog.MODEL_BY_ID:
            raise ValueError(f"Unknown model: {model_id}")
        spec = catalog.MODEL_BY_ID[model_id]
        return self._launch(f"model:{model_id}", spec.name, lambda: self._install_model(spec))

    def start_llama_server(self) -> dict[str, Any]:
        return self._launch("runtime:llama-server", "llama.cpp server", self._install_llama_server)

    def start_ffmpeg(self) -> dict[str, Any]:
        return self._launch("runtime:ffmpeg", "FFmpeg audio toolkit", self._install_ffmpeg)

    def delete_model(self, model_id: str) -> None:
        if model_id not in catalog.MODEL_BY_ID:
            raise ValueError(f"Unknown model: {model_id}")
        with self._lock:
            if self._state["active"] and self._state["target"] == f"model:{model_id}":
                raise RuntimeError("Cancel the active download before removing this model.")
        folder = catalog.model_folder(model_id, self.root)
        if folder.is_dir():
            shutil.rmtree(folder)
        if self._on_change:
            self._on_change()

    def _launch(self, target: str, label: str, work: Callable[[], None]) -> dict[str, Any]:
        with self._lock:
            if self._state["active"]:
                raise RuntimeError(f"Already downloading {self._state['label']}. Wait or cancel it first.")
            self._cancel.clear()
            self._state.update({
                "active": True,
                "target": target,
                "label": label,
                "phase": "downloading",
                "file": "",
                "downloaded": 0,
                "total": 0,
                "percent": 0.0,
                "message": f"Starting {label}…",
                "error": "",
                "updated": time.time(),
            })

        def runner() -> None:
            try:
                work()
                self._update(active=False, phase="done", percent=100.0, message=f"{label} is ready.")
            except InterruptedError:
                self._update(active=False, phase="cancelled", message="Download cancelled.", error="")
            except Exception as err:
                self._update(active=False, phase="error", error=str(err), message=f"Failed: {err}")

        self._thread = threading.Thread(target=runner, daemon=True)
        self._thread.start()
        return self.snapshot()

    def _install_model(self, spec: catalog.ModelSpec) -> None:
        self._update(message=f"Checking files in {spec.repo_id}…")
        tree = _http_json(f"{HF_API}/{spec.repo_id}/tree/main")
        chosen, main_rel, mmproj_rel = select_hf_files(spec, tree)
        dest_dir = catalog.model_folder(spec.id, self.root)
        dest_dir.mkdir(parents=True, exist_ok=True)

        total_bytes = sum(int(item.get("size") or 0) for item in chosen)
        completed_before = 0
        last_emit = 0.0

        for item in chosen:
            rel = item["path"]
            target_file = dest_dir / rel
            quoted = urllib.parse.quote(rel, safe="/")
            url = f"{HF_RESOLVE}/{spec.repo_id}/resolve/main/{quoted}"

            def on_prog(done: int, file_total: int, *, _base: int = completed_before, _rel: str = rel) -> None:
                nonlocal last_emit
                now = time.monotonic()
                if now - last_emit < 0.25:
                    return
                last_emit = now
                overall_done = _base + done
                overall_total = total_bytes or (_base + file_total)
                pct = round(100.0 * overall_done / overall_total, 1) if overall_total else 0.0
                self._update(
                    file=Path(_rel).name,
                    downloaded=overall_done,
                    total=overall_total,
                    percent=min(99.9, pct),
                    message=f"Downloading {Path(_rel).name}…",
                )

            got = download_file(url, target_file, cancel_event=self._cancel, on_progress=on_prog)
            completed_before += int(item.get("size") or got)

        manifest = {
            "id": spec.id,
            "repo_id": spec.repo_id,
            "model_file": main_rel,
            "mmproj_file": mmproj_rel,
            "files": [item["path"] for item in chosen],
            "installed_at": time.time(),
        }
        mpath = catalog.manifest_path(spec.id, self.root)
        tmp = mpath.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, mpath)

    def _install_llama_server(self) -> None:
        hw = hardware.detect_hardware(self.root)
        self._update(message="Checking latest llama.cpp release…")
        release = _http_json(LLAMA_RELEASES_API)
        assets = select_llama_release_assets(release.get("assets") or [], hw["platform_tag"], hw["backend"])

        target_dir = paths.llama_bin_dir(self.root)
        with tempfile.TemporaryDirectory(prefix="vt-llama-") as tmp_str:
            tmp = Path(tmp_str)
            extracted = tmp / "out"
            extracted.mkdir()
            for idx, asset in enumerate(assets, start=1):
                name = str(asset["name"])
                archive = tmp / name
                last_emit = 0.0

                def on_prog(done: int, total: int, *, _name: str = name) -> None:
                    nonlocal last_emit
                    now = time.monotonic()
                    if now - last_emit < 0.25:
                        return
                    last_emit = now
                    pct = round(100.0 * done / total, 1) if total else 0.0
                    self._update(
                        file=_name, downloaded=done, total=total, percent=min(95.0, pct),
                        message=f"Downloading {_name} ({idx}/{len(assets)})…",
                    )

                download_file(asset["browser_download_url"], archive, cancel_event=self._cancel, on_progress=on_prog)
                self._update(phase="extracting", message=f"Extracting {name}…")
                _safe_extract_archive(archive, extracted)

            # Flatten binaries/libraries into bin/llama so llama-server finds its DLLs/SOs beside it.
            for old in list(target_dir.iterdir()):
                if old.is_dir():
                    shutil.rmtree(old)
                else:
                    old.unlink()

            exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
            found_server = False
            for file in extracted.rglob("*"):
                is_lib = file.suffix.lower() in (".dll", ".so", ".dylib") or ".so." in file.name
                if not (file.name == exe_name or is_lib):
                    continue
                dest = target_dir / file.name
                if file.is_symlink():
                    # Preserve SONAME symlinks (e.g. libllama.so.0 -> libllama.so.0.x.y) inside bin/llama/.
                    link_target = os.readlink(file)
                    dest.unlink(missing_ok=True)
                    os.symlink(Path(link_target).name, dest)
                    continue
                if not file.is_file():
                    continue
                shutil.copy2(file, dest)
                if file.name == exe_name:
                    found_server = True
                    if sys.platform != "win32":
                        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            if not found_server:
                raise RuntimeError(f"Downloaded archive did not contain {exe_name}.")

    def _install_ffmpeg(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError(
                "Install ffmpeg with your system package manager "
                "(macOS: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg` or `sudo pacman -S ffmpeg`)."
            )
        self._update(message="Checking latest Windows FFmpeg build…")
        release = _http_json(FFMPEG_WIN_RELEASES_API)
        asset = select_ffmpeg_windows_asset(release.get("assets") or [])
        target_dir = paths.ffmpeg_bin_dir(self.root)
        with tempfile.TemporaryDirectory(prefix="vt-ffmpeg-") as tmp_str:
            tmp = Path(tmp_str)
            archive = tmp / asset["name"]
            last_emit = 0.0

            def on_prog(done: int, total: int) -> None:
                nonlocal last_emit
                now = time.monotonic()
                if now - last_emit < 0.25:
                    return
                last_emit = now
                pct = round(100.0 * done / total, 1) if total else 0.0
                self._update(file=asset["name"], downloaded=done, total=total, percent=min(95.0, pct),
                             message=f"Downloading {asset['name']}…")

            download_file(asset["browser_download_url"], archive, cancel_event=self._cancel, on_progress=on_prog)
            self._update(phase="extracting", message="Extracting ffmpeg.exe…")
            extracted = tmp / "out"
            extracted.mkdir()
            _safe_extract_archive(archive, extracted)
            found = next((p for p in extracted.rglob("ffmpeg.exe") if p.is_file()), None)
            if not found:
                raise RuntimeError("Downloaded archive did not contain ffmpeg.exe.")
            shutil.copy2(found, target_dir / "ffmpeg.exe")
