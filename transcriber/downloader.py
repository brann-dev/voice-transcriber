"""Background downloads and installs: speech models, the llama.cpp engine, FFmpeg and the speaker runtime.

One job runs at a time and the rest wait their turn, so "set everything up" is a list of jobs
and two clicks on two models are simply two jobs. Every download is resumed after a dropped
connection, checked for size and (where the source publishes one) for its SHA-256, and only
then moved into place: a file that is there is a whole file. Archives wait in <data>/downloads
until what is in them is installed, so that a cancel or a restart of the app costs nothing.

The first line of an error is for the person at the screen; what a helper needs follows "Details:".
"""
from __future__ import annotations

import collections
import errno
import functools
import gzip
import hashlib
import http.client
import json
import lzma
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable

from . import __version__, catalog, engine, hardware, paths, runtime, tinyasr

USER_AGENT = f"VoiceTranscriber/{__version__}"
HF_API = "https://huggingface.co/api/models"
HF_RESOLVE = "https://huggingface.co"
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
FFMPEG_RELEASES_API = "https://api.github.com/repos/FFmpeg-Builds/FFmpeg-Builds/releases/latest"
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
RETRY_WAITS = (2.0, 5.0, 10.0, 20.0)     # seconds between tries that bring nothing new
# On Windows a virus scanner opens every new file for a moment, and nobody can move it meanwhile.
PATIENCE = 10.0 if sys.platform == "win32" else 0.0
STALE_AFTER = 24 * 3600.0                # an installer's working folder this old belongs to nobody
KEEP_ARCHIVES = 30 * 24 * 3600.0
# Where the systems keep the certificates they trust. A copy of the app that was built on Ubuntu
# looks where Ubuntu has them, and finds none on other systems.
CA_FILES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem",
            "/etc/ssl/cert.pem")

Job = tuple[str, str, Callable[[], None]]   # target, what to call it on the screen, the work


class IncompleteDownload(RuntimeError):
    """The connection ended before the file did. What arrived is kept, and the next try goes on from there."""


class DamagedDownload(IncompleteDownload):
    """All of it arrived and it is not the file that was asked for: it is thrown away and fetched anew."""


def _certificate_problem(err: BaseException | None) -> ssl.SSLCertVerificationError | None:
    """The refused certificate behind an error, if that is what it was: urllib wraps it."""
    for _ in range(8):
        if err is None or isinstance(err, ssl.SSLCertVerificationError):
            return err
        reason = getattr(err, "reason", None)
        err = reason if isinstance(reason, BaseException) else (err.__cause__ or err.__context__)
    return None


def _friendly_network_error(url: str, err: Exception) -> RuntimeError:
    host = urllib.parse.urlsplit(url).hostname or "the download server"
    refused = _certificate_problem(err)
    if refused is not None:
        return RuntimeError(
            f"This computer could not make sure that {host} is the real one, so nothing was downloaded from it. Check that "
            "the date and time of this computer are right. A company network or an antivirus program that looks into "
            f"secure connections can cause this too: then try another network. Then press Try again.\n\nDetails:\n{refused}")
    if isinstance(err, urllib.error.HTTPError):
        if err.code in (403, 429) and "github" in host:
            return RuntimeError("GitHub is limiting downloads from your network right now. Wait a few minutes and try again.")
        if err.code in (401, 403):
            return RuntimeError(f"{host} refused the download (error {err.code}).")
        if err.code == 404:
            return RuntimeError(f"The file is no longer at {host} (error 404). The app may need an update.")
        return RuntimeError(f"{host} answered with error {err.code}. Try again in a little while.")
    return RuntimeError(f"Could not reach {host}. Check your internet connection and try again.\n\nDetails:\n{err}")


@functools.lru_cache(maxsize=1)
def _https_context() -> ssl.SSLContext:
    """How the app decides whom to trust, for every secure connection it makes.

    Windows and macOS are asked themselves (truststore). Python alone sees only the certificates that
    a Windows has collected so far: a new one fetches most of them when a program of its own first
    needs them, and until then every download would fail.
    """
    if sys.platform in ("win32", "darwin"):
        try:
            import truststore  # type: ignore[import-not-found]

            context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.set_alpn_protocols(["http/1.1"])
            return context
        except Exception:       # not installed, or a system too old for it: Python's own way, as before
            pass
    context = ssl.create_default_context()
    context.set_alpn_protocols(["http/1.1"])
    if sys.platform != "win32":
        for candidate in (os.environ.get("SSL_CERT_FILE", ""), *CA_FILES):
            if candidate and os.path.isfile(candidate):
                try:
                    context.load_verify_locations(cafile=candidate)
                    break
                except (OSError, ssl.SSLError):
                    continue
    return context


def _open(url: str, headers: dict[str, str] | None = None, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    # Put together for each request: a proxy that the system was given meanwhile counts at once.
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=_https_context()))
    return opener.open(req, timeout=timeout)


def _http_json(url: str, timeout: float = 30.0) -> Any:
    try:
        with _open(url, {"Accept": "application/json"}, timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as err:
        raise _friendly_network_error(url, err) from err


def _http_text(url: str, timeout: float = 30.0, limit: int = 4096) -> str:
    try:
        with _open(url, None, timeout) as resp:
            return resp.read(limit).decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
        raise _friendly_network_error(url, err) from err


def _sha256_of(asset: dict[str, Any]) -> str:
    """The SHA-256 a source publishes for a file: GitHub's `digest`, Hugging Face's `lfs.oid`."""
    digest = str(asset.get("digest") or "")
    if digest.startswith("sha256:"):
        return digest[7:].lower()
    oid = str((asset.get("lfs") or {}).get("oid") or "")
    return oid.lower() if re.fullmatch(r"[0-9a-fA-F]{64}", oid) else ""


def _model_files_missing(details: str) -> RuntimeError:
    return RuntimeError(f"The files of this model are not where they were. The app may need an update.\n\nDetails:\n{details}")


def select_hf_files(spec: catalog.ModelSpec, tree: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str]:
    """Pick the exact files to download from a Hugging Face repo tree response.

    Returns (file_entries, model_filename, mmproj_filename).
    """
    files = [item for item in tree if item.get("type") == "file" and item.get("path")]
    if spec.kind == "diarize":
        keep = [
            f for f in files
            if not f["path"].startswith(".") and "/" not in f["path"]
            and (f["path"].endswith((".json", ".safetensors")) or f["path"] == "LICENSE")
        ]
        if not any(f["path"].endswith(".safetensors") for f in keep):
            raise _model_files_missing(f"No .safetensors weights found in {spec.repo_id}.")
        # The big file last: when it is there, all of them are.
        return sorted(keep, key=lambda item: int(item.get("size") or 0)), "", ""

    ggufs = [f for f in files if f["path"].lower().endswith(".gguf")]
    mmprojs = [f for f in ggufs if Path(f["path"]).name.lower().startswith("mmproj")]
    mains = [f for f in ggufs if not catalog.is_side_file(Path(f["path"]).name)]
    if not mains:
        raise _model_files_missing(f"No GGUF model files found in {spec.repo_id}.")

    def pick(candidates: list[dict[str, Any]], prefs: tuple[str, ...]) -> dict[str, Any]:
        for pref in prefs:
            for item in candidates:
                if pref.lower() in item["path"].lower():
                    return item
        # Nothing asked for is there: the smallest is the one a modest computer can still load.
        return min(candidates, key=lambda item: int(item.get("size") or 0))

    # After the size the catalog names, the nearest in size and never a bigger one by surprise:
    # for a 4-bit model, Q8_0 (twice the download) comes after every other 4-bit build.
    if spec.quant_hint.upper().startswith("Q4"):
        fallbacks: tuple[str, ...] = ("Q4_K_M", "Q4_0", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0")
    else:
        fallbacks = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "F16", "BF16")
    chosen_main = pick(mains, tuple(p for p in (spec.quant_hint, *fallbacks) if p))
    chosen = [chosen_main]
    mmproj_path = ""
    if spec.needs_mmproj:
        if not mmprojs:
            raise _model_files_missing(f"Expected an mmproj GGUF file in {spec.repo_id}, found none.")
        chosen_mm = pick(mmprojs, tuple(p for p in (spec.quant_hint, "Q8_0", "F16", "BF16") if p))
        chosen.append(chosen_mm)
        mmproj_path = chosen_mm["path"]
    return chosen, chosen_main["path"], mmproj_path


def _has_programs(assets: list[dict[str, Any]] | None) -> bool:
    return any("-bin-" in str(a.get("name", "")) and str(a.get("name", "")).endswith((".zip", ".tar.gz"))
               for a in assets or [])


def resolve_llama_release(
    fetch_json: Callable[[str], Any] = _http_json,
    fetch_text: Callable[[str], str] = _http_text,
) -> dict[str, Any]:
    """The llama.cpp release whose files are programs to run.

    llama.cpp's "latest" release is a version's announcement (v1.2.0) and carries one file,
    nightly-tag.txt, which names the build (b13368) that has that version's programs.
    """
    latest = fetch_json(f"{LLAMA_RELEASES_API}/latest")
    if _has_programs(latest.get("assets")):
        return latest
    pointer = next((a for a in latest.get("assets") or [] if a.get("name") == "nightly-tag.txt"), None)
    if pointer and pointer.get("browser_download_url"):
        tag = fetch_text(pointer["browser_download_url"]).strip()
        if re.fullmatch(r"[\w.-]{1,40}", tag):
            release = fetch_json(f"{LLAMA_RELEASES_API}/tags/{tag}")
            if _has_programs(release.get("assets")):
                return release
    # No pointer: the newest build that has finished uploading (one still uploading has few files).
    for release in fetch_json(f"{LLAMA_RELEASES_API}?per_page=30"):
        if _has_programs(release.get("assets")) and len(release.get("assets") or []) >= 20:
            return release
    raise RuntimeError("The engine could not be found for download right now. Try again later.\n\nDetails:\n"
                       "No llama.cpp release with programs among the newest ones.")


def _no_engine_for(platform_tag: str) -> RuntimeError:
    return RuntimeError("There is no engine for this kind of computer yet, so the app cannot write down speech on it."
                        f"\n\nDetails:\nNo llama.cpp build for {platform_tag}.")


def llama_asset_candidates(assets: list[dict[str, Any]], platform_tag: str, backend: str) -> list[list[dict[str, Any]]]:
    """The builds of the engine worth trying on this computer, best first; each is one or two archives."""
    usable = [(a, str(a.get("name", "")).lower()) for a in assets if a.get("browser_download_url")]

    def find(pattern: str, prefix: str = "llama-") -> dict[str, Any] | None:
        for asset, lower in usable:
            if lower.startswith(prefix) and pattern in lower and lower.endswith((".zip", ".tar.gz")):
                return asset
        return None

    groups: list[list[dict[str, Any]]] = []

    def add(*patterns: str) -> None:
        for pattern in patterns:
            found = find(pattern)
            if found and [found] not in groups:
                groups.append([found])

    arch = "arm64" if platform_tag.endswith("arm64") else "x64"
    if platform_tag.startswith("windows"):
        if backend == "cuda" and arch == "x64":
            # The program and NVIDIA's libraries come as two archives ("cudart-..."). CUDA 12 first:
            # it still runs on the graphics cards and drivers that CUDA 13 has dropped.
            versions: list[tuple[int, int, str]] = []
            for _asset, lower in usable:
                match = re.search(r"^llama-.*-bin-win-cuda-(\d+)\.(\d+)-x64\.zip$", lower)
                if match:
                    versions.append((int(match.group(1)), int(match.group(2)), f"{match.group(1)}.{match.group(2)}"))
            for _major, _minor, version in sorted(versions, key=lambda v: (v[0] != 12, v[0], -v[1])):
                program = find(f"-bin-win-cuda-{version}-x64.")
                libraries = find(f"-bin-win-cuda-{version}-x64.", prefix="cudart-")
                if program:
                    groups.append([program] + ([libraries] if libraries else []))
        if arch == "x64":
            add("-bin-win-vulkan-x64.", "-bin-win-cpu-x64.")
        else:
            add("-bin-win-cpu-arm64.", "-bin-win-vulkan-arm64.")
    elif platform_tag.startswith("macos"):
        add(f"-bin-macos-{arch}.")
    else:
        add(f"-bin-ubuntu-vulkan-{arch}.", f"-bin-ubuntu-{arch}.")
    return groups


def select_llama_release_assets(assets: list[dict[str, Any]], platform_tag: str, backend: str) -> list[dict[str, Any]]:
    """The first choice of llama_asset_candidates()."""
    groups = llama_asset_candidates(assets, platform_tag, backend)
    if not groups:
        raise _no_engine_for(platform_tag)
    return groups[0]


def select_ffmpeg_asset(assets: list[dict[str, Any]], platform_tag: str) -> dict[str, Any]:
    """The static FFmpeg build for this computer: the newest release branch, else the daily build."""
    build = {"windows-x64": "win64", "windows-arm64": "winarm64", "linux-x64": "linux64", "linux-arm64": "linuxarm64"}.get(platform_tag)
    if not build:
        raise RuntimeError("There is no ready-made FFmpeg for this kind of computer.")
    ext = ".zip" if build.startswith("win") else ".tar.xz"
    released: list[tuple[tuple[int, int], dict[str, Any]]] = []
    daily = None
    for asset in assets:
        name = str(asset.get("name", "")).lower()
        if not asset.get("browser_download_url"):
            continue
        match = re.fullmatch(rf"ffmpeg-n(\d+)\.(\d+)-latest-{build}-gpl-\d+\.\d+{re.escape(ext)}", name)
        if match:
            released.append(((int(match.group(1)), int(match.group(2))), asset))
        elif name == f"ffmpeg-master-latest-{build}-gpl{ext}":
            daily = asset
    if released:
        return max(released, key=lambda pair: pair[0])[1]
    if daily:
        return daily
    raise RuntimeError("Could not find an FFmpeg build to download. Try again later.")


def _replace(src: Path, dest: Path, patience: float | None = None) -> None:
    """os.replace(), for a file or a folder, with patience for a virus scanner that is still looking at it."""
    deadline = time.monotonic() + (PATIENCE if patience is None else patience)
    while True:
        if src.is_dir() and dest.is_dir():
            # An empty folder in the way is no reason to fail: paths.py makes the folders it is asked for.
            try:
                os.rmdir(dest)
            except OSError:
                pass
        try:
            os.replace(src, dest)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def _rmtree(path: Path, patience: float | None = None) -> None:
    """Remove a folder, read-only files included (Windows refuses those until they are made writable)."""
    if path.is_symlink():
        path.unlink()
        return
    if not path.exists():
        return
    deadline = time.monotonic() + (PATIENCE if patience is None else patience)

    def retry(func: Any, target: Any, problem: Any) -> None:
        err = problem[1] if isinstance(problem, tuple) else problem     # before Python 3.12 it is exc_info
        if isinstance(err, FileNotFoundError):
            return                      # somebody else was quicker
        if func not in (os.unlink, os.remove, os.rmdir):
            raise err                   # a folder that cannot be read: nothing to try again with
        while True:
            try:
                if not os.path.islink(target):      # chmod would reach through to what the link points at
                    os.chmod(target, stat.S_IRWXU)
                func(target)
                return
            except FileNotFoundError:
                return
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


def _rmtree_quietly(path: Path) -> None:
    """For what is only in the way: a file that somebody holds is left for the next time."""
    try:
        _rmtree(path, patience=min(PATIENCE, 2.0))
    except OSError:
        pass


def downloads_dir(root: Path | None = None) -> Path:
    """Where archives arrive and wait until they are installed."""
    path = (root or paths.data_dir()) / "downloads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def clear_leftovers(root: Path | None = None, min_age: float = 0.0) -> None:
    """Remove what an install that was killed half way left behind. Never while one is running:
    min_age spares the working folder of another copy of the app.
    """
    base = root or paths.data_dir()
    now = time.time()

    def old_enough(path: Path, age: float) -> bool:
        if age <= 0:
            return True             # no comparing of clocks: a file's time can be a moment ahead of the system's
        try:
            return now - path.stat().st_mtime >= age
        except OSError:
            return False

    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    engine_dir = base / "bin" / "llama"
    for before in sorted((base / "bin").glob("llama.old*"), reverse=True):
        # Killed between moving the old engine away and putting the new one there: the old one still works.
        if (before / exe).is_file() and not (engine_dir / exe).is_file() and old_enough(before, min_age):
            try:
                _replace(before, engine_dir)
            except OSError:
                return
    for folder, prefixes in ((base / "bin", ("llama-new-", "ffmpeg-new-", "llama.old")), (base / "runtime", ("uv-new-",))):
        for path in (list(folder.iterdir()) if folder.is_dir() else []):
            if path.name.startswith(prefixes) and old_enough(path, min_age):
                _rmtree_quietly(path)
    waiting = base / "downloads"
    for path in (list(waiting.iterdir()) if waiting.is_dir() else []):
        if path.is_file() and old_enough(path, KEEP_ARCHIVES):
            path.unlink(missing_ok=True)


def _unsafe_archive(details: str) -> RuntimeError:
    return RuntimeError(f"The download looks unsafe, so it was not opened.\n\nDetails:\n{details}")


ARCHIVE_ERRORS = (zipfile.BadZipFile, tarfile.TarError, zlib.error, lzma.LZMAError, EOFError)


def _damaged_archive(archive: Path, err: Exception) -> RuntimeError:
    """An archive that cannot be opened is of no use for a second try either."""
    archive.unlink(missing_ok=True)
    return RuntimeError(f"The download arrived damaged. Press Try again to fetch it once more.\n\nDetails:\n{archive.name}: {err}")


def _safe_extract_archive(archive: Path, dest: Path) -> None:
    """Extract .zip, .tar.gz or .tar.xz safely into dest, rejecting any path traversal entries."""
    dest_resolved = dest.resolve()
    lower = archive.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                target = (dest / member.filename).resolve()
                if target != dest_resolved and dest_resolved not in target.parents:
                    raise _unsafe_archive(f"Refusing unsafe zip member: {member.filename}")
                zf.extract(member, dest)
    elif lower.endswith((".tar.gz", ".tgz", ".tar.xz")):
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                target = (dest / member.name).resolve()
                if target != dest_resolved and dest_resolved not in target.parents:
                    raise _unsafe_archive(f"Refusing unsafe tar member: {member.name}")
                if member.issym():
                    link = Path(member.linkname)
                    if link.is_absolute():
                        raise _unsafe_archive(f"Refusing absolute symlink in archive: {member.name} -> {member.linkname}")
                    resolved_link = (target.parent / link).resolve()
                    if resolved_link != dest_resolved and dest_resolved not in resolved_link.parents:
                        raise _unsafe_archive(f"Refusing escaping symlink in archive: {member.name} -> {member.linkname}")
                elif member.islnk():
                    continue
                elif not (member.isfile() or member.isdir()):
                    continue            # devices and pipes have no business in a download
                if hasattr(tarfile, "data_filter"):
                    try:
                        tf.extract(member, dest, filter="data")
                    except tarfile.TarError as err:
                        raise _unsafe_archive(f"Refusing unsafe tar member: {member.name} ({err})") from err
                else:
                    tf.extract(member, dest)
    else:
        raise _unsafe_archive(f"Unsupported archive format: {archive.name}")


def _extract_one(archive: Path, basename: str, dest: Path) -> None:
    """Copy the one program named basename out of an archive, wherever it sits inside."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".new")
    found = False
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if not info.is_dir() and Path(info.filename).name == basename:
                    with zf.open(info) as src, open(tmp, "wb") as out:
                        shutil.copyfileobj(src, out, 1024 * 1024)
                    found = True
                    break
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf:
                if member.isfile() and Path(member.name).name == basename:
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, open(tmp, "wb") as out:
                            shutil.copyfileobj(src, out, 1024 * 1024)
                        found = True
                        break
    if not found:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"The download does not hold what it should. Try again later.\n\nDetails:\nNo {basename} in {archive.name}.")
    if sys.platform != "win32":
        tmp.chmod(tmp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    _replace(tmp, dest)


def file_sha256(path: Path, cancel_event: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Download cancelled.")
            block = fh.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _download_once(
    url: str,
    part: Path,
    *,
    cancel_event: threading.Event | None,
    on_progress: Callable[[int, int], None] | None,
    timeout: float,
    expected_size: int,
) -> int:
    """One try: go on from what the .part file holds. Returns the bytes it holds afterwards."""
    existing = part.stat().st_size if part.is_file() else 0
    if expected_size and existing > expected_size:
        part.unlink()                   # not this file's beginning
        existing = 0
    if expected_size and existing == expected_size:
        return existing

    try:
        resp = _open(url, {"Range": f"bytes={existing}-"} if existing else None, timeout)
    except urllib.error.HTTPError as err:
        if err.code == 416 and existing > 0:
            part.unlink(missing_ok=True)    # the server has nothing from there on: begin again
            existing = 0
            resp = _open(url, None, timeout)
        else:
            raise

    with resp:
        if getattr(resp, "status", 200) == 206:
            mode, done = "ab", existing
        else:
            mode, done = "wb", 0            # the server sent the whole file again
        length = int(resp.headers.get("Content-Length") or 0)
        total = expected_size or (done + length if length else 0)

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

    # http.client hands back a short read without a word when the connection drops.
    if total and done < total:
        raise IncompleteDownload(f"The connection dropped after {done} of {total} bytes.")
    if total and done > total:
        raise DamagedDownload("The server sent more than the file holds.")
    return done


def download_file(
    url: str,
    dest: Path,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    timeout: float = 60.0,
    expected_size: int = 0,
    expected_sha256: str = "",
    retry_waits: tuple[float, ...] | None = None,
) -> int:
    """Download url to dest: resumed after a dropped connection, checked, then moved into place.

    A dest that is already there with the right size (and SHA-256, when one is known) is kept. Only
    tries that bring nothing new are counted, and it gives up after one more of them in a row than
    there are waits: a slow line that drops every few minutes still gets there.
    """
    waits = RETRY_WAITS if retry_waits is None else retry_waits
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    expected_sha256 = expected_sha256.lower()

    def say(text: str) -> None:
        if on_status:
            on_status(text)

    if dest.is_file() and expected_size and dest.stat().st_size == expected_size:
        if expected_sha256:
            say("Checking the download…")
        if not expected_sha256 or file_sha256(dest, cancel_event) == expected_sha256:
            if on_progress:
                on_progress(expected_size, expected_size)
            return expected_size
        dest.unlink()                   # a damaged copy: fetch it again

    fruitless = damaged = 0
    most = part.stat().st_size if part.is_file() else 0
    while True:
        try:
            done = _download_once(url, part, cancel_event=cancel_event, on_progress=on_progress,
                                  timeout=timeout, expected_size=expected_size)
            if expected_sha256:
                say("Checking the download…")
                if file_sha256(part, cancel_event) != expected_sha256:
                    raise DamagedDownload("The SHA-256 is not the one that was published.")
        except InterruptedError:        # Cancel was pressed
            raise
        except urllib.error.HTTPError as err:
            if err.code not in (408, 425, 429, 500, 502, 503, 504):
                raise _friendly_network_error(url, err) from err
            problem: Exception = err
        except DamagedDownload as err:
            # Once is normal: the beginning was from an older version of the file, kept from an earlier try.
            part.unlink(missing_ok=True)
            damaged, most, problem = damaged + 1, 0, err
            if damaged > 1:
                raise RuntimeError("The download arrived damaged twice. Wait a few minutes, then press Try again."
                                   f"\n\nDetails:\n{dest.name}: {err}") from err
        except (IncompleteDownload, http.client.HTTPException, OSError) as err:
            if isinstance(err, OSError) and err.errno in (errno.ENOSPC, errno.EACCES, errno.EPERM, errno.EROFS):
                raise                   # the disk, not the connection: trying again changes nothing
            if _certificate_problem(err) is not None:
                raise _friendly_network_error(url, err) from err
            problem = err
        else:
            _replace(part, dest)
            return done

        have = part.stat().st_size if part.is_file() else 0
        if have > most:
            most, fruitless = have, 0
        else:
            fruitless += 1
        if fruitless > len(waits):
            if isinstance(problem, urllib.error.HTTPError):
                raise _friendly_network_error(url, problem) from problem
            raise RuntimeError(
                "The download kept getting interrupted. Check your internet connection and press Try again: it carries on "
                f"from where it stopped.\n\nDetails:\n{dest.name}: {problem}") from problem
        pause = waits[max(0, fruitless - 1)] if waits else 0.0
        say("Connection interrupted, trying again…")
        waited = 0.0
        while waited < pause:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Download cancelled.")
            time.sleep(0.2)
            waited += 0.2


def _run_program(binary: Path, flag: str, timeout: float) -> subprocess.CompletedProcess[str]:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL, "capture_output": True, "text": True, "errors": "replace", "timeout": timeout,
        "cwd": str(binary.parent), "env": paths.library_env(binary),
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
        try:
            import ctypes
            # no "a DLL was not found" window for a build that does not fit: its exit code says it
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass
    return subprocess.run([str(binary), flag], **kwargs)


def check_program_starts(binary: Path, flag: str = "--version", timeout: float = 90.0) -> None:
    """Run a downloaded program once, so that one this computer cannot start is found now and not mid-meeting."""
    try:
        done = _run_program(binary, flag, timeout)
    except (OSError, subprocess.SubprocessError) as err:
        raise engine.DoesNotStart(str(err)) from err
    if done.returncode != 0:
        tail = " ".join(((done.stderr or "") + (done.stdout or "")).split())[-300:]
        raise engine.DoesNotStart(f"exit code {done.returncode}" + (f": {tail}" if tail else ""), done.returncode)


def engine_finds_nvidia(binary: Path, timeout: float = 90.0) -> bool:
    """Whether a build for NVIDIA cards can use the card of this computer.

    The part for the card is a library that the engine leaves out without a word when it does not fit
    the driver: the engine then starts, and does everything on the processor. "No" is only what the
    engine says itself (or a crash as it looks); an answer that cannot be read counts as yes.
    """
    try:
        done = _run_program(binary, "--list-devices", timeout)
    except (OSError, subprocess.SubprocessError):
        return True
    code = engine.unsigned_code(done.returncode) or 0
    if code >= 0xC0000000:
        return False
    if code != 0 or "Available devices" not in (done.stdout or ""):
        return True
    return re.search(r"^\s*CUDA\d+:", done.stdout, re.M) is not None


class DownloadManager:
    """Runs the download and install jobs one after another and reports how far the current one is."""

    def __init__(
        self,
        root: Path | None = None,
        on_change: Callable[[], None] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.root = root
        self._on_change = on_change         # something was installed, failed or queued: the page asks again
        self._on_progress = on_progress     # only the figures moved: they are handed over as they are
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._queue: collections.deque[Job] = collections.deque()
        self._last_tick = 0.0
        self._microsoft_part_added = False      # its installer has run to a good end since the app was started
        self._restart_needed = False            # and said that Windows finishes the rest at its next start
        try:
            clear_leftovers(root, STALE_AFTER)
        except OSError:
            pass
        self._state: dict[str, Any] = {
            "active": False,
            "target": "",
            "label": "",
            "phase": "idle",       # idle | downloading | extracting | installing | done | error | cancelled
            "file": "",
            "downloaded": 0,
            "total": 0,
            "percent": 0.0,
            "indeterminate": False,
            "message": "",
            "error": "",
            "queue": [],           # what waits after the current job: [{target, label}]
            "batch_done": 0,       # jobs finished since the queue was last empty
            "batch_total": 0,      # jobs in this run: finished, current and waiting
            "updated": 0.0,
        }

    # ---- state ---------------------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {**self._state, "queue": [dict(item) for item in self._state["queue"]]}

    def _update(self, **fields: Any) -> None:
        """The figures of the running job moved."""
        with self._lock:
            self._state.update(fields)
            self._state["updated"] = time.time()
            snap = {**self._state, "queue": [dict(item) for item in self._state["queue"]]}
        if self._on_progress:
            self._on_progress(snap)
        elif self._on_change:
            self._on_change()

    def _changed(self) -> None:
        if self._on_change:
            self._on_change()

    def _tick(self, **fields: Any) -> None:
        """Byte counts, at most four times a second."""
        now = time.monotonic()
        if now - self._last_tick >= 0.25:
            self._last_tick = now
            self._update(**fields)

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise InterruptedError("Download cancelled.")

    def cancel(self) -> bool:
        with self._lock:
            if not self._state["active"]:
                return False
            self._cancel.set()
            return True

    def busy_with(self, target: str) -> bool:
        with self._lock:
            return (self._state["active"] and self._state["target"] == target) or any(
                job[0] == target for job in self._queue)

    # ---- what can be asked for -----------------------------------------------------------------

    def start_model(self, model_id: str) -> dict[str, Any]:
        if model_id not in catalog.MODEL_BY_ID:
            raise ValueError(f"Unknown model: {model_id}")
        if catalog.MODEL_BY_ID[model_id].family == "tinyasr" and not paths.find_tinyasr():
            raise RuntimeError(tinyasr.NOT_IN_THIS_COPY)       # nothing here could read the pack
        return self._enqueue(self._model_jobs(catalog.MODEL_BY_ID[model_id]))

    def start_llama_server(self) -> dict[str, Any]:
        return self._enqueue(self._jobs_for("runtime:llama-server"))

    def start_ffmpeg(self) -> dict[str, Any]:
        return self._enqueue(self._jobs_for("runtime:ffmpeg"))

    def start_quick_setup(self, include: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
        """Everything this computer still lacks for recording, plus the optional parts named."""
        plan = catalog.quick_setup_plan(hardware.detect_hardware(self.root), self.root)
        chosen = plan["items"] + [extra for extra in plan["optional"] if extra["target"] in include]
        targets = [item["target"] for item in chosen if not item["done"]]
        # A computer set up with TinyASR has no engine in its plan. What is added to it now may need one.
        wants_engine = any(target.startswith("model:") and catalog.needs_engine(catalog.MODEL_BY_ID[target[6:]])
                           for target in targets)
        if wants_engine and "runtime:llama-server" not in targets and not paths.find_llama_server(self.root):
            targets.insert(0, "runtime:llama-server")
        jobs: list[Job] = []
        for target in targets:
            jobs += self._jobs_for(target)
        if not jobs:
            return self.snapshot()
        return self._enqueue(jobs)

    def delete_model(self, model_id: str) -> None:
        if model_id not in catalog.MODEL_BY_ID:
            raise ValueError(f"Unknown model: {model_id}")
        spec = catalog.MODEL_BY_ID[model_id]
        if self.busy_with(f"model:{model_id}") or (spec.kind == "diarize" and self.busy_with("runtime:speaker")):
            raise RuntimeError("Cancel the download before removing this.")
        folder = catalog.model_folder(model_id, self.root)
        try:
            if folder.is_dir():
                _rmtree(folder, patience=min(PATIENCE, 3.0))
            if spec.kind == "diarize":
                _rmtree(paths.runtime_dir(self.root), patience=min(PATIENCE, 3.0))  # the software that only it uses
        except OSError as err:
            raise RuntimeError("Not everything could be removed: another program is using some of the files. "
                               f"Wait a moment and try again.\n\nDetails:\n{err}") from err
        self._changed()

    def _jobs_for(self, target: str) -> list[Job]:
        if target == "runtime:llama-server":
            return [(target, "Private AI engine", self._install_llama_server)]
        if target == "runtime:ffmpeg":
            return [(target, "Audio & video file support", self._install_ffmpeg)]
        if target.startswith("model:") and target[6:] in catalog.MODEL_BY_ID:
            return self._model_jobs(catalog.MODEL_BY_ID[target[6:]])
        raise ValueError(f"Unknown download: {target}")

    def _model_jobs(self, spec: catalog.ModelSpec) -> list[Job]:
        jobs: list[Job] = []
        if spec.kind == "diarize" and not runtime.speaker_runtime_status(self.root)["available"]:
            jobs.append(("runtime:speaker", "Voice-recognition software", self._install_speaker_runtime))
        jobs.append((f"model:{spec.id}", spec.name.split(" (")[0], lambda: self._install_model(spec)))
        return jobs

    # ---- the queue -----------------------------------------------------------------------------

    def _queue_view(self) -> list[dict[str, str]]:
        return [{"target": job[0], "label": job[1]} for job in self._queue]

    def _enqueue(self, jobs: list[Job]) -> dict[str, Any]:
        with self._lock:
            taken = {job[0] for job in self._queue}
            if self._state["active"]:
                taken.add(self._state["target"])
            fresh: list[Job] = []
            for job in jobs:
                if job[0] not in taken:
                    taken.add(job[0])
                    fresh.append(job)
            if fresh and not self._state["active"]:
                self._cancel.clear()
                self._queue.extend(fresh)
                self._state.update({
                    "active": True, "target": fresh[0][0], "label": fresh[0][1], "phase": "downloading",
                    "file": "", "downloaded": 0, "total": 0, "percent": 0.0, "indeterminate": True,
                    "message": f"Starting {fresh[0][1]}…", "error": "",
                    "queue": self._queue_view()[1:], "batch_done": 0, "batch_total": len(fresh),
                    "updated": time.time(),
                })
                self._thread = threading.Thread(target=self._run_queue, daemon=True)
                self._thread.start()
            elif fresh:
                self._queue.extend(fresh)
                self._state["queue"] = self._queue_view()
                self._state["batch_total"] += len(fresh)
        self._changed()
        return self.snapshot()

    def _run_queue(self) -> None:
        label = ""
        while True:
            with self._lock:
                if not self._queue:
                    several = self._state["batch_done"] > 1
                    self._state.update({
                        "active": False, "phase": "done", "percent": 100.0, "indeterminate": False, "file": "",
                        "queue": [], "message": "Everything is ready." if several else f"{label} is ready.",
                        "updated": time.time(),
                    })
                    break
                target, label, work = self._queue.popleft()
                self._state.update({
                    "target": target, "label": label, "phase": "downloading", "file": "", "downloaded": 0,
                    "total": 0, "percent": 0.0, "indeterminate": True, "message": f"Starting {label}…",
                    "error": "", "queue": self._queue_view(), "updated": time.time(),
                })
            self._changed()
            try:
                work()
            except InterruptedError:
                self._stop_queue("cancelled", "Cancelled.", "")
                return
            except Exception as err:    # one job's failure ends the run: the rest may depend on it
                self._stop_queue("error", f"{label} could not be installed.", self._why(err))
                return
            with self._lock:
                self._state["batch_done"] += 1
            self._changed()             # the catalog has one more thing installed
        self._changed()

    @staticmethod
    def _why(err: Exception) -> str:
        """An error in words for the screen. RuntimeError is what this module raises, in such words already."""
        if isinstance(err, OSError) and err.errno == errno.ENOSPC:
            return "The disk is full. Free up some space and try again."
        if isinstance(err, PermissionError):
            return ("A file could not be written or moved: another program, often a virus scanner, may be holding it. "
                    f"Wait a moment, then press Try again.\n\nDetails:\n{err}")
        if type(err) is RuntimeError or isinstance(err, engine.DoesNotStart):
            return str(err)
        return f"Something unexpected went wrong. Press Try again.\n\nDetails:\n{type(err).__name__}: {err}"

    def _stop_queue(self, phase: str, message: str, error: str) -> None:
        with self._lock:
            self._queue.clear()
            self._state.update({
                "active": False, "phase": phase, "message": message, "error": error, "indeterminate": False,
                "queue": [], "updated": time.time(),
            })
        self._changed()

    # ---- the jobs ------------------------------------------------------------------------------

    def _fetch(self, url: str, dest: Path, name: str, *, size: int = 0, sha256: str = "",
               base: int = 0, overall: int = 0, ceiling: float = 99.9) -> int:
        """Download one file of the running job, with its progress on the screen."""

        def on_progress(done: int, file_total: int) -> None:
            total = overall or (base + file_total)
            pct = round(100.0 * (base + done) / total, 1) if total else 0.0
            self._tick(phase="downloading", file=name, downloaded=base + done, total=total,
                       percent=min(ceiling, pct), indeterminate=not total, message=f"Downloading {name}…")

        return download_file(
            url, dest, cancel_event=self._cancel, on_progress=on_progress,
            on_status=lambda text: self._update(message=text),
            expected_size=size, expected_sha256=sha256,
        )

    def _install_tinyasr_pack(self, spec: catalog.ModelSpec) -> None:
        """A TinyASR language pack: its model and the voice detector, both published gzipped."""
        label = spec.name.split(" (")[0]
        self._update(message=f"Looking up {label}…", indeterminate=True)
        tree = _http_json(f"{HF_API}/{spec.repo_id}/tree/{spec.revision}/models")
        if not isinstance(tree, list):
            raise RuntimeError(f"The list of files to download could not be read. Try again later.\n\nDetails:\n{spec.repo_id}")
        listed = {Path(str(item.get("path", ""))).name: item for item in tree if item.get("type") == "file"}
        # What is unpacked last is what catalog.installed_files asks for last: the model.
        wanted = [(f"{catalog.TINYASR_VAD}.gz", catalog.TINYASR_VAD),
                  (f"{catalog.tinyasr_pack(spec)}.tzf.gz", f"{catalog.tinyasr_pack(spec)}.tzf")]
        missing = [packed for packed, _ in wanted if packed not in listed]
        if missing:
            raise _model_files_missing(f"{', '.join(missing)} not found in {spec.repo_id} at {spec.revision[:12]}.")

        dest_dir = catalog.model_folder(spec.id, self.root)
        dest_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = sum(int(listed[packed].get("size") or 0) for packed, _ in wanted)
        free = hardware.disk_free_bytes(dest_dir)
        if free and 3 * total_bytes + 200 * 1024 * 1024 > free:         # the packed files, and what they unpack to
            raise RuntimeError(
                f"Not enough free disk space: this needs {3 * total_bytes / 1024 ** 2:.0f} MB and "
                f"{free / 1024 ** 2:.0f} MB is free. Free up some space and try again."
            )

        completed = 0
        for packed, plain in wanted:
            item = listed[packed]
            size = int(item.get("size") or 0)
            url = f"{HF_RESOLVE}/{spec.repo_id}/resolve/{spec.revision}/{urllib.parse.quote(str(item['path']), safe='/')}"
            got = self._fetch(url, dest_dir / packed, packed, size=size, sha256=_sha256_of(item),
                              base=completed, overall=total_bytes)
            completed += size or got
        self._update(phase="installing", message=f"Unpacking {label}…", indeterminate=True, file="")
        for packed, plain in wanted:
            self._check_cancel()
            unpacking = dest_dir / f"{plain}.unpacking"
            try:
                with gzip.open(dest_dir / packed, "rb") as src, open(unpacking, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            except (EOFError, gzip.BadGzipFile, zlib.error) as err:
                unpacking.unlink(missing_ok=True)
                (dest_dir / packed).unlink(missing_ok=True)      # so that Try again fetches it anew
                raise RuntimeError(f"A downloaded file of {label} is damaged. Press Try again.\n\nDetails:\n{packed}: {err}") from err
            _replace(unpacking, dest_dir / plain)
        for packed, _ in wanted:
            try:
                (dest_dir / packed).unlink()
            except OSError:
                pass                    # held by a virus scanner: a few megabytes that go with the pack

    def _install_model(self, spec: catalog.ModelSpec) -> None:
        if spec.family == "tinyasr":
            self._install_tinyasr_pack(spec)
            return
        self._update(message=f"Looking up {spec.name.split(' (')[0]}…", indeterminate=True)
        tree = _http_json(f"{HF_API}/{spec.repo_id}/tree/{spec.revision}")
        if not isinstance(tree, list):
            raise RuntimeError(f"The list of files to download could not be read. Try again later.\n\nDetails:\n{spec.repo_id}")
        chosen, main_rel, mmproj_rel = select_hf_files(spec, tree)
        dest_dir = catalog.model_folder(spec.id, self.root)
        dest_dir.mkdir(parents=True, exist_ok=True)

        total_bytes = sum(int(item.get("size") or 0) for item in chosen)
        have = sum(
            (dest_dir / item["path"]).stat().st_size if (dest_dir / item["path"]).is_file()
            else (dest_dir / (item["path"] + ".part")).stat().st_size if (dest_dir / (item["path"] + ".part")).is_file()
            else 0
            for item in chosen
        )
        free = hardware.disk_free_bytes(dest_dir)
        needed = max(0, total_bytes - have)
        if free and needed + 200 * 1024 * 1024 > free:
            raise RuntimeError(
                f"Not enough free disk space: this needs {needed / 1024 ** 3:.1f} GB and "
                f"{free / 1024 ** 3:.1f} GB is free. Free up some space and try again."
            )

        completed = 0
        for item in chosen:
            rel = item["path"]
            url = f"{HF_RESOLVE}/{spec.repo_id}/resolve/{spec.revision}/{urllib.parse.quote(rel, safe='/')}"
            size = int(item.get("size") or 0)
            got = self._fetch(url, dest_dir / rel, Path(rel).name, size=size, sha256=_sha256_of(item),
                              base=completed, overall=total_bytes)
            completed += size or got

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
        _replace(tmp, mpath)

    def _fetch_archive(self, asset: dict[str, Any], name: str = "", *, base: int = 0, overall: int = 0,
                       ceiling: float = 95.0) -> Path:
        """Download a release's archive to where it waits until what is in it is installed."""
        archive = downloads_dir(self.root) / re.sub(r"[^\w.+-]", "_", str(asset["name"]))
        self._fetch(asset["browser_download_url"], archive, name or archive.name, size=int(asset.get("size") or 0),
                    sha256=_sha256_of(asset), base=base, overall=overall, ceiling=ceiling)
        return archive

    def _forget_archives(self, *prefixes: str) -> None:
        """What they held is installed: remove them, and with them what is left of an older version's."""
        for path in downloads_dir(self.root).iterdir():
            if path.name.lower().startswith(prefixes):
                try:
                    path.unlink()
                except OSError:
                    pass                # held by a virus scanner: it goes with the next install

    # ---- Microsoft's runtime (Windows) ---------------------------------------------------------

    def _add_microsoft_part(self, needed: tuple[str, ...], although_there: bool = False) -> bool:
        """Have Microsoft's own installer add its C++ runtime where Windows lacks it. True when it ran.

        The way for an app that came without its own copies of the runtime, and for a program that those
        copies did not get going. although_there: a program that just failed says that what is there is
        not enough.
        """
        missing = runtime.microsoft_files_missing(needed)
        if sys.platform != "win32" or self._microsoft_part_added or not (missing or although_there):
            return False
        self._update(phase="downloading", message="Getting a free Microsoft component that this computer lacks…",
                     file="", downloaded=0, total=0, percent=0.0, indeterminate=True)
        link = engine.microsoft_link()
        installer = downloads_dir(self.root) / link.rsplit("/", 1)[1]
        started = [installer, installer.with_suffix(installer.suffix + ".part")]
        try:
            for path in started:            # the file behind the link changes: never go on from an older one
                path.unlink(missing_ok=True)
            self._fetch(link, installer, "a free Microsoft component")
            self._update(phase="installing", message="Checking that it really comes from Microsoft…", file="",
                         downloaded=0, total=0, percent=0.0, indeterminate=True)
            problem = runtime.signature_problem(installer)
            if problem:
                raise RuntimeError(problem)
            self._check_cancel()
            self._update(message="Windows now asks for permission, once, to add a free Microsoft component: please choose Yes.")
            code = runtime.run_microsoft_installer(installer, self._cancel.is_set)
            if code not in runtime.MICROSOFT_INSTALLER_FINE:
                raise RuntimeError(f"Microsoft's installer ended with code {code} (0x{code:08X}).")
        except InterruptedError:
            raise
        except (RuntimeError, OSError, subprocess.SubprocessError) as err:
            if isinstance(err, OSError) and err.errno == errno.ENOSPC:
                raise
            details = str(err).replace("\n\nDetails:\n", "\n")
            if missing:
                details += "\nNot found in Windows: " + ", ".join(missing)
            raise RuntimeError(engine.microsoft_part_missing(details)) from err
        finally:
            for path in started:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        self._microsoft_part_added = True
        self._restart_needed = code == runtime.MICROSOFT_RESTART
        return True

    def _microsoft_part_missing(self, details: str) -> RuntimeError:
        if self._restart_needed:
            return RuntimeError("Restart this computer: Windows then finishes adding a free Microsoft component that this app "
                                f"needs. After that, press Try again.\n\nDetails:\n{details}")
        return RuntimeError(engine.microsoft_part_missing(details))

    def _microsoft_part_up_front(self, needed: tuple[str, ...]) -> None:
        """An app without its own copies of Microsoft's runtime has to ask Microsoft's installer for it.

        That one wants a Yes from whoever sits at the computer: it runs first, while they are still looking.
        """
        if runtime.packed_microsoft_folder() is None:
            self._add_microsoft_part(needed)

    def _add_packed_microsoft_part(self, beside: Iterable[Path]) -> bool:
        """Put the app's own copies of Microsoft's runtime beside a program. True when that changed something."""
        try:
            return bool(runtime.add_packed_microsoft_files(beside))
        except OSError as err:
            if err.errno == errno.ENOSPC:
                raise
            return False                # a folder that cannot be written: Microsoft's installer is the other way

    def _with_microsoft_part(self, needed: tuple[str, ...], check: Callable[[], Any], beside: Iterable[Path] = ()) -> Any:
        """Run a check that a program starts, seeing to it that Microsoft's runtime is there for it.

        Where Windows lacks the runtime, the app's own copies go beside the program first, and nobody is
        asked anything. A program that still fails the way a missing or outdated runtime makes it fail
        gets those copies if it had none yet. If they do not help either (a program newer than this app
        can need a newer runtime), Microsoft's installer puts the newest into Windows, and the copies go.
        """
        beside = list(beside)
        packed = bool(runtime.microsoft_files_missing(needed)) and self._add_packed_microsoft_part(beside)
        try:
            return check()
        except engine.DoesNotStart as err:
            if not (err.lacks_microsoft_part or err.crashed):
                raise
            first = err
        if not packed and self._add_packed_microsoft_part(beside):
            try:
                return check()
            except engine.DoesNotStart as err:
                if not (err.lacks_microsoft_part or err.crashed):
                    raise
                first = err
        if not self._add_microsoft_part(needed, although_there=True):
            raise first
        runtime.remove_packed_microsoft_files(beside)
        return check()

    # ---- the engine ----------------------------------------------------------------------------

    def _install_llama_server(self) -> None:
        clear_leftovers(self.root)
        self._microsoft_part_up_front(runtime.ENGINE_NEEDS)
        hw = hardware.detect_hardware(self.root)
        self._update(phase="downloading", message="Finding the right engine for this computer…", indeterminate=True)
        release = resolve_llama_release()
        candidates = llama_asset_candidates(release.get("assets") or [], hw["platform_tag"], hw["backend"])
        if not candidates:
            raise _no_engine_for(hw["platform_tag"])

        exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        problems: list[str] = []
        lacks_microsoft_part = False
        slow: tuple[Path, list[dict[str, Any]]] | None = None       # starts, and cannot use the graphics card
        # Staged beside where it will live: one volume, so putting it in place is a rename.
        with tempfile.TemporaryDirectory(prefix="llama-new-", dir=paths.bin_dir(self.root), ignore_cleanup_errors=True) as tmp_str:
            tmp = Path(tmp_str)
            for number, assets in enumerate(candidates):
                name = str(assets[0]["name"])
                for_nvidia = "-cuda-" in name.lower()
                if for_nvidia and slow is not None:
                    continue            # what one of them lacks (a newer driver), the next one needs even more
                staged = tmp / f"build-{number}"
                try:
                    self._stage_llama_build(assets, tmp / f"work-{number}", staged, exe_name)
                    self._update(phase="extracting", message="Checking that the engine starts…", indeterminate=True)
                    self._with_microsoft_part(runtime.ENGINE_NEEDS, lambda program=staged / exe_name: check_program_starts(program),
                                              beside=[staged])
                except InterruptedError:
                    raise
                except engine.DoesNotStart as err:
                    problems.append(f"{name}: {err}")
                    lacks_microsoft_part = lacks_microsoft_part or err.lacks_microsoft_part
                    _rmtree_quietly(staged)
                    continue            # e.g. a build for another kind of processor: try the next kind
                except (RuntimeError, OSError) as err:
                    if slow is None:
                        raise
                    problems.append(f"{name}: {err}")
                    break               # no better one is to be had: the slow one works
                if for_nvidia and not engine_finds_nvidia(staged / exe_name):
                    problems.append(f"{name}: starts, but finds no NVIDIA card it can use (is the driver too old?)")
                    slow = (staged, assets)
                    continue
                self._put_engine_in_place(staged, assets, release)
                return
            if slow is not None:
                self._put_engine_in_place(*slow, release)
                return
        details = "\n".join(problems)
        if lacks_microsoft_part:
            raise self._microsoft_part_missing(details)
        raise RuntimeError("The engine was downloaded but cannot run on this computer. Install the updates that Windows or your "
                           f"system offers, and the newest graphics driver, then press Try again.\n\nDetails:\n{details}")

    def _stage_llama_build(self, assets: list[dict[str, Any]], work: Path, staged: Path, exe_name: str) -> None:
        """Download one build's archives and lay the server and its libraries out flat in `staged`."""
        extracted = work / "out"
        extracted.mkdir(parents=True)
        staged.mkdir(parents=True)
        overall = sum(int(a.get("size") or 0) for a in assets)
        base = 0
        for asset in assets:
            archive = self._fetch_archive(asset, base=base, overall=overall)
            base += archive.stat().st_size
            self._update(phase="extracting", message="Unpacking the engine…", indeterminate=True)
            try:
                _safe_extract_archive(archive, extracted)
            except ARCHIVE_ERRORS as err:
                raise _damaged_archive(archive, err) from err
            self._check_cancel()

        found_server = False
        for file in extracted.rglob("*"):
            is_lib = file.suffix.lower() in (".dll", ".so", ".dylib") or ".so." in file.name
            if not (file.name == exe_name or is_lib):
                continue
            dest = staged / file.name
            if file.is_symlink():
                # Keep the short names that point at the real library (libllama.so.0 -> libllama.so.0.x.y).
                dest.unlink(missing_ok=True)
                os.symlink(Path(os.readlink(file)).name, dest)
                continue
            if not file.is_file():
                continue
            shutil.copy2(file, dest)
            if file.name == exe_name:
                found_server = True
                if sys.platform != "win32":
                    dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        _rmtree_quietly(work)
        if not found_server:
            raise RuntimeError("The download does not hold what it should. Try again later.\n\nDetails:\n"
                               f"No {exe_name} in " + ", ".join(str(a["name"]) for a in assets) + ".")

    def _put_engine_in_place(self, staged: Path, assets: list[dict[str, Any]], release: dict[str, Any]) -> None:
        note = {"tag": release.get("tag_name", ""), "files": [a["name"] for a in assets], "installed_at": time.time()}
        (staged / "build.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        self._swap_in(staged, paths.llama_bin_dir(self.root))
        self._forget_archives("llama-", "cudart-")

    @staticmethod
    def _swap_in(staged: Path, target_dir: Path, patience: float | None = None) -> None:
        """Put a checked build in place of the old one, which comes back if that does not work."""
        old = target_dir.with_name(target_dir.name + ".old")
        try:
            _rmtree(old, patience)
        except OSError:                 # something in it is still held: leave it to clear_leftovers()
            old = target_dir.with_name(f"{target_dir.name}.old-{time.time_ns()}")
        had_one = target_dir.exists()
        try:
            if had_one:
                _replace(target_dir, old, patience)
        except OSError as err:
            raise RuntimeError("The engine is in use. Stop the recording or summary, then try again."
                               f"\n\nDetails:\n{err}") from err
        try:
            _replace(staged, target_dir, patience)
        except OSError as err:
            if had_one:
                try:
                    _replace(old, target_dir, patience)
                except OSError:
                    pass                # clear_leftovers() brings it back before the next install
            raise RuntimeError("The new engine could not be put in place: another program, often a virus scanner, is holding "
                               f"its files. Wait a moment, then press Try again.\n\nDetails:\n{err}") from err
        _rmtree_quietly(old)

    def _install_ffmpeg(self) -> None:
        platform_tag = paths.platform_tag()
        if platform_tag.startswith("macos"):
            raise RuntimeError("On a Mac, FFmpeg comes from Homebrew: run `brew install ffmpeg` in Terminal, "
                               "then start Voice Transcriber again.")
        clear_leftovers(self.root)
        self._update(message="Finding FFmpeg for this computer…", indeterminate=True)
        asset = select_ffmpeg_asset(_http_json(FFMPEG_RELEASES_API).get("assets") or [], platform_tag)
        exe_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
        target = paths.ffmpeg_bin_dir(self.root) / exe_name
        archive = self._fetch_archive(asset)
        with tempfile.TemporaryDirectory(prefix="ffmpeg-new-", dir=paths.bin_dir(self.root), ignore_cleanup_errors=True) as tmp_str:
            self._update(phase="extracting", message="Unpacking FFmpeg…", indeterminate=True)
            staged = Path(tmp_str) / exe_name
            try:
                _extract_one(archive, exe_name, staged)
            except ARCHIVE_ERRORS as err:
                raise _damaged_archive(archive, err) from err
            try:
                check_program_starts(staged, "-version")
            except engine.DoesNotStart as err:
                raise RuntimeError(f"FFmpeg was downloaded but does not start on this computer.\n\nDetails:\n{err}") from err
            try:
                _replace(staged, target)
            except PermissionError as err:
                raise RuntimeError("FFmpeg is in use. Wait until the recording has been written down, then try again."
                                   f"\n\nDetails:\n{err}") from err
        self._forget_archives("ffmpeg-")

    def _install_speaker_runtime(self) -> None:
        """Python, PyTorch and Transformers for speaker labels, in a folder of the app's own."""
        clear_leftovers(self.root)
        self._microsoft_part_up_front(runtime.SPEAKER_SOFTWARE_NEEDS)
        uv = runtime.find_uv(self.root)
        if uv is None:
            self._update(phase="downloading", message="Getting the installer for the voice-recognition software…", indeterminate=True)
            release = _http_json(runtime.UV_RELEASE_API)
            asset = runtime.select_uv_asset(release.get("assets") or [], paths.platform_tag())
            exe_name = "uv.exe" if sys.platform == "win32" else "uv"
            archive = self._fetch_archive(asset, "the installer", ceiling=10.0)
            uv = runtime.uv_dir(self.root) / exe_name
            try:
                _extract_one(archive, exe_name, uv)
            except ARCHIVE_ERRORS as err:
                raise _damaged_archive(archive, err) from err
            self._forget_archives("uv-")

        runtime.ready_file(self.root).unlink(missing_ok=True)
        _rmtree(runtime.speaker_env_dir(self.root))
        runtime.write_requirements(self.root)
        for message, command in runtime.install_commands(uv, self.root):
            self._update(phase="installing", message=message, indeterminate=True, file="", downloaded=0, total=0, percent=0.0)
            self._run_tool(command, runtime.uv_environment(self.root))
        self._check_cancel()
        self._update(message="Checking that it runs on this computer…", file="")
        try:
            version = self._with_microsoft_part(runtime.SPEAKER_SOFTWARE_NEEDS, lambda: runtime.smoke_test(self.root),
                                                beside=runtime.speaker_program_folders(self.root))
        except engine.DoesNotStart as err:
            if not err.lacks_microsoft_part:
                raise
            raise self._microsoft_part_missing(str(err).partition("\n\nDetails:\n")[2]) from err
        runtime.mark_ready(version, self.root)
        _rmtree_quietly(paths.runtime_dir(self.root) / "uv-cache")      # the downloads, now installed

    def _run_tool(self, command: list[str], env: dict[str, str]) -> None:
        """Run an installer to its end, with its last line on the screen; a cancel stops it."""
        kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "env": env}
        if sys.platform == "win32":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(command, **kwargs)
        except OSError as err:
            raise RuntimeError("The installer of the voice-recognition software could not be started. Press Try again."
                               f"\n\nDetails:\n{err}") from err
        tail: collections.deque[str] = collections.deque(maxlen=12)

        def read() -> None:
            assert proc.stdout is not None
            with proc.stdout:
                for raw in proc.stdout:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        tail.append(line)
                        self._tick(file=line[:140])

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        while proc.poll() is None:
            if self._cancel.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("Download cancelled.")
            time.sleep(0.2)
        reader.join(timeout=5)
        if proc.returncode != 0:
            text = "\n".join(tail)
            if "No space left" in text or "os error 112" in text:
                raise RuntimeError("The disk filled up while installing. Free up some space and try again.")
            raise RuntimeError("The voice-recognition software could not be installed. Check your internet connection and "
                               "press Try again.\n\nDetails:\n" + "\n".join([*list(tail)[-4:], f"exit code {proc.returncode}"]))
