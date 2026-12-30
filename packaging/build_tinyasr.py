#!/usr/bin/env python3
"""Builds vt-tinyasr, the small program that runs Telegram's TinyASR speech models for the app.

TinyASR is a Rust library and publishes no programs to download, so each build of the app makes
its own. This fetches TinyASR's source at one fixed commit (only the source: the repository also
holds a gigabyte of model files), builds native/tinyasr-runner against it and puts the program
with TinyASR's license into .build-assets/tinyasr/, where the app run from the sources finds it
and from where the installers take it. Needs git and Rust (cargo, 1.85 or newer).

    python packaging/build_tinyasr.py
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "native" / "tinyasr-runner"
SOURCE_URL = "https://github.com/dkaraush/tinyasr.git"
# The library and the model files belong together: transcriber/catalog.py names the revision of
# the models (TINYASR_REVISION) that this commit reads. Change the two together.
SOURCE_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
SOURCE_PARTS = ("/Cargo.toml", "/LICENSE", "/README.md", "/src/", "/include/")
EXE = "vt-tinyasr.exe" if sys.platform == "win32" else "vt-tinyasr"


def run(cmd: list[str], cwd: Path) -> None:
    print("   $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def fetch_source(folder: Path) -> None:
    """TinyASR's source at SOURCE_COMMIT, without its history and without its model files."""
    marker = folder / ".commit"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == SOURCE_COMMIT and (folder / "src" / "lib.rs").is_file():
        print(f"==> TinyASR's source is there already ({SOURCE_COMMIT[:12]})")
        return
    print(f"==> Fetching TinyASR's source ({SOURCE_COMMIT[:12]})")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    run(["git", "init", "--quiet"], folder)
    run(["git", "remote", "add", "origin", SOURCE_URL], folder)
    run(["git", "sparse-checkout", "set", "--no-cone", *SOURCE_PARTS], folder)
    run(["git", "fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", SOURCE_COMMIT], folder)
    run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", "FETCH_HEAD"], folder)
    got = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, check=True, capture_output=True, text=True).stdout.strip()
    if got != SOURCE_COMMIT:
        raise SystemExit(f"Fetched {got}, not {SOURCE_COMMIT}.")
    marker.write_text(SOURCE_COMMIT + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / ".build-assets" / "tinyasr", help="where the program is put")
    args = parser.parse_args()

    for tool in ("git", "cargo"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} was not found. Building vt-tinyasr needs git and Rust (https://rustup.rs).")
    fetch_source(RUNNER / "vendor" / "tinyasr")

    print("==> Building vt-tinyasr")
    run(["cargo", "--version"], RUNNER)
    run(["cargo", "build", "--release", "--locked"], RUNNER)
    built = RUNNER / "target" / "release" / EXE
    if not built.is_file():
        raise SystemExit(f"cargo finished, yet {built} is not there.")

    if sys.platform == "win32" and b"vcruntime140" in built.read_bytes().lower():
        raise SystemExit("vt-tinyasr.exe asks for Microsoft's Visual C++ runtime, which a fresh Windows does not have "
                         "(native/tinyasr-runner/.cargo/config.toml should have built that runtime in).")

    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, args.out / EXE)
    shutil.copy2(RUNNER / "vendor" / "tinyasr" / "LICENSE", args.out / "LICENSE-tinyasr.txt")
    said = subprocess.run([str(args.out / EXE), "--version"], check=True, capture_output=True, text=True).stdout.strip()
    print(f"==> {args.out / EXE}: {said} ({(args.out / EXE).stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
