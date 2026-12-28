"""Tests for what a new user's Setup does: finding the right downloads, fetching them whole, and the queue.

The file lists are the real ones of 2026-12-28 (llama.cpp build b13368, FFmpeg-Builds, uv 0.14.0 and
the models' Hugging Face repositories), cut down to the names that matter.
"""
from __future__ import annotations

import hashlib
import http.server
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

from transcriber import catalog, downloader, engine, llm, paths, runtime

API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"


def _assets(*names: str) -> list[dict]:
    return [{"name": name, "browser_download_url": f"https://example/{name}"} for name in names]


# In the order GitHub lists them: NVIDIA's libraries ("cudart-") come before the programs.
LLAMA_B13368 = _assets(
    "cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-13.5-x64.zip",
    "llama-b13368-bin-macos-arm64.tar.gz",
    "llama-b13368-bin-ubuntu-arm64.tar.gz",
    "llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "llama-b13368-bin-ubuntu-vulkan-arm64.tar.gz",
    "llama-b13368-bin-ubuntu-vulkan-x64.tar.gz",
    "llama-b13368-bin-ubuntu-x64.tar.gz",
    "llama-b13368-bin-win-cpu-arm64.zip",
    "llama-b13368-bin-win-cpu-x64.zip",
    "llama-b13368-bin-win-cuda-12.4-x64.zip",
    "llama-b13368-bin-win-cuda-13.5-x64.zip",
    "llama-b13368-bin-win-vulkan-arm64.zip",
    "llama-b13368-bin-win-vulkan-x64.zip",
    "llama-b13368-ui.tar.gz",
)


def _names(groups: list[list[dict]]) -> list[list[str]]:
    return [[asset["name"] for asset in group] for group in groups]


class TestEngineDownload(unittest.TestCase):
    def test_latest_release_points_at_the_build_with_the_programs(self):
        """llama.cpp's "latest" is an announcement with one text file; the programs are in the build it names."""
        asked: list[str] = []
        latest = {"tag_name": "v1.2.0", "assets": [
            {"name": "nightly-tag.txt", "browser_download_url": "https://example/nightly-tag.txt"}]}
        build = {"tag_name": "b13368", "assets": LLAMA_B13368}

        def fetch_json(url: str):
            asked.append(url)
            return {f"{API}/latest": latest, f"{API}/tags/b13368": build}[url]

        found = downloader.resolve_llama_release(fetch_json, lambda url: "b13368\n")
        self.assertEqual(found["tag_name"], "b13368")
        self.assertEqual(asked, [f"{API}/latest", f"{API}/tags/b13368"])

    def test_a_latest_release_with_programs_is_used_as_it_is(self):
        latest = {"tag_name": "b9000", "assets": LLAMA_B13368}
        self.assertIs(downloader.resolve_llama_release(lambda url: latest, lambda url: ""), latest)

    def test_without_a_pointer_the_newest_finished_build_is_used(self):
        """A build that is still being uploaded has a handful of files and must be passed over."""
        uploading = {"tag_name": "b13370", "assets": LLAMA_B13368[:3]}
        finished = {"tag_name": "b13369", "assets": LLAMA_B13368 + _assets(*(f"llama-b13369-bin-x{i}.zip" for i in range(8)))}

        def fetch_json(url: str):
            return [uploading, finished] if "per_page" in url else {"tag_name": "v1.2.0", "assets": []}

        self.assertEqual(downloader.resolve_llama_release(fetch_json, lambda url: "")["tag_name"], "b13369")

    def test_windows_with_an_nvidia_card_gets_program_and_libraries_and_has_fallbacks(self):
        groups = _names(downloader.llama_asset_candidates(LLAMA_B13368, "windows-x64", "cuda"))
        self.assertEqual(groups, [
            ["llama-b13368-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"],
            ["llama-b13368-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip"],
            ["llama-b13368-bin-win-vulkan-x64.zip"],
            ["llama-b13368-bin-win-cpu-x64.zip"],
        ])
        # The libraries alone are never taken for the engine, whatever the order of the list.
        first = downloader.select_llama_release_assets(list(reversed(LLAMA_B13368)), "windows-x64", "cuda")
        self.assertEqual(first[0]["name"], "llama-b13368-bin-win-cuda-12.4-x64.zip")

    def test_every_other_kind_of_computer_gets_a_build_that_exists(self):
        pick = lambda tag, backend: _names(downloader.llama_asset_candidates(LLAMA_B13368, tag, backend))
        self.assertEqual(pick("windows-x64", "cpu"), [["llama-b13368-bin-win-vulkan-x64.zip"], ["llama-b13368-bin-win-cpu-x64.zip"]])
        self.assertEqual(pick("windows-arm64", "cpu"), [["llama-b13368-bin-win-cpu-arm64.zip"], ["llama-b13368-bin-win-vulkan-arm64.zip"]])
        self.assertEqual(pick("macos-arm64", "metal"), [["llama-b13368-bin-macos-arm64.tar.gz"]])
        self.assertEqual(pick("linux-x64", "cuda"), [["llama-b13368-bin-ubuntu-vulkan-x64.tar.gz"], ["llama-b13368-bin-ubuntu-x64.tar.gz"]])
        self.assertEqual(pick("linux-arm64", "cpu"), [["llama-b13368-bin-ubuntu-vulkan-arm64.tar.gz"], ["llama-b13368-bin-ubuntu-arm64.tar.gz"]])
        with self.assertRaises(RuntimeError):
            downloader.select_llama_release_assets(LLAMA_B13368, "macos-x64", "cpu")     # no Intel Mac build exists

    def test_ffmpeg_is_the_newest_released_version_for_this_computer(self):
        assets = _assets(
            "ffmpeg-master-latest-linux64-gpl.tar.xz", "ffmpeg-master-latest-win64-gpl.zip",
            "ffmpeg-master-latest-win64-gpl-shared.zip", "ffmpeg-n8.1-latest-win64-gpl-8.1.zip",
            "ffmpeg-n9.1-latest-win64-gpl-9.1.zip", "ffmpeg-n9.1-latest-win64-lgpl-9.1.zip",
            "ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip", "ffmpeg-n9.1-latest-winarm64-gpl-9.1.zip",
            "ffmpeg-n9.1-latest-linux64-gpl-9.1.tar.xz",
        )
        self.assertEqual(downloader.select_ffmpeg_asset(assets, "windows-x64")["name"], "ffmpeg-n9.1-latest-win64-gpl-9.1.zip")
        self.assertEqual(downloader.select_ffmpeg_asset(assets, "windows-arm64")["name"], "ffmpeg-n9.1-latest-winarm64-gpl-9.1.zip")
        self.assertEqual(downloader.select_ffmpeg_asset(assets, "linux-x64")["name"], "ffmpeg-n9.1-latest-linux64-gpl-9.1.tar.xz")
        self.assertEqual(downloader.select_ffmpeg_asset(assets[:3], "windows-x64")["name"], "ffmpeg-master-latest-win64-gpl.zip")
        with self.assertRaises(RuntimeError):
            downloader.select_ffmpeg_asset(assets, "macos-arm64")

    def test_a_failed_start_is_said_in_plain_words_with_the_details_kept(self):
        tail = ["load_tensors: loading model tensors", "ggml_vulkan: Device memory allocation of size 2147483648 failed",
                "llama_model_load: error loading model: unable to allocate Vulkan0 buffer"]
        text = engine.explain_failure(1, tail, "Cohere Transcribe 2.0")
        plain, _, details = text.partition("\n\nDetails:\n")
        self.assertIn("memory", plain.lower())
        self.assertNotIn("ggml", plain)
        self.assertIn("ggml_vulkan", details)
        # Windows: a program that cannot find a library ends with this code and says nothing.
        missing_dll = engine.explain_failure(0xC0000135 - (1 << 32), [], "The engine")
        self.assertIn("Reinstall", missing_dll)


class TestModelFiles(unittest.TestCase):
    def test_the_summary_models_get_one_file_of_the_size_the_catalog_names(self):
        # Gemma has no Q4_K_M: the 4-bit file is taken, not the 8 GB one, and never a side model.
        gemma = [{"type": "file", "path": path, "size": size} for path, size in (
            ("gemma-4-E4B-it-BF16.gguf", 15_000_000_000), ("gemma-4-E4B-it-Q4_0.gguf", 4_590_800_000),
            ("gemma-4-E4B-it-Q8_0.gguf", 8_031_200_000), ("mmproj-gemma-4-E4B-it-BF16.gguf", 900_000_000),
            ("mtp-gemma-4-E4B-it-Q4_0.gguf", 100_000_000), ("README.md", 1000))]
        spec = next(m for m in catalog.MODELS if m.repo_id == "ggml-org/gemma-4-E4B-it-GGUF")
        chosen, main, mmproj = downloader.select_hf_files(spec, gemma)
        self.assertEqual((main, mmproj, len(chosen)), ("gemma-4-E4B-it-Q4_0.gguf", "", 1))

        qwen = [{"type": "file", "path": path, "size": size} for path, size in (
            ("mtp-Qwen3.5-4B-Q4_K_M.gguf", 90_000_000), ("mmproj-Qwen3.5-4B-Q8_0.gguf", 600_000_000),
            ("Qwen3.5-4B-Q8_0.gguf", 4_800_000_000), ("Qwen3.5-4B-Q4_K_M.gguf", 3_032_000_000))]
        chosen, main, _ = downloader.select_hf_files(catalog.MODEL_BY_ID["qwen3.5-4b"], qwen)
        self.assertEqual((main, len(chosen)), ("Qwen3.5-4B-Q4_K_M.gguf", 1))

    def test_speaker_labels_take_only_what_the_model_needs(self):
        tree = [{"type": "file", "path": path, "size": 10} for path in (
            ".gitattributes", "LICENSE", "README.md", "config.json", "processor_config.json", "model.safetensors",
            "nemotron-3-diarization.nemo", "nemotron-3-diarization.q8_0.gguf", "docs/architecture.png")]
        chosen, _, _ = downloader.select_hf_files(catalog.MODEL_BY_ID[catalog.DIARIZE_ID], tree)
        self.assertEqual({f["path"] for f in chosen}, {"LICENSE", "config.json", "processor_config.json", "model.safetensors"})

    def test_side_files_are_never_taken_for_the_model_itself(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            folder = catalog.model_folder("qwen3.5-4b", root)
            folder.mkdir(parents=True)
            (folder / "mtp-Qwen3.5-4B-Q4_K_M.gguf").write_bytes(b"side")
            self.assertIsNone(catalog.installed_files("qwen3.5-4b", root))
            (folder / "Qwen3.5-4B-Q4_K_M.gguf").write_bytes(b"main")
            found = catalog.installed_files("qwen3.5-4b", root)
            assert found is not None
            self.assertTrue(found["model_file"].endswith("Qwen3.5-4B-Q4_K_M.gguf"))

    def test_checksums_are_read_from_both_sources(self):
        digest = "a" * 64
        self.assertEqual(downloader._sha256_of({"digest": f"sha256:{digest}"}), digest)
        self.assertEqual(downloader._sha256_of({"lfs": {"oid": digest.upper()}}), digest)
        self.assertEqual(downloader._sha256_of({"oid": "0123abcd"}), "")      # a git blob id is no SHA-256


class _Flaky(http.server.BaseHTTPRequestHandler):
    """A download server whose first answers break off half way."""

    payload = b""
    cuts_left = 0
    requests: list[str] = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        cls = type(self)
        rng = self.headers.get("Range", "")
        cls.requests.append(rng)
        start = int(rng.split("=")[1].split("-")[0]) if rng.startswith("bytes=") else 0
        body = cls.payload[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{len(cls.payload) - 1}/{len(cls.payload)}")
        self.end_headers()
        if cls.cuts_left > 0:
            cls.cuts_left -= 1
            self.wfile.write(body[:len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


class TestDownloads(unittest.TestCase):
    def setUp(self):
        _Flaky.payload = bytes(range(256)) * 400
        _Flaky.cuts_left = 0
        _Flaky.requests = []
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Flaky)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/model.gguf"
        self.sha = hashlib.sha256(_Flaky.payload).hexdigest()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_a_connection_that_drops_is_resumed_and_the_file_arrives_whole(self):
        _Flaky.cuts_left = 2
        said: list[str] = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            dest = Path(tmp) / "model.gguf"
            got = downloader.download_file(self.url, dest, expected_size=len(_Flaky.payload), expected_sha256=self.sha,
                                           on_status=said.append, retry_waits=(0, 0, 0))
            self.assertEqual(got, len(_Flaky.payload))
            self.assertEqual(dest.read_bytes(), _Flaky.payload)
        self.assertEqual(len(_Flaky.requests), 3)
        self.assertTrue(_Flaky.requests[1].startswith("bytes=") and _Flaky.requests[2].startswith("bytes="))
        self.assertTrue(any("trying again" in line for line in said))

    def test_half_a_file_is_never_installed(self):
        _Flaky.cuts_left = 99
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            dest = Path(tmp) / "model.gguf"
            with self.assertRaises(RuntimeError) as ctx:
                downloader.download_file(self.url, dest, expected_size=len(_Flaky.payload), retry_waits=(0, 0))
            self.assertIn("interrupted", str(ctx.exception))
            self.assertFalse(dest.exists())

    def test_a_damaged_file_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            dest = Path(tmp) / "model.gguf"
            with self.assertRaises(RuntimeError):
                downloader.download_file(self.url, dest, expected_size=len(_Flaky.payload), expected_sha256="0" * 64,
                                         retry_waits=(0,))
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_suffix(".gguf.part").exists())

    def test_a_file_that_is_already_there_and_right_is_not_fetched_again(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            dest = Path(tmp) / "model.gguf"
            dest.write_bytes(_Flaky.payload)
            downloader.download_file(self.url, dest, expected_size=len(_Flaky.payload), expected_sha256=self.sha)
            self.assertEqual(_Flaky.requests, [])
            dest.write_bytes(_Flaky.payload[:-1] + b"!")       # the right size, the wrong contents
            downloader.download_file(self.url, dest, expected_size=len(_Flaky.payload), expected_sha256=self.sha)
            self.assertEqual(dest.read_bytes(), _Flaky.payload)


class TestQueue(unittest.TestCase):
    def _wait(self, manager: downloader.DownloadManager) -> dict:
        deadline = time.monotonic() + 10
        while manager.snapshot()["active"] and time.monotonic() < deadline:
            time.sleep(0.01)
        return manager.snapshot()

    def test_jobs_run_one_after_another_and_report_their_place(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            seen: list[tuple[str, int, int, list[str]]] = []
            manager = downloader.DownloadManager(root=Path(tmp))
            gate = threading.Event()

            def work(name: str):
                def run() -> None:
                    snap = manager.snapshot()
                    seen.append((name, snap["batch_done"], snap["batch_total"], [q["target"] for q in snap["queue"]]))
                    gate.wait(5)
                return run

            first = manager._enqueue([("a", "First", work("a")), ("b", "Second", work("b"))])
            self.assertTrue(first["active"])
            self.assertEqual(first["batch_total"], 2)
            manager._enqueue([("b", "Second", work("b")), ("c", "Third", work("c"))])    # b is already waiting
            self.assertTrue(manager.busy_with("c"))
            gate.set()
            done = self._wait(manager)
            self.assertEqual(done["phase"], "done")
            self.assertEqual(done["batch_done"], 3)
            self.assertEqual([entry[0] for entry in seen], ["a", "b", "c"])
            self.assertEqual(seen[0][3][0], "b")
            self.assertEqual(seen[2][1:], (2, 3, []))

    def test_a_failure_ends_the_run_and_says_why(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            manager = downloader.DownloadManager(root=Path(tmp))
            ran: list[str] = []

            def fail() -> None:
                raise RuntimeError("No internet connection.\n\nDetails:\ngetaddrinfo failed")

            manager._enqueue([("a", "Engine", fail), ("b", "Model", lambda: ran.append("b"))])
            done = self._wait(manager)
            self.assertEqual((done["phase"], done["queue"], ran), ("error", [], []))
            self.assertIn("Engine", done["message"])
            self.assertTrue(done["error"].startswith("No internet connection."))

    def test_cancel_stops_the_job_and_empties_the_queue(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            manager = downloader.DownloadManager(root=Path(tmp))
            ran: list[str] = []

            def slow() -> None:
                while True:
                    manager._check_cancel()
                    time.sleep(0.01)

            manager._enqueue([("a", "Engine", slow), ("b", "Model", lambda: ran.append("b"))])
            self.assertTrue(manager.cancel())
            done = self._wait(manager)
            self.assertEqual((done["phase"], done["error"], ran), ("cancelled", "", []))


class TestQuickSetup(unittest.TestCase):
    WINDOWS_NVIDIA = {"tier": "gpu_full", "backend": "cuda", "platform_tag": "windows-x64", "os": "Windows"}
    PLAIN_LAPTOP = {"tier": "cpu_light", "backend": "cpu", "platform_tag": "windows-x64", "os": "Windows"}

    def test_the_plan_names_everything_a_new_computer_lacks(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            plan = catalog.quick_setup_plan(self.WINDOWS_NVIDIA, root)
            targets = [item["target"] for item in plan["items"]]
            self.assertIn("model:cohere-2.0", targets)
            self.assertIn(f"model:{catalog.DIARIZE_ID}", targets)
            self.assertFalse(plan["ready"])
            pending = [item for item in plan["items"] if not item["done"]]
            self.assertAlmostEqual(plan["total_gb"], round(sum(item["size_gb"] for item in pending), 1), places=1)
            self.assertEqual([extra["target"] for extra in plan["optional"]], ["model:qwen3.5-4b"])
            self.assertTrue(plan["optional"][0]["suggested"])

            light = catalog.quick_setup_plan(self.PLAIN_LAPTOP, root)
            self.assertIn("model:cohere-2.0-nano", [item["target"] for item in light["items"]])
            self.assertFalse(light["optional"][0]["suggested"])     # too heavy for a laptop without a graphics card

    def test_speaker_labels_count_as_installed_only_with_their_software(self):
        if runtime.speaker_runtime_status(None)["source"] == "bundled":
            self.skipTest("this Python has PyTorch itself")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            folder = catalog.model_folder(catalog.DIARIZE_ID, root)
            folder.mkdir(parents=True)
            (folder / "config.json").write_text("{}")
            (folder / "model.safetensors").write_bytes(b"w")
            catalog.manifest_path(catalog.DIARIZE_ID, root).write_text('{"files": ["config.json", "model.safetensors"]}')
            self.assertFalse(catalog.speaker_labels_ready(root))
            python = runtime.speaker_python(root)
            python.parent.mkdir(parents=True)
            python.write_text("")
            runtime.mark_ready("2.15.0+cpu", root)
            self.assertTrue(catalog.speaker_labels_ready(root))
            command = runtime.worker_command(str(folder), root)
            assert command is not None
            self.assertEqual(command[0], str(python))
            self.assertTrue(command[2].endswith("diarize_worker.py"))

    def test_the_installer_for_the_voice_software_exists_for_every_computer(self):
        assets = _assets(
            "uv-aarch64-apple-darwin.tar.gz", "uv-aarch64-pc-windows-msvc.zip", "uv-aarch64-unknown-linux-gnu.tar.gz",
            "uv-x86_64-apple-darwin.tar.gz", "uv-x86_64-pc-windows-msvc.zip", "uv-x86_64-unknown-linux-gnu.tar.gz",
            "uv-x86_64-unknown-linux-musl.tar.gz", "uv-installer.sh")
        expect = {"windows-x64": "uv-x86_64-pc-windows-msvc.zip", "windows-arm64": "uv-aarch64-pc-windows-msvc.zip",
                  "macos-arm64": "uv-aarch64-apple-darwin.tar.gz", "macos-x64": "uv-x86_64-apple-darwin.tar.gz",
                  "linux-x64": "uv-x86_64-unknown-linux-gnu.tar.gz", "linux-arm64": "uv-aarch64-unknown-linux-gnu.tar.gz"}
        for tag, name in expect.items():
            self.assertEqual(runtime.select_uv_asset(assets, tag)["name"], name)

    def test_the_voice_software_is_installed_without_touching_the_users_own_python(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            env = runtime.uv_environment(root)
            self.assertEqual(env["UV_PYTHON_PREFERENCE"], "only-managed")
            self.assertTrue(env["UV_PYTHON_INSTALL_DIR"].startswith(str(root)))
            self.assertNotIn("VIRTUAL_ENV", env)
            self.assertNotIn("PYTHONPATH", env)
            steps = runtime.install_commands(Path("/x/uv"), root)
            self.assertEqual(len(steps), 2)
            self.assertIn("venv", steps[0][1])
            self.assertIn("--torch-backend", steps[1][1])
            self.assertIn("cpu", steps[1][1])
            listed = runtime.write_requirements(root).read_text()
            self.assertIn("transformers==", listed)
            self.assertIn("torch==", listed)


class TestSettingsAndSummaries(unittest.TestCase):
    def test_settings_that_make_no_sense_are_not_kept(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            saved = paths.save_settings({"listen_mode": "everything", "clean_mode": "yes", "my_name": "Sam" * 400,
                                         "made_up": 1, "keep_audio": True}, root)
            self.assertEqual(saved["listen_mode"], "both")
            self.assertIsInstance(saved["clean_mode"], bool)
            self.assertLessEqual(len(str(saved["my_name"])), 500)
            self.assertNotIn("made_up", saved)
            self.assertTrue(saved["keep_audio"])
            paths.settings_file(root).write_text("{ not json", encoding="utf-8")
            self.assertEqual(paths.load_settings(root)["listen_mode"], "both")

    def test_a_long_meeting_is_read_in_parts_that_keep_every_line(self):
        lines = [f"**[10:{i // 60:02d}:{i % 60:02d}] Speaker {i % 3 + 1}:** Line number {i} of the meeting." for i in range(900)]
        body = "\n\n".join(lines)
        parts = llm.split_for_reading(body, 4)
        self.assertEqual(len(parts), 4)
        joined = "\n".join(parts)
        for line in (lines[0], lines[449], lines[450], lines[-1]):       # the middle is what used to be cut
            self.assertIn(line, joined)
        self.assertGreater(llm.estimate_tokens(body), llm.estimate_tokens(parts[0]))

    def test_a_stuck_record_is_taken_out_of_what_the_model_wrote(self):
        stuck = "\n".join(
            ["**Decisions**", "* Launch moves to 14 March.", "", "**Action items**", "* **Dana:** Book the booth."]
            + [f"* **{name}:** Take screenshots once the new header is merged." for name in ("Tom", "Dana", "Priya", "Tom") * 6]
        )
        cleaned = llm.drop_repeats(stuck)
        self.assertEqual(cleaned.count("Take screenshots"), 1)
        self.assertIn("* **Tom:** Take screenshots once the new header is merged.", cleaned)
        for kept in ("**Decisions**", "* Launch moves to 14 March.", "* **Dana:** Book the booth."):
            self.assertIn(kept, cleaned)

        # Said twice, or short, or the frame of the notes: left as it is.
        notes = "\n".join([
            "*Dana*", "• Done: reviewed the billing change with the contractor", "• Blocked: nothing",
            "*Priya*", "• Done: reviewed the billing change with the contractor", "• Blocked: nothing",
            "*Tom*", "• Next: more testing", "• Blocked: nothing",
        ])
        self.assertEqual(llm.drop_repeats(notes), notes)

        # The same words again and again inside one line.
        line = "We agreed to ship on Friday. " + "and then we will see how it goes " * 9 + "That is all."
        self.assertEqual(llm.drop_repeats(line).count("and then we will see how it goes"), 1)
        self.assertTrue(llm.drop_repeats(line).endswith("That is all."))

        # A model that numbers its repeats to get past the engine's guard.
        numbered = "\n".join(f"* **Priya:** Report on the reseller discount by Thursday (duplicate mention {n})." for n in range(9))
        self.assertEqual(llm.drop_repeats(numbered).count("reseller discount"), 1)
        self.assertEqual(llm.drop_repeats(""), "")

    def test_a_stuck_answer_is_asked_for_once_more(self):
        good = "- Launch moves to 14 March.\n- Marcus owns the Windows installer."
        loop = "- Launch moves to 14 March.\n" + "- Dana will take the screenshots for marketing.\n" * 30

        class Engine:
            def __init__(self, answers):
                self.answers, self.asked = list(answers), []

            def post_json(self, path, payload, timeout):
                self.asked.append(payload)
                text, reason = self.answers.pop(0)
                return {"choices": [{"message": {"content": text}, "finish_reason": reason}]}

        engine_ = Engine([(loop, "length"), (good, "stop")])
        self.assertEqual(llm._ask(engine_, "notes", 500, 5.0), good)
        self.assertEqual(len(engine_.asked), 2)
        self.assertGreater(engine_.asked[1]["dry_multiplier"], engine_.asked[0]["dry_multiplier"])
        self.assertEqual(engine_.asked[0]["reasoning_effort"], "none")

        # Stuck both times: the cleaned first answer is still an answer.
        engine_ = Engine([(loop, "length"), (loop, "length")])
        answer = llm._ask(engine_, "notes", 500, 5.0)
        self.assertEqual(answer.count("screenshots"), 1)
        self.assertIn("14 March", answer)

        # A good answer costs one request, and a line cut off by the limit is dropped.
        cut = "- One thing was decided.\n- Another thing was decided.\n- A third thing.\n- And the fourth was cut in the mid"
        engine_ = Engine([(cut, "length")])
        self.assertEqual(llm._ask(engine_, "notes", 500, 5.0), cut[: cut.rindex("\n")])
        self.assertEqual(len(engine_.asked), 1)

        engine_ = Engine([("", "stop"), ("", "stop")])
        with self.assertRaises(RuntimeError) as caught:
            llm._ask(engine_, "notes", 500, 5.0)
        self.assertIn("returned nothing", str(caught.exception))

    def test_a_long_meeting_is_written_up_from_notes_of_every_part(self):
        lines = [f"**[10:{i // 60:02d}:{i % 60:02d}] Speaker {i % 3 + 1}:** {'word ' * 40}number {i}." for i in range(900)]
        body = "# Planning\n\n" + "\n\n".join(lines)
        asked: list[str] = []
        said: list[str] = []

        class Engine:
            def __init__(self, binary, args, **kwargs):
                self.args = args

            def start(self):
                pass

            def close(self):
                said.append("closed")

            def post_json(self, path, payload, timeout):
                if path == "/tokenize":
                    return {"tokens": [0] * (len(payload["content"]) // 4)}
                text = payload["messages"][1]["content"]
                asked.append(text)
                return {"choices": [{"message": {"content": f"- notes {len(asked)}"}, "finish_reason": "stop"}]}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            binary = root / "llama-server"
            binary.write_text("stub", encoding="utf-8")
            model_file = root / "model.gguf"
            model_file.write_bytes(b"stub")
            with mock.patch.object(llm.engine, "LlamaServer", Engine):
                text = llm.generate_section(body, llm.SUMMARY_PROMPT, "qwen3.5-4b", root=root, binary=binary,
                                            model_file=model_file, on_status=said.append)
        parts = len(asked) - 1
        self.assertGreater(parts, 4)
        self.assertEqual(text, f"- notes {len(asked)}")
        for line in (lines[0], lines[450], lines[-1]):
            self.assertEqual(sum(line in ask for ask in asked[:-1]), 1)
        for ask in asked[:-1]:
            self.assertLess(len(ask) // 4, llm.PART_TOKENS * 1.2)
        for number in range(1, parts + 1):                      # the last reading has the notes of every part
            self.assertIn(f"Part {number} of {parts}:\n- notes {number}", asked[-1])
        self.assertIn("# Planning", asked[-1])
        self.assertIn(llm.SUMMARY_PROMPT, asked[-1])
        self.assertIn(f"Reading part {parts} of {parts} of a long meeting…", said)
        self.assertEqual(said[-1], "closed")

        # A graphics card that will not take the model: the summary is written on the processor.
        starts: list[list[str]] = []

        class NoCard(Engine):
            def start(self):
                starts.append(self.args)
                if "auto" in self.args:
                    raise RuntimeError("Qwen does not fit in the memory that is free right now.")

        said.clear()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "llama-server").write_text("stub", encoding="utf-8")
            (root / "model.gguf").write_bytes(b"stub")
            with mock.patch.object(llm.engine, "LlamaServer", NoCard):
                text = llm.generate_section("**[10:00:01] Me:** Ship it.", llm.SUMMARY_PROMPT, "qwen3.5-4b", root=root,
                                            binary=root / "llama-server", model_file=root / "model.gguf", on_status=said.append)

            class NeverStarts(Engine):
                def start(self):
                    raise RuntimeError("first reason" if "auto" in self.args else "second reason")

            with mock.patch.object(llm.engine, "LlamaServer", NeverStarts):
                with self.assertRaises(RuntimeError) as caught:
                    llm.generate_section("**[10:00:01] Me:** Ship it.", llm.SUMMARY_PROMPT, "qwen3.5-4b", root=root,
                                         binary=root / "llama-server", model_file=root / "model.gguf")
        self.assertTrue(text.startswith("- notes"))
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[1][-4:], ["-ngl", "0", "--device", "none"])
        self.assertTrue(any("on the processor" in line for line in said))
        self.assertEqual(str(caught.exception), "first reason")

        # The notes of a very long recording are kept short enough to be read together.
        self.assertLessEqual(40 * llm.notes_allowance(40, 14000), 14000)
        self.assertEqual(llm.notes_allowance(5, 14000), llm.PART_NOTES_TOKENS)


if __name__ == "__main__":
    unittest.main()
