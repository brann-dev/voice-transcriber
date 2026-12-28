"""Tests for hardware recommendations, Hugging Face file selection, GitHub asset matching, and downloads."""
from __future__ import annotations

import http.server
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

from transcriber import catalog, downloader


class TestCatalogAndDownloader(unittest.TestCase):
    def test_recommendations_adapt_to_hardware_tier(self):
        full = catalog.recommended_ids({"tier": "gpu_full"})
        self.assertIn("cohere-2.0", full)
        self.assertIn("qwen3-asr-1.7b", full)
        self.assertIn("qwen3.5-4b", full)

        compact = catalog.recommended_ids({"tier": "gpu_compact"})
        self.assertIn("cohere-2.0-nano", compact)
        self.assertIn("qwen3-asr-0.6b", compact)
        self.assertIn("qwen3.5-4b", compact)

        cpu = catalog.recommended_ids({"tier": "cpu_light"})
        self.assertIn("cohere-2.0-nano", cpu)
        self.assertIn("qwen3-asr-0.6b", cpu)
        self.assertNotIn("qwen3.5-4b", cpu)

    def test_select_hf_files_for_gguf_and_diarize(self):
        asr_tree = [
            {"type": "file", "path": "README.md", "size": 100},
            {"type": "file", "path": "cohere-transcribe-2.0-Q4_K_M.gguf", "size": 1000},
            {"type": "file", "path": "cohere-transcribe-2.0-Q8_0.gguf", "size": 2000},
            {"type": "file", "path": "mmproj-cohere-transcribe-2.0-Q8_0.gguf", "size": 500},
        ]
        chosen, main_f, mm_f = downloader.select_hf_files(catalog.MODEL_BY_ID["cohere-2.0"], asr_tree)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(main_f, "cohere-transcribe-2.0-Q8_0.gguf")
        self.assertEqual(mm_f, "mmproj-cohere-transcribe-2.0-Q8_0.gguf")

        llm_tree = [
            {"type": "file", "path": "Qwen3.5-4B-Q8_0.gguf", "size": 4000},
            {"type": "file", "path": "Qwen3.5-4B-Q4_K_M.gguf", "size": 3000},
        ]
        chosen, main_f, mm_f = downloader.select_hf_files(catalog.MODEL_BY_ID["qwen3.5-4b"], llm_tree)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(main_f, "Qwen3.5-4B-Q4_K_M.gguf")
        self.assertEqual(mm_f, "")

        diar_tree = [
            {"type": "file", "path": "config.json", "size": 200},
            {"type": "file", "path": "model.safetensors", "size": 9000},
            {"type": "file", "path": ".gitattributes", "size": 50},
        ]
        chosen, _, _ = downloader.select_hf_files(catalog.MODEL_BY_ID["nemotron-3-diarization"], diar_tree)
        self.assertEqual({f["path"] for f in chosen}, {"config.json", "model.safetensors"})

    def test_select_llama_release_assets_windows_cuda_and_fallbacks(self):
        assets = [
            {"name": "llama-b9999-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cuda.zip"},
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cudart.zip"},
            {"name": "llama-b9999-bin-win-vulkan-x64.zip", "browser_download_url": "https://example/vulkan.zip"},
            {"name": "llama-b9999-bin-macos-arm64.tar.gz", "browser_download_url": "https://example/mac.tar.gz"},
            {"name": "llama-b9999-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://example/linux.tar.gz"},
        ]
        win_cuda = downloader.select_llama_release_assets(assets, "windows-x64", "cuda")
        self.assertEqual([a["name"] for a in win_cuda], [
            "llama-b9999-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
        ])
        win_cpu = downloader.select_llama_release_assets(assets, "windows-x64", "cpu")
        self.assertEqual([a["name"] for a in win_cpu], ["llama-b9999-bin-win-vulkan-x64.zip"])
        mac = downloader.select_llama_release_assets(assets, "macos-arm64", "metal")
        self.assertEqual([a["name"] for a in mac], ["llama-b9999-bin-macos-arm64.tar.gz"])
        linux = downloader.select_llama_release_assets(assets, "linux-x64", "cpu")
        self.assertEqual([a["name"] for a in linux], ["llama-b9999-bin-ubuntu-x64.tar.gz"])

    def test_safe_extract_rejects_path_traversal(self):
        import io
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_zip = root / "evil.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.txt", "boom")
            out = root / "out"
            out.mkdir()
            with self.assertRaises(RuntimeError):
                downloader._safe_extract_archive(bad_zip, out)

            # Safe relative SONAME symlink in .tar.gz succeeds
            good_tar = root / "good.tar.gz"
            with tarfile.open(good_tar, "w:gz") as tf:
                data = b"elf-lib"
                info = tarfile.TarInfo("build/libllama.so.0.1")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
                sym = tarfile.TarInfo("build/libllama.so.0")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "libllama.so.0.1"
                tf.addfile(sym)
            good_out = root / "good_out"
            good_out.mkdir()
            downloader._safe_extract_archive(good_tar, good_out)
            self.assertTrue((good_out / "build/libllama.so.0").is_symlink())

            # Escaping symlink in .tar.gz is rejected
            bad_tar = root / "bad.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                sym = tarfile.TarInfo("build/evil.so")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "../../../../etc/passwd"
                tf.addfile(sym)
            bad_out = root / "bad_out"
            bad_out.mkdir()
            with self.assertRaises(RuntimeError):
                downloader._safe_extract_archive(bad_tar, bad_out)

    def test_download_file_streams_and_resumes(self):
        payload = b"0123456789" * 1000

        class RangeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                rng = self.headers.get("Range", "")
                if rng.startswith("bytes="):
                    start = int(rng.split("=")[1].split("-")[0])
                    chunk = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/model.gguf"
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "model.gguf"
                dest.with_suffix(".gguf.part").write_bytes(payload[:2500])
                seen_prog: list[tuple[int, int]] = []
                got = downloader.download_file(url, dest, on_progress=lambda d, t: seen_prog.append((d, t)))
                self.assertEqual(got, len(payload))
                self.assertEqual(dest.read_bytes(), payload)
                self.assertFalse(dest.with_suffix(".gguf.part").exists())
                self.assertTrue(seen_prog)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_installed_files_fallback_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = catalog.model_folder("cohere-2.0", root)
            folder.mkdir(parents=True)
            (folder / "cohere-transcribe-2.0-Q8_0.gguf").write_bytes(b"a")
            (folder / "mmproj-cohere-transcribe-2.0-Q8_0.gguf").write_bytes(b"b")
            found = catalog.installed_files("cohere-2.0", root)
            self.assertIsNotNone(found)
            assert found is not None
            self.assertTrue(found["model_file"].endswith("cohere-transcribe-2.0-Q8_0.gguf"))
            self.assertTrue(found["mmproj_file"].endswith("mmproj-cohere-transcribe-2.0-Q8_0.gguf"))


if __name__ == "__main__":
    unittest.main()
