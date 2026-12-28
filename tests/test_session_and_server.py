"""End-to-end tests for MeetingSession, HTTP/SSE server, file upload, speaker rename, and LLM summary."""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from transcriber import asr, llm, paths, server, session


class _StubASR:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.closed = False

    def transcribe_pcm(self, pcm: bytes, **kwargs) -> tuple[str, str]:
        self.calls.append({"bytes": len(pcm), **kwargs})
        return f"Transcribed clip {len(self.calls)}.", kwargs.get("language") or "en"

    def close(self) -> None:
        self.closed = True


def _make_speech_like_wav(seconds: float = 2.0) -> bytes:
    samples = bytearray()
    n = int(seconds * session.RATE)
    for i in range(n):
        val = int(8000 * math.sin(2 * math.pi * 300 * i / session.RATE))
        samples += struct.pack("<h", val)
    return asr.pcm_to_wav_bytes(bytes(samples))


class TestSessionAndServer(unittest.TestCase):
    def _req(self, base: str, path: str, *, method: str = "GET", body: bytes | None = None, headers: dict[str, str] | None = None):
        hdrs = {"X-VT": "1", **(headers or {})}
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{base}{path}", data=body, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            try:
                return err.code, err.read()
            finally:
                err.close()

    def test_security_headers_and_static_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            httpd, state = server.create_server(port=0, root=Path(tmp))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                # Missing X-VT header is rejected on API routes
                req = urllib.request.Request(f"{base}/api/state")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

                # Cross-origin POST is rejected
                code, _ = self._req(
                    base, "/api/settings", method="POST", body=b"{}",
                    headers={"Origin": "https://evil.example"},
                )
                self.assertEqual(code, 403)

                # Valid GET /api/state works
                code, raw = self._req(base, "/api/state")
                self.assertEqual(code, 200)
                snap = json.loads(raw.decode("utf-8"))
                self.assertIn("hardware", snap)
                self.assertIn("catalog", snap)
                self.assertEqual(snap["meetings"], [])

                # Valid GET /api/metrics returns live RAM/GPU/storage snapshot
                code, raw_m = self._req(base, "/api/metrics")
                self.assertEqual(code, 200)
                metrics = json.loads(raw_m.decode("utf-8"))
                self.assertIn("ram", metrics)
                self.assertIn("gpus", metrics)
                self.assertIn("engine_status", metrics)

                # Built static index.html is served with CSP header
                with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("Content-Security-Policy", resp.headers)
                    self.assertIn(b"Voice Transcriber", resp.read())
            finally:
                state.shutdown()
                httpd.shutdown()
                httpd.server_close()

    def test_upload_transcribe_rename_search_export_and_delete(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed on PATH")
        stub = _StubASR()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            httpd, state = server.create_server(port=0, root=root, asr_server_factory=lambda: stub)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                wav = _make_speech_like_wav(seconds=2.0)
                code, raw = self._req(
                    base,
                    "/api/session/upload?asr_model=cohere-2.0&clean_mode=1&language=en&diarize=0&keep_audio=1",
                    method="POST",
                    body=wav,
                    headers={"X-VT-Filename": "demo-call.wav", "Content-Type": "application/octet-stream"},
                )
                self.assertEqual(code, 200, raw.decode("utf-8", errors="replace"))

                # Wait for file transcription to finish
                deadline = time.monotonic() + 15.0
                live = None
                while time.monotonic() < deadline:
                    _, raw_state = self._req(base, "/api/state")
                    live = json.loads(raw_state.decode("utf-8"))["live"]
                    if live and live["phase"] in ("done", "error"):
                        break
                    time.sleep(0.1)
                self.assertIsNotNone(live)
                assert live is not None
                self.assertEqual(live["phase"], "done", live.get("error"))
                self.assertEqual(live["title"], "# demo-call.wav")
                self.assertTrue(stub.closed)
                self.assertEqual(len(live["lines"]), 1)
                self.assertEqual(live["lines"][0]["text"], "Transcribed clip 1.")
                self.assertTrue(stub.calls[0]["clean"])
                self.assertEqual(stub.calls[0]["language"], "en")
                # Temporary uploaded copy is automatically cleaned up
                self.assertEqual(list(paths.uploads_dir(root).iterdir()), [])
                fname = live["file"]

                # Second upload in the same minute never overwrites the first transcript
                code2, _ = self._req(
                    base,
                    "/api/session/upload?asr_model=cohere-2.0&diarize=0",
                    method="POST",
                    body=wav,
                    headers={"X-VT-Filename": "demo-call.wav", "Content-Type": "application/octet-stream"},
                )
                self.assertEqual(code2, 200)
                deadline2 = time.monotonic() + 15.0
                live2 = None
                while time.monotonic() < deadline2:
                    _, raw_state = self._req(base, "/api/state")
                    live2 = json.loads(raw_state.decode("utf-8"))["live"]
                    if live2 and live2["id"] != live["id"] and live2["phase"] in ("done", "error"):
                        break
                    time.sleep(0.1)
                self.assertIsNotNone(live2)
                assert live2 is not None
                self.assertEqual(live2["phase"], "done")
                self.assertNotEqual(live2["file"], fname)
                self._req(base, "/api/meeting/delete", method="POST", body=json.dumps({"file": live2["file"]}).encode())

                # Search transcripts
                code, raw = self._req(base, "/api/meetings?q=Transcribed")
                self.assertEqual(code, 200)
                self.assertEqual(len(json.loads(raw)), 1)

                # Rename "Them" -> "Alex"
                code, raw = self._req(
                    base, "/api/meeting/rename", method="POST",
                    body=json.dumps({"file": fname, "names": {"Them": "Alex"}}).encode(),
                )
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(raw)["changed"]["Them"], 1)

                # Export as plain .txt
                with urllib.request.urlopen(f"{base}/api/meeting/export?file={fname}&format=txt", timeout=5) as resp:
                    exported = resp.read().decode("utf-8")
                self.assertIn("Alex: Transcribed clip 1.", exported)

                # Custom notes prompt saves and restores cleanly
                code, raw = self._req(
                    base, "/api/settings", method="POST",
                    body=json.dumps({"my_name": "Jordan", "notes_prompt": "Custom bullet format"}).encode(),
                )
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(raw)["notes_prompt"], "Custom bullet format")

                # Delete transcript + kept wav clips
                code, _ = self._req(base, "/api/meeting/delete", method="POST", body=json.dumps({"file": fname}).encode())
                self.assertEqual(code, 200)
                self.assertEqual(session.list_transcripts(root), [])
                self.assertEqual(list(paths.meetings_dir(root).glob("*.wav")), [])
            finally:
                state.shutdown()
                httpd.shutdown()
                httpd.server_close()

    @unittest.skipIf(sys.platform == "win32", "the stand-in engine is a script, which Windows cannot start")
    def test_local_llm_generate_section_and_shutdown(self):
        fake = """#!/usr/bin/env python3
import http.server, json, socketserver, sys
http.server.HTTPServer.server_bind = socketserver.TCPServer.server_bind
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        out = json.dumps({"choices": [{"message": {"content": "- Decided to ship v0.1"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "llama-server"
            fake_bin.write_text(fake, encoding="utf-8")
            os.chmod(fake_bin, 0o755)
            model_file = root / "qwen3.5-4b.gguf"
            model_file.write_bytes(b"stub")

            summary = llm.generate_section(
                "**[10:00:01] Me:** Let's ship v0.1 tomorrow.",
                llm.SUMMARY_PROMPT,
                "qwen3.5-4b",
                root=root,
                binary=fake_bin,
                model_file=model_file,
                startup_timeout=10,
            )
            self.assertEqual(summary, "- Decided to ship v0.1")


if __name__ == "__main__":
    unittest.main()
