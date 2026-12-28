"""Unit and lifecycle tests for transcriber.asr."""
from __future__ import annotations

import http.server
import io
import json
import os
import struct
import tempfile
import threading
import sys
import unittest
import wave
from pathlib import Path

from transcriber import asr


class TestASR(unittest.TestCase):
    def test_validate_language(self):
        self.assertEqual(asr.validate_language("cohere-2.0", ""), "")
        self.assertEqual(asr.validate_language("cohere-2.0", " EN "), "en")
        self.assertEqual(asr.validate_language("qwen3-asr-1.7b", "ru"), "ru")
        with self.assertRaises(ValueError):
            asr.validate_language("cohere-2.0", "ru")
        with self.assertRaises(ValueError):
            asr.validate_language("qwen3-asr-1.7b", "bad;lang")

    def test_split_pcm_chunks_and_wav_encoding(self):
        rate = asr.RATE
        self.assertEqual(asr.split_pcm_chunks(b"\x00\x00" * 511, rate=rate), [])
        loud = struct.pack("<h", 5000) * rate
        quiet = struct.pack("<h", 0) * (rate // 10 * 3)
        pcm = loud * 25 + quiet + loud * 24 + struct.pack("<h", 5000) * (rate // 10 * 7)
        chunks = asr.split_pcm_chunks(pcm, rate=rate, max_seconds=28, search_seconds=5)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(b"".join(chunks), pcm)
        self.assertAlmostEqual(len(chunks[0]) / (rate * 2), 25.0, delta=0.25)

        wav_bytes = asr.pcm_to_wav_bytes(chunks[0][:rate * 2])
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, rate))

    def test_transcribe_cohere_and_qwen_requests(self):
        seen: list[tuple[str, str, bytes]] = []

        class Stub(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                seen.append((self.path, self.headers.get("Content-Type", ""), raw))
                if self.path == "/v1/chat/completions":
                    reply = json.dumps({"choices": [{"message": {"content": "clean reply"}}]}).encode()
                elif b'name="prompt"' in raw:
                    reply = json.dumps({"text": "language English<asr_text>hello Anirudh"}).encode()
                else:
                    reply = json.dumps({"text": "verbatim reply"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            wav = asr.pcm_to_wav_bytes(b"\x00\x00" * 1600)

            text, lang = asr.transcribe_wav_via_server(url, wav, family="cohere", language="en", clean=False)
            self.assertEqual((text, lang), ("verbatim reply", "en"))
            self.assertEqual(seen[-1][0], "/v1/audio/transcriptions")

            text, lang = asr.transcribe_wav_via_server(url, wav, family="cohere", language="fr", clean=True)
            self.assertEqual((text, lang), ("clean reply", "fr"))
            body = json.loads(seen[-1][2].decode("utf-8"))
            self.assertEqual(body["messages"][0]["content"], "<|clean|><|fr|>")

            text, lang = asr.transcribe_wav_via_server(
                url, wav, family="qwen_asr", context_prompt="Anirudh, Kubernetes"
            )
            self.assertEqual((text, lang), ("hello Anirudh", "English"))
            self.assertIn(b"Anirudh, Kubernetes", seen[-1][2])
        finally:
            srv.shutdown()
            srv.server_close()

    @unittest.skipIf(sys.platform == "win32", "the stand-in engine is a script, which Windows cannot start")
    def test_asr_server_lifecycle_chunking_and_crash_recovery(self):
        fake = """#!/usr/bin/env python3
import http.server, json, socketserver, sys
http.server.HTTPServer.server_bind = socketserver.TCPServer.server_bind
port = int(sys.argv[sys.argv.index("--port") + 1])
n = 0
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        global n
        n += 1
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        out = json.dumps({"text": f"part-{n}"}).encode()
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
            mf = root / "cohere-transcribe-2.0-Q8_0.gguf"
            mm = root / "mmproj-cohere-transcribe-2.0-Q8_0.gguf"
            mf.write_bytes(b"stub")
            mm.write_bytes(b"stub")

            with asr.ASRServer("cohere-2.0", root=root, binary=fake_bin, model_file=mf, mmproj_file=mm, startup_timeout=10) as s:
                text, _ = s.transcribe_pcm(b"\x00\x00" * (asr.RATE * 38), language="en")
                self.assertEqual(text, "part-1 part-2")
                old_pid = s.proc.pid
                s.proc.kill()
                s.proc.wait(timeout=5)
                text2, _ = s.transcribe_pcm(b"\x00\x00" * 1600)
                self.assertEqual(text2, "part-1")
                self.assertNotEqual(s.proc.pid, old_pid)
            self.assertIsNone(s.proc)


if __name__ == "__main__":
    unittest.main()
