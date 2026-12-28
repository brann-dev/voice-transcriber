"""Tests for a meeting from Start to the saved transcript: stopping early, devices that go away,
what the page is told while it runs, and what the server refuses."""
from __future__ import annotations

import datetime
import json
import math
import queue
import re
import shutil
import socket
import struct
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from transcriber import asr, capture, llm, paths, server, session


class _StubASR:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    def transcribe_pcm(self, pcm: bytes, **kwargs) -> tuple[str, str]:
        self.calls += 1
        return f"Clip {self.calls}\nsecond line.", "en"

    def close(self) -> None:
        self.closed = True


def _tone(seconds: float, level: int = 8000) -> bytes:
    n = int(seconds * session.RATE)
    return b"".join(struct.pack("<h", int(level * math.sin(2 * math.pi * 300 * i / session.RATE))) for i in range(n))


class _FakeStream(capture.AudioStream):
    """A microphone that plays what it is given, a tenth of a second at a time, then does as told."""

    def __init__(self, audio: bytes, then: str = "silence"):
        self._chunks = [audio[i:i + 3200] for i in range(0, len(audio), 3200)]
        self._then = then           # silence | gone
        self.closed = False

    def read(self, timeout: float = 0.3) -> bytes | None:
        if self.closed:
            return None
        if self._chunks:
            return self._chunks.pop(0)
        if self._then == "gone":
            return None
        time.sleep(0.02)
        return b""

    def close(self) -> None:
        self.closed = True


def _wait(check, seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


class TestTranscriptFiles(unittest.TestCase):
    def test_a_models_own_headings_cannot_break_the_transcript_apart(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            path = paths.meetings_dir(root) / "2026-12-01_0900.md"
            path.write_text("# Meeting, 01 December 2026, 09:00\n\n**[09:00:01] Me:** Ship it Friday.\n", encoding="utf-8")
            written = "# Summary\n\n## Decisions\n- Ship on Friday\n\n## Action items\n- Me: tell the team"
            with mock.patch.object(llm, "generate_section", return_value=written):
                session.add_llm_section(path.name, "Summary", llm.SUMMARY_PROMPT, "qwen3.5-4b", root=root)
                session.add_llm_section(path.name, "Status notes", "notes", "qwen3.5-4b", root=root)
                session.add_llm_section(path.name, "Summary", llm.SUMMARY_PROMPT, "qwen3.5-4b", root=root)
            parsed = session.read_transcript(path)
            self.assertEqual(sorted(parsed["sections"]), ["Status notes", "Summary"])
            self.assertIn("### Decisions", parsed["sections"]["Summary"])
            self.assertIn("### Action items", parsed["sections"]["Summary"])
            self.assertEqual(len(parsed["lines"]), 1)
            self.assertEqual(len(re.findall(r"^## Summary$", path.read_text(encoding="utf-8"), re.M)), 1)

    def test_a_meeting_can_be_given_a_name(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            path = paths.meetings_dir(root) / "2026-12-01_0900.md"
            path.write_text("# Meeting, 01 December 2026, 09:00\n\n**[09:00:01] Me:** Hello.\n", encoding="utf-8")
            self.assertEqual(session.rename_title(path.name, "  ## Budget review\n", root), "Budget review")
            parsed = session.read_transcript(path)
            self.assertEqual((parsed["title"], len(parsed["lines"])), ("Budget review", 1))
            with self.assertRaises(ValueError):
                session.rename_title(path.name, "   ", root)
            with self.assertRaises(ValueError):
                session.rename_title("../outside.md", "x", root)

    def test_meetings_are_listed_by_when_they_were_held_not_when_they_were_last_touched(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            folder = paths.meetings_dir(root)
            (folder / "2026-12-02_1400.md").write_text("# Later\n\n**[14:00:01] Me:** Two.\n", encoding="utf-8")
            (folder / "2026-12-01_0900.md").write_text("# Earlier\n\n**[09:00:01] Me:** One.\n", encoding="utf-8")
            session.rename_speakers("2026-12-01_0900.md", {"Me": "Sam"}, root)      # touches the older one last
            listed = session.list_transcripts(root)
            self.assertEqual([item["title"] for item in listed], ["Later", "Earlier"])
            self.assertTrue(listed[1]["when"].startswith("01 Dec 2026"))
            self.assertEqual(list(folder.glob(".*")), [])        # no half-written spare left behind

    def test_lines_stay_in_order_when_a_meeting_runs_past_midnight(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            sess = session.MeetingSession(asr_model="cohere-2.0", root=root, asr_server_factory=_StubASR)
            sess.transcript_path = paths.meetings_dir(root) / "late.md"
            sess.title = "# Late"
            for when, text in ((datetime.datetime(2026, 12, 2, 0, 0, 5), "after midnight"),
                               (datetime.datetime(2026, 12, 1, 23, 59, 50), "before midnight")):
                sess.lines.append({"time": f"{when:%H:%M:%S}", "who": "Me", "text": text})
                sess._whens.append(when)
            sess._write_markdown()
            texts = [line["text"] for line in session.read_transcript(sess.transcript_path)["lines"]]
            self.assertEqual(texts, ["before midnight", "after midnight"])

    def test_small_helpers(self):
        self.assertEqual(session.level_of(0), 0.0)
        self.assertEqual(session.level_of(32768), 1.0)
        self.assertLess(session.level_of(300), session.level_of(3000))
        self.assertEqual(session.safe_file_stem('Ana: "the boss"?'), "Ana_ _the boss__")
        self.assertEqual(session.safe_file_stem("CON"), "CON_")
        self.assertEqual(session.safe_file_stem("Zoë. "), "Zoë")


class TestLiveMeeting(unittest.TestCase):
    def _session(self, root: Path, opened: list, **kwargs) -> session.MeetingSession:
        def fake_open(role: str, device_id: str = "", root: Path | None = None) -> capture.AudioStream:
            made = opened.pop(0)
            if isinstance(made, Exception):
                raise made
            return made

        patcher = mock.patch.object(capture, "open_live_stream", side_effect=fake_open)
        patcher.start()
        self.addCleanup(patcher.stop)
        return session.MeetingSession(asr_model="cohere-2.0", root=root, asr_server_factory=_StubASR,
                                      enable_diarize=False, **kwargs)

    def test_a_meeting_is_written_down_and_the_page_hears_of_every_line(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            deltas: list[dict] = []
            levels: list[dict] = []
            sess = self._session(Path(tmp), [_FakeStream(_tone(2.0))], listen_mode="mic", my_name="Sam",
                                 on_live=deltas.append, on_levels=levels.append)
            sess.start()
            self.assertTrue(_wait(lambda: sess.snapshot()["phase"] == "listening" and levels))
            time.sleep(0.5)
            sess.stop()
            self.assertTrue(_wait(lambda: not sess.running()))
            snap = sess.snapshot()
            self.assertEqual((snap["phase"], snap["error"], snap["kind"]), ("done", "", "live"))
            self.assertEqual(snap["lines"], [{"time": snap["lines"][0]["time"], "who": "Sam", "text": "Clip 1 second line."}])
            self.assertEqual(snap["pending"], 0)
            self.assertEqual(snap["levels"], {"mic": None, "speakers": None})
            self.assertTrue(any(level["mic"] and level["mic"] > 0.5 for level in levels))
            with_line = [delta for delta in deltas if delta["lines"]]
            self.assertEqual(len(with_line), 1)
            self.assertEqual((with_line[0]["from"], with_line[0]["count"]), (0, 1))
            self.assertIn("**[", Path(snap["transcript"]).read_text(encoding="utf-8"))

    def test_nothing_said_leaves_no_empty_transcript(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            sess = self._session(root, [_FakeStream(b"")], listen_mode="mic")
            sess.start()
            self.assertTrue(_wait(lambda: sess.snapshot()["phase"] == "listening"))
            sess.stop()
            self.assertTrue(_wait(lambda: not sess.running()))
            snap = sess.snapshot()
            self.assertEqual((snap["phase"], snap["file"], snap["error"]), ("done", "", ""))
            self.assertEqual(snap["messages"][-1], session.NOTHING_HEARD)
            self.assertEqual(session.list_transcripts(root), [])

    def test_stop_while_the_model_is_loading_ends_quietly(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            loaded = threading.Event()
            stub = _StubASR()

            def slow_factory() -> _StubASR:
                loaded.wait(10)
                return stub

            sess = session.MeetingSession(asr_model="cohere-2.0", root=root, asr_server_factory=slow_factory, listen_mode="mic")
            sess.start()
            self.assertTrue(_wait(lambda: sess.messages))
            sess.stop()
            self.assertEqual(sess.snapshot()["phase"], "stopping")
            self.assertTrue(sess.running())
            loaded.set()
            self.assertTrue(_wait(lambda: not sess.running()))
            snap = sess.snapshot()
            self.assertEqual((snap["phase"], snap["error"], snap["file"]), ("done", "", ""))
            self.assertTrue(stub.closed)
            self.assertEqual(session.list_transcripts(root), [])

    def test_one_source_that_cannot_be_opened_does_not_cost_the_meeting(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            sess = self._session(Path(tmp), [RuntimeError("No microphone was found."), _FakeStream(_tone(1.5))],
                                 listen_mode="both")
            sess.start()
            self.assertTrue(_wait(lambda: sess.snapshot()["phase"] == "listening"))
            time.sleep(0.4)
            sess.stop()
            self.assertTrue(_wait(lambda: not sess.running()))
            snap = sess.snapshot()
            self.assertEqual((snap["phase"], snap["error"]), ("done", ""))
            self.assertEqual([line["who"] for line in snap["lines"]], ["Them"])
            self.assertTrue(any("microphone could not be opened" in text and "computer audio only" in text
                                for text in snap["messages"]))

    def test_with_nothing_to_listen_to_the_reason_is_given(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            sess = self._session(Path(tmp), [RuntimeError("No microphone was found.")], listen_mode="mic")
            sess.start()
            self.assertTrue(_wait(lambda: not sess.running()))
            snap = sess.snapshot()
            self.assertEqual((snap["phase"], snap["error"], snap["file"]), ("error", "No microphone was found.", ""))

    def test_a_device_that_goes_away_is_reconnected(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            first, second = _FakeStream(_tone(1.0), then="gone"), _FakeStream(_tone(1.0))
            sess = self._session(Path(tmp), [first, second], listen_mode="mic")
            sess.start()
            self.assertTrue(_wait(lambda: any("Reconnected" in text for text in sess.snapshot()["messages"]), 10))
            self.assertTrue(first.closed)
            time.sleep(0.4)
            sess.stop()
            self.assertTrue(_wait(lambda: not sess.running()))
            snap = sess.snapshot()
            self.assertEqual((snap["phase"], snap["error"]), ("done", ""))
            self.assertGreaterEqual(len(snap["lines"]), 1)
            self.assertTrue(second.closed)


class TestServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.stub = _StubASR()
        self._start(asr_server_factory=lambda: self.stub)

    def _start(self, **kwargs) -> None:
        self.httpd, self.state = server.create_server(port=0, root=self.root, **kwargs)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

    def _stop(self) -> None:
        self.state.shutdown()
        self.httpd.shutdown()
        self.httpd.server_close()

    def tearDown(self):
        self._stop()
        self.tmp.cleanup()

    def _req(self, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict, dict]:
        hdrs = {"X-VT": "1", "Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(self.base + path, data=body, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw, code, got = resp.read(), resp.status, dict(resp.headers)
        except urllib.error.HTTPError as err:
            raw, code, got = err.read(), err.code, dict(err.headers)
            err.close()
        try:
            return code, json.loads(raw), got
        except ValueError:
            return code, {"raw": raw}, got

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        code, data, _ = self._req(path, json.dumps(payload).encode())
        return code, data

    def test_the_state_says_what_setup_still_needs(self):
        code, snap, _ = self._req("/api/state")
        self.assertEqual(code, 200)
        self.assertIn("items", snap["quick_setup"])
        self.assertIsInstance(snap["quick_setup"]["ready"], bool)
        self.assertEqual(snap["can_quit"], False)
        self.assertRegex(snap["version"], r"^\d+\.\d+\.\d+")
        self.assertEqual(set(snap["hardware"]["diarize_runtime"]), {"available", "source", "missing"})
        for key in ("queue", "batch_done", "batch_total", "indeterminate"):
            self.assertIn(key, snap["download"])

    def test_a_second_start_of_the_app_can_find_this_one(self):
        with urllib.request.urlopen(f"{self.base}/api/ping", timeout=5) as resp:
            self.assertEqual(json.loads(resp.read())["app"], "voice-transcriber")

    def test_page_files_are_served_as_what_they_are(self):
        static = Path(self.tmp.name) / "static"
        (static / "assets").mkdir(parents=True)
        (static / "index.html").write_text("<!doctype html><title>Voice Transcriber</title>", encoding="utf-8")
        (static / "assets" / "app.js").write_text("export {}", encoding="utf-8")
        (static / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
        self._stop()
        with mock.patch.dict("os.environ", {"VT_STATIC_DIR": str(static)}):
            self._start()
        code, _, headers = self._req("/assets/app.js")
        self.assertEqual((code, headers["Content-Type"]), (200, "text/javascript; charset=utf-8"))
        self.assertEqual(self._req("/favicon.svg")[2]["Content-Type"], "image/svg+xml")
        self.assertEqual(self._req("/assets/gone.js")[0], 404)          # never the page under a script's name
        code, _, headers = self._req("/anything/else")
        self.assertEqual(code, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertEqual(self._req("/api/nothing-here")[0], 404)

    def test_a_recording_cannot_start_before_setup_and_says_where_to_go(self):
        self._stop()
        self._start()                                   # the real thing: no stand-in for the speech model
        with mock.patch.object(paths, "find_llama_server", return_value=None):
            code, data = self._post("/api/session/start", {"listen_mode": "mic"})
        self.assertEqual(code, 409)
        self.assertIn("Setup", data["error"])
        with mock.patch.object(paths, "find_llama_server", return_value=Path("/x/llama-server")):
            code, data = self._post("/api/session/start", {"listen_mode": "mic", "asr_model": "cohere-2.0-nano"})
        self.assertEqual(code, 409)
        self.assertIn("not downloaded yet", data["error"])
        self.assertFalse(self.state.is_running())

    def test_only_recordings_are_taken_in_and_a_refusal_can_be_read(self):
        code, data, _ = self._req("/api/session/upload", b"x" * 300_000, {"X-VT-Filename": "report.pdf"})
        self.assertEqual(code, 400)
        self.assertIn("audio or video", data["error"])
        self.assertEqual(self._req("/api/state")[0], 200)
        self.assertEqual(list(paths.uploads_dir(self.root).iterdir()), [])

    def test_half_an_upload_is_thrown_away(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed on PATH")
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as sock:
            sock.sendall(
                b"POST /api/session/upload HTTP/1.1\r\nHost: 127.0.0.1\r\nX-VT: 1\r\nX-VT-Filename: call.wav\r\n"
                b"Content-Type: application/octet-stream\r\nContent-Length: 500000\r\n\r\n" + b"\0" * 1000)
            sock.shutdown(socket.SHUT_WR)
            answer = b""
            while chunk := sock.recv(65536):
                answer += chunk
        self.assertIn(b" 400 ", answer.split(b"\r\n", 1)[0])
        self.assertIn(b"did not arrive completely", answer)
        self.assertEqual(list(paths.uploads_dir(self.root).iterdir()), [])
        self.assertFalse(self.state.is_running())

    def test_a_silent_recording_leaves_no_transcript_and_says_so(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed on PATH")
        events: queue.Queue[tuple[str, str]] = queue.Queue()

        def listen() -> None:
            with urllib.request.urlopen(f"{self.base}/api/events", timeout=30) as resp:
                name = ""
                for raw in resp:
                    line = raw.decode("utf-8").rstrip("\n")
                    if line.startswith("event: "):
                        name = line[7:]
                    elif line.startswith("data: "):
                        events.put((name, line[6:]))

        threading.Thread(target=listen, daemon=True).start()
        self.assertEqual(events.get(timeout=5), ("update", "1"))
        code, started, _ = self._req("/api/session/upload?diarize=0", asr.pcm_to_wav_bytes(bytes(2 * 32000)),
                                     {"X-VT-Filename": "quiet.wav", "Content-Type": "application/octet-stream"})
        self.assertEqual((code, started["kind"]), (200, "file"))
        self.assertTrue(_wait(lambda: not self.state.is_running()))
        live = self._req("/api/state")[1]["live"]
        self.assertEqual((live["phase"], live["file"], live["messages"][-1]), ("done", "", session.NOTHING_IN_FILE))
        self.assertEqual(self._req("/api/state")[1]["meetings"], [])
        seen = []
        while not events.empty():
            seen.append(events.get())
        told = [json.loads(data) for name, data in seen if name == "live"]
        self.assertTrue(told and all(item["id"] == live["id"] for item in told))

    def test_nothing_that_needs_the_memory_runs_beside_a_recording(self):
        release = threading.Event()

        def slow_factory() -> _StubASR:
            release.wait(10)
            return self.stub

        self.state.asr_server_factory = slow_factory
        with mock.patch.object(capture, "open_live_stream", return_value=_FakeStream(b"")):
            code, _ = self._post("/api/session/start", {"listen_mode": "mic"})
            self.assertEqual(code, 200)
            path = paths.meetings_dir(self.root) / "2026-12-01_0900.md"
            path.write_text("# Old\n\n**[09:00:01] Me:** Hello.\n", encoding="utf-8")
            code, data = self._post("/api/meeting/summarize", {"file": path.name})
            self.assertEqual((code, data["error"]), (409, server.BUSY_RECORDING))
            self.assertEqual(self._post("/api/session/start", {"listen_mode": "mic"})[0], 409)
            self.assertEqual(self._post("/api/runtime/install", {"runtime": "llama-server"})[0], 409)
            self.assertEqual(self._post("/api/models/delete", {"model_id": "cohere-2.0"})[0], 409)
            self.assertEqual(self._post("/api/session/stop", {})[1]["phase"], "stopping")
            release.set()
            self.assertTrue(_wait(lambda: not self.state.is_running()))

    def test_quit_ends_the_app_only_where_something_can_end_it(self):
        code, data = self._post("/api/quit", {})
        self.assertEqual(code, 409)
        asked = threading.Event()
        self.state.on_quit = asked.set
        self.assertTrue(self._req("/api/state")[1]["can_quit"])
        self.assertEqual(self._post("/api/quit", {})[0], 200)
        self.assertTrue(asked.wait(5))

    def test_a_meeting_is_renamed_through_the_page(self):
        path = paths.meetings_dir(self.root) / "2026-12-01_0900.md"
        path.write_text("# Meeting\n\n**[09:00:01] Me:** Hello.\n", encoding="utf-8")
        self.assertEqual(self._post("/api/meeting/title", {"file": path.name, "title": "Kick-off"}), (200, {"title": "Kick-off"}))
        self.assertEqual(self._req("/api/state")[1]["meetings"][0]["title"], "Kick-off")
        self.assertEqual(self._post("/api/meeting/title", {"file": "nope.md", "title": "x"})[0], 400)

    def test_a_tab_that_falls_behind_is_told_to_ask_again(self):
        bus = server.EventBus()
        slow = bus.subscribe()
        for n in range(400):
            bus.publish("levels", {"mic": n})
        got = []
        while not slow.empty():
            got.append(slow.get_nowait())
        self.assertLess(len(got), 300)
        self.assertEqual(got[0], ("update", "1"))
        self.assertEqual(json.loads(got[-1][1]), {"mic": 399})


if __name__ == "__main__":
    unittest.main()
