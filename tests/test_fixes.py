"""Tests for what a review of the app found: damaged files, sleeping laptops, full disks, settings changed
at the same moment, and requests that must be refused before anything is touched."""
from __future__ import annotations

import errno
import http.client
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import launcher
from transcriber import asr, capture, catalog, diarize, paths, runtime, server, session


class _StubASR:
    note = ""

    def __init__(self) -> None:
        self.calls = 0
        self.on_close = lambda: None

    def start(self) -> None:
        pass

    def transcribe_pcm(self, pcm: bytes, **kwargs) -> tuple[str, str]:
        self.calls += 1
        return f"Clip {self.calls}.", "en"

    def close(self) -> None:
        self.on_close()


def _tone(seconds: float, level: int = 8000) -> bytes:
    n = int(seconds * session.RATE)
    return b"".join(struct.pack("<h", int(level * math.sin(2 * math.pi * 300 * i / session.RATE))) for i in range(n))


def _silence(seconds: float) -> bytes:
    return bytes(int(seconds * session.RATE) * 2)


class _FakeStream(capture.AudioStream):
    """Plays what it is given a tenth of a second at a time, and then does as told."""

    def __init__(self, audio: bytes, then: str = "silence", ended: tuple[int, str] = (0, "")):
        self.chunks = [audio[i:i + 3200] for i in range(0, len(audio), 3200)]
        self.then = then            # silence | gone
        self.closed = False
        self._ended = ended

    def play(self, audio: bytes) -> None:
        self.chunks += [audio[i:i + 3200] for i in range(0, len(audio), 3200)]

    def read(self, timeout: float = 0.3) -> bytes | None:
        if self.closed:
            return None
        if self.chunks:
            return self.chunks.pop(0)
        if self.then == "gone":
            return None
        time.sleep(0.02)
        return b""

    def close(self) -> None:
        self.closed = True

    def ended(self) -> tuple[int, str]:
        return self._ended


class _Time:
    """The time module with clocks that can be moved on, as they are when a laptop wakes up."""

    def __init__(self) -> None:
        self.counted = 0.0          # how far time.monotonic() has jumped
        self.shown = 0.0            # how far the clock on the wall has

    def monotonic(self) -> float:
        return time.monotonic() + self.counted

    def time(self) -> float:
        return time.time() + self.shown

    def __getattr__(self, name: str):
        return getattr(time, name)


def _wait(check, seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


class _WithFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def _patch(self, target, name: str, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()


class TestSettings(_WithFolder):
    def test_changes_made_at_the_same_moment_are_all_kept(self):
        changes = [{"my_name": "Sam"}, {"language": "fr"}, {"clean_mode": True}, {"context_prompt": "Kubernetes"},
                   {"keep_audio": True}, {"diarize": False}, {"listen_mode": "mic"}, {"mic_device": "usb"}]
        together = threading.Barrier(len(changes))
        failed: list[BaseException] = []

        def save(change: dict) -> None:
            together.wait(10)
            try:
                for _ in range(10):
                    paths.save_settings(change, self.root)
                    paths.load_settings(self.root)
            except BaseException as err:
                failed.append(err)

        threads = [threading.Thread(target=save, args=(change,)) for change in changes]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(failed, [])
        kept = paths.load_settings(self.root)
        for change in changes:
            for key, value in change.items():
                self.assertEqual(kept[key], value)
        self.assertEqual([p.name for p in self.root.iterdir()], ["settings.json"])

    def test_a_file_that_is_open_elsewhere_is_replaced_a_moment_later(self):
        real, tries = os.replace, []

        def busy_twice(old, new):
            tries.append(old)
            if len(tries) < 3:
                raise PermissionError(13, "in use")
            real(old, new)

        with mock.patch.object(paths.os, "replace", side_effect=busy_twice):
            self.assertEqual(paths.save_settings({"my_name": "Sam"}, self.root)["my_name"], "Sam")
        self.assertEqual(len(tries), 3)
        self.assertEqual(paths.load_settings(self.root)["my_name"], "Sam")

    def test_settings_that_cannot_be_saved_say_so_plainly_and_do_not_stop_a_meeting(self):
        with mock.patch.object(paths, "replace_patiently", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            with self.assertRaises(RuntimeError) as ctx:
                paths.save_settings({"my_name": "Sam"}, self.root)
            plain, details = session.split_details(str(ctx.exception))
            self.assertNotIn("Errno", plain)
            self.assertIn("No space left", details)
            self.assertEqual(list(self.root.iterdir()), [])
            state = server.AppState(root=self.root, asr_server_factory=_StubASR)
            with mock.patch.object(capture, "open_live_stream", return_value=_FakeStream(b"")):
                self.assertIn(state.start_session({"listen_mode": "mic"})["phase"], ("starting", "listening"))
                state.shutdown()

    def test_homebrews_ffmpeg_is_found_without_a_path(self):
        brew = self.root / "homebrew"
        brew.mkdir()
        (brew / "ffmpeg").write_bytes(b"")
        with mock.patch.object(paths.shutil, "which", return_value=None), \
                mock.patch.object(paths, "MAC_TOOL_FOLDERS", (str(self.root / "none"), str(brew))), \
                mock.patch.dict("os.environ", {"VT_FFMPEG": ""}):
            with mock.patch.object(paths.sys, "platform", "darwin"):
                self.assertEqual(paths.find_ffmpeg(self.root), brew / "ffmpeg")
            with mock.patch.object(paths.sys, "platform", "linux"):
                self.assertIsNone(paths.find_ffmpeg(self.root))


class TestNames(unittest.TestCase):
    def test_a_name_is_cut_by_what_it_takes_on_the_disk(self):
        self.assertEqual(session.fit_bytes("call.wav", 200), "call.wav")
        cut = session.fit_bytes("会" * 100, 200)
        self.assertEqual(cut, "会" * 66)
        self.assertEqual(session.fit_bytes("会" * 100 + ".wav", 200, keep_end=True), "会" * 65 + ".wav")
        self.assertLessEqual(len(session.safe_file_stem("𠀋" * 80).encode("utf-8")), 200)

    def test_a_place_in_a_recording_is_written_as_in_its_transcript(self):
        self.assertEqual(session.clock(5025.9), "01:23:45")
        self.assertEqual(session.clock(0), "00:00:00")


class TestMeeting(_WithFolder):
    def _live(self, streams: dict, **kwargs) -> session.MeetingSession:
        """A meeting on made-up devices: for each kind, the streams that opening it gives, one after the other."""
        def fake_open(role: str, device_id: str = "", root: Path | None = None) -> capture.AudioStream:
            made = streams[role].pop(0) if streams[role] else OSError("gone")
            if isinstance(made, Exception):
                raise made
            return made

        self._patch(capture, "open_live_stream", side_effect=fake_open)
        kwargs = {"asr_server_factory": _StubASR, "enable_diarize": False, **kwargs}
        sess = session.MeetingSession(asr_model="cohere-2.0", root=self.root, **kwargs)
        self.addCleanup(lambda: (sess.stop(), _wait(lambda: not sess.running())))
        return sess

    def _finish(self, sess: session.MeetingSession) -> dict:
        sess.stop()
        self.assertTrue(_wait(lambda: not sess.running()))
        return sess.snapshot()

    def test_a_clip_that_cannot_be_saved_does_not_cost_the_words(self):
        two_pieces = _tone(1.0) + _silence(3.5) + _tone(1.0) + _silence(3.5)
        full = self._patch(session, "save_wav", side_effect=OSError(errno.ENOSPC, "No space left on device"))
        sess = self._live({"mic": [_FakeStream(two_pieces)]}, listen_mode="mic", keep_audio=True)
        sess.start()
        self.assertTrue(_wait(lambda: len(sess.lines) == 2))
        snap = self._finish(sess)
        self.assertEqual((snap["phase"], snap["error"], full.call_count), ("done", "", 2))
        self.assertEqual([line["text"] for line in snap["lines"]], ["Clip 1.", "Clip 2."])
        told = [text for text in snap["messages"] if "audio clips could not be saved (the disk is full)" in text]
        self.assertEqual(len(told), 1)

    def test_a_long_name_makes_no_clip_the_disk_refuses(self):
        sess = self._live({"mic": [_FakeStream(_tone(1.0) + _silence(3.5))]}, listen_mode="mic", keep_audio=True,
                          my_name="会" * 60)
        sess.start()
        self.assertTrue(_wait(lambda: sess.lines))
        self._finish(sess)
        self.assertEqual(len(list(paths.meetings_dir(self.root).glob("*.wav"))), 1)

    def _sleep_through(self, counted: float) -> None:
        clocks = _Time()
        self._patch(session, "time", clocks)
        loudness = self._patch(session, "loudness", wraps=session.loudness)
        mic = _FakeStream(_tone(1.0))
        sess = self._live({"mic": [mic]}, listen_mode="mic")
        sess.start()
        self.assertTrue(_wait(lambda: not mic.chunks))
        time.sleep(0.2)
        clocks.counted, clocks.shown = counted, 3600.0      # an hour with the lid closed
        time.sleep(0.2)
        mic.play(_tone(1.0) + _silence(3.5))
        self.assertTrue(_wait(lambda: len(sess.lines) == 2))
        snap = self._finish(sess)
        self.assertEqual((snap["phase"], snap["error"]), ("done", ""))
        self.assertLess(loudness.call_count, 200)           # an hour of silence would be 36,000
        first, second = sess._whens
        self.assertAlmostEqual((second - first).total_seconds(), 3600, delta=6)

    def test_an_hour_asleep_is_not_filled_with_silence_and_the_times_stay_right(self):
        self._sleep_through(counted=3600.0)                 # Windows: the counting clock runs on

    def test_the_times_are_right_where_the_counting_clock_slept_too(self):
        self._sleep_through(counted=0.0)                    # Linux, macOS

    def test_sleep_does_not_count_against_the_speaker_model(self):
        clocks = _Time()
        self._patch(diarize, "time", clocks)
        voices = diarize.Diarizer(root=self.root)
        voices.failed = ""                                  # not installed here; what is tried is its patience
        voices.check(0, True)
        clocks.counted += 3600
        voices.check(0, True)
        self.assertEqual(voices.failed, "")
        for _ in range(11):                                 # looked at all the time, and no answer
            clocks.counted += 10
            voices.check(0, True)
        self.assertIn("stopped answering", voices.failed)

    def test_no_sound_from_the_computer_is_pointed_out_until_there_is_some(self):
        self._patch(session, "SPEAKERS_SILENT_AFTER", 10)
        speakers = _FakeStream(b"")
        sess = self._live({"mic": [_FakeStream(_tone(3.0))], "speakers": [speakers]}, listen_mode="both")
        sess.start()
        self.assertTrue(_wait(lambda: session.NO_COMPUTER_SOUND in sess.snapshot()["messages"]))
        speakers.play(_tone(0.5))
        self.assertTrue(_wait(lambda: session.NO_COMPUTER_SOUND not in sess.snapshot()["messages"]))
        self._finish(sess)

    def test_no_such_hint_while_nobody_speaks_or_without_the_computers_sound(self):
        self._patch(session, "SPEAKERS_SILENT_AFTER", 5)
        for streams, mode in (({"mic": [_FakeStream(b"")], "speakers": [_FakeStream(b"")]}, "both"),
                              ({"mic": [_FakeStream(_tone(3.0))], "speakers": []}, "mic"),
                              ({"mic": [], "speakers": [_FakeStream(b"")]}, "speakers")):
            sess = self._live(streams, listen_mode=mode)
            sess.start()
            self.assertTrue(_wait(lambda: sess.snapshot()["phase"] == "listening"))
            time.sleep(1.2)
            self.assertNotIn(session.NO_COMPUTER_SOUND, self._finish(sess)["messages"])

    def test_a_side_that_does_not_come_back_is_named_with_what_helps(self):
        speakers = _FakeStream(_tone(0.5))
        sess = self._live({"mic": [_FakeStream(_tone(1.0), then="gone")], "speakers": [speakers]}, listen_mode="both")
        sess._stopping.wait = lambda timeout=None: False    # type: ignore[method-assign]    # no seconds between tries
        sess.start()
        self.assertTrue(_wait(lambda: any("could not be reconnected" in text for text in sess.messages)))
        told = sess.messages[-1]
        self.assertIn("The microphone stopped", told)
        self.assertIn("goes on with the computer audio only", told)
        self.assertIn("stop the recording and start it again", told)
        self.assertTrue(sess.running())
        speakers.then = "gone"
        self.assertTrue(_wait(lambda: not sess.running()))
        self.assertTrue(any("nothing left to listen to" in text for text in sess.messages))
        self.assertEqual(sess.snapshot()["phase"], "done")

    def test_a_refused_microphone_is_explained_and_the_meeting_goes_on(self):
        refused = RuntimeError(capture.MIC_REFUSED + "\n\nDetails:\n[Errno -9999] Unanticipated host error")
        sess = self._live({"mic": [refused], "speakers": [_FakeStream(b"")]}, listen_mode="both")
        sess.start()
        self.assertTrue(_wait(lambda: sess.snapshot()["phase"] == "listening"))
        told = next(text for text in self._finish(sess)["messages"] if "microphone" in text)
        self.assertEqual(told, capture.MIC_REFUSED + " The recording goes on with the computer audio only.")

    def test_with_both_refused_the_technical_lines_come_last(self):
        sess = self._live({"mic": [RuntimeError("No microphone.\n\nDetails:\nerror 1")],
                           "speakers": [RuntimeError("No speakers.\n\nDetails:\nerror 2")]}, listen_mode="both")
        sess.start()
        self.assertTrue(_wait(lambda: not sess.running()))
        self.assertEqual(sess.error, "No microphone. No speakers.\n\nDetails:\nerror 1\nerror 2")

    def test_it_is_over_only_when_the_memory_and_the_uploaded_copy_are_gone(self):
        copy = self.root / "upload.wav"
        copy.write_bytes(b"x")
        stub, seen = _StubASR(), []
        self._patch(paths, "find_ffmpeg", return_value=Path("/x/ffmpeg"))
        self._patch(capture, "probe_length", return_value=(1.0, True))
        self._patch(capture, "open_file_stream", return_value=_FakeStream(_tone(1.0), then="gone"))
        sess = session.MeetingSession(asr_model="cohere-2.0", root=self.root, file_path=copy, delete_file_after=True,
                                      enable_diarize=False, asr_server_factory=lambda: stub,
                                      on_change=lambda: seen.append((sess.phase, copy.exists())))
        stub.on_close = lambda: (time.sleep(0.2), seen.append((sess.phase, "closing")))
        sess.start()
        self.assertTrue(_wait(lambda: not sess.running()))
        self.assertTrue(_wait(lambda: seen and seen[-1] == ("done", False)))
        self.assertIn(("stopping", "closing"), seen)
        self.assertNotIn(("done", True), seen)

    def test_an_engine_that_runs_without_the_graphics_card_says_so(self):
        stub = _StubASR()
        stub.note = asr.NO_GRAPHICS_CARD
        self._patch(asr, "ASRServer", return_value=stub)
        sess = self._live({"mic": [_FakeStream(b"")]}, listen_mode="mic", asr_server_factory=None)
        sess.start()
        self.assertTrue(_wait(lambda: sess.snapshot()["phase"] == "listening"))
        self.assertIn(asr.NO_GRAPHICS_CARD, self._finish(sess)["messages"])


class TestDamagedRecordings(_WithFolder):
    def _write_down(self, stream: capture.AudioStream, length: tuple[float, bool]) -> dict:
        with mock.patch.object(paths, "find_ffmpeg", return_value=Path("/x/ffmpeg")), \
                mock.patch.object(capture, "probe_length", return_value=length), \
                mock.patch.object(capture, "open_file_stream", return_value=stream):
            return self._run(self.root / "call.mp3")

    def _run(self, path: Path) -> dict:
        sess = session.MeetingSession(asr_model="cohere-2.0", root=self.root, file_path=path, enable_diarize=False,
                                      asr_server_factory=_StubASR)
        sess.start()
        self.assertTrue(_wait(lambda: not sess.running(), 60))
        return sess.snapshot()

    def test_nothing_that_can_be_read_is_not_called_silence(self):
        snap = self._write_down(_FakeStream(b"", "gone", (183, "moov atom not found")), (0.0, False))
        self.assertEqual((snap["phase"], snap["file"]), ("error", ""))
        self.assertEqual(snap["error"], session.UNREADABLE + "\n\nDetails:\nmoov atom not found")

    def test_a_file_that_breaks_off_keeps_its_transcript_and_says_where(self):
        for ended, length in (((1, "I/O error"), (0.0, False)), ((0, "partial file"), (60.0, True)),
                              ((0, "Error during demuxing: Invalid data"), (0.0, False))):
            snap = self._write_down(_FakeStream(_tone(2.0), "gone", ended), length)
            self.assertEqual((snap["phase"], len(snap["lines"])), ("error", 1))
            self.assertIn("could only be read up to 00:00:02.", snap["error"])
            self.assertTrue(snap["error"].endswith("\n\nDetails:\n" + ended[1]))
            self.assertTrue(Path(snap["transcript"]).is_file())

    def test_a_recording_is_heard_to_its_last_sound(self):
        heard: list[int] = []

        class Listening(_StubASR):
            def transcribe_pcm(self, pcm: bytes, **kwargs) -> tuple[str, str]:
                heard.append(len(pcm))
                return super().transcribe_pcm(pcm, **kwargs)

        # 2.04 seconds: the last 0.04 fill no tenth of a second, and a word may end in them.
        with mock.patch.object(paths, "find_ffmpeg", return_value=Path("/x/ffmpeg")), \
                mock.patch.object(capture, "probe_length", return_value=(2.04, True)), \
                mock.patch.object(capture, "open_file_stream", return_value=_FakeStream(_tone(2.04), "gone")):
            sess = session.MeetingSession(asr_model="cohere-2.0", root=self.root, file_path=self.root / "call.mp3",
                                          enable_diarize=False, asr_server_factory=Listening)
            sess.start()
            self.assertTrue(_wait(lambda: not sess.running(), 60))
        self.assertEqual((sess.snapshot()["phase"], sess.snapshot()["error"]), ("done", ""))
        self.assertGreaterEqual(sum(heard), len(_tone(2.04)))

    def test_a_short_file_without_a_complaint_gets_a_hint_only(self):
        snap = self._write_down(_FakeStream(_tone(2.0), "gone"), (60.0, True))
        self.assertEqual((snap["phase"], snap["error"]), ("done", ""))
        self.assertTrue(any("ends at 00:00:02, but the file should be 00:01:00 long" in text for text in snap["messages"]))

    def test_a_good_file_and_a_guessed_length_raise_no_alarm(self):
        for ended, length in (((0, "Header missing"), (2.0, True)), ((0, "Header missing"), (60.0, False)), ((0, ""), (0.0, False))):
            snap = self._write_down(_FakeStream(_tone(2.0), "gone", ended), length)
            self.assertEqual((snap["phase"], snap["error"], len(snap["lines"])), ("done", "", 1))
            self.assertFalse(any("ends at" in text for text in snap["messages"]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed on PATH")
    def test_real_damaged_files(self):
        whole = self.root / "whole.flac"
        subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=40",
                        str(whole)], check=True, stdin=subprocess.DEVNULL, timeout=60)
        half = self.root / "half.flac"
        half.write_bytes(whole.read_bytes()[:whole.stat().st_size // 2])
        text = self.root / "text.mp3"
        text.write_text("This is no recording.", encoding="utf-8")

        good = self._run(whole)
        self.assertEqual((good["phase"], good["error"]), ("done", ""))
        broken = self._run(half)
        self.assertGreaterEqual(len(broken["lines"]), 1)
        # Whether FFmpeg complains about the missing half differs between its versions.
        self.assertRegex(broken["error"] + "\n".join(broken["messages"]), r"(could only be read up to|ends at) 00:00:[12]\d")
        none = self._run(text)
        self.assertEqual((none["phase"], session.split_details(none["error"])[0]), ("error", session.UNREADABLE))


class _FakePyAudio(types.ModuleType):
    """PyAudioWPatch without Windows: it notices when two threads are inside PortAudio at once."""

    paWASAPI, paInt16, paContinue = 13, 8, 0

    def __init__(self) -> None:
        super().__init__("pyaudiowpatch")
        self.inside = self.most = 0
        self.refuse: Exception | None = None
        module = self

        class PyAudio:
            def __init__(self) -> None:
                module._enter()

            def terminate(self) -> None:
                module._enter()

            def get_host_api_info_by_type(self, _which: int) -> dict:
                return {"index": 0, "defaultInputDevice": 0, "defaultOutputDevice": 1}

            def get_device_count(self) -> int:
                return 2

            def get_device_info_by_index(self, idx: int) -> dict:
                module._enter()
                return {"index": idx, "hostApi": 0, "maxInputChannels": 1, "defaultSampleRate": 16000.0,
                        "name": ["Headset", "Speakers [Loopback]"][idx], "isLoopbackDevice": idx == 1}

            def open(self, **_kwargs):
                module._enter()
                if module.refuse:
                    raise module.refuse
                return mock.Mock()

        self.PyAudio = PyAudio

    def _enter(self) -> None:
        self.inside += 1
        self.most = max(self.most, self.inside)
        time.sleep(0.002)
        self.inside -= 1


class TestCapture(unittest.TestCase):
    def test_portaudio_is_used_by_one_thread_at_a_time(self):
        fake = _FakePyAudio()
        with mock.patch.dict(sys.modules, {"pyaudiowpatch": fake}):
            listed: list[dict] = []

            def list_devices() -> None:
                for _ in range(5):
                    listed.append(capture._list_windows_wasapi_devices())

            def record() -> None:
                for _ in range(5):
                    capture.WasapiAudioStream(loopback=False).close()

            threads = [threading.Thread(target=job) for job in (list_devices, record, list_devices, record)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
        self.assertEqual((len(listed), fake.most), (10, 1))
        self.assertEqual(listed[0]["mics"], [{"id": "Headset", "label": "Headset"}])
        self.assertEqual(listed[0]["speakers"], [{"id": "Speakers [Loopback]", "label": "Speakers"}])

    def test_a_microphone_windows_refuses_leads_to_its_privacy_settings(self):
        fake = _FakePyAudio()
        fake.refuse = OSError(-9999, "Unanticipated host error")
        with mock.patch.dict(sys.modules, {"pyaudiowpatch": fake}):
            for loopback, expected in ((False, capture.MIC_REFUSED), (True, capture.SPEAKERS_REFUSED)):
                with self.assertRaises(RuntimeError) as ctx:
                    capture.WasapiAudioStream(loopback=loopback)
                plain, details = session.split_details(str(ctx.exception))
                self.assertEqual(plain, expected)
                self.assertIn("Unanticipated host error", details)
        self.assertIn("Privacy & security > Microphone", capture.MIC_REFUSED)

    def test_listing_devices_never_raises_and_its_notes_are_plain(self):
        crash = OSError("PortAudio not initialized")
        with mock.patch.object(capture, "_list_windows_wasapi_devices", side_effect=crash), \
                mock.patch.object(capture, "_list_macos_devices", side_effect=crash), \
                mock.patch.object(capture, "_list_linux_devices", side_effect=crash):
            self.assertEqual(capture.list_audio_devices(), {"mics": [], "speakers": [], "note": capture.DEVICES_UNKNOWN})
        with mock.patch.dict(sys.modules, {"pyaudiowpatch": None}), \
                mock.patch.object(capture.shutil, "which", return_value=None), \
                mock.patch.object(capture.paths, "find_ffmpeg", return_value=None):
            notes = [capture._list_windows_wasapi_devices()["note"], capture._list_linux_devices()["note"],
                     capture._list_macos_devices()["note"]]
        for note in notes:
            first = note.split(". ")[0]
            self.assertIn("because", first)
            for word in ("pactl", "pip", "PATH", "brew", "PyAudio"):
                self.assertNotIn(word, first)

    def _child(self, code: str) -> capture.SubprocessAudioStream:
        return capture.SubprocessAudioStream([sys.executable, "-c", code])

    def test_how_a_program_ended_is_known_with_its_last_words(self):
        stream = self._child("import sys; sys.stdout.buffer.write(bytes(6400)); sys.stdout.flush(); "
                             "sys.stderr.write('bad header\\n'); sys.exit(3)")
        got = b""
        while (chunk := stream.read(timeout=10)) is not None:
            got += chunk
        self.assertEqual((len(got), stream.ended()), (6400, (3, "bad header")))
        stream.close()

    def test_after_stop_nothing_waits_on_a_queue_nobody_reads(self):
        stream = self._child("import sys\nwhile True: sys.stdout.buffer.write(bytes(32768))")
        self.assertTrue(_wait(stream._queue.full, 30))
        stream.close()
        stream._reader.join(10)
        self.assertFalse(stream._reader.is_alive())
        while (chunk := stream.read(timeout=0.1)) is not None:
            self.assertTrue(chunk)


class TestServer(_WithFolder):
    def setUp(self):
        super().setUp()
        self.httpd, self.state = server.create_server(port=0, root=self.root, asr_server_factory=_StubASR)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (self.state.shutdown(), self.httpd.shutdown(), self.httpd.server_close()))

    def _req(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=15)
        try:
            conn.request(method, path, body=body, headers={"X-VT": "1", **(headers or {})})
            answer = conn.getresponse()
            raw = answer.read()
        finally:
            conn.close()
        try:
            return answer.status, json.loads(raw)
        except ValueError:
            return answer.status, {}

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        return self._req("POST", path, json.dumps(payload).encode())

    def _record(self) -> str:
        """Start a meeting on a made-up microphone; returns its file's name once the file is there."""
        self._patch(capture, "open_live_stream", return_value=_FakeStream(_tone(1.0) + _silence(3.5)))
        self.assertEqual(self._post("/api/session/start", {"listen_mode": "mic"})[0], 200)
        sess = self.state.current_session
        assert sess is not None
        self.assertTrue(_wait(lambda: sess.lines and sess.transcript_path and sess.transcript_path.is_file()))
        return sess.transcript_path.name

    def test_a_path_to_another_computer_is_refused_before_the_disk_is_touched(self):
        with mock.patch.object(Path, "resolve", side_effect=AssertionError("the disk was touched")):
            for path in ("/%5C%5Cevil.example%5Cshare%5Cx.png", "/x%5Cy.png", "/C:/Windows/win.ini", "/x%00.png"):
                code, answer = self._req("GET", path)
                self.assertEqual((code, answer), (404, {"error": "Not found."}), path)
        self.assertEqual(self._req("GET", "/")[0], 200)

    def test_an_origin_that_makes_no_sense_is_refused_with_an_answer(self):
        for origin in ("http://127.0.0.1:port", "http://127.0.0.1:999999", "http://[::1", "null"):
            self.assertEqual(self._req("POST", "/api/settings", b"{}", {"Origin": origin})[0], 403, origin)

    def test_a_meeting_being_written_cannot_be_renamed_or_deleted(self):
        name = self._record()
        for path, body in (("title", {"title": "Budget"}), ("rename", {"names": {"Me": "Sam"}}), ("delete", {})):
            code, answer = self._post(f"/api/meeting/{path}", {"file": name, **body})
            self.assertEqual((code, answer["error"]), (409, server.STILL_WRITING), path)
        self.assertEqual(self._post("/api/session/stop", {})[0], 200)
        self.assertTrue(_wait(lambda: not self.state.is_running()))
        self.assertEqual(self._post("/api/meeting/title", {"file": name, "title": "Budget"}), (200, {"title": "Budget"}))
        self.assertEqual(self._post("/api/meeting/rename", {"file": name, "names": {"Me": "Sam"}})[0], 200)
        parsed = session.read_transcript(paths.meetings_dir(self.root) / name)
        self.assertEqual((parsed["title"], parsed["people"]), ("Budget", ["Sam"]))

    def test_a_linked_data_folder_does_not_get_around_that(self):
        link = self.root / "link"
        real = self.root / "real"
        real.mkdir()
        try:
            link.symlink_to(real, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("links cannot be made here")
        self.state.root = link
        name = self._record()
        self.assertEqual(self._post("/api/meeting/delete", {"file": name})[0], 409)
        self.assertTrue((real / "meetings" / name).is_file())

    def test_a_recording_with_a_very_long_name_is_taken_in(self):
        self._patch(paths, "find_ffmpeg", return_value=Path("/x/ffmpeg"))
        self._patch(capture, "probe_length", return_value=(1.0, True))
        self._patch(capture, "open_file_stream", return_value=_FakeStream(_tone(1.0), then="gone"))
        name = "会议" * 60 + ".wav"
        code, answer = self._req("POST", "/api/session/upload?diarize=0&keep_audio=1", b"x" * 100,
                                 {"X-VT-Filename": "%E4%BC%9A%E8%AE%AE" * 60 + ".wav"})
        self.assertEqual(code, 200, answer)
        self.assertTrue(_wait(lambda: not self.state.is_running()))
        live = self._req("GET", "/api/state")[1]["live"]
        self.assertEqual((live["phase"], live["title"], len(live["lines"])), ("done", f"# {name}", 1))
        self.assertEqual(len(list(paths.meetings_dir(self.root).glob("*.wav"))), 1)
        self.assertEqual(list(paths.uploads_dir(self.root).iterdir()), [])


class _SlowSession:
    """A meeting with parts still to write down, which takes a while for each, or gets stuck."""

    def __init__(self, parts: int, each: float):
        self.parts, self.each = parts, each
        self.stopped = 0.0

    def stop(self) -> None:
        self.stopped = time.monotonic()

    def _done(self) -> int:
        return int((time.monotonic() - self.stopped) / self.each) if self.stopped else 0

    def work_left(self) -> tuple[int, int]:
        return max(0, self.parts - self._done()), 0

    def running(self) -> bool:
        return self._done() < self.parts


class TestQuit(_WithFolder):
    def _quit(self, sess: _SlowSession) -> float:
        state = server.AppState(root=self.root)
        state.current_session = sess        # type: ignore[assignment]
        begun = time.monotonic()
        with mock.patch.object(server, "QUIT_PATIENCE", 1.5):
            state.shutdown()
        return time.monotonic() - begun

    def test_quitting_waits_while_the_transcript_gets_on(self):
        slow = _SlowSession(parts=6, each=0.5)
        self.assertGreater(self._quit(slow), 2.5)       # longer than its patience for no progress at all
        self.assertFalse(slow.running())

    def test_quitting_does_not_wait_for_ever(self):
        stuck = _SlowSession(parts=2, each=1000.0)
        self.assertLess(self._quit(stuck), 10)
        self.assertTrue(stuck.running())

    def test_quitting_from_the_page_is_answered_at_once(self):
        httpd, state = server.create_server(port=0, root=self.root)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        state.current_session = _SlowSession(parts=1, each=1000.0)      # type: ignore[assignment]
        state.on_quit = lambda: time.sleep(5)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
            begun = time.monotonic()
            conn.request("POST", "/api/quit", body=b"{}", headers={"X-VT": "1"})
            self.assertEqual(json.loads(conn.getresponse().read()), {"ok": True, "finishing": True})
            self.assertLess(time.monotonic() - begun, 3)
            conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestLibraryPath(unittest.TestCase):
    def test_a_built_linux_app_gives_its_children_the_systems_libraries(self):
        def after(platform: str, frozen: bool, env: dict[str, str]) -> str | None:
            with mock.patch.dict(os.environ, env), mock.patch.object(sys, "platform", platform), \
                    mock.patch.object(sys, "frozen", frozen, create=True):
                launcher._restore_library_path()
                return os.environ.get("LD_LIBRARY_PATH")

        inside = {"LD_LIBRARY_PATH": "/app/_internal"}
        with mock.patch.dict(os.environ):
            os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
            self.assertIsNone(after("linux", True, inside))
            self.assertEqual(after("linux", True, {**inside, "LD_LIBRARY_PATH_ORIG": "/opt/mine"}), "/opt/mine")
            self.assertEqual(after("linux", False, inside), "/app/_internal")
            self.assertEqual(after("darwin", True, inside), "/app/_internal")

    def test_a_built_app_that_starts_itself_as_the_helper_sets_its_libraries_up_again(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for command, expected in (([sys.executable, "--diarize-worker", "x"], "1"), (["/env/bin/python", "x"], None)):
                with mock.patch.object(catalog, "installed_files", return_value={"dir": "x"}), \
                        mock.patch.object(runtime, "worker_command", return_value=command), \
                        mock.patch.object(sys, "frozen", True, create=True), \
                        mock.patch.object(diarize.subprocess, "Popen", side_effect=OSError("not here")) as started:
                    diarize.Diarizer(root=Path(tmp))
                self.assertEqual(started.call_args.kwargs["env"].get("PYINSTALLER_RESET_ENVIRONMENT"), expected)


@unittest.skipIf(sys.platform == "win32", "the stand-in engine is a script, which Windows cannot start")
class TestWithoutTheGraphicsCard(_WithFolder):
    def _server(self, works_with: str) -> asr.ASRServer:
        """An engine that writes down how it was started and runs only with the given number of layers."""
        engine = self.root / "llama-server"
        engine.write_text(f"""#!/usr/bin/env python3
import http.server, socketserver, sys
http.server.HTTPServer.server_bind = socketserver.TCPServer.server_bind
layers = sys.argv[sys.argv.index("-ngl") + 1]
with open({str(self.root / "starts")!r}, "a") as out:
    out.write(" ".join(sys.argv[1:]) + "\\n")
if layers != {works_with!r}:
    sys.exit("driver trouble with " + layers)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"status":"ok"}}')
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
""", encoding="utf-8")
        os.chmod(engine, 0o755)
        for name in ("model.gguf", "mmproj.gguf"):
            (self.root / name).write_bytes(b"stub")
        made = asr.ASRServer("cohere-2.0", root=self.root, binary=engine, model_file=self.root / "model.gguf",
                             mmproj_file=self.root / "mmproj.gguf", startup_timeout=20)
        self.addCleanup(made.close)
        return made

    def _starts(self) -> list[str]:
        return (self.root / "starts").read_text(encoding="utf-8").splitlines()

    def test_the_processor_is_tried_when_the_graphics_card_fails(self):
        made = self._server(works_with="0")
        made.start()
        self.assertEqual(made.note, asr.NO_GRAPHICS_CARD)
        first, second = self._starts()
        self.assertIn("-ngl auto", first)
        self.assertIn("-ngl 0 --device none --no-mmproj-offload", second)
        self.assertIn("--mmproj", second)

    def test_no_note_when_all_is_well(self):
        made = self._server(works_with="auto")
        made.start()
        self.assertEqual((made.note, len(self._starts())), ("", 1))

    def test_when_both_fail_the_first_reason_is_given(self):
        made = self._server(works_with="never")
        with self.assertRaises(RuntimeError) as ctx:
            made.start()
        self.assertIn("driver trouble with auto", str(ctx.exception))
        self.assertEqual((made.note, len(self._starts())), ("", 2))

    def test_stop_is_not_answered_with_a_second_start(self):
        made = self._server(works_with="0")
        made.close()
        with self.assertRaises(RuntimeError):
            made.start()
        self.assertEqual(len(self._starts()), 1)


if __name__ == "__main__":
    unittest.main()
