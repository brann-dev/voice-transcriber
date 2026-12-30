"""TinyASR: its language packs in the catalog, their download, and the program that runs them.

The program itself (vt-tinyasr) is built with Rust and is not there when these tests run, so a
stand-in written in Python speaks its part: the lines and bytes described at the top of
native/tinyasr-runner/src/main.rs.
"""
from __future__ import annotations

import gzip
import hashlib
import http.server
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from transcriber import asr, catalog, downloader, paths, server, session, tinyasr

PACK = "tinyasr-en-ru-uk"

# What vt-tinyasr does, as far as the app can tell. It "hears" what the audio's first bytes spell.
STAND_IN = textwrap.dedent('''
    import os, sys, time
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    mode = os.environ.get("STAND_IN", "")
    if mode == "unreadable":
        out.write(b"failed model file: bad magic\\n"); out.flush(); sys.exit(2)
    if mode == "crash":
        sys.stderr.write("thread 'main' panicked\\n"); sys.exit(134)
    if mode == "other-program":
        out.write(b"ready 99 10 en\\n"); out.flush()
    else:
        out.write(b"ready 1 10 en,ru,uk\\n"); out.flush()
    count_file = os.environ.get("STAND_IN_COUNT", "")
    def die():
        os.close(1)             # as Windows has it: the pipe is seen to close a moment before the program has gone
        time.sleep(0.3)
        os._exit(134)
    while True:
        fields = inp.readline().decode().split()
        if not fields or fields == ["quit"]:
            sys.exit(0)
        _, lang, beam, hints, audio = fields
        hints, audio = inp.read(int(hints)), inp.read(int(audio))
        if count_file:
            asked = int(open(count_file).read() or 0) + 1 if os.path.exists(count_file) else 1
            open(count_file, "w").write(str(asked))
            if mode == "dies-once" and asked == 1:
                die()
        if mode == "dies":
            die()
        if mode == "stuck":
            time.sleep(30)
        if lang not in ("en", "ru", "uk"):
            body = b"this model does not have the language given"
            out.write(b"no %d\\n" % len(body) + body + b"\\n"); out.flush(); continue
        heard = audio.rstrip(b"\\x00").decode("ascii", "replace")
        body = ("[%s|%s|%d] %s" % (lang, hints.decode().replace("\\n", "+"), len(audio), heard)).encode()
        out.write(("ok %s %d\\n" % (lang, len(body))).encode() + body + b"\\n"); out.flush()
''')


class _StandIn(tinyasr.TinyASRServer):
    """TinyASRServer, started with the stand-in in place of vt-tinyasr."""
    script = ""

    def _command(self, model_file: str, vad_file: str) -> list[str]:
        return [sys.executable, self.script, "serve", model_file, vad_file, str(self.threads)]


def _install(root: Path, model_id: str = PACK) -> Path:
    """Put a pack's two files where a download would."""
    folder = catalog.model_folder(model_id, root)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{catalog.tinyasr_pack(catalog.MODEL_BY_ID[model_id])}.tzf").write_bytes(b"model")
    (folder / catalog.TINYASR_VAD).write_bytes(b"vad")
    return folder


def _speech(words: str) -> bytes:
    """Audio the stand-in "hears" as words: long enough to count as sound, an even number of bytes."""
    return words.encode("ascii").ljust(2048, b"\x00")


class TestPacksInTheCatalog(unittest.TestCase):
    def test_every_pack_has_a_name_languages_and_a_folder_of_its_own(self):
        packs = catalog.TINYASR_MODELS
        self.assertEqual(len(packs), 37)
        self.assertEqual(len({spec.id for spec in catalog.MODELS}), len(catalog.MODELS))
        self.assertEqual(len({spec.name for spec in catalog.MODELS}), len(catalog.MODELS))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            self.assertEqual(len({catalog.model_folder(spec.id, Path(tmp)) for spec in packs}), len(packs))
        for spec in packs:
            self.assertEqual((spec.kind, spec.family, spec.min_vram_gb), ("asr", "tinyasr", 0.0))
            # The session names a recording after its model, and the page finds the model by that name.
            self.assertTrue(spec.name.split(" (")[0].startswith("TinyASR "))
            self.assertNotIn(" · ", spec.name)
            self.assertTrue(0.03 < spec.size_gb < 0.05, spec.size_gb)
            self.assertTrue(spec.language_options)
            self.assertEqual(spec.revision, catalog.TINYASR_REVISION)
            for code, label in spec.language_options:
                self.assertIn(catalog.base_language(code), catalog.LANGUAGE_NAMES, code)
                self.assertNotEqual(label, code)
        codes = [code for spec in packs for code, _ in spec.language_options]
        self.assertEqual(len({catalog.base_language(code) for code in codes}), 73)
        self.assertEqual(codes.count("en"), 1)      # English is offered in one pack only, as on Telegram's own page

    def test_the_library_and_the_models_are_named_together(self):
        build = (Path(__file__).resolve().parent.parent / "packaging" / "build_tinyasr.py").read_text(encoding="utf-8")
        self.assertRegex(build, r'SOURCE_COMMIT = "[0-9a-f]{40}"')
        self.assertRegex(catalog.TINYASR_REVISION, r"^[0-9a-f]{40}$")

    def test_a_pack_writes_in_the_language_asked_for_or_in_its_first(self):
        english, chinese = catalog.MODEL_BY_ID[PACK], catalog.MODEL_BY_ID["tinyasr-zh"]
        nordic, slavic = catalog.MODEL_BY_ID["tinyasr-nl-sv-no-da-is-af"], catalog.MODEL_BY_ID["tinyasr-bg-sr-hr-bs-sl-mk"]
        self.assertEqual(catalog.pack_language(english, ""), "en")          # "auto-detect" of another model
        self.assertEqual(catalog.pack_language(english, "de"), "en")        # a language this pack lacks
        self.assertEqual(catalog.pack_language(english, " RU "), "ru")
        self.assertEqual(catalog.pack_language(chinese, "zh"), "zh-Hans")
        self.assertEqual(catalog.pack_language(chinese, "zh-hant"), "zh-Hant")     # settings are kept in small letters
        self.assertEqual(catalog.pack_language(nordic, "no-bokmål"), "no-Bokmål")
        self.assertEqual(catalog.pack_language(nordic, "no"), "no-Bokmål")
        self.assertEqual(catalog.pack_language(slavic, "sr-latn"), "sr_latn")
        self.assertEqual(asr.validate_language(PACK, ""), "en")
        self.assertEqual(asr.validate_language(PACK, "uk"), "uk")
        self.assertEqual(asr.validate_language("cohere-2.0", ""), "")       # the others still detect it themselves
        self.assertEqual(catalog.language_label("ar-EG"), "Arabic (Egyptian)")
        self.assertEqual(catalog.language_label("yue"), "Cantonese")

    def test_a_pack_counts_as_installed_only_with_its_model_and_the_voice_detector(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self.assertIsNone(catalog.installed_files(PACK, root))
            folder = _install(root)
            found = catalog.installed_files(PACK, root)
            self.assertEqual(Path(found["model_file"]).name, "en-ru-uk.tzf")
            self.assertEqual(Path(found["vad_file"]).name, "silero_vad.onnx")
            self.assertIsNone(catalog.installed_files("tinyasr-fr-de", root))       # another pack, another folder
            (folder / "silero_vad.onnx").unlink()
            self.assertIsNone(catalog.installed_files(PACK, root))

    def test_quick_setup_keeps_a_pack_that_is_there_and_never_picks_one_itself(self):
        hw = {"tier": "cpu_light", "backend": "cpu", "platform_tag": "linux-x64", "llama_server": "", "ffmpeg": ""}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self.assertIn("model:cohere-2.0-nano", [item["target"] for item in catalog.quick_setup_plan(hw, root)["items"]])
            self.assertFalse(any(spec.family == "tinyasr" for spec in catalog.MODELS if spec.id in catalog.recommended_ids(hw)))
            _install(root)
            items = {item["target"]: item for item in catalog.quick_setup_plan(hw, root)["items"]}
            self.assertTrue(items[f"model:{PACK}"]["done"])
            self.assertEqual(items[f"model:{PACK}"]["label"], "TinyASR English, Russian, Ukrainian")
            self.assertNotIn("model:cohere-2.0-nano", items)

    def test_a_computer_set_up_with_a_pack_is_not_asked_for_the_engine(self):
        hw = {"tier": "cpu_light", "backend": "cpu", "platform_tag": "linux-x64", "llama_server": "", "ffmpeg": "/bin/ffmpeg"}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self.assertIn("runtime:llama-server", [item["target"] for item in catalog.quick_setup_plan(hw, root)["items"]])
            _install(root)
            targets = [item["target"] for item in catalog.quick_setup_plan(hw, root)["items"]]
            self.assertNotIn("runtime:llama-server", targets)
            self.assertIn(f"model:{catalog.DIARIZE_ID}", targets)
            # An engine that is there already stays on the list, as done.
            with_engine = catalog.quick_setup_plan({**hw, "llama_server": "/bin/llama-server"}, root)["items"]
            self.assertTrue(next(item for item in with_engine if item["target"] == "runtime:llama-server")["done"])
            # A larger speech model beside the pack needs the engine again.
            folder = catalog.model_folder("cohere-2.0-nano", root)
            folder.mkdir(parents=True)
            (folder / "cohere-transcribe-2.0-nano-Q8_0.gguf").write_bytes(b"gguf")
            (folder / "mmproj-cohere-transcribe-2.0-nano-Q8_0.gguf").write_bytes(b"gguf")
            self.assertIsNotNone(catalog.installed_files("cohere-2.0-nano", root))
            self.assertIn("runtime:llama-server", [item["target"] for item in catalog.quick_setup_plan(hw, root)["items"]])

    def test_summaries_added_to_such_a_computer_bring_the_engine_along(self):
        hw = {"tier": "cpu_light", "backend": "cpu", "platform_tag": "linux-x64", "llama_server": "", "ffmpeg": "/bin/ffmpeg"}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _install(root)
            manager = downloader.DownloadManager(root=root)
            asked: list[list[str]] = []
            with mock.patch.object(downloader.hardware, "detect_hardware", lambda root=None: dict(hw)), \
                    mock.patch.object(paths, "find_llama_server", lambda root=None: None), \
                    mock.patch.object(manager, "_enqueue", lambda jobs: asked.append([job[0] for job in jobs]) or {}):
                manager.start_quick_setup()
                manager.start_quick_setup(["model:qwen3.5-4b"])
            self.assertNotIn("runtime:llama-server", asked[0])
            self.assertEqual(asked[1][0], "runtime:llama-server")
            self.assertIn("model:qwen3.5-4b", asked[1])


class _Hub(http.server.BaseHTTPRequestHandler):
    """Hugging Face, as far as a pack's download goes."""
    files: dict[str, bytes] = {}
    asked: list[str] = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        _Hub.asked.append(self.path)
        rev = catalog.TINYASR_REVISION
        if self.path == f"/api/models/{catalog.TINYASR_REPO}/tree/{rev}/models":
            body = json.dumps([
                {"type": "file", "path": f"models/{name}", "size": len(data), "lfs": {"oid": hashlib.sha256(data).hexdigest()}}
                for name, data in _Hub.files.items()
            ]).encode()
        elif self.path.startswith(f"/{catalog.TINYASR_REPO}/resolve/{rev}/models/"):
            body = _Hub.files.get(self.path.rsplit("/", 1)[1], b"")
        else:
            body = b""
        if not body:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestPackDownload(unittest.TestCase):
    def setUp(self):
        _Hub.asked = []
        _Hub.files = {"en-ru-uk.tzf.gz": gzip.compress(b"TZF7" + bytes(5000)),
                      "silero_vad.onnx.gz": gzip.compress(b"onnx" + bytes(900)),
                      "fr-de.tzf.gz": gzip.compress(b"another pack")}
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        for patch in (mock.patch.object(downloader, "HF_API", f"{base}/api/models"),
                      mock.patch.object(downloader, "HF_RESOLVE", base),
                      mock.patch.object(paths, "find_tinyasr", lambda: Path(sys.executable))):
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def _run(self, manager: downloader.DownloadManager, model_id: str = PACK) -> dict:
        manager.start_model(model_id)
        deadline = time.monotonic() + 20
        while manager.snapshot()["active"] and time.monotonic() < deadline:
            time.sleep(0.01)
        return manager.snapshot()

    def test_a_pack_is_fetched_from_its_fixed_revision_and_unpacked(self):
        done = self._run(downloader.DownloadManager(root=self.root))
        self.assertEqual((done["phase"], done["error"]), ("done", ""))
        folder = catalog.model_folder(PACK, self.root)
        self.assertEqual((folder / "en-ru-uk.tzf").read_bytes(), b"TZF7" + bytes(5000))
        self.assertEqual((folder / "silero_vad.onnx").read_bytes(), b"onnx" + bytes(900))
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["en-ru-uk.tzf", "silero_vad.onnx"])
        self.assertTrue(all(catalog.TINYASR_REVISION in path for path in _Hub.asked), _Hub.asked)
        self.assertIsNotNone(catalog.installed_files(PACK, self.root))

    def test_removing_one_pack_leaves_the_others(self):
        manager = downloader.DownloadManager(root=self.root)
        self._run(manager)
        self._run(manager, "tinyasr-fr-de")
        manager.delete_model(PACK)
        self.assertIsNone(catalog.installed_files(PACK, self.root))
        self.assertIsNotNone(catalog.installed_files("tinyasr-fr-de", self.root))

    def test_a_damaged_download_is_never_installed(self):
        _Hub.files["en-ru-uk.tzf.gz"] = _Hub.files["en-ru-uk.tzf.gz"][:-40]      # cut short on the server itself
        done = self._run(downloader.DownloadManager(root=self.root))
        self.assertEqual(done["phase"], "error")
        self.assertIn("damaged", done["error"])
        self.assertIsNone(catalog.installed_files(PACK, self.root))
        self.assertFalse((catalog.model_folder(PACK, self.root) / "en-ru-uk.tzf.gz").exists())     # fetched anew next time

    def test_a_pack_that_is_no_longer_published_says_so(self):
        del _Hub.files["en-ru-uk.tzf.gz"]
        done = self._run(downloader.DownloadManager(root=self.root))
        self.assertEqual(done["phase"], "error")
        self.assertIn("The app may need an update", done["error"])

    def test_a_copy_of_the_app_without_the_program_does_not_download_packs(self):
        with mock.patch.object(paths, "find_tinyasr", lambda: None):
            with self.assertRaises(RuntimeError) as caught:
                downloader.DownloadManager(root=self.root).start_model(PACK)
        self.assertIn("cannot run TinyASR", str(caught.exception))


class TestTheProgram(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        _install(self.root)
        _StandIn.script = str(self.root / "stand_in.py")
        Path(_StandIn.script).write_text(STAND_IN, encoding="utf-8")
        self.count = self.root / "asked.txt"
        self.servers: list[tinyasr.TinyASRServer] = []
        for name in ("STAND_IN", "STAND_IN_COUNT"):
            os.environ.pop(name, None)
        self.addCleanup(lambda: [os.environ.pop(name, None) for name in ("STAND_IN", "STAND_IN_COUNT")])

    def tearDown(self):
        for srv in self.servers:
            srv.close()
        self.tmp.cleanup()

    def _server(self, mode: str = "", **kwargs) -> tinyasr.TinyASRServer:
        os.environ["STAND_IN"] = mode
        os.environ["STAND_IN_COUNT"] = str(self.count)
        srv = _StandIn(PACK, root=self.root, binary=Path(sys.executable), **kwargs)
        self.servers.append(srv)
        return srv

    def test_a_piece_of_speech_is_written_down_in_the_language_chosen(self):
        srv = self._server().start()
        self.assertEqual(srv.languages, ["en", "ru", "uk"])
        text, lang = srv.transcribe_pcm(_speech("hello there"), language="ru")
        self.assertEqual(lang, "ru")
        self.assertTrue(text.startswith("[ru||"), text)
        self.assertTrue(text.endswith("hello there"), text)
        # Half a second of silence follows every piece, so that a word at its very end is still written.
        self.assertIn(f"|{2048 + 16000}]", text)
        text, lang = srv.transcribe_pcm(_speech("again"), language="")      # "detect it" becomes the pack's first
        self.assertEqual((lang, text.split("]")[0]), ("en", f"[en||{2048 + 16000}"))
        text, lang = srv.transcribe_pcm(_speech("german"), language="de")
        self.assertEqual(lang, "en")
        srv.close()
        self.assertIsNone(srv.proc)

    def test_what_holds_no_speech_is_not_sent_at_all(self):
        srv = self._server().start()
        self.assertEqual(srv.transcribe_pcm(b"\x00" * 600, language="en"), ("", "en"))
        self.assertFalse(self.count.exists())

    def test_name_hints_stay_off_until_the_catalog_says_otherwise(self):
        srv = self._server().start()
        text, _ = srv.transcribe_pcm(_speech("hi"), language="en", context_prompt="Anirudh, Kubernetes")
        self.assertTrue(text.startswith("[en||"), text)
        # The form the hints would be sent in:
        self.assertEqual(tinyasr.hint_lines("Anirudh,  Subodh Rao ;Kubernetes\nQ4 roadmap, Anirudh,"),
                         "Anirudh\nSubodh Rao\nKubernetes\nQ4 roadmap".encode())
        self.assertEqual(tinyasr.hint_lines(""), b"")

    def test_a_program_that_dies_in_the_middle_is_started_again_once(self):
        srv = self._server("dies-once").start()
        text, lang = srv.transcribe_pcm(_speech("still here"), language="en")
        self.assertTrue(text.endswith("still here"))
        self.assertEqual(self.count.read_text(), "2")

    def test_a_program_that_keeps_dying_is_named_in_plain_words(self):
        srv = self._server("dies").start()
        with self.assertRaises(RuntimeError) as caught:
            srv.transcribe_pcm(_speech("anyone"), language="en")
        self.assertIn("stopped while it was writing this down", str(caught.exception))

    def test_a_pack_that_cannot_be_read_says_to_download_it_again(self):
        with self.assertRaises(RuntimeError) as caught:
            self._server("unreadable").start()
        self.assertIn("download it again", str(caught.exception))
        self.assertIn("bad magic", str(caught.exception))

    def test_a_program_that_will_not_start_says_so_with_its_last_words(self):
        with self.assertRaises(RuntimeError) as caught:
            self._server("crash").start()
        said = str(caught.exception)
        self.assertIn("could not be started", said)
        self.assertIn("panicked", said)
        self.assertIn("code 134", said)

    def test_another_programs_greeting_is_not_taken_for_ready(self):
        with self.assertRaises(RuntimeError) as caught:
            self._server("other-program").start()
        self.assertIn("not the one this app came with", str(caught.exception))

    def test_an_answer_that_never_comes_ends_the_wait_and_the_program(self):
        srv = self._server("stuck").start()
        proc = srv.proc
        with self.assertRaises(RuntimeError) as caught:
            srv.transcribe_pcm(_speech("anyone"), language="en", timeout=0.5)
        self.assertIn("did not answer", str(caught.exception))
        self.assertIsNotNone(proc.poll())

    def test_without_the_program_or_the_pack_it_says_what_is_missing(self):
        with self.assertRaises(RuntimeError) as caught:
            _StandIn(PACK, root=self.root, binary=self.root / "nowhere").start()
        self.assertIn("cannot run TinyASR", str(caught.exception))
        with self.assertRaises(RuntimeError) as caught:
            _StandIn("tinyasr-fr-de", root=self.root, binary=Path(sys.executable)).start()
        self.assertIn("not downloaded yet", str(caught.exception))
        with self.assertRaises(ValueError):
            tinyasr.TinyASRServer("cohere-2.0", root=self.root)

    def test_the_right_engine_is_opened_for_each_model(self):
        with mock.patch.object(paths, "find_tinyasr", lambda: Path(sys.executable)), \
                mock.patch.object(paths, "find_llama_server", lambda root=None: Path(sys.executable)):
            self.assertIsInstance(asr.open_server(PACK, root=self.root), tinyasr.TinyASRServer)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                gguf = Path(tmp) / "m.gguf"
                gguf.write_bytes(b"x")
                with mock.patch.object(catalog, "installed_files", lambda *_: {"model_file": str(gguf), "mmproj_file": str(gguf)}):
                    self.assertIsInstance(asr.open_server("cohere-2.0", root=self.root), asr.ASRServer)


class TestRecordingWithAPack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_recording_needs_the_pack_and_the_program_but_no_engine(self):
        state = server.AppState(root=self.root)
        with mock.patch.object(paths, "find_llama_server", lambda root=None: None):
            with mock.patch.object(paths, "find_tinyasr", lambda: Path(sys.executable)):
                with self.assertRaises(RuntimeError) as caught:
                    state._require_ready(PACK)
                self.assertIn("not downloaded yet", str(caught.exception))
                _install(self.root)
                state._require_ready(PACK)                  # no llama-server anywhere, and that is fine
                with self.assertRaises(RuntimeError) as caught:
                    state._require_ready("cohere-2.0")
                self.assertIn("engine is not installed", str(caught.exception))
            with mock.patch.object(paths, "find_tinyasr", lambda: None):
                with self.assertRaises(RuntimeError) as caught:
                    state._require_ready(PACK)
                self.assertIn("cannot run TinyASR", str(caught.exception))

    def test_the_session_names_the_language_it_will_write_in(self):
        sess = session.MeetingSession(asr_model=PACK, root=self.root, language="", asr_server_factory=lambda: None)
        self.assertEqual(sess.language, "en")
        self.assertIn(" · English · ", sess.about)
        sess = session.MeetingSession(asr_model="tinyasr-zh", root=self.root, language="zh-hant", asr_server_factory=lambda: None)
        self.assertEqual(sess.language, "zh-Hant")
        self.assertIn("Chinese (Traditional)", sess.about)
        sess = session.MeetingSession(asr_model="cohere-2.0", root=self.root, language="", asr_server_factory=lambda: None)
        self.assertEqual(sess.language, "")

    def test_a_long_stretch_with_nothing_written_points_at_the_language(self):
        sess = session.MeetingSession(asr_model=PACK, root=self.root, language="ru", asr_server_factory=lambda: None)
        sess._nothing_written(30.0)
        self.assertEqual(sess.messages, [])
        sess._nothing_written(20.0)
        self.assertEqual(len(sess.messages), 1)
        self.assertIn("Russian is chosen", sess.messages[0])
        sess._nothing_written(60.0)
        self.assertEqual(len(sess.messages), 1)             # said once
        other = session.MeetingSession(asr_model="cohere-2.0", root=self.root, asr_server_factory=lambda: None)
        other._nothing_written(600.0)
        self.assertEqual(other.messages, [])                # the others detect the language themselves


if __name__ == "__main__":
    unittest.main()
