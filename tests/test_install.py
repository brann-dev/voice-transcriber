"""Tests for installing on computers that are not ready for it: a Windows without Microsoft's runtime, a
virus scanner that holds new files, a connection that keeps dropping, an install that was killed half way.

What only Windows does is played by stand-ins, so that all of this runs on every system.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

from transcriber import catalog, downloader, engine, hardware, paths, runtime

EXE = "llama-server.exe" if sys.platform == "win32" else "llama-server"
DLL_NOT_FOUND = 0xC0000135
NOT_FOR_THE_SCREEN = re.compile(r"python|\bpip\b|\buv\b|llama\.cpp|\bdll\b|exit code|traceback|gguf|safetensors", re.I)


def _scratch() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def _as_windows() -> contextlib.AbstractContextManager:
    return mock.patch.object(sys, "platform", "win32")


def _first_part(text: str) -> str:
    return text.partition("\n\nDetails:\n")[0]


class _Files(http.server.BaseHTTPRequestHandler):
    """A download server that can continue a file, and that hangs up after `cut` bytes for each number in cuts."""

    files: dict[str, bytes] = {}
    cuts: list[int] = []
    asked: list[tuple[str, int]] = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        cls = type(self)
        name = self.path.rsplit("/", 1)[1]
        rng = self.headers.get("Range", "")
        start = int(rng[6:].split("-")[0]) if rng else 0
        cls.asked.append((name, start))
        if name not in cls.files:
            self.send_error(404)
            return
        body = cls.files[name][start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.cuts:
            body = body[:cls.cuts.pop(0)]
            self.close_connection = True
        self.wfile.write(body)


class _WithServer(unittest.TestCase):
    def setUp(self):
        _Files.files, _Files.cuts, _Files.asked = {}, [], []
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Files)
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        downloader._https_context()     # made now: a test that plays Windows has no Windows certificates to ask for
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        tmp = _scratch()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def offer(self, name: str, data: bytes) -> dict:
        _Files.files[name] = data
        return {"name": name, "size": len(data), "browser_download_url": f"{self.base}/{name}",
                "digest": "sha256:" + hashlib.sha256(data).hexdigest()}

    def run_job(self, manager: downloader.DownloadManager, work) -> dict:
        manager._enqueue([("job", "The engine", work)])
        deadline = time.monotonic() + 30
        while manager.snapshot()["active"] and time.monotonic() < deadline:
            time.sleep(0.01)
        return manager.snapshot()


class TestMicrosoftPart(_WithServer):
    """Microsoft's C++ runtime, which a fresh Windows lacks and without which nothing here starts."""

    def _manager(self) -> downloader.DownloadManager:
        _Files.files["vc_redist.x64.exe"] = b"MZ installer"
        for patch in (mock.patch.object(engine, "microsoft_link", return_value=f"{self.base}/vc_redist.x64.exe"),
                      mock.patch.dict(os.environ, {"VT_ASSUME_NO_VC_RUNTIME": "1"})):
            patch.start()
            self.addCleanup(patch.stop)
        return downloader.DownloadManager(root=self.root)

    def test_only_what_windows_lacks_is_missed(self):
        windows = self.root / "System32"
        windows.mkdir()
        for name in runtime.ENGINE_NEEDS:
            (windows / name).write_bytes(b"")
        with mock.patch.dict(os.environ, {"VT_ASSUME_NO_VC_RUNTIME": ""}):
            with _as_windows(), mock.patch.object(paths, "platform_tag", return_value="windows-x64"):
                self.assertEqual(runtime.microsoft_files_missing(runtime.ENGINE_NEEDS, windows), [])
                # An old version of the runtime: enough for the engine, not for PyTorch.
                self.assertEqual(runtime.microsoft_files_missing(runtime.SPEAKER_SOFTWARE_NEEDS, windows),
                                 ["msvcp140_atomic_wait.dll", "vcruntime140_threads.dll"])
                self.assertEqual(runtime.microsoft_files_missing(runtime.ENGINE_NEEDS, self.root), list(runtime.ENGINE_NEEDS))
        with mock.patch.dict(os.environ, {"VT_ASSUME_NO_VC_RUNTIME": "1"}):
            with _as_windows(), mock.patch.object(paths, "platform_tag", return_value="windows-x64"):
                self.assertEqual(len(runtime.microsoft_files_missing(runtime.ENGINE_NEEDS, windows)), 3)
            with _as_windows(), mock.patch.object(paths, "platform_tag", return_value="windows-arm64"):
                self.assertEqual(len(runtime.microsoft_files_missing(runtime.ENGINE_NEEDS, windows)), 2)
            if sys.platform != "win32":
                self.assertEqual(runtime.microsoft_files_missing(runtime.ENGINE_NEEDS, windows), [])

    def test_only_a_file_that_microsoft_signed_is_opened(self):
        real = "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US"
        cases = {
            f"Status: Valid\r\nSigner: {real}\r\n": True,
            f"Status: HashMismatch\r\nSigner: {real}\r\n": False,
            "Status: NotSigned\r\n": False,
            "Status: Valid\r\nSigner: CN=Microsoft Corporation Ltd, O=Somebody, C=US\r\n": False,
            'Status: Valid\r\nSigner: CN="x, CN=Microsoft Corporation, O=Microsoft Corporation, y", O=Somebody\r\n': False,
            "": False,
        }
        for said, good in cases.items():
            run = mock.Mock(return_value=mock.Mock(stdout=said, stderr="", returncode=0))
            with mock.patch.dict(os.environ, {"PSModulePath": "C:\\PowerShell\\7\\Modules"}):
                problem = runtime.signature_problem(Path("C:/Users/Zoë O'Neil/vc.exe"), run)
            self.assertEqual(problem == "", good, said)
            command, kwargs = run.call_args.args[0], run.call_args.kwargs
            self.assertIn("-NoProfile", command)
            self.assertIn("-NonInteractive", command)
            self.assertNotIn("O'Neil", " ".join(command))           # a name in the path cannot become a command
            self.assertIn("O'Neil", kwargs["env"]["VT_FILE_TO_CHECK"])
            self.assertNotIn("PSMODULEPATH", {key.upper() for key in kwargs["env"]})
        self.assertIn("could not be checked", runtime.signature_problem(Path("x"), mock.Mock(side_effect=OSError("no PowerShell"))))

    def test_the_installer_is_waited_for_and_its_code_is_read_as_windows_means_it(self):
        def ends_with(code):
            return mock.Mock(return_value=mock.Mock(poll=mock.Mock(side_effect=[None, code]), returncode=code))
        popen = ends_with(3010)
        self.assertEqual(runtime.run_microsoft_installer(Path("vc.exe"), lambda: False, popen=popen), 3010)
        self.assertEqual(popen.call_args.args[0][1:], ["/install", "/passive", "/norestart"])
        self.assertEqual(runtime.run_microsoft_installer(Path("vc.exe"), lambda: False, popen=ends_with(DLL_NOT_FOUND - (1 << 32))), DLL_NOT_FOUND)
        waiting = mock.Mock(return_value=mock.Mock(poll=mock.Mock(return_value=None)))
        with self.assertRaises(InterruptedError):
            runtime.run_microsoft_installer(Path("vc.exe"), lambda: True, popen=waiting)
        with self.assertRaises(RuntimeError):
            runtime.run_microsoft_installer(Path("vc.exe"), lambda: False, patience=0.0, popen=waiting)

    def test_it_is_fetched_checked_run_once_and_removed(self):
        manager = self._manager()
        said: list[str] = []
        manager._on_progress = lambda snap: said.append(snap["message"])
        seen: list[bytes] = []

        def install(installer: Path, cancelled) -> int:
            seen.append(installer.read_bytes())
            return 0

        def work() -> None:
            self.assertTrue(manager._add_microsoft_part(runtime.ENGINE_NEEDS))
            self.assertFalse(manager._add_microsoft_part(runtime.SPEAKER_SOFTWARE_NEEDS))       # not twice

        with _as_windows(), mock.patch.object(runtime, "signature_problem", return_value="") as checked, \
                mock.patch.object(runtime, "run_microsoft_installer", side_effect=install):
            done = self.run_job(manager, work)
        self.assertEqual((done["phase"], done["error"]), ("done", ""))
        self.assertEqual(seen, [b"MZ installer"])
        self.assertEqual(checked.call_count, 1)
        self.assertTrue(any("choose Yes" in text for text in said))
        self.assertEqual(list(downloader.downloads_dir(self.root).iterdir()), [])

    def test_when_it_cannot_be_added_the_user_gets_the_link_and_nothing_unsigned_is_run(self):
        ran = mock.Mock(return_value=1602)                          # "No" to Windows' question
        for problem, runs in (("signed by somebody else", 0), ("", 1)):
            manager = self._manager()
            ran.reset_mock()
            with _as_windows(), mock.patch.object(runtime, "signature_problem", return_value=problem), \
                    mock.patch.object(runtime, "run_microsoft_installer", ran):
                done = self.run_job(manager, lambda manager=manager: manager._add_microsoft_part(runtime.ENGINE_NEEDS))
            self.assertEqual(done["phase"], "error")
            plain, _, details = done["error"].partition("\n\nDetails:\n")
            self.assertIn(f"{self.base}/vc_redist.x64.exe", plain)
            self.assertIn("Try again", plain)
            self.assertNotRegex(plain.replace(self.base, ""), NOT_FOR_THE_SCREEN)
            self.assertIn(problem or "1602", details)
            self.assertIn("msvcp140.dll", details)
            self.assertEqual(ran.call_count, runs)
            self.assertEqual(list(downloader.downloads_dir(self.root).iterdir()), [])

    def test_a_program_that_lacks_it_is_tried_again_after_it_was_added(self):
        manager = downloader.DownloadManager(root=self.root)
        tries: list[int] = []

        def check() -> str:
            tries.append(1)
            if len(tries) == 1:
                raise engine.DoesNotStart("exit code 3221225781", DLL_NOT_FOUND)
            return "fine"

        with mock.patch.object(manager, "_add_microsoft_part", return_value=True) as add:
            self.assertEqual(manager._with_microsoft_part(runtime.ENGINE_NEEDS, check), "fine")
            self.assertTrue(add.call_args.kwargs["although_there"])
        with mock.patch.object(manager, "_add_microsoft_part") as add, self.assertRaises(engine.DoesNotStart):
            manager._with_microsoft_part(runtime.ENGINE_NEEDS, mock.Mock(side_effect=engine.DoesNotStart("exit code 1", 1)))
        add.assert_not_called()

    def test_failures_that_mean_a_missing_library_are_known(self):
        self.assertTrue(engine.DoesNotStart("x", DLL_NOT_FOUND).lacks_microsoft_part)
        self.assertTrue(engine.DoesNotStart("x", DLL_NOT_FOUND - (1 << 32)).lacks_microsoft_part)
        self.assertTrue(engine.DoesNotStart('OSError: [WinError 126] ... Error loading "c10.dll"', 1).lacks_microsoft_part)
        self.assertTrue(engine.DoesNotStart("ImportError: DLL load failed while importing _C", 1).lacks_microsoft_part)
        self.assertFalse(engine.DoesNotStart("ModuleNotFoundError: No module named 'torch'", 1).lacks_microsoft_part)
        text = engine.explain_failure(DLL_NOT_FOUND, [], "Cohere Transcribe 2.0")
        self.assertIn("Microsoft", _first_part(text))
        self.assertNotIn(str(DLL_NOT_FOUND), _first_part(text))
        self.assertIn(str(DLL_NOT_FOUND), text)

    def test_the_voice_software_says_so_too(self):
        said = 'Traceback (most recent call last):\nOSError: [WinError 126] The specified module could not be found.'
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr=said)
        with mock.patch.object(runtime.subprocess, "run", return_value=failed), self.assertRaises(engine.DoesNotStart) as ctx:
            runtime.smoke_test(self.root)
        self.assertTrue(ctx.exception.lacks_microsoft_part)
        self.assertNotRegex(_first_part(str(ctx.exception)), NOT_FOR_THE_SCREEN)


class TestPackedMicrosoftPart(unittest.TestCase):
    """The installed app's own copies of Microsoft's runtime, which go beside the programs that need them."""

    FILES = ("concrt140.dll", "msvcp140.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll",
             "vcruntime140_threads.dll")

    def setUp(self):
        tmp = _scratch()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bundle = self.root / "bundle"
        self.packed = self.bundle / runtime.PACKED_FOLDER / "x64"
        self.packed.mkdir(parents=True)
        for name in self.FILES:
            (self.packed / name).write_bytes(b"Microsoft's " + name.encode())
        (self.packed / "notes.txt").write_text("not a library", encoding="utf-8")

    def _installed_app(self, tag: str = "windows-x64") -> contextlib.ExitStack:
        stack = contextlib.ExitStack()
        stack.enter_context(_as_windows())
        stack.enter_context(mock.patch.object(sys, "_MEIPASS", str(self.bundle), create=True))
        stack.enter_context(mock.patch.object(paths, "platform_tag", return_value=tag))
        return stack

    def test_only_the_installed_windows_app_has_them_and_only_for_its_kind_of_processor(self):
        with self._installed_app():
            self.assertEqual(runtime.packed_microsoft_folder(), self.packed)
        with self._installed_app("windows-arm64"):
            self.assertIsNone(runtime.packed_microsoft_folder())
            (self.bundle / runtime.PACKED_FOLDER / "arm64").mkdir()
            self.assertIsNone(runtime.packed_microsoft_folder())            # an empty folder is none
            (self.bundle / runtime.PACKED_FOLDER / "arm64" / "msvcp140.dll").write_bytes(b"for ARM")
            self.assertEqual(runtime.packed_microsoft_folder().name, "arm64")
        with _as_windows(), mock.patch.object(paths, "platform_tag", return_value="windows-x64"):
            if not getattr(sys, "frozen", False):
                self.assertIsNone(runtime.packed_microsoft_folder())        # run from its sources
        if sys.platform != "win32":
            with mock.patch.object(sys, "_MEIPASS", str(self.bundle), create=True):
                self.assertIsNone(runtime.packed_microsoft_folder())
                self.assertEqual(runtime.add_packed_microsoft_files([self.root]), [])

    def test_they_go_beside_the_program_and_leave_what_is_there(self):
        program = self.root / "llama"
        program.mkdir()
        (program / "vcruntime140.dll").write_bytes(b"the program's own")
        with self._installed_app():
            added = runtime.add_packed_microsoft_files([program, self.root / "no such folder"])
            self.assertEqual(added, sorted(set(self.FILES) - {"vcruntime140.dll"}))
            self.assertEqual(runtime.add_packed_microsoft_files([program]), [])        # nothing to do a second time
        self.assertEqual((program / "vcruntime140.dll").read_bytes(), b"the program's own")
        self.assertEqual((program / "msvcp140.dll").read_bytes(), b"Microsoft's msvcp140.dll")
        # No notes.txt and no half files; the list of what was added is there.
        self.assertEqual(sorted(path.name for path in program.iterdir()), sorted([*self.FILES, runtime.PACKED_NOTE]))

    def test_a_newer_app_renews_its_copies_and_they_can_be_taken_away_again(self):
        program = self.root / "python"
        program.mkdir()
        (program / "vcruntime140.dll").write_bytes(b"the program's own")
        with self._installed_app():
            runtime.add_packed_microsoft_files([program])
            (self.packed / "msvcp140.dll").write_bytes(b"Microsoft's, a year later")        # the app was updated
            (self.packed / "msvcp140_2.dll").write_bytes(b"new in that version")
            self.assertEqual(runtime.add_packed_microsoft_files([program]), ["msvcp140.dll", "msvcp140_2.dll"])
            self.assertEqual((program / "msvcp140.dll").read_bytes(), b"Microsoft's, a year later")
            self.assertEqual((program / "vcruntime140.dll").read_bytes(), b"the program's own")
        (program / runtime.PACKED_NOTE).write_text(
            (program / runtime.PACKED_NOTE).read_text(encoding="utf-8") + "..\\python.exe\nsub/other.dll\n", encoding="utf-8")
        (program / "python.exe").write_bytes(b"the program")
        runtime.remove_packed_microsoft_files([program, self.root / "no such folder"])
        self.assertEqual(sorted(path.name for path in program.iterdir()), ["python.exe", "vcruntime140.dll"])
        runtime.remove_packed_microsoft_files([program])            # nothing noted: nothing touched
        self.assertEqual(sorted(path.name for path in program.iterdir()), ["python.exe", "vcruntime140.dll"])

    def test_a_copy_that_fails_leaves_no_half_file(self):
        program = self.root / "llama"
        program.mkdir()
        with self._installed_app(), mock.patch.object(runtime.shutil, "copyfile", side_effect=OSError(28, "disk full")), \
                self.assertRaises(OSError):
            runtime.add_packed_microsoft_files([program])
        # Only the note of what was about to be added: no library, and no half of one.
        self.assertEqual([path.name for path in program.iterdir()], [runtime.PACKED_NOTE])

    def test_the_voice_software_gets_them_in_the_apps_own_folders_only(self):
        env = runtime.speaker_env_dir(self.root)
        scripts = runtime.speaker_python(self.root).parent
        scripts.mkdir(parents=True)
        own = paths.runtime_dir(self.root) / "python" / "cpython-3.13.18-windows-x86_64-none"
        own.mkdir(parents=True)
        elsewhere = self.root / "somebody's Python"
        elsewhere.mkdir()
        self.assertEqual(runtime.speaker_program_folders(self.root), [scripts])        # no pyvenv.cfg yet
        (env / "pyvenv.cfg").write_text(f"home = {own}\nimplementation = CPython\nuv = 0.14.0\n", encoding="utf-8")
        self.assertEqual(runtime.speaker_program_folders(self.root), [scripts, own])
        (env / "pyvenv.cfg").write_text(f"home = {elsewhere}\n", encoding="utf-8")
        self.assertEqual(runtime.speaker_program_folders(self.root), [scripts])
        (env / "pyvenv.cfg").write_text(f"home = {own / 'gone'}\n", encoding="utf-8")
        self.assertEqual(runtime.speaker_program_folders(self.root), [scripts])

    def _flow(self, missing: list[str], failures: list[Exception], packed: bool = True):
        """One check of a program in a folder; returns (what the check saw beside it each time, the installer's calls)."""
        program = Path(tempfile.mkdtemp(prefix="program-", dir=self.root))
        manager = downloader.DownloadManager(root=self.root)
        seen: list[bool] = []
        failures = list(failures)

        def check() -> str:
            seen.append((program / "msvcp140.dll").is_file())
            if failures:
                raise failures.pop(0)
            return "fine"

        with contextlib.ExitStack() as stack:
            if packed:
                stack.enter_context(self._installed_app())
            stack.enter_context(mock.patch.object(runtime, "microsoft_files_missing", return_value=missing))
            installer = stack.enter_context(mock.patch.object(manager, "_add_microsoft_part", return_value=True))
            try:
                result: object = manager._with_microsoft_part(runtime.ENGINE_NEEDS, check, beside=[program])
            except engine.DoesNotStart as err:
                result = err
        return result, seen, installer

    def test_where_windows_lacks_it_the_copies_are_there_before_the_first_try_and_nobody_is_asked(self):
        result, seen, installer = self._flow(["msvcp140.dll"], [])
        self.assertEqual((result, seen), ("fine", [True]))
        installer.assert_not_called()

    def test_a_windows_that_has_it_is_left_to_use_its_own(self):
        result, seen, installer = self._flow([], [])
        self.assertEqual((result, seen), ("fine", [False]))
        installer.assert_not_called()

    def test_an_outdated_one_in_windows_is_overruled_by_the_copies_without_asking(self):
        result, seen, installer = self._flow([], [engine.DoesNotStart("crashed", 0xC0000005)])
        self.assertEqual((result, seen), ("fine", [False, True]))
        installer.assert_not_called()

    def test_when_the_copies_do_not_help_microsofts_installer_is_next(self):
        lacking = engine.DoesNotStart("exit code 3221225781", DLL_NOT_FOUND)
        result, seen, installer = self._flow(["msvcp140.dll"], [lacking])
        # The second try runs on what the installer put into Windows: the copies no longer stand in its way.
        self.assertEqual((result, seen), ("fine", [True, False]))
        self.assertTrue(installer.call_args.kwargs["although_there"])
        result, seen, installer = self._flow([], [lacking, engine.DoesNotStart("crashed", 0xC0000005)])
        self.assertEqual((result, len(seen)), ("fine", 3))
        installer.assert_called_once()

    def test_a_failure_of_another_kind_is_not_laid_at_microsofts_door(self):
        other = engine.DoesNotStart("exit code 1", 1)
        result, seen, installer = self._flow([], [other])
        self.assertIs(result, other)
        installer.assert_not_called()
        result, seen, installer = self._flow([], [engine.DoesNotStart("crashed", 0xC0000005), other])
        self.assertIs(result, other)
        installer.assert_not_called()

    def test_an_app_without_copies_asks_microsofts_installer_first(self):
        manager = downloader.DownloadManager(root=self.root)
        with mock.patch.object(manager, "_add_microsoft_part") as installer:
            with self._installed_app():
                manager._microsoft_part_up_front(runtime.ENGINE_NEEDS)
            installer.assert_not_called()
            with _as_windows(), mock.patch.object(runtime, "packed_microsoft_folder", return_value=None):
                manager._microsoft_part_up_front(runtime.ENGINE_NEEDS)
            installer.assert_called_once_with(runtime.ENGINE_NEEDS)
        result, seen, installer = self._flow(["msvcp140.dll"], [engine.DoesNotStart("x", DLL_NOT_FOUND)], packed=False)
        self.assertEqual((result, seen), ("fine", [False, False]))
        installer.assert_called_once()

    def test_a_folder_that_cannot_be_written_is_no_reason_to_stop(self):
        manager = downloader.DownloadManager(root=self.root)
        with mock.patch.object(runtime, "add_packed_microsoft_files", side_effect=PermissionError(13, "held")):
            self.assertFalse(manager._add_packed_microsoft_part([self.root]))
        with mock.patch.object(runtime, "add_packed_microsoft_files", side_effect=OSError(28, "disk full")), \
                self.assertRaises(OSError):
            manager._add_packed_microsoft_part([self.root])


class TestTrust(unittest.TestCase):
    """Whom a secure connection trusts, and what is said when it does not."""

    def setUp(self):
        downloader._https_context.cache_clear()
        self.addCleanup(downloader._https_context.cache_clear)

    def test_windows_and_macs_are_asked_themselves(self):
        made = []

        class Asked:
            def __init__(self, protocol):
                made.append(protocol)

            def set_alpn_protocols(self, names):
                pass

        for system in ("win32", "darwin"):
            downloader._https_context.cache_clear()
            with mock.patch.object(sys, "platform", system), \
                    mock.patch.dict(sys.modules, {"truststore": types.SimpleNamespace(SSLContext=Asked)}):
                self.assertIsInstance(downloader._https_context(), Asked)
        self.assertEqual(made, [ssl.PROTOCOL_TLS_CLIENT] * 2)

    def test_without_that_library_python_decides_as_before(self):
        with mock.patch.dict(sys.modules, {"truststore": None}):
            context = downloader._https_context()
            self.assertIsInstance(context, ssl.SSLContext)
            self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(context.check_hostname)
            own = mock.Mock()
            for system in ("win32", "darwin"):
                downloader._https_context.cache_clear()
                with mock.patch.object(sys, "platform", system), mock.patch.object(ssl, "create_default_context", return_value=own):
                    self.assertIs(downloader._https_context(), own)

    def test_a_copy_built_elsewhere_finds_this_systems_certificates(self):
        with _scratch() as tmp:
            there, not_there = Path(tmp) / "bundle.crt", Path(tmp) / "gone.crt"
            there.write_text("", encoding="utf-8")
            context = mock.Mock()
            with mock.patch.object(ssl, "create_default_context", return_value=context), mock.patch.object(sys, "platform", "linux"), \
                    mock.patch.object(downloader, "CA_FILES", (str(not_there), str(there))), \
                    mock.patch.dict(os.environ, {"SSL_CERT_FILE": ""}):
                downloader._https_context()
                context.load_verify_locations.assert_called_once_with(cafile=str(there))
                own = Path(tmp) / "own.crt"
                own.write_text("", encoding="utf-8")
                downloader._https_context.cache_clear()
                os.environ["SSL_CERT_FILE"] = str(own)
                downloader._https_context()
                context.load_verify_locations.assert_called_with(cafile=str(own))

    def test_a_refused_certificate_is_not_called_a_missing_connection(self):
        refused = ssl.SSLCertVerificationError(1, "certificate verify failed: unable to get local issuer certificate")
        text = str(downloader._friendly_network_error("https://huggingface.co/x", urllib.error.URLError(refused)))
        self.assertIn("huggingface.co", _first_part(text))
        self.assertIn("date and time", _first_part(text))
        self.assertNotIn("internet connection", text)
        self.assertIn("local issuer", text)
        plain = str(downloader._friendly_network_error("https://huggingface.co/x", urllib.error.URLError(OSError("refused"))))
        self.assertIn("internet connection", plain)

        # And it ends a download at once: no certificate gets better by waiting.
        with _scratch() as tmp, mock.patch.object(downloader, "_open", side_effect=urllib.error.URLError(refused)) as opened:
            with self.assertRaises(RuntimeError) as ctx:
                downloader.download_file("https://huggingface.co/x", Path(tmp) / "x", retry_waits=(0, 0, 0))
        self.assertEqual(opened.call_count, 1)
        self.assertIn("date and time", str(ctx.exception))


class TestFilesThatAreHeld(unittest.TestCase):
    """Windows, while a virus scanner looks at a new file: moving and removing it is refused for a moment."""

    def test_a_move_is_tried_until_the_file_is_let_go(self):
        with _scratch() as tmp:
            src, dest = Path(tmp) / "new", Path(tmp) / "there"
            src.write_text("new", encoding="utf-8")
            real, calls = os.replace, []

            def held(a, b):
                calls.append(1)
                if len(calls) < 3:
                    raise PermissionError(13, "Access is denied")
                real(a, b)

            with mock.patch.object(downloader.os, "replace", side_effect=held):
                downloader._replace(src, dest, patience=10)
            self.assertEqual((len(calls), dest.read_text(encoding="utf-8")), (3, "new"))
            with mock.patch.object(downloader.os, "replace", side_effect=PermissionError(13, "no")), self.assertRaises(PermissionError):
                downloader._replace(dest, src, patience=0)

    def test_a_folder_that_was_made_again_meanwhile_is_not_in_the_way(self):
        with _scratch() as tmp:
            src, dest = Path(tmp) / "staged", Path(tmp) / "llama"
            src.mkdir()
            (src / EXE).write_text("new", encoding="utf-8")
            dest.mkdir()                # what paths.llama_bin_dir() does whenever the page asks for the engine
            real = os.replace

            def as_windows(a, b):
                if Path(b).is_dir():
                    raise PermissionError(13, "Access is denied")
                real(a, b)

            with mock.patch.object(downloader.os, "replace", side_effect=as_windows):
                downloader._replace(src, dest, patience=0)
            self.assertTrue((dest / EXE).is_file())

    def test_the_old_engine_comes_back_when_the_new_one_cannot_be_put_in_place(self):
        with _scratch() as tmp:
            staged, target = Path(tmp) / "staged", Path(tmp) / "llama"
            for folder, text in ((staged, "new"), (target, "old")):
                folder.mkdir()
                (folder / EXE).write_text(text, encoding="utf-8")
            real = os.replace

            def held(a, b):
                if Path(a) == staged:
                    raise PermissionError(13, "Access is denied")
                real(a, b)

            with mock.patch.object(downloader.os, "replace", side_effect=held), self.assertRaises(RuntimeError) as ctx:
                downloader.DownloadManager._swap_in(staged, target, patience=0)
            self.assertEqual((target / EXE).read_text(encoding="utf-8"), "old")
            self.assertNotIn("denied", _first_part(str(ctx.exception)))
            downloader.DownloadManager._swap_in(staged, target, patience=0)
            self.assertEqual((target / EXE).read_text(encoding="utf-8"), "new")
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["llama"])

    def test_a_folder_is_removed_with_its_read_only_files(self):
        with _scratch() as tmp:
            folder = Path(tmp) / "models"
            (folder / "in").mkdir(parents=True)
            (folder / "in" / "file").write_text("x", encoding="utf-8")
            os.chmod(folder / "in" / "file", 0o400)
            downloader._rmtree(folder)
            self.assertFalse(folder.exists())
            downloader._rmtree(folder)              # not there: nothing to do

    @unittest.skipIf(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, "needs a folder that refuses its owner")
    def test_a_folder_that_cannot_be_opened_says_so(self):
        with _scratch() as tmp:
            closed = Path(tmp) / "models" / "closed"
            closed.mkdir(parents=True)
            (closed / "file").write_text("x", encoding="utf-8")
            os.chmod(closed, 0)
            try:
                with self.assertRaises(PermissionError):        # and no TypeError from calling os.open again
                    downloader._rmtree(closed.parent, patience=0)
            finally:
                os.chmod(closed, 0o700)


class TestInterruptedDownloads(_WithServer):
    PAYLOAD = bytes(range(256)) * 400

    def _fetch(self, dest: Path, waits=(0, 0)) -> list[str]:
        said: list[str] = []
        downloader.download_file(f"{self.base}/file.zip", dest, expected_size=len(self.PAYLOAD), retry_waits=waits,
                                 expected_sha256=hashlib.sha256(self.PAYLOAD).hexdigest(), on_status=said.append)
        return said

    def test_a_line_that_drops_again_and_again_gets_there_as_long_as_something_arrives(self):
        _Files.files["file.zip"] = self.PAYLOAD
        _Files.cuts = [5000] * 12                   # far more often than there are tries
        self._fetch(self.root / "file.zip")
        self.assertEqual((self.root / "file.zip").read_bytes(), self.PAYLOAD)
        self.assertEqual([start for _, start in _Files.asked], [5000 * n for n in range(13)])

    def test_a_line_that_brings_nothing_is_given_up(self):
        _Files.files["file.zip"] = self.PAYLOAD
        _Files.cuts = [5000] + [0] * 50
        with self.assertRaises(RuntimeError) as ctx:
            self._fetch(self.root / "file.zip")
        self.assertEqual(len(_Files.asked), 1 + 3)
        self.assertIn("carries on", _first_part(str(ctx.exception)))
        self.assertEqual((self.root / "file.zip.part").stat().st_size, 5000)

    def test_the_beginning_of_an_older_file_costs_one_more_download_and_no_failure(self):
        _Files.files["file.zip"] = self.PAYLOAD
        (self.root / "file.zip.part").write_bytes(b"older" * 1000)
        self._fetch(self.root / "file.zip")
        self.assertEqual((self.root / "file.zip").read_bytes(), self.PAYLOAD)
        self.assertEqual([start for _, start in _Files.asked], [5000, 0])

    def test_a_source_that_hands_out_the_wrong_file_does_not_go_on_for_ever(self):
        _Files.files["file.zip"] = bytes(len(self.PAYLOAD))
        with self.assertRaises(RuntimeError) as ctx:
            self._fetch(self.root / "file.zip", waits=(0,) * 9)
        self.assertEqual(len(_Files.asked), 2)
        self.assertIn("damaged", str(ctx.exception))

    def test_cancel_is_no_failure_whenever_it_comes(self):
        _Files.files["file.zip"] = self.PAYLOAD
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            downloader.download_file(f"{self.base}/file.zip", self.root / "file.zip", cancel_event=cancel, retry_waits=())


def _build(text: str = "program") -> bytes:
    """An archive as llama.cpp publishes them, for whatever system this runs on."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"build/{EXE}", text)
        zf.writestr("build/ggml-base.dll", "library")
        zf.writestr("build/README.md", "not needed")
    return data.getvalue()


class TestEngineInstall(_WithServer):
    NAMES = ("llama-b1-bin-win-cuda-12.4-x64.zip", "llama-b1-bin-win-cuda-13.5-x64.zip",
             "llama-b1-bin-win-vulkan-x64.zip", "llama-b1-bin-win-cpu-x64.zip")

    def setUp(self):
        super().setUp()
        self.release = {"tag_name": "b1", "assets": [self.offer(name, _build(name)) for name in self.NAMES]}
        self.starts: dict[str, Exception] = {}
        self.finds_nvidia = True
        for patch in (
            mock.patch.object(hardware, "detect_hardware", return_value={"platform_tag": "windows-x64", "backend": "cuda"}),
            mock.patch.object(downloader, "resolve_llama_release", return_value=self.release),
            mock.patch.object(downloader, "check_program_starts", side_effect=self._check),
            mock.patch.object(downloader, "engine_finds_nvidia", side_effect=lambda program: self.finds_nvidia),
            mock.patch.object(downloader, "RETRY_WAITS", ()),
            mock.patch.object(runtime, "microsoft_files_missing", return_value=[]),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.manager = downloader.DownloadManager(root=self.root)

    def _check(self, program: Path, *args) -> None:
        problem = self.starts.get(program.read_text(encoding="utf-8"))
        if problem:
            raise problem

    def _install(self) -> dict:
        return self.run_job(self.manager, self.manager._install_llama_server)

    def _installed(self) -> str:
        program = self.root / "bin" / "llama" / EXE
        return program.read_text(encoding="utf-8") if program.is_file() else ""

    def _asked(self) -> list[str]:
        return list(dict.fromkeys(name for name, _ in _Files.asked))

    def test_on_a_windows_without_microsofts_runtime_the_engine_gets_the_apps_copies(self):
        packed = self.root / "packed"
        packed.mkdir()
        for name in runtime.ENGINE_NEEDS:
            (packed / name).write_bytes(b"Microsoft's")
        beside: list[list[str]] = []
        self.starts = {}
        checked = downloader.check_program_starts

        def check(program: Path, *args) -> None:
            beside.append(sorted(path.name for path in program.parent.glob("*140*.dll")))
            checked(program, *args)

        with mock.patch.object(runtime, "microsoft_files_missing", return_value=list(runtime.ENGINE_NEEDS)), \
                mock.patch.object(runtime, "packed_microsoft_folder", return_value=packed), \
                mock.patch.object(downloader, "check_program_starts", side_effect=check), \
                mock.patch.object(self.manager, "_add_microsoft_part") as installer:
            done = self._install()
        self.assertEqual((done["phase"], done["error"]), ("done", ""))
        installer.assert_not_called()
        self.assertEqual(beside, [sorted(runtime.ENGINE_NEEDS)])
        installed = self.root / "bin" / "llama"
        self.assertEqual(sorted(path.name for path in installed.glob("*140*.dll")), sorted(runtime.ENGINE_NEEDS))
        self.assertEqual(self._installed(), self.NAMES[0])

    def test_the_first_build_that_works_is_installed_and_its_archive_removed(self):
        done = self._install()
        self.assertEqual((done["phase"], done["error"]), ("done", ""))
        self.assertEqual(self._installed(), self.NAMES[0])
        self.assertEqual(self._asked(), [self.NAMES[0]])
        self.assertTrue((self.root / "bin" / "llama" / "ggml-base.dll").is_file())
        self.assertFalse((self.root / "bin" / "llama" / "README.md").exists())
        self.assertEqual(json.loads((self.root / "bin" / "llama" / "build.json").read_text(encoding="utf-8"))["tag"], "b1")
        self.assertEqual(list((self.root / "downloads").iterdir()), [])
        self.assertEqual([p.name for p in (self.root / "bin").iterdir()], ["llama"])

    def test_an_nvidia_build_that_finds_no_card_makes_way_for_the_next_kind(self):
        self.finds_nvidia = False
        self.assertEqual(self._install()["phase"], "done")
        self.assertEqual(self._installed(), self.NAMES[2])
        self.assertNotIn(self.NAMES[1], self._asked())              # it would want an even newer driver

    def test_a_wrong_no_never_costs_the_install(self):
        self.finds_nvidia = False
        self.starts = {name: engine.DoesNotStart("exit code 1", 1) for name in self.NAMES[2:]}
        self.assertEqual(self._install()["phase"], "done")
        self.assertEqual(self._installed(), self.NAMES[0])
        # The same when the other builds cannot be downloaded at all.
        shutil.rmtree(self.root / "bin")
        self.starts = {}
        for name in self.NAMES[2:]:
            del _Files.files[name]
        self.assertEqual(self._install()["phase"], "done")
        self.assertEqual(self._installed(), self.NAMES[0])

    def test_a_download_that_broke_off_goes_on_after_a_restart_of_the_app(self):
        size = len(_Files.files[self.NAMES[0]])
        _Files.cuts = [size // 2, 0, 0, 0]
        failed = self._install()
        self.assertEqual(failed["phase"], "error")
        self.assertIn("carries on", _first_part(failed["error"]))
        self.assertEqual(self._installed(), "")
        _Files.cuts, _Files.asked = [], []
        self.manager = downloader.DownloadManager(root=self.root)       # the app was closed and started again
        self.assertEqual(self._install()["phase"], "done")
        self.assertEqual(_Files.asked, [(self.NAMES[0], size // 2)])
        self.assertEqual(self._installed(), self.NAMES[0])

    def test_when_no_build_starts_the_reason_is_for_people_and_the_codes_are_below(self):
        self.starts = {name: engine.DoesNotStart(f"exit code {DLL_NOT_FOUND}", DLL_NOT_FOUND) for name in self.NAMES}
        plain, _, details = self._install()["error"].partition("\n\nDetails:\n")
        self.assertIn(engine.MICROSOFT_LINK.rsplit("/", 1)[0], plain)
        self.assertNotRegex(plain, NOT_FOR_THE_SCREEN)
        self.assertIn(str(DLL_NOT_FOUND), details)
        self.starts = {name: engine.DoesNotStart("exit code 1: illegal instruction", 1) for name in self.NAMES}
        plain, _, details = self._install()["error"].partition("\n\nDetails:\n")
        self.assertNotRegex(plain, NOT_FOR_THE_SCREEN)
        self.assertIn("illegal instruction", details)

    def test_an_archive_that_cannot_be_opened_is_thrown_away(self):
        self.release["assets"] = [self.offer(self.NAMES[3], b"PK this is no archive")]
        done = self._install()
        self.assertEqual(done["phase"], "error")
        self.assertIn("damaged", _first_part(done["error"]))
        self.assertEqual(list((self.root / "downloads").iterdir()), [])

    def test_a_working_folder_of_a_killed_install_goes_and_a_fresh_one_of_another_copy_stays(self):
        old, fresh = self.root / "bin" / "llama-new-old", self.root / "bin" / "ffmpeg-new-fresh"
        for folder in (old, fresh):
            folder.mkdir(parents=True)
            (folder / "half").write_text("x", encoding="utf-8")
        long_ago = time.time() - 3 * 24 * 3600
        os.utime(old, (long_ago, long_ago))
        manager = downloader.DownloadManager(root=self.root)
        self.assertEqual((old.exists(), fresh.exists()), (False, True))
        self.manager = manager
        self.assertEqual(self._install()["phase"], "done")          # before an install, all of them
        self.assertFalse(fresh.exists())

    def test_an_engine_that_was_moved_aside_by_a_killed_install_comes_back(self):
        aside = self.root / "bin" / "llama.old"
        aside.mkdir(parents=True)
        (aside / EXE).write_text("old", encoding="utf-8")
        (self.root / "bin" / "llama").mkdir()
        downloader.clear_leftovers(self.root)
        self.assertEqual(self._installed(), "old")
        self.assertFalse(aside.exists())


class TestNvidiaAnswer(unittest.TestCase):
    """The output is that of common_print_available_devices() in llama.cpp's common/arg.cpp."""

    def _says(self, stdout: str, code: int = 0, stderr: str = "") -> bool:
        done = subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)
        with mock.patch.object(downloader, "_run_program", return_value=done):
            return downloader.engine_finds_nvidia(Path("x"))

    def test_only_a_clear_no_is_a_no(self):
        self.assertTrue(self._says("Available devices:\n  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11200 MiB free)\n"))
        self.assertFalse(self._says("Available devices:\n  (none)\n"))
        self.assertFalse(self._says("Available devices:\n"))
        self.assertFalse(self._says("Available devices:\n  RPC0: not CUDA0 (1 MiB, 1 MiB free)\n"))
        self.assertFalse(self._says("", 0xC0000005))                # it crashed as it looked for the card
        self.assertTrue(self._says("", 1, "error: invalid argument: --list-devices"))
        self.assertTrue(self._says("something else"))
        with mock.patch.object(downloader, "_run_program", side_effect=subprocess.TimeoutExpired("x", 1)):
            self.assertTrue(downloader.engine_finds_nvidia(Path("x")))


class TestSpeakerModel(unittest.TestCase):
    def test_half_a_speaker_model_is_none(self):
        with _scratch() as tmp:
            root = Path(tmp)
            folder = catalog.model_folder(catalog.DIARIZE_ID, root)
            folder.mkdir(parents=True)
            installed = lambda: catalog.installed_files(catalog.DIARIZE_ID, root) is not None
            (folder / "config.json").write_text("{}", encoding="utf-8")
            (folder / "model.safetensors").write_bytes(b"w")
            self.assertFalse(installed())           # the download ended before the last small file
            (folder / "processor_config.json").write_text("{}", encoding="utf-8")
            self.assertTrue(installed())            # copied there by hand: all it needs
            (folder / "model-2.safetensors.part").write_bytes(b"w")
            self.assertFalse(installed())
            manifest = catalog.manifest_path(catalog.DIARIZE_ID, root)
            (folder / "model-2.safetensors.part").unlink()
            manifest.write_text(json.dumps({"files": ["config.json", "extra.json", "model.safetensors", "LICENSE"]}), encoding="utf-8")
            (folder / "processor_config.json").unlink()
            self.assertFalse(installed())           # a file that was downloaded is gone
            (folder / "extra.json").write_text("{}", encoding="utf-8")
            self.assertTrue(installed())

    def test_the_big_file_comes_last(self):
        tree = [{"type": "file", "path": path, "size": size} for path, size in (
            ("config.json", 1458), ("model.safetensors", 396954592), ("processor_config.json", 623), ("README.md", 44081))]
        chosen, _, _ = downloader.select_hf_files(catalog.MODEL_BY_ID[catalog.DIARIZE_ID], tree)
        self.assertEqual([item["path"] for item in chosen], ["processor_config.json", "config.json", "model.safetensors"])


class TestWords(unittest.TestCase):
    """What is said to somebody who only wants to write down a meeting."""

    def test_no_first_line_needs_a_dictionary(self):
        said: list[str] = []

        def note(call) -> None:
            with self.assertRaises(RuntimeError) as ctx:
                call()
            said.append(str(ctx.exception))

        note(lambda: downloader.select_llama_release_assets([], "macos-x64", "cpu"))
        note(lambda: downloader.resolve_llama_release(lambda url: [] if "per_page" in url else {}, lambda url: ""))
        note(lambda: downloader.select_hf_files(catalog.MODEL_BY_ID["cohere-2.0"], []))
        note(lambda: downloader.select_hf_files(catalog.MODEL_BY_ID[catalog.DIARIZE_ID], []))
        note(lambda: runtime.select_uv_asset([], "linux-riscv"))
        said += [downloader.DownloadManager._why(err) for err in (
            PermissionError(13, "Access is denied", "ggml.dll"), KeyError("assets"), OSError(28, "No space left on device"))]
        said += [engine.explain_failure(code, [], "Qwen 3.5 4B") for code in (1, 0xC0000142, DLL_NOT_FOUND)]
        for text in said:
            self.assertNotRegex(_first_part(text), NOT_FOR_THE_SCREEN)
            self.assertGreater(len(_first_part(text)), 20)


if __name__ == "__main__":
    unittest.main()
