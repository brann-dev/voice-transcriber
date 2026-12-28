"""Tests for starting the app: one copy at a time, and a second start finds the first."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

import launcher
from transcriber import paths, server


class TestLauncher(unittest.TestCase):
    def test_a_second_start_finds_the_running_copy(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self.assertEqual(launcher.running_instance(root, 0), "")
            httpd, state = server.create_server(port=0, root=root)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            port = httpd.server_address[1]
            try:
                # Found by the note it left in its data folder, and found on the usual port without one.
                launcher._note_instance(root, port)
                self.assertEqual(json.loads(paths.instance_file(root).read_text())["port"], port)
                self.assertEqual(launcher.running_instance(root, 0), f"http://127.0.0.1:{port}")
                launcher._forget_instance(root, port + 1)       # another copy's note is not this one's to remove
                self.assertTrue(paths.instance_file(root).exists())
                launcher._forget_instance(root, port)
                self.assertFalse(paths.instance_file(root).exists())
                self.assertEqual(launcher.running_instance(root, port), f"http://127.0.0.1:{port}")
            finally:
                state.shutdown()
                httpd.shutdown()
                httpd.server_close()
            # A note left behind by a copy that is gone, or a port something else answers on, is nobody.
            launcher._note_instance(root, port)
            self.assertEqual(launcher.running_instance(root, port), "")

    def test_a_signal_ends_the_app_even_when_the_main_thread_is_busy_elsewhere(self):
        import os
        import signal

        if not hasattr(signal, "SIGTERM") or os.name == "nt":
            self.skipTest("POSIX signals only")
        stop = threading.Event()
        before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        old_fd = signal.set_wakeup_fd(-1)
        try:
            launcher.watch_signals(stop)
            os.kill(os.getpid(), signal.SIGTERM)
            self.assertTrue(stop.wait(5))
        finally:
            signal.set_wakeup_fd(old_fd)
            for sig, handler in before.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    unittest.main()
