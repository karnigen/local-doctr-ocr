import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import server


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.config = root / "config.toml"
        self.config.write_text("test = true\n", encoding="utf-8")
        self.socket = root / "server.sock"
        self.instance = server.OcrServer(self.config, self.socket, idle_seconds=30)
        self.thread = threading.Thread(target=self.instance.serve)
        self.thread.start()
        self.addCleanup(self.stop_instance)
        deadline = time.monotonic() + 3
        while not self.socket.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.socket.exists())

    def stop_instance(self):
        with self.instance.lock:
            self.instance.stopping = True
        self.thread.join(3)
        self.assertFalse(self.thread.is_alive())

    def request(self, pid=None, fingerprint=None):
        return server.send_request(
            self.socket,
            {
                "command": "recognize",
                "client_pid": pid or os.getpid(),
                "config_fingerprint": fingerprint or self.instance.config_fingerprint,
                "image": str(self.config),
            },
        )

    def test_reuses_models_and_preserves_other_clients(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        with patch.object(server, "load_predictor", return_value=("model", {})) as load:
            with patch.object(server, "recognize", return_value={"rendered": "ok", "exported": {}}):
                self.request()
                self.request(child.pid)
                self.assertEqual(load.call_count, 1)
                with self.assertRaisesRegex(RuntimeError, "another"):
                    server.send_request(self.socket, {"command": "stop", "client_pid": os.getpid()})
                self.assertTrue(server.send_request(self.socket, {"command": "ping"})["ok"])
                child.terminate()
                child.wait()
                root = Path(self.directory.name)
                with patch.object(server, "runtime_paths", return_value=(self.socket, root / "lock", root / "log")):
                    message = server.stop_server(self.config, os.getpid())
                self.assertIn("stopped", message)
                self.assertFalse(self.socket.exists())

    def test_reports_configuration_changes_and_idle_shutdown(self):
        with self.assertRaisesRegex(RuntimeError, "configuration changed"):
            self.request(fingerprint="wrong")
        self.instance.idle_seconds = 0.1
        self.thread.join(3)
        self.assertFalse(self.thread.is_alive())
        self.assertFalse(self.socket.exists())

    def test_running_requests_are_serialized_and_cannot_be_stopped(self):
        started = threading.Event()
        release = threading.Event()
        results = []
        errors = []

        def fake_recognize(*_args):
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test timed out")
            return {"rendered": "ok", "exported": {}}

        def run_request():
            try:
                results.append(self.request())
            except Exception as error:
                errors.append(error)

        with patch.object(server, "load_predictor", return_value=("model", {})) as load:
            with patch.object(server, "recognize", side_effect=fake_recognize):
                first = threading.Thread(target=run_request)
                second = threading.Thread(target=run_request)
                first.start()
                try:
                    self.assertTrue(started.wait(3))
                    second.start()
                    deadline = time.monotonic() + 3
                    while time.monotonic() < deadline:
                        with self.instance.lock:
                            if self.instance.active == 2:
                                break
                        time.sleep(0.01)
                    with self.instance.lock:
                        self.assertEqual(self.instance.active, 2)
                    with self.assertRaisesRegex(RuntimeError, "in use"):
                        server.send_request(self.socket, {"command": "stop", "client_pid": os.getpid()})
                finally:
                    release.set()
                    first.join(5)
                    if second.ident is not None:
                        second.join(5)
                self.assertFalse(first.is_alive())
                self.assertFalse(second.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(len(results), 2)
                self.assertEqual(load.call_count, 1)

    def test_shutdown_after_last_client_exits(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        with patch.object(server, "load_predictor", return_value=("model", {})):
            with patch.object(server, "recognize", return_value={"rendered": "ok", "exported": {}}):
                self.request(child.pid)
        child.terminate()
        child.wait()
        self.thread.join(3)
        self.assertFalse(self.thread.is_alive())
        self.assertFalse(self.socket.exists())


if __name__ == "__main__":
    unittest.main()
