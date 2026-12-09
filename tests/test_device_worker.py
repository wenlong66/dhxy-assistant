"""Exercise device-process failures without an emulator or native Maa handles."""
import functools
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gui_app
from gui_backend import DeviceBackend


class StalledSession:
    def __init__(self, folder, mode, config, *, execute=False):
        self.folder = Path(folder)
        self.mode = mode
        self.execute = execute
        self.address = "offline-device"
        self.on_frame = None

    def connect(self):
        return self

    def capture(self):
        import numpy as np
        return np.zeros((100, 100, 3), dtype=np.uint8)

    def stall(self):
        (self.folder / "blocked").touch()
        while not (self.folder / "release").exists():
            time.sleep(0.01)

    def close(self):
        if self.mode == "close":
            self.stall()

    def __del__(self):
        if self.mode == "destroy":
            self.stall()


class OfflineBackend(DeviceBackend):
    def __init__(self, folder, mode):
        super().__init__(functools.partial(StalledSession, folder, mode))
        self.folder = Path(folder)

    def _config(self):
        return {"database": self.folder / "quiz.sqlite3"}

    def guard(self):
        if self.session.mode == "crash":
            os._exit(2)
        if self.session.mode == "call":
            self.session.stall()
            (self.folder / "late-input").touch()
        return {}

    def auto_answer(self, *, should_stop, on_result):
        (self.folder / "blocked").touch()
        while not should_stop():
            time.sleep(0.01)
        return {"reason": "stopped", "submitted": 0}


class DeviceProcessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.messages = []
        self.connected = threading.Event()
        self.disconnected = threading.Event()
        self.answered = threading.Event()
        self.worker = None
        grace = patch("device_worker.DEVICE_SHUTDOWN_GRACE_SECONDS", 0.2)
        grace.start()
        self.addCleanup(grace.stop)

    def emit(self, kind, payload):
        self.messages.append((kind, payload))
        if kind == "done" and payload[0] == "connect":
            self.connected.set()
        if kind == "disconnected":
            self.disconnected.set()
        if kind == "done" and payload[0] == "auto_answer":
            self.answered.set()

    def start(self, mode):
        self.worker = gui_app.ProcessDeviceWorker(
            SimpleNamespace(message=SimpleNamespace(emit=self.emit)),
            backend_factory=functools.partial(OfflineBackend, self.folder, mode))
        self.assertTrue(self.worker.submit("connect"))
        self.assertTrue(self.connected.wait(8), self.messages)

    def wait_until_blocked(self):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if (self.folder / "blocked").exists():
                return
            time.sleep(0.01)
        self.fail("Did not enter the blocked native call")

    def tearDown(self):
        (self.folder / "release").touch()
        if self.worker is not None:
            self.worker.shutdown()
            self.worker.thread.join(8)
            self.assertFalse(self.worker.thread.is_alive(), "Worker did not exit")
        self.temporary.cleanup()

    def test_disconnect_recovers_from_blocked_close(self):
        self.start("close")
        self.worker.disconnect()
        self.wait_until_blocked()
        self.assertTrue(self.disconnected.wait(7), "Disconnect is stuck in session.close()")
        self.assertFalse(self.worker.stop_requested)
        self.assertFalse((self.folder / "quiz.device.lock").exists())

    def test_disconnect_recovers_from_blocked_destructor(self):
        self.start("destroy")
        self.worker.disconnect()
        self.wait_until_blocked()
        self.assertTrue(self.disconnected.wait(7), "Disconnect is stuck destroying the session")
        self.assertFalse((self.folder / "quiz.device.lock").exists())

    def test_disconnect_kills_inflight_call_before_reconnect(self):
        self.start("call")
        self.assertTrue(self.worker.submit("guard"))
        self.wait_until_blocked()
        self.worker.disconnect()
        self.assertFalse(self.worker.submit("guard"))
        self.assertTrue(self.disconnected.wait(7), "Disconnect is queued behind a stuck call")
        (self.folder / "release").touch()
        self.assertFalse((self.folder / "late-input").exists())
        self.connected.clear()
        self.assertTrue(self.worker.submit("connect"))
        self.assertTrue(self.connected.wait(8), self.messages)
        self.assertFalse((self.folder / "late-input").exists())

    def test_normal_stop_keeps_the_same_process_connection_and_preview(self):
        self.start("normal")
        process = self.worker.process
        self.assertTrue(self.worker.preview_enabled)
        self.assertTrue(self.worker.submit("auto_answer"))
        self.wait_until_blocked()
        self.worker.stop()
        self.assertTrue(self.answered.wait(3), self.messages)
        self.assertFalse(self.worker.cancelled.is_set())
        self.assertTrue(self.worker.preview_enabled)
        self.assertTrue(process.is_alive())
        self.assertFalse(self.disconnected.is_set())
        self.assertTrue(self.worker.submit("guard"))

    def test_crashed_device_process_releases_only_its_lock(self):
        self.start("crash")
        process = self.worker.process
        self.assertTrue(self.worker.submit("guard"))
        self.assertTrue(self.disconnected.wait(5), self.messages)
        self.assertFalse(process.is_alive())
        self.assertFalse((self.folder / "quiz.device.lock").exists())
        self.assertFalse(self.worker.busy)

    def test_disconnect_does_not_remove_another_process_lock(self):
        self.start("close")
        self.worker.disconnect()
        self.wait_until_blocked()
        lock = self.folder / "quiz.device.lock"
        content = json.dumps({"pid": os.getpid()})
        lock.write_text(content, encoding="utf-8")
        self.assertTrue(self.disconnected.wait(5), self.messages)
        self.assertEqual(lock.read_text(encoding="utf-8"), content)
        self.assertTrue(any(kind == "error" and "不属于" in payload[1]
                            for kind, payload in self.messages), self.messages)

    def test_supervisor_error_still_terminates_the_process_and_releases_its_lock(self):
        self.start("call")
        process = self.worker.process
        forward = self.worker._forward
        def fail_on_guard(kind, payload):
            if kind == "started" and payload == "guard":
                raise RuntimeError("offline transport failure")
            forward(kind, payload)
        with patch.object(self.worker, "_forward", side_effect=fail_on_guard):
            self.assertTrue(self.worker.submit("guard"))
            self.worker.thread.join(5)
        self.assertFalse(self.worker.thread.is_alive())
        self.assertFalse(process.is_alive())
        self.assertFalse((self.folder / "quiz.device.lock").exists())

    def test_shutdown_does_not_wait_forever_for_native_teardown(self):
        self.start("destroy")
        self.worker.shutdown()
        self.wait_until_blocked()
        self.worker.thread.join(7)
        self.assertFalse(self.worker.thread.is_alive(), "Window shutdown is stuck in native teardown")
        self.assertFalse((self.folder / "quiz.device.lock").exists())


if __name__ == "__main__":
    unittest.main()
