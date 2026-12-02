"""Connection and task cancellation controls, without a real device."""
import importlib.util
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class WorkerTaskStopTests(unittest.TestCase):
    def test_stop_keeps_connection_preview_and_allows_another_task(self):
        import gui_app
        for command in ("auto_answer", "auto_daily", "auto_ring", "auto_exam"):
            with self.subTest(command=command):
                started, release, done, guarded = (threading.Event() for _ in range(4))
                messages = []
                backend = Mock(session=SimpleNamespace(capture=Mock()))

                def operation(*, should_stop, on_result):
                    started.set()
                    if not release.wait(2) or not should_stop():
                        raise AssertionError("Cancellation did not reach the active task")
                    return {"reason": "stopped"}

                def emit(kind, payload):
                    messages.append((kind, payload))
                    if kind == "done":
                        (done if payload[0] == command else guarded).set()

                setattr(backend, command, operation)
                worker = gui_app.DeviceWorker(
                    SimpleNamespace(message=SimpleNamespace(emit=emit)),
                    backend_factory=lambda: backend)
                try:
                    worker.preview_enabled = True
                    self.assertTrue(worker.submit(command))
                    self.assertTrue(started.wait(2))
                    worker.stop()
                    self.assertTrue(worker.cancelled.is_set())
                    self.assertFalse(worker.submit("guard"))
                    release.set()
                    self.assertTrue(done.wait(2))
                    self.assertFalse(worker.busy)
                    self.assertFalse(worker.stop_requested)
                    self.assertFalse(worker.cancelled.is_set())
                    self.assertTrue(worker.preview_enabled)
                    backend.disconnect.assert_not_called()
                    self.assertFalse(any(kind in ("error", "disconnected") for kind, _ in messages), messages)
                    self.assertIn(("done", (command, {"reason": "stopped"})), messages)
                    self.assertTrue(worker.submit("guard"))
                    self.assertTrue(guarded.wait(2))
                finally:
                    release.set()
                    worker.shutdown()
                    worker.thread.join(2)
                self.assertFalse(worker.thread.is_alive())

    def test_stop_while_idle_does_not_cancel_preview(self):
        import gui_app
        with patch.object(gui_app.threading, "Thread"):
            worker = gui_app.DeviceWorker(Mock())
        worker.preview_enabled = True
        worker.stop()
        self.assertFalse(worker.cancelled.is_set())
        self.assertTrue(worker.preview_enabled)
        self.assertTrue(worker.queue.empty())


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class GuiConnectionControlTests(unittest.TestCase):
    def setUp(self):
        import gui_app
        from PySide6.QtWidgets import QApplication
        self.environment = patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"})
        self.environment.start()
        self.app = QApplication.instance() or QApplication([])
        self.worker = Mock(busy=False, stop_requested=False, preview_enabled=True,
                           cancelled=threading.Event())
        self.worker.thread.is_alive.return_value = False
        self.worker.stop.side_effect = self.worker.cancelled.set
        settings = dict.fromkeys(("adb_path", "address", "account_scope", "layout"), "")
        with patch.object(gui_app, "DeviceWorker", return_value=self.worker), \
                patch.object(gui_app, "local_settings", return_value=settings):
            self.window = gui_app.MainWindow()
        self.save = patch.object(self.window, "save_settings", return_value=True)
        self.save.start()

    def tearDown(self):
        self.window.current_busy = False
        self.window.stopping = False
        self.worker.busy = False
        self.worker.stop_requested = False
        self.window.close()
        self.save.stop()
        self.environment.stop()

    def devices(self, count):
        return [{"name": f"实例{i}", "adb_path": f"C:/adb{i}.exe", "address": f"127.0.0.1:{5555 + i}"}
                for i in range(count)]

    def test_auto_connect_is_opt_in_and_uses_the_discovered_device(self):
        window = self.window
        self.assertFalse(window.auto_connect.isChecked())
        window.on_event("done", ("devices", self.devices(1)))
        self.worker.submit.assert_not_called()
        window.auto_connect.setChecked(True)
        window.on_event("done", ("devices", self.devices(1)))
        self.worker.submit.assert_called_once_with("connect")
        self.assertEqual(window.adb_edit.text(), "C:/adb0.exe")
        self.assertEqual(window.addr_edit.text(), "127.0.0.1:5555")
        self.assertTrue(window.current_busy)
        self.assertFalse(window.auto_connect.isEnabled())
        self.assertFalse(window.stop_btn.isEnabled())

    def test_multiple_devices_preserve_selected_or_configured_address(self):
        window = self.window
        window.on_event("done", ("devices", self.devices(2)))
        window.device_combo.setCurrentIndex(2)
        window.auto_connect.setChecked(True)
        window.on_event("done", ("devices", list(reversed(self.devices(2)))))
        self.assertEqual(window.device_combo.currentData()["address"], "127.0.0.1:5556")
        self.worker.submit.assert_called_once_with("connect")
        self.assertEqual(window.addr_edit.text(), "127.0.0.1:5556")
        window.current_busy = False
        window.device_combo.clear()
        self.worker.submit.reset_mock()
        window.on_event("done", ("devices", self.devices(2)))
        self.worker.submit.assert_called_once_with("connect")
        self.assertEqual(window.device_combo.currentData()["address"], "127.0.0.1:5556")

    def test_empty_or_ambiguous_scan_does_not_auto_connect(self):
        self.window.auto_connect.setChecked(True)
        for devices in ([], self.devices(2)):
            with self.subTest(count=len(devices)):
                self.window.on_event("done", ("devices", devices))
                self.worker.submit.assert_not_called()

    def test_cancelled_scan_does_not_auto_connect(self):
        self.window.auto_connect.setChecked(True)
        self.window.stop_device()
        self.window.on_event("done", ("devices", self.devices(1)))
        self.worker.submit.assert_not_called()
        self.worker.disconnect.assert_called_once_with()

    def test_task_stop_is_separate_from_disconnect(self):
        window = self.window
        self.assertEqual(window.disconnect_btn.text(), "断开")
        self.assertEqual(window.stop_btn.text(), "停止")
        self.assertIs(window.stop_btn.parentWidget(), window.preview_label.parentWidget())
        window.connected = True
        window._refresh_controls()
        self.assertFalse(window.stop_btn.isEnabled())
        for command in ("capture", "answer", "auto_answer", "auto_daily", "auto_ring", "auto_exam"):
            with self.subTest(command=command):
                window.run_command(command)
                is_automatic = command.startswith("auto_")
                self.assertEqual(window.stop_btn.isEnabled(), is_automatic)
                if is_automatic:
                    self.worker.stop.reset_mock()
                    window.stop_btn.click()
                    self.worker.stop.assert_called_once_with()
                    self.worker.disconnect.assert_not_called()
                    self.assertTrue(window.connected)
                    self.assertTrue(self.worker.preview_enabled)
                    self.assertFalse(window.stop_btn.isEnabled())
                window.on_event("error", (command, "offline completion"))
                self.worker.cancelled.clear()
                self.assertFalse(window.stop_btn.isEnabled())
        window.disconnect_btn.click()
        self.worker.disconnect.assert_called_once_with()
        self.assertTrue(window.stopping)
        window.on_event("disconnected", {})
        self.assertFalse(window.connected)
        self.assertFalse(window.stopping)


if __name__ == "__main__":
    unittest.main()
