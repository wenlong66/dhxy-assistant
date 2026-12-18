"""Connection and task cancellation controls, without a real device."""
import importlib.util
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class WorkerTaskStopTests(unittest.TestCase):
    def test_stop_keeps_connection_preview_and_allows_another_task(self):
        import gui_app
        for command in ("auto_answer", "auto_daily", "auto_ring", "auto_exam", "auto_wuyao"):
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
        with patch("device_worker.threading.Thread"):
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
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.ui_path = Path(self.temporary.name) / "gui.ini"
        settings_class = gui_app.QSettings
        self.settings_patch = patch.object(
            gui_app, "QSettings", side_effect=lambda *_: settings_class(str(self.ui_path), settings_class.Format.IniFormat))
        settings_mock = self.settings_patch.start()
        settings_mock.Status = settings_class.Status
        settings_mock.Format = settings_class.Format
        self.addCleanup(self.settings_patch.stop)
        self.worker = Mock(busy=False, stop_requested=False, preview_enabled=True,
                           cancelled=threading.Event())
        self.worker.thread.is_alive.return_value = False
        self.worker.stop.side_effect = self.worker.cancelled.set
        settings = dict.fromkeys(("adb_path", "address", "account_scope", "layout"), "")
        with patch.object(gui_app, "ProcessDeviceWorker", return_value=self.worker), \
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

    def test_close_during_a_task_stops_asynchronously_without_a_modal_blocker(self):
        import gui_app
        from PySide6.QtGui import QCloseEvent
        self.window.connected = True
        self.window.current_busy = True
        self.worker.busy = True
        self.worker.thread.is_alive.return_value = True
        event = QCloseEvent()
        try:
            with patch.object(gui_app.QTimer, "singleShot") as retry, \
                    patch.object(gui_app.QMessageBox, "information") as dialog:
                self.window.closeEvent(event)
                self.assertFalse(event.isAccepted())
                self.assertTrue(self.window._closing)
                self.worker.shutdown.assert_called_once_with()
                self.worker.thread.join.assert_not_called()
                dialog.assert_not_called()
                self.assertEqual(retry.call_args.args[0], 50)
                self.assertFalse(self.window.daily_start_btn.isEnabled())
                self.worker.thread.is_alive.return_value = False
                finished = QCloseEvent()
                self.window.closeEvent(finished)
                self.assertTrue(finished.isAccepted())
                self.worker.shutdown.assert_called_once_with()
        finally:
            self.worker.thread.is_alive.return_value = False

    def test_idle_stop_has_no_effect_on_connection_preview_or_future_schedule(self):
        window = self.window
        window.connected = True
        window._refresh_controls()
        before = window.logs.toPlainText()
        self.assertFalse(window.stop_btn.isEnabled())
        window.stop_task()
        self.worker.stop.assert_not_called()
        self.worker.disconnect.assert_not_called()
        self.assertFalse(window.was_stopped)
        self.assertFalse(self.worker.cancelled.is_set())
        self.assertTrue(self.worker.preview_enabled)
        self.assertTrue(window.connected)
        self.assertEqual(window.logs.toPlainText(), before)

    def test_stopping_daily_does_not_disable_later_scheduled_task(self):
        import gui_app
        from datetime import datetime
        window = self.window
        window.connected = True
        with patch.object(gui_app, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 2, 12, 21)
            window.auto_wuyao.setChecked(True)
            window.run_command("auto_daily")
            window.stop_btn.click()
            self.worker.stop.assert_called_once()
            self.assertTrue(self.worker.cancelled.is_set())
            self.assertFalse(window.was_stopped)
            clock.now.return_value = datetime(2026, 12, 2, 12, 22)
            window.check_wuyao_time()
            self.worker.submit.assert_called_once_with("auto_daily")
            self.worker.cancelled.clear()  # Worker clears only when the current task has exited.
            window.on_event("done", ("auto_daily", {"reason": "stopped"}))
            self.assertIn("当前日常任务已停止", window.logs.toPlainText())
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 2)
            self.assertEqual(self.worker.submit.call_args.args, ("auto_wuyao",))
            self.assertTrue(window.auto_wuyao.isChecked())
            self.worker.disconnect.assert_not_called()

    def test_task_stop_log_is_distinct_from_disconnect_shutdown_log(self):
        self.window.on_event("stop_requested", None)
        message = self.window.logs.toPlainText().splitlines()[-1]
        self.assertIn("已请求停止当前任务", message)
        self.assertIn("后续任务仍可正常启动", message)
        self.assertNotIn("终止设备进程", message)
        self.window.stopping = True
        self.window.on_event("stop_requested", None)
        self.assertIn("最多等待5秒", self.window.logs.toPlainText().splitlines()[-1])

    def test_forced_disconnect_reports_recovery_and_allows_reconnection(self):
        self.window.connected = True
        self.window.current_busy = True
        self.window.stopping = True
        self.window.on_event("disconnected", {"forced": True})
        self.assertFalse(self.window.connected)
        self.assertFalse(self.window.current_busy)
        self.assertTrue(self.window.connect_btn.isEnabled())
        self.assertIn("已终止设备进程", self.window.logs.toPlainText())

    def devices(self, count):
        return [{"name": f"实例{i}", "adb_path": f"C:/adb{i}.exe", "address": f"127.0.0.1:{5555 + i}"}
                for i in range(count)]

    def test_ai_config_button_creates_template_then_preserves_existing_file(self):
        import gui_app
        folder = Path(self.temporary.name)
        target = folder / "config/ai.local.json"
        target.parent.mkdir()
        template = folder / "config/ai.example.json"
        template.write_text('{"base_url": "https://api.openai.com/v1", "model": "YOUR_MODEL_ID", "api_key": "YOUR_API_KEY"}\n', encoding="utf-8")
        expected = template.read_bytes()
        self.assertEqual(self.window.ai_config_btn.text(), "配置 AI")
        with patch.object(gui_app, "ROOT", folder), \
                patch.object(gui_app, "LOCAL_AI_CONFIG", target, create=True), \
                patch.object(gui_app.QDesktopServices, "openUrl", return_value=True) as open_file:
            self.window.ai_config_btn.click()
            self.assertEqual(target.read_bytes(), expected)
            self.assertEqual(open_file.call_args.args[0].toLocalFile(), str(target).replace("\\", "/"))
            existing = b'{invalid-json-with-private-value}'
            target.write_bytes(existing)
            template.unlink()
            self.window.ai_config_btn.click()
            self.assertEqual(target.read_bytes(), existing)
            self.assertEqual(open_file.call_count, 2)
        self.assertNotIn("private-value", self.window.logs.toPlainText())
        self.worker.submit.assert_not_called()

    def test_ai_config_button_reports_default_application_failure(self):
        import gui_app
        target = Path(self.temporary.name) / "ai.local.json"
        target.write_text("{}", encoding="utf-8")
        with patch.object(gui_app, "LOCAL_AI_CONFIG", target, create=True), \
                patch.object(gui_app.QDesktopServices, "openUrl", return_value=False):
            self.window.ai_config_btn.click()
        self.assertIn("无法打开 AI 配置文件", self.window.logs.toPlainText())
        self.assertIn("config/ai.local.json", self.window.logs.toPlainText())
        self.assertEqual(target.read_text(encoding="utf-8"), "{}")

    def test_ai_config_creation_failure_does_not_launch_or_expose_error_details(self):
        import gui_app
        folder = Path(self.temporary.name)
        target = folder / "config/ai.local.json"
        with patch.object(gui_app, "ROOT", folder), \
                patch.object(gui_app, "LOCAL_AI_CONFIG", target, create=True), \
                patch.object(Path, "read_text", side_effect=OSError("private-error-details")), \
                patch.object(gui_app.QDesktopServices, "openUrl") as open_file:
            self.window.ai_config_btn.click()
        open_file.assert_not_called()
        self.assertFalse(target.exists())
        self.assertIn("无法打开 AI 配置文件", self.window.logs.toPlainText())
        self.assertNotIn("private-error-details", self.window.logs.toPlainText())

    def test_quiz_pacing_controls_forward_only_to_supported_automatic_tasks(self):
        window = self.window
        self.assertEqual((window.quiz_pause_min.value(), window.quiz_pause_max.value(),
                          window.quiz_poll_interval.value()), (.1, .3, .1))
        window.quiz_pause_min.setValue(.1)
        window.quiz_pause_max.setValue(.4)
        window.quiz_poll_interval.setValue(.15)
        automatic = window.answer_params(execute=True, automatic=True)
        self.assertEqual(automatic["input_pause_seconds"], (.1, .4))
        self.assertEqual(automatic["poll_seconds"], .15)
        self.assertNotIn("input_pause_seconds", window.answer_params(execute=False))
        for command, start in (("auto_daily", window.start_daily), ("auto_ring", window.start_ring),
                               ("auto_exam", window.start_exam)):
            with self.subTest(command=command), patch.object(window, "run_command") as run:
                start()
                self.assertEqual(run.call_args.args[0], command)
                self.assertEqual(run.call_args.kwargs["input_pause_seconds"], (.1, .4))
                self.assertEqual(run.call_args.kwargs["poll_seconds"], .15)
        window.current_busy = True
        window._refresh_controls()
        self.assertTrue(all(not spin.isEnabled() for spin in
                            (window.quiz_pause_min, window.quiz_pause_max, window.quiz_poll_interval)))

    def test_quiz_pacing_is_restored_after_reopening(self):
        import gui_app
        self.window.quiz_pause_min.setValue(0.)
        self.window.quiz_pause_max.setValue(.3)
        self.window.quiz_poll_interval.setValue(.05)
        settings = dict.fromkeys(("adb_path", "address", "account_scope", "layout"), "")
        with patch.object(gui_app, "ProcessDeviceWorker", return_value=self.worker), \
                patch.object(gui_app, "local_settings", return_value=settings):
            reopened = gui_app.MainWindow()
        try:
            self.assertEqual(reopened.quiz_pacing_options(), {"input_pause_seconds": (0., .3), "poll_seconds": .05})
        finally:
            reopened.close()

    def test_invalid_quiz_pacing_stops_start_and_invalid_saved_values_restore_defaults(self):
        import gui_app
        self.window.quiz_pause_min.setValue(2.)
        self.window.quiz_pause_max.setValue(1.)
        with patch.object(self.window, "run_command") as run, patch.object(gui_app.QMessageBox, "question") as confirm:
            self.window.start_auto_answer()
            self.window.start_exam()
        run.assert_not_called()
        confirm.assert_not_called()
        self.assertIn("等待", self.window.logs.toPlainText())
        self.window.ui_settings.setValue("quiz_pacing/min_seconds", "nan")
        self.window.ui_settings.sync()
        settings = dict.fromkeys(("adb_path", "address", "account_scope", "layout"), "")
        with patch.object(gui_app, "ProcessDeviceWorker", return_value=self.worker), \
                patch.object(gui_app, "local_settings", return_value=settings):
            reopened = gui_app.MainWindow()
        try:
            self.assertEqual(reopened.quiz_pacing_options(), {"input_pause_seconds": (.1, .3), "poll_seconds": .1})
            self.assertIn("答题节奏设置读取失败", reopened.logs.toPlainText())
        finally:
            reopened.close()

    def test_quiz_pacing_save_failure_is_reported(self):
        from PySide6.QtCore import QSettings
        with patch.object(self.window.ui_settings, "status", return_value=QSettings.Status.AccessError):
            self.window.quiz_pause_min.setValue(.15)
        self.assertIn("答题节奏设置保存失败", self.window.logs.toPlainText())

    def test_auto_connect_defaults_on_and_can_be_disabled(self):
        window = self.window
        self.assertTrue(window.auto_connect.isChecked())
        window.auto_connect.setChecked(False)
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

    def test_auto_connect_remembers_both_states_after_reopening(self):
        import gui_app
        settings = dict.fromkeys(("adb_path", "address", "account_scope", "layout"), "")
        for checked in (False, True):
            with self.subTest(checked=checked):
                self.window.auto_connect.setChecked(checked)
                self.assertTrue(self.ui_path.exists())
                with patch.object(gui_app, "ProcessDeviceWorker", return_value=self.worker), \
                        patch.object(gui_app, "local_settings", return_value=settings):
                    reopened = gui_app.MainWindow()
                try:
                    self.assertEqual(reopened.auto_connect.isChecked(), checked)
                finally:
                    reopened.close()

    def test_invalid_saved_choice_disables_auto_connect_and_reports_error(self):
        import gui_app
        self.window.ui_settings.setValue("auto_connect", "invalid")
        self.window.ui_settings.sync()
        settings = dict.fromkeys(("adb_path", "address", "account_scope", "layout"), "")
        with patch.object(gui_app, "ProcessDeviceWorker", return_value=self.worker), \
                patch.object(gui_app, "local_settings", return_value=settings):
            reopened = gui_app.MainWindow()
        try:
            self.assertFalse(reopened.auto_connect.isChecked())
            self.assertIn("自动连接设置读取失败", reopened.logs.toPlainText())
        finally:
            reopened.close()

    def test_auto_connect_save_failure_is_reported(self):
        from PySide6.QtCore import QSettings
        with patch.object(self.window.ui_settings, "status", return_value=QSettings.Status.AccessError):
            self.window.auto_connect.setChecked(False)
        self.assertIn("自动连接设置保存失败", self.window.logs.toPlainText())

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

    def test_wuyao_manual_button_ignores_quiz_options_and_blocks_duplicate_start(self):
        window = self.window
        self.assertEqual(window.wuyao_start_btn.text(), "开始耀武台")
        self.assertFalse(window.auto_wuyao.isChecked())
        self.assertFalse(window.wuyao_start_btn.isEnabled())
        window.connected = True
        window._refresh_controls()
        self.assertTrue(window.wuyao_start_btn.isEnabled())
        with patch.object(window, "quiz_options", side_effect=AssertionError("Not a quiz")):
            window.wuyao_start_btn.click()
        self.worker.submit.assert_called_once_with("auto_wuyao")
        self.assertFalse(window.wuyao_start_btn.isEnabled())
        self.assertTrue(window.stop_btn.isEnabled())
        window.start_wuyao()
        self.worker.submit.assert_called_once()

    def test_wuyao_timer_checks_twice_only_and_success_consumes_window(self):
        import gui_app
        from datetime import datetime, timedelta
        window = self.window
        window.connected = True
        now = datetime(2026, 12, 2, 12, 21, 59)
        with patch.object(gui_app, "datetime") as clock:
            clock.now.return_value = now
            window.auto_wuyao.setChecked(True)
            self.worker.submit.assert_not_called()
            now = now + timedelta(seconds=1)
            clock.now.return_value = now
            window.check_wuyao_time()
            self.worker.submit.assert_called_once_with("auto_wuyao", preempt=True)
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 1)
            window.on_event("done", ("auto_wuyao", {"reason": "not_available", "message": "no task"}))
            clock.now.return_value = now + timedelta(seconds=59)
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 1)
            clock.now.return_value = now + timedelta(seconds=60)
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 2)
            window.on_event("done", ("auto_wuyao", {"reason": "not_available", "message": "no task"}))
            clock.now.return_value = now + timedelta(minutes=5)
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 2)
            clock.now.return_value = now.replace(hour=18, minute=2)
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 3)
            window.on_event("done", ("auto_wuyao", {"reason": "completed", "message": "three rounds"}))
            clock.now.return_value = now.replace(hour=18, minute=10)
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 3)

    def test_wuyao_timer_never_preempts_busy_disconnected_or_stopped_state(self):
        import gui_app
        from datetime import datetime
        window = self.window
        with patch.object(gui_app, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 2, 18, 2)
            window.auto_wuyao.setChecked(True)
            self.worker.submit.assert_not_called()
            for owner, field in ((window, "current_busy"), (self.worker, "busy"),
                                 (window, "stopping"), (self.worker, "stop_requested"), (window, "was_stopped")):
                window.connected = True
                setattr(owner, field, True)
                window.check_wuyao_time()
                self.worker.submit.assert_not_called()
                setattr(owner, field, False)
            window.check_wuyao_time()
            self.worker.submit.assert_called_once_with("auto_wuyao", preempt=True)
            window.stop_btn.click()
            self.worker.cancelled.clear()
            window.on_event("done", ("auto_wuyao", {"reason": "stopped", "message": "stopped"}))
            window.check_wuyao_time()
            self.worker.submit.assert_called_once()
            clock.now.return_value = datetime(2026, 12, 3, 18, 2)
            window.check_wuyao_time()
            self.assertEqual(self.worker.submit.call_count, 2)

    def test_wuyao_error_does_not_reenter_half_finished_task_and_submit_rejection_does_not_count(self):
        import gui_app
        from datetime import datetime
        window = self.window
        window.connected = True
        with patch.object(gui_app, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 2, 18, 2)
            self.worker.submit.return_value = False
            window.auto_wuyao.setChecked(True)
            self.assertEqual(window.wuyao_schedule.checks, {})
            self.worker.submit.return_value = True
            window.check_wuyao_time()
            window.on_event("error", ("auto_wuyao", "unknown page"))
            self.worker.submit.reset_mock()
            clock.now.return_value = datetime(2026, 12, 2, 18, 10)
            window.check_wuyao_time()
            self.worker.submit.assert_not_called()

    def wait_for_bank(self, condition):
        deadline = time.monotonic() + 2
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(condition(), self.window.logs.toPlainText())

    def test_bank_tab_refresh_and_search_during_task_read_only_committed_answers(self):
        import json
        from PySide6.QtWidgets import QPushButton
        from quiz_core import Question, QuizStore
        window = self.window
        window.connected = True
        window.run_command("auto_answer")
        self.worker.busy = True
        config = self.ui_path.with_name("local.json")
        db = self.ui_path.with_name("quiz.sqlite3")
        config.write_text(json.dumps({"database": str(db), "account_scope": "test"}), encoding="utf-8")
        store = QuizStore(db)
        self.addCleanup(store.close)
        for scope in ("test", "other"):
            question = Question("测试题目", (("A", "甲"), ("B", "乙")), "instance", scope=scope)
            store.learn_revealed_answer(question, "甲", "offline")
        table = window.bank_table
        with patch("gui_backend.LOCAL_CONFIG", config):
            with store.transaction() as tx:
                tx.execute("UPDATE answers SET answer_text='乙' WHERE scope='test'")
                window.tabs.setCurrentWidget(table.parentWidget())
                self.wait_for_bank(lambda: table.rowCount() == 1)
                self.assertEqual(table.item(0, 2).text(), "甲")
            refresh = next(b for b in window.tabs.currentWidget().findChildren(QPushButton) if b.text() == "刷新题库")
            refresh.click()
            self.wait_for_bank(lambda: table.item(0, 2).text() == "乙")
            window.bank_search.setText("甲")
            window.bank_search.returnPressed.emit()
            self.wait_for_bank(lambda: table.rowCount() == 0)
            window.bank_search.clear()
            window.tabs.setCurrentIndex(0)
            window.tabs.setCurrentWidget(table.parentWidget())
            self.wait_for_bank(lambda: table.rowCount() == 1)
        self.worker.submit.assert_called_once_with("auto_answer")
        self.assertTrue(window.current_busy)
        self.assertEqual(window.current_command, "auto_answer")
        window.stop_btn.click()
        self.worker.stop.assert_called_once_with()

    def test_bank_error_does_not_end_active_task(self):
        window = self.window
        window.run_command("auto_daily")
        with patch("gui_backend.DeviceBackend.bank", side_effect=OSError("offline error")):
            window.refresh_bank()
            self.wait_for_bank(lambda: "offline error" in window.logs.toPlainText())
        self.assertTrue(window.current_busy)
        self.assertEqual(window.current_command, "auto_daily")
        self.assertTrue(window.stop_btn.isEnabled())
        self.worker.submit.assert_called_once_with("auto_daily")

    def test_task_stop_is_separate_from_disconnect(self):
        window = self.window
        self.assertEqual(window.disconnect_btn.text(), "断开")
        self.assertEqual(window.stop_btn.text(), "停止")
        self.assertIs(window.stop_btn.parentWidget(), window.preview_label.parentWidget())
        window.connected = True
        window._refresh_controls()
        self.assertFalse(window.stop_btn.isEnabled())
        for command in ("capture", "answer", "auto_answer", "auto_daily", "auto_ring", "auto_exam", "auto_wuyao"):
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
