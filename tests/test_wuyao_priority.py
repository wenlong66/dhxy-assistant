"""GUI scheduling stays serial while timed Wuyao interrupts and resumes daily/ring jobs."""
import importlib.util
import unittest
from datetime import datetime
from unittest.mock import patch

import test_gui_controls as controls


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class WuyaoPriorityTests(unittest.TestCase):
    setUp = controls.GuiConnectionControlTests.setUp
    tearDown = controls.GuiConnectionControlTests.tearDown

    def arm(self, command="auto_daily", **args):
        import gui_app
        timer = patch.object(gui_app, "datetime")
        self.clock = timer.start()
        self.addCleanup(timer.stop)
        self.clock.now.return_value = datetime(2026, 12, 17, 18, 0)
        self.window.connected = True
        self.window.auto_wuyao.setChecked(True)
        self.window.run_command(command, **args)
        self.worker.busy = True
        self.worker.submit.reset_mock()
        self.clock.now.return_value = datetime(2026, 12, 17, 18, 2)
        self.window.check_wuyao_time()

    def done(self, command, result):
        self.worker.busy = False
        self.worker.cancelled.clear()
        self.window.on_event("done", (command, result))

    def test_preempts_ring_and_daily_once_and_only_submits_after_old_job_exits(self):
        self.arm("auto_daily", selected=["师门任务"], task_interval_max=90)
        self.worker.stop.assert_called_once()
        self.worker.submit.assert_not_called()
        self.window.check_wuyao_time()
        self.worker.stop.assert_called_once()
        self.assertEqual(self.window.wuyao_schedule.checks, {})
        self.done("auto_daily", {"reason": "stopped"})
        self.worker.submit.assert_called_once_with("auto_wuyao", preempt=True)
        self.assertEqual(self.window.current_command, "auto_wuyao")
        self.done("auto_wuyao", {"reason": "completed", "message": "done"})
        self.assertEqual(self.worker.submit.call_args.args, ("auto_daily",))
        self.assertEqual(self.worker.submit.call_args.kwargs, {"selected": ["师门任务"], "task_interval_max": 90})

    def test_ring_settings_are_restored_after_not_available_and_second_check_remains_due(self):
        self.arm("auto_ring", random_percentage=40, input_pause_seconds=(.1, .3), poll_seconds=.1)
        self.done("auto_ring", {"reason": "stopped"})
        self.done("auto_wuyao", {"reason": "not_available", "message": "not found"})
        self.assertEqual(self.window.current_command, "auto_ring")
        self.assertEqual(self.worker.submit.call_args.kwargs["input_pause_seconds"], (.1, .3))
        self.worker.busy = True
        self.clock.now.return_value = datetime(2026, 12, 17, 18, 3)
        self.window.check_wuyao_time()
        self.assertEqual(self.worker.stop.call_count, 2)

    def test_manual_stop_during_handoff_cancels_pending_wuyao_and_resume(self):
        self.arm()
        self.window._refresh_controls()
        self.assertTrue(self.window.stop_btn.isEnabled())
        self.window.stop_btn.click()
        self.done("auto_daily", {"reason": "stopped"})
        self.window.check_wuyao_time()
        self.worker.submit.assert_not_called()

    def test_manual_stop_or_error_during_wuyao_does_not_resume_old_job(self):
        self.arm("auto_ring")
        self.done("auto_ring", {"reason": "stopped"})
        self.worker.submit.reset_mock()
        self.window.stop_btn.click()
        self.done("auto_wuyao", {"reason": "stopped", "message": "stopped"})
        self.worker.submit.assert_not_called()

    def test_wuyao_error_never_resumes_old_job(self):
        self.arm()
        self.done("auto_daily", {"reason": "stopped"})
        self.worker.submit.reset_mock()
        self.window.on_event("error", ("auto_wuyao", "unknown popup"))
        self.worker.submit.assert_not_called()
        self.window.check_wuyao_time()
        self.worker.submit.assert_not_called()

    def test_disconnect_or_close_clears_handoff(self):
        self.arm()
        self.window.stop_device()
        self.done("auto_daily", {"reason": "stopped"})
        self.worker.submit.assert_not_called()

    def test_expired_window_or_unchecked_checkbox_resumes_original_without_starting_wuyao(self):
        self.arm("auto_ring")
        self.clock.now.return_value = datetime(2026, 12, 17, 19, 0)
        self.done("auto_ring", {"reason": "stopped"})
        self.worker.submit.assert_called_once_with("auto_ring")

    def test_unchecking_during_handoff_resumes_original(self):
        self.arm()
        self.window.auto_wuyao.setChecked(False)
        self.done("auto_daily", {"reason": "stopped"})
        self.worker.submit.assert_called_once_with("auto_daily")

    def test_finished_original_job_is_not_started_again(self):
        self.arm("auto_ring")
        self.done("auto_ring", {"reason": "completed", "message": "done"})
        self.worker.submit.assert_called_once_with("auto_wuyao", preempt=True)
        self.done("auto_wuyao", {"reason": "completed", "message": "done"})
        self.worker.submit.assert_called_once()

    def test_failed_original_job_is_not_automatically_resumed(self):
        self.arm()
        self.worker.busy = False
        self.worker.cancelled.clear()
        self.window.on_event("error", ("auto_daily", "failed"))
        self.assertEqual(self.window.current_command, "auto_wuyao")
        self.done("auto_wuyao", {"reason": "completed", "message": "done"})
        self.worker.submit.assert_called_once_with("auto_wuyao", preempt=True)

    def test_noninterruptible_operation_is_not_concurrently_replaced(self):
        self.arm("capture")
        self.worker.stop.assert_not_called()
        self.worker.submit.assert_not_called()

    def test_submit_rejection_does_not_consume_a_check_and_retries_when_idle(self):
        self.arm()
        self.worker.submit.return_value = False
        self.done("auto_daily", {"reason": "stopped"})
        self.assertEqual(self.window.wuyao_schedule.checks, {})
        self.worker.submit.return_value = True
        self.window.check_wuyao_time()
        self.assertEqual(self.window.current_command, "auto_wuyao")
        self.assertEqual(self.worker.submit.call_args.args, ("auto_wuyao",))


if __name__ == "__main__":
    unittest.main()
