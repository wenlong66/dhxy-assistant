"""Noon announcement closure: real cropped art/OCR and safe task-start replay."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from activity_popup import (CLOSE_BUTTON, FOOTER, HEADER, close_target, dismiss_before_task,
                            popup_visible, template)
from daily_tasks import Card, DailyRunner, DailyStopped, DailyTimeout, DailyView
from exam_tasks import ExamRunner
from gui_backend import DeviceBackend
from quiz_core import QuizError
from quiz_vision import TextBlock
from ring_tasks import RingRunner
from wuyao_tasks import WuyaoRunner
from test_daily_tasks import Clock

FIXTURE = json.loads((Path(__file__).parent / "fixtures/activity_popup_ocr.json").read_text(encoding="utf-8"))


def view(*, visible=True, scale=1, close=True):
    frame = np.zeros((470 * scale, 834 * scale, 3), dtype=np.uint8)
    if visible:
        for name, (x, y, w, h) in (("header", HEADER), ("close", CLOSE_BUTTON)):
            if name == "close" and not close:
                continue
            frame[y * scale:(y + h) * scale, x * scale:(x + w) * scale] = np.repeat(np.repeat(template(name), scale, 0), scale, 1)
    blocks = [TextBlock(b["text"], b["score"], tuple(v * scale for v in b["box"])) for b in FIXTURE] if visible else []
    return DailyView(frame, blocks)


class ActivityPopupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.clock = Clock()
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)
        self.session = Mock()
        self.runner = DailyRunner(self.session, Path(self.temp.name), lambda: False)

    def test_real_art_and_ocr_confirm_only_this_popup_at_two_scales(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                current = view(scale=scale)
                self.assertTrue(popup_visible(current))
                self.assertEqual(close_target(current), CLOSE_BUTTON)
                self.assertFalse(popup_visible(view(visible=False, scale=scale)))
        for field in ("12:15", "12:00"):
            current = view()
            current.blocks = [replace(b, text=b.text.replace(field, "12:30")) for b in current.blocks]
            with self.assertRaises(QuizError):
                close_target(current)
        with self.assertRaises(QuizError):
            close_target(view(close=False))
        current = view()
        current.blocks = [b for b in current.blocks if not b.text.startswith("12:00")]
        with self.assertRaises(QuizError):
            close_target(current)

    def test_absent_popup_keeps_original_frame_and_does_not_capture_or_click(self):
        current = view(visible=False)
        self.assertIs(dismiss_before_task(self.runner, current), current)
        self.session.click.assert_not_called()
        with patch.object(self.runner, "read", return_value=current) as read:
            self.assertIs(self.runner.start_view(), current)
        read.assert_called_once()
        self.session.click.assert_not_called()

    def test_single_close_click_rechecks_after_random_pause_and_then_returns_new_frame(self):
        delays, points = [], []
        self.session.click.side_effect = lambda *p: points.append(p)
        for scale in (1, 2):
            for _ in range(15):
                current, fresh, cleared = view(scale=scale), view(scale=scale), view(visible=False, scale=scale)
                with patch.object(self.runner, "read", side_effect=(fresh, cleared)) as read, \
                        patch.object(self.runner, "sleep", side_effect=delays.append):
                    self.assertIs(dismiss_before_task(self.runner, current), cleared)
                self.assertEqual(read.call_count, 2)
                x, y = points[-1]
                bx, by, w, h = (v * scale for v in CLOSE_BUTTON)
                self.assertTrue(bx < x < bx + w and by < y < by + h)
        self.assertEqual(len(points), 30)
        self.assertTrue(all(.3 <= d <= 1 for d in delays))
        self.assertGreater(len(set(delays)), 1)
        self.assertGreater(len(set(points)), 1)

    def test_close_waits_one_second_before_checking_and_can_stop_without_another_frame(self):
        for stop in (False, True):
            with self.subTest(stop=stop):
                self.session.click.reset_mock()
                self.runner.should_stop = lambda: stop and self.session.click.called
                clicked_at = []
                captured_at = []
                self.session.click.side_effect = lambda *p: clicked_at.append(self.clock.now)

                def read():
                    captured_at.append(self.clock.now)
                    return view(visible=not self.session.click.called)

                with patch.object(self.runner, "read", side_effect=read):
                    if stop:
                        with self.assertRaises(DailyStopped):
                            dismiss_before_task(self.runner, view())
                        self.assertEqual(len(captured_at), 1)
                    else:
                        self.assertFalse(popup_visible(dismiss_before_task(self.runner, view())))
                        self.assertAlmostEqual(captured_at[-1] - clicked_at[-1], 1, delta=.002)
                self.session.click.assert_called_once()

    def test_stop_stale_or_changed_popup_never_clicks_old_x(self):
        for fault in ("stop", "stale", "fresh_stale", "gone", "missing_x", "wrong_footer", "size"):
            with self.subTest(fault=fault):
                session = Mock()
                runner = DailyRunner(session, Path(self.temp.name), lambda: False)
                current, fresh = view(), view()
                if fault == "stale":
                    current.captured_at = self.clock.now - 11
                if fault == "fresh_stale":
                    fresh.captured_at = self.clock.now - 11
                elif fault == "gone":
                    fresh = view(visible=False)
                elif fault == "missing_x":
                    fresh = view(close=False)
                elif fault == "wrong_footer":
                    fresh.blocks = [replace(b, text="12:30开始") if b.text.startswith("12:00") else b for b in fresh.blocks]
                elif fault == "size":
                    fresh = view(scale=2)
                def pause(_):
                    if fault == "stop":
                        runner.should_stop = lambda: True
                with patch.object(runner, "sleep", side_effect=pause), patch.object(runner, "read", return_value=fresh):
                    with self.assertRaises((QuizError, DailyStopped)):
                        dismiss_before_task(runner, current)
                session.click.assert_not_called()

    def test_popup_not_closed_times_out_without_repeating_x(self):
        with patch.object(self.runner, "read", side_effect=view):
            with self.assertRaisesRegex(DailyTimeout, "未重复点击X"):
                dismiss_before_task(self.runner, view())
        self.session.click.assert_called_once()

    def test_task_runners_all_close_before_their_original_navigation(self):
        for kind in (DailyRunner, RingRunner, ExamRunner, WuyaoRunner):
            with self.subTest(kind=kind.__name__):
                session = Mock()
                options = {"quiz_reader": Mock(), "answer_quiz": Mock()} if kind is ExamRunner else {}
                runner = kind(session, Path(self.temp.name), lambda: False, **options)
                popup, fresh, cleared = view(), view(), view(visible=False)
                # A completed ring lets the original loop exit without any new navigation input.
                ring_complete = DailyView(cleared.frame, [TextBlock("200环任务链（200/200）", .99, (685, 125, 140, 18))])
                with patch.object(runner, "read", side_effect=(popup, fresh, cleared)), \
                        patch.object(runner, "save"), patch.object(runner, "save_metrics"):
                    if kind is DailyRunner:
                        with patch.object(runner, "stable_list", return_value=(cleared, [Card("帮派任务", 20, 20, "", None)])):
                            result = runner.run(["帮派任务"])
                    elif kind is RingRunner:
                        def enter(v):
                            self.assertIs(v, cleared)
                            session.click.assert_called_once()
                            return ring_complete
                        with patch.object(runner, "open_ring", side_effect=enter):
                            result = runner.run()
                    elif kind is ExamRunner:
                        def prepare(v):
                            self.assertIs(v, cleared)
                            session.click.assert_called_once()
                            return None
                        with patch.object(runner, "prepare_exam", side_effect=prepare):
                            result = runner.run()
                    else:
                        with patch.object(runner, "select_daily_tracker", side_effect=lambda v: v), \
                                patch("wuyao_tasks.tracker_target", return_value=None) as tracker:
                            result = runner.run()
                            self.assertIs(tracker.call_args.args[0], cleared)
                    self.assertIn(result["reason"], ("completed", "needs_attention", "not_available"))
                    session.click.assert_called_once()

    def test_automatic_quiz_closes_popup_before_reader_and_restores_input(self):
        backend = DeviceBackend()
        backend.session = self.session
        backend.cfg = {"runtime_dir": Path(self.temp.name), "layout": "config/dali.layout.json", "account_scope": "test",
                       "timeout_seconds": 4}
        frames = [view(), view(), view(visible=False)]
        with patch.object(DailyRunner, "read", side_effect=frames), \
                patch("gui_backend.UnifiedQuizReader") as reader, \
                patch("gui_backend.read_for_answer") as read, \
                patch.object(backend, "answer", return_value={"click_sent": True}):
            def read_quiz(_):
                self.session.click.assert_called_once()
                return Mock(question=Mock(stem="无题号题目", view_token="same"))
            read.side_effect = read_quiz
            self.assertEqual(backend.auto_answer(should_stop=lambda: False), {"submitted": 1, "reason": "completed"})
            reader.assert_called_once()
        self.assertFalse(self.session.execute)
        for error in (DailyStopped(), QuizError("X invalid")):
            with patch.object(DailyRunner, "start_view", side_effect=error):
                if isinstance(error, DailyStopped):
                    self.assertEqual(backend.auto_answer(should_stop=lambda: False), {"submitted": 0, "reason": "stopped"})
                else:
                    with self.assertRaises(QuizError):
                        backend.auto_answer(should_stop=lambda: False)
            self.assertFalse(self.session.execute)


if __name__ == "__main__":
    unittest.main()
