"""Real, redacted lock-panel replay and bounded-retry input safety."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyView
from exam_tasks import ExamRunner
from game_lock import HANDLE, PROMPT, SWIPE_END, SWIPE_MS, lock_parts
from gui_backend import DeviceBackend
from local_vision import scaled_roi
from quiz_core import QuizError
from ring_tasks import RingRunner
from test_daily_tasks import Clock
from wuyao_tasks import WuyaoRunner

FIXTURE = Path(__file__).parent / "fixtures/game_lock_1600.png"
SIZES = ((834, 470), (1280, 720), (1600, 900), (1668, 940))


def view(size=(1600, 900), *, visible=True, missing=None):
    with Image.open(FIXTURE) as image:
        frame = np.asarray(image.resize(size, Image.Resampling.LANCZOS))[:, :, ::-1].copy()
    if not visible:
        frame = np.zeros_like(frame)
    if missing is not None:
        x, y, w, h = scaled_roi(missing, *size)
        frame[y:y + h, x:x + w] = 0
    return DailyView(frame, [])


class GameLockTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.clock = Clock()
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)
        self.session = Mock(execute=True)
        self.runner = DailyRunner(self.session, Path(self.temp.name), lambda: False)

    def test_real_panel_matches_at_all_calibrated_sizes_but_partial_panel_does_not_authorize(self):
        for size in SIZES:
            with self.subTest(size=size):
                self.assertEqual(lock_parts(view(size)), (True, True))
                self.assertEqual(lock_parts(view(size, visible=False)), (False, False))
                self.assertEqual(lock_parts(view(size, missing=HANDLE)), (False, True))
                self.assertEqual(lock_parts(view(size, missing=PROMPT)), (True, False))
        for missing in (HANDLE, PROMPT):
            with patch.object(self.runner, "capture_view", return_value=view(missing=missing)) as capture:
                with self.assertRaisesRegex(QuizError, "无法确认"):
                    self.runner.read()
            capture.assert_called_once()
        self.session.swipe.assert_not_called()

    def test_random_swipe_stays_inside_handle_and_right_end_and_waits_before_recheck(self):
        points, delays = [], []
        for size in SIZES:
            for _ in range(8):
                initial, fresh, cleared = view(size), view(size), view(size, visible=False)
                events = []
                self.session.swipe.side_effect = lambda *p: (points.append(p), events.append(("swipe", self.clock.now)))
                original_sleep = self.runner.sleep
                def pause(seconds):
                    delays.append(seconds)
                    original_sleep(seconds)
                def capture():
                    events.append(("capture", self.clock.now))
                    return next(frames)
                frames = iter((initial, fresh, cleared))
                with patch.object(self.runner, "capture_view", side_effect=capture), \
                        patch.object(self.runner, "sleep", side_effect=pause):
                    generation = self.runner.reader.generation
                    self.assertIs(self.runner.read(), cleared)
                self.assertEqual(self.runner.reader.generation, generation + 1)
                self.assertEqual([e[0] for e in events], ["capture", "capture", "swipe", "capture"])
                self.assertAlmostEqual(events[-1][1] - events[-2][1], 1, delta=.002)
                x1, y1, x2, y2, duration = points[-1]
                for point, box in (((x1, y1), HANDLE), ((x2, y2), SWIPE_END)):
                    x, y, w, h = scaled_roi(box, *size)
                    self.assertTrue(x < point[0] < x + w and y < point[1] < y + h)
                self.assertGreater(x2, x1)
                self.assertEqual(duration, SWIPE_MS)
        self.assertTrue(all(.3 <= d <= 1 for d in delays[::2]))
        self.assertTrue(all(d == 1 for d in delays[1::2]))
        self.assertGreater(len(set(delays[::2])), 1)
        self.assertGreater(len(set(points)), 1)
        self.session.click.assert_not_called()

    def test_stop_stale_partial_or_resolution_change_never_swipes(self):
        for fault in ("stopped", "pause_stop", "fresh_stop", "stale", "future", "fresh_stale", "partial", "size"):
            with self.subTest(fault=fault):
                session = Mock(execute=True)
                stopped = [fault == "stopped"]
                runner = DailyRunner(session, Path(self.temp.name), lambda: stopped[0])
                initial, fresh = view(), view()
                if fault == "stale":
                    initial.captured_at -= 11
                elif fault == "future":
                    initial.captured_at += 1
                elif fault == "fresh_stale":
                    fresh.captured_at -= 11
                elif fault == "partial":
                    fresh = view(missing=HANDLE)
                elif fault == "size":
                    fresh = view(SIZES[0])
                frames = iter((initial, fresh))
                def capture():
                    current = next(frames)
                    if fault == "fresh_stop" and current is fresh:
                        stopped[0] = True
                    return current
                def pause(_):
                    if fault == "pause_stop":
                        stopped[0] = True
                with patch.object(runner, "capture_view", side_effect=capture) as captured, \
                        patch.object(runner, "sleep", side_effect=pause):
                    with self.assertRaises((QuizError, DailyStopped)):
                        runner.read()
                if fault == "pause_stop":
                    self.assertEqual(captured.call_count, 1)
                session.swipe.assert_not_called()
                session.click.assert_not_called()

    def test_overlay_disappearing_during_pause_returns_new_frame_without_swiping(self):
        cleared = view(visible=False)
        with patch.object(self.runner, "capture_view", side_effect=(view(), cleared)) as capture:
            self.assertIs(self.runner.read(), cleared)
        self.assertEqual(capture.call_count, 2)
        self.session.swipe.assert_not_called()

    def test_stop_after_swipe_skips_post_input_capture(self):
        self.runner.should_stop = lambda: self.session.swipe.called
        with patch.object(self.runner, "capture_view", side_effect=view) as capture:
            with self.assertRaises(DailyStopped):
                self.runner.read()
        self.assertEqual(capture.call_count, 2)
        self.session.swipe.assert_called_once()

    def test_overlay_remaining_retries_once_and_ambiguous_input_is_not_retried(self):
        with patch.object(self.runner, "capture_view", side_effect=view) as capture:
            with self.assertRaisesRegex(QuizError, "两次滑动后.*不再重试"):
                self.runner.read()
        self.assertEqual(capture.call_count, 5)
        self.assertEqual(self.session.swipe.call_count, 2)
        self.session.swipe.reset_mock()
        self.session.swipe.side_effect = QuizError("input failed")
        generation = self.runner.reader.generation
        initial, fresh = view(), view()
        with patch.object(self.runner, "capture_view", side_effect=(initial, fresh)) as capture:
            with self.assertRaisesRegex(QuizError, "input failed"):
                self.runner.read()
        self.assertEqual(capture.call_count, 2)
        self.session.swipe.assert_called_once()
        self.assertEqual(self.runner.reader.generation, generation + 1)
        with self.assertRaisesRegex(QuizError, "必须重新截图"):
            self.runner._check_tap_view(fresh)

    def test_retry_rechecks_new_frame_and_waits_one_second_after_each_swipe(self):
        events = []
        cleared = view(visible=False)
        frames = iter((view(), view(), view(), view(), cleared))
        def capture():
            events.append(("capture", self.clock.now))
            return next(frames)
        self.session.swipe.side_effect = lambda *p: events.append(("swipe", self.clock.now))
        with patch.object(self.runner, "capture_view", side_effect=capture), \
                patch("game_lock.random.uniform", side_effect=(.3, .8)):
            self.assertIs(self.runner.read(), cleared)
        self.assertEqual([e[0] for e in events],
                         ["capture", "capture", "swipe", "capture", "capture", "swipe", "capture"])
        self.assertAlmostEqual(events[3][1] - events[2][1], 1, delta=.002)
        self.assertAlmostEqual(events[4][1] - events[3][1], .8, delta=.002)
        self.assertAlmostEqual(events[6][1] - events[5][1], 1, delta=.002)
        self.assertEqual(self.session.swipe.call_count, 2)
        self.assertEqual(self.runner.reader.generation, 2)

    def test_retry_does_not_swipe_after_stop_stale_partial_changed_size_or_cleared_screen(self):
        for fault in ("stop", "stale", "partial", "size", "cleared"):
            with self.subTest(fault=fault):
                session = Mock(execute=True)
                stopped = [False]
                runner = DailyRunner(session, Path(self.temp.name), lambda: stopped[0])
                fresh = view()
                if fault == "stale":
                    fresh.captured_at -= 11
                elif fault == "partial":
                    fresh = view(missing=HANDLE)
                elif fault == "size":
                    fresh = view(SIZES[0])
                elif fault == "cleared":
                    fresh = view(visible=False)
                frames = iter((view(), view(), view(), fresh))
                pauses = []
                def pause(seconds):
                    pauses.append(seconds)
                    if fault == "stop" and len(pauses) == 3:
                        stopped[0] = True
                with patch.object(runner, "capture_view", side_effect=lambda: next(frames)) as capture, \
                        patch.object(runner, "sleep", side_effect=pause):
                    if fault == "cleared":
                        self.assertIs(runner.read(), fresh)
                    else:
                        with self.assertRaises((QuizError, DailyStopped)):
                            runner.read()
                session.swipe.assert_called_once()
                self.assertEqual(capture.call_count, 3 if fault == "stop" else 4)
                session.click.assert_not_called()

    def test_read_only_capture_and_nonexecuting_read_never_unlock(self):
        self.session.capture.side_effect = lambda: view().frame
        self.assertEqual(lock_parts(self.runner.capture_view()), (True, True))
        self.session.execute = False
        self.assertEqual(lock_parts(self.runner.read()), (True, True))
        self.assertEqual(self.session.capture.call_count, 2)
        self.session.swipe.assert_not_called()
        self.session.click.assert_not_called()

    def test_shared_task_read_returns_only_unlocked_frame(self):
        for kind in (DailyRunner, RingRunner, ExamRunner, WuyaoRunner):
            with self.subTest(kind=kind.__name__):
                session = Mock(execute=True)
                options = {"quiz_reader": Mock(), "answer_quiz": Mock()} if kind is ExamRunner else {}
                runner = kind(session, Path(self.temp.name), lambda: False, **options)
                session.capture.side_effect = (view().frame, view().frame, view(visible=False).frame)
                self.assertEqual(lock_parts(runner.read()), (False, False))
                self.assertEqual(session.capture.call_count, 3)
                session.swipe.assert_called_once()
                session.click.assert_not_called()

    def test_automatic_quiz_unlocks_before_reading_and_restores_input_permission(self):
        backend = DeviceBackend()
        backend.session = self.session
        backend.cfg = {"runtime_dir": Path(self.temp.name), "layout": "config/dali.layout.json",
                       "account_scope": "test", "timeout_seconds": 4}
        self.session.capture.side_effect = (view().frame, view().frame, view(visible=False).frame)
        def read_quiz(_):
            self.session.swipe.assert_called_once()
            return Mock(question=Mock(stem="无题号题目", view_token="same"))
        with patch("gui_backend.read_for_answer", side_effect=read_quiz), \
                patch.object(backend, "answer", return_value={"click_sent": True}):
            self.assertEqual(backend.auto_answer(should_stop=lambda: False), {"submitted": 1, "reason": "completed"})
        self.assertFalse(self.session.execute)


if __name__ == "__main__":
    unittest.main()
