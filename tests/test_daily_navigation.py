import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from daily_tasks import DailyRunner, DailyStopped, DailyTimeout, DailyView
from daily_welfare import DailyWelfare
from pet_battle import CLOSE_BUTTON, NAME, PetBattle
from quiz_core import QuizError
from test_daily_tasks import Clock, view as daily_view
from test_pet_battle import Session, view


class DailyNavigationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runtime = Path(folder.name)
        self.clock = Clock()
        self.session = Session(self.clock)
        self.runner = DailyRunner(self.session, self.runtime, lambda: False)
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)

    def test_daily_run_closes_leftover_lobby_then_only_fills_remaining_rounds(self):
        for current in (0, 2, 3):
            with self.subTest(current=current):
                session = Session(self.clock, current)
                session.scene = "lobby"
                runner = DailyRunner(session, self.runtime, lambda: False)
                result = runner.run([NAME])
                self.assertEqual(result["reason"], "completed")
                self.assertEqual(session.current, 3)
                first = session.clicks[0]
                self.assertEqual(first[0], "lobby")
                x, y, w, h = CLOSE_BUTTON
                self.assertTrue(x < first[2] < x + w and y < first[3] < y + h)
                self.assertEqual(sum(c[0] == "combat" for c in session.clicks), 3 - current)

    def test_all_daily_navigation_entries_close_lobby_before_continuing(self):
        welfare = daily_view("weekly_activity")
        entries = (
            (self.runner.open_list, daily_view("initial")),
            (lambda: PetBattle(self.runner).inspect()[0], view("activity", 3)),
            (lambda: DailyWelfare(self.runner).open_activity(view("lobby")), welfare),
        )
        for enter, cleared in entries:
            with self.subTest(enter=enter):
                self.runner.session.click = Mock()
                with patch.object(self.runner, "read", side_effect=lambda: (
                        cleared if self.runner.session.click.called else view("lobby"))), \
                        patch("daily_welfare.daily_tab_selected", return_value=True):
                    self.assertIs(enter(), cleared)
                self.runner.session.click.assert_called_once()
                px, py = self.runner.session.click.call_args.args
                x, y, w, h = CLOSE_BUTTON
                self.assertTrue(x < px < x + w and y < py < y + h)

    def test_close_uses_random_pause_fresh_frame_and_interior_points_at_both_scales(self):
        delays, points = [], []
        self.runner.session.click = Mock(side_effect=lambda *p: points.append(p))
        for scale in (1, 2):
            for _ in range(12):
                old, fresh, cleared = view("lobby", scale=scale), view("lobby", scale=scale), view("world", scale=scale)
                with patch.object(self.runner, "read", side_effect=(fresh, cleared)) as read, \
                        patch.object(self.runner, "sleep", side_effect=delays.append):
                    self.assertIs(self.runner.dismiss_task_window(old), cleared)
                self.assertEqual(read.call_count, 2)
                x, y = points[-1]
                bx, by, w, h = (v * scale for v in CLOSE_BUTTON)
                self.assertTrue(bx < x < bx + w and by < y < by + h)
        self.assertTrue(all(.3 <= delay <= 1 for delay in delays))
        self.assertGreater(len(set(delays)), 1)
        self.assertGreater(len(set(points)), 1)

    def test_stop_stale_changed_page_size_or_missing_x_never_clicks(self):
        for fault in ("stop", "stale", "fresh_stale", "page", "size", "missing_x"):
            with self.subTest(fault=fault):
                self.runner.session.click = Mock()
                self.runner.should_stop = lambda: False
                old, fresh = view("lobby"), view("lobby")
                if fault == "stale":
                    old.captured_at = self.clock.now - 11
                elif fault == "fresh_stale":
                    fresh.captured_at = self.clock.now - 11
                elif fault == "page":
                    fresh = view("world")
                elif fault == "size":
                    fresh = view("lobby", scale=2)
                elif fault == "missing_x":
                    fresh = DailyView(view("world").frame, fresh.blocks)
                def pause(_):
                    if fault == "stop":
                        self.runner.should_stop = lambda: True
                with patch.object(self.runner, "read", return_value=fresh), \
                        patch.object(self.runner, "sleep", side_effect=pause):
                    with self.assertRaises((QuizError, DailyStopped)):
                        self.runner.dismiss_task_window(old)
                self.runner.session.click.assert_not_called()

    def test_close_timeout_does_not_retry_or_start_matching(self):
        self.runner.session.click = Mock()
        with patch.object(self.runner, "read", side_effect=lambda: view("lobby")):
            with self.assertRaises(DailyTimeout):
                self.runner.dismiss_task_window(view("lobby"))
        self.runner.session.click.assert_called_once()

    def test_missing_initial_x_never_clicks(self):
        self.runner.session.click = Mock()
        old = DailyView(view("world").frame, view("lobby").blocks)
        with self.assertRaises(QuizError):
            self.runner.dismiss_task_window(old)
        self.runner.session.click.assert_not_called()

    def test_other_pages_are_unchanged_without_capture_or_click(self):
        unknown = DailyView(view("lobby").frame, [])
        for current in (view("world"), view("activity"), view("combat"), view("matching"), unknown):
            with patch.object(self.runner, "read") as read, patch.object(self.runner.session, "click") as click:
                self.assertIs(self.runner.dismiss_task_window(current), current)
                read.assert_not_called()
                click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
