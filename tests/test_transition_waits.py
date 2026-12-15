"""Post-input navigation waits; offline only, with no device or real resource use."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from daily_tasks import DailyRunner, DailyStopped
from daily_welfare import DailyWelfare
from test_daily_tasks import Clock, view
from test_daily_welfare import view as welfare_view


class TransitionWaitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        for name in ("monotonic", "sleep"):
            timer = patch("daily_tasks.time." + name, getattr(self.clock, name))
            timer.start()
            self.addCleanup(timer.stop)
        self.runner = DailyRunner(Mock(), Path(self.tmp.name), lambda: False)

    def test_main_activity_then_broom_wait_before_first_new_frame(self):
        frames = iter((view("five_end"), view("activity"), view("initial")))
        captures = []
        clicks = []

        def read():
            captures.append(self.clock.now)
            return next(frames)

        with patch.object(self.runner, "read", side_effect=read), \
                patch.object(self.runner, "tap", side_effect=lambda *a, **k: clicks.append(self.clock.now)):
            self.assertTrue(self.runner.open_list().sweep_panel)
        self.assertEqual(len(clicks), 2)
        self.assertAlmostEqual(captures[1] - clicks[0], 1)
        self.assertAlmostEqual(captures[2] - clicks[1], 1, delta=.002)

    def test_stop_during_main_page_wait_does_not_check_or_click_next_page(self):
        self.runner.should_stop = lambda: self.clock.now >= .2
        with patch.object(self.runner, "read", return_value=view("five_end")) as read, \
                patch.object(self.runner, "tap") as tap:
            with self.assertRaises(DailyStopped):
                self.runner.open_list()
        self.assertEqual(read.call_count, 1)
        tap.assert_called_once()
        self.assertLessEqual(self.clock.now, .4)

    def test_welfare_subpage_waits_precede_checks_without_delaying_same_page_selection(self):
        welfare = DailyWelfare(self.runner)
        checks = []
        taps = []
        frames = iter((welfare_view("overview"), welfare_view("selection"),
                       welfare_view("selection", selected=True), welfare_view("activity", done=True)))
        welfare.inspect = Mock(return_value=(welfare_view("activity"), Mock(done=False)))
        welfare.tap = Mock(side_effect=lambda *a: taps.append(self.clock.now))

        def until(*args, **kwargs):
            checks.append(self.clock.now)
            return next(frames)

        with patch.object(self.runner, "until", side_effect=until):
            self.assertTrue(welfare.donate())
        self.assertEqual(len(taps), 4)
        for index, expected in enumerate((1, 1, 0, 1)):
            self.assertAlmostEqual(checks[index] - taps[index], expected, delta=.002)


if __name__ == "__main__":
    unittest.main()
