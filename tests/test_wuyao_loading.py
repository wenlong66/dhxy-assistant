"""Delayed battle controls must not abort Wuyao or authorize a blind auto click."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from daily_tasks import DailyStopped, DailyTimeout, DailyView
from local_vision import VisionOptions
from quiz_core import QuizError
from wuyao_tasks import AUTO_BUTTON, WuyaoRunner
from test_daily_tasks import Clock
from test_wuyao_tasks import Session, view


def loading_view():
    current = view("combat")
    return DailyView(np.zeros_like(current.frame), current.blocks)


class LoadingSession(Session):
    def __init__(self, clock, delay):
        super().__init__(clock, skill=False, result=False)
        self.scene = "lobby"
        self.delay = delay
        self.entered_at = None

    def current_view(self):
        current = super().current_view()
        if self.scene == "combat":
            if self.entered_at is None:
                self.entered_at = self.clock.now
            if self.clock.now < self.entered_at + self.delay:
                return loading_view()
        return current


class WuyaoLoadingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.clock = Clock()
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)
        self.session = Mock()
        self.runner = self.make_runner(self.session)

    def make_runner(self, session, should_stop=lambda: False):
        return WuyaoRunner(session, self.folder, should_stop, vision_options=VisionOptions(mode="full"))

    def test_delayed_controls_finish_round_instead_of_aborting_at_battle_header(self):
        session = LoadingSession(self.clock, delay=8)
        runner = self.make_runner(session)
        returned = runner.play_round(view("lobby"), 3)
        self.assertEqual(session.count, 2)
        self.assertEqual(returned.text((485, 350, 72, 48)), "剩余2次")
        clicks = [c for c in session.clicks if c[0] == "combat"]
        self.assertEqual(len(clicks), 1)
        self.assertGreaterEqual(clicks[0][1] - session.entered_at, 8)
        matching = [t for scene, t in session.captures if scene == "matching"]
        self.assertTrue(any(abs(b - a - 5) < .01 for a, b in zip(matching, matching[1:])))
        combat = [t for scene, t in session.captures if scene == "combat"]
        self.assertTrue(any(abs(b - a - 1) < .01 for a, b in zip(combat, combat[1:])))
        auto = [t for scene, t in session.captures if scene == "skill_missing"]
        self.assertTrue(any(abs(b - a - 30) < .01 for a, b in zip(auto, auto[1:])))

    def test_no_control_recognition_before_five_seconds_and_one_second_polls(self):
        captured, inspected = [], []
        def read():
            captured.append(self.clock.now)
            return loading_view() if self.clock.now < 8 else view("combat")
        def locate(current):
            from pet_battle import AutoButtonNotFound
            inspected.append(self.clock.now)
            if self.clock.now < 8:
                raise AutoButtonNotFound("loading")
            return AUTO_BUTTON
        with patch.object(self.runner, "read", side_effect=read), patch("wuyao_tasks.auto_target", side_effect=locate):
            current = self.runner.wait_battle_controls(loading_view())
        self.assertEqual(captured, [5, 6, 7, 8])
        self.assertEqual(inspected, captured)
        self.assertEqual(current.text((0, 20, 100, 45)), "回合战斗指令")
        self.session.click.assert_not_called()

    def test_ready_at_final_deadline_is_accepted_and_missing_button_times_out(self):
        for ready in (True, False):
            self.clock.now = 0
            captures = []
            def read():
                captures.append(self.clock.now)
                return view("combat") if ready and self.clock.now >= 20 else loading_view()
            with self.subTest(ready=ready), patch.object(self.runner, "read", side_effect=read):
                if ready:
                    self.runner.wait_battle_controls(loading_view())
                else:
                    with self.assertRaisesRegex(DailyTimeout, "自动战斗"):
                        self.runner.wait_battle_controls(loading_view())
            self.assertEqual(len(captures), 16)
            for actual, expected in zip(captures, range(5, 21)):
                self.assertAlmostEqual(actual, expected, delta=.02)
        self.session.click.assert_not_called()

    def test_stop_during_initial_or_additional_wait_never_sends_input(self):
        for stop_at in (2, 7):
            self.clock.now = 0
            runner = self.make_runner(self.session, should_stop=lambda: self.clock.now >= stop_at)
            with self.subTest(stop_at=stop_at), patch.object(runner, "read", side_effect=loading_view):
                with self.assertRaises(DailyStopped):
                    runner.wait_battle_controls(loading_view())
            self.assertLessEqual(self.clock.now, stop_at + .21)
        self.session.click.assert_not_called()

    def test_stale_or_resized_fresh_frame_does_not_authorize_auto_click(self):
        for fault in ("stale", "size"):
            self.clock.now = 0
            def read():
                current = view("combat", scale=2 if fault == "size" else 1)
                if fault == "stale":
                    current.captured_at = self.clock.now - 11
                return current
            with self.subTest(fault=fault), patch.object(self.runner, "read", side_effect=read):
                with self.assertRaises(QuizError):
                    self.runner.wait_battle_controls(loading_view())
        self.session.click.assert_not_called()

    def test_already_auto_or_lobby_returns_without_toggling_or_clicking(self):
        for scene in ("auto", "lobby"):
            self.clock.now = 0
            with self.subTest(scene=scene), patch.object(self.runner, "read", side_effect=lambda: view(scene)):
                returned = self.runner.wait_battle_controls(loading_view())
            self.assertEqual(self.clock.now, 5)
            self.assertEqual(returned.blocks, view(scene).blocks)
        self.session.click.assert_not_called()

    def test_unknown_page_keeps_waiting_but_does_not_authorize_a_click(self):
        with patch.object(self.runner, "read", side_effect=lambda: view("unknown")):
            with self.assertRaises(DailyTimeout):
                self.runner.wait_battle_controls(loading_view())
        self.session.click.assert_not_called()

    def test_existing_click_recheck_relocates_or_rejects_changed_button(self):
        old = view("combat")
        fresh = view("combat")
        x, y, w, h = AUTO_BUTTON
        frame = np.zeros_like(fresh.frame)
        frame[y:y+h, x+2:x+2+w] = fresh.frame[y:y+h, x:x+w]
        relocated = DailyView(frame, fresh.blocks)
        with patch.object(self.runner, "read", return_value=relocated):
            from wuyao_tasks import auto_target
            self.runner.tap_target(old, auto_target)
        px, py = self.session.click.call_args.args
        self.assertTrue(x+2 < px < x+2+w and y < py < y+h)
        self.session.click.reset_mock()
        for scene in ("auto", "unknown"):
            with self.subTest(scene=scene), patch.object(self.runner, "read", side_effect=lambda: view(scene)):
                with self.assertRaises(QuizError):
                    self.runner.tap_target(view("combat"), auto_target)
            self.session.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
