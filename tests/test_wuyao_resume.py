"""Resume an open Wuyao lobby or an in-flight match without replaying navigation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from daily_tasks import DailyTimeout
from local_vision import VisionOptions
from quiz_core import QuizError
from wuyao_tasks import WuyaoRunner
from test_daily_tasks import Clock
from test_wuyao_tasks import Session, view


class WuyaoResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        for name in ("monotonic", "sleep"):
            timer = patch("daily_tasks.time." + name, getattr(self.clock, name))
            timer.start()
            self.addCleanup(timer.stop)

    def runner(self, session, should_stop=lambda: False):
        return WuyaoRunner(session, Path(self.tmp.name), should_stop, vision_options=VisionOptions(mode="full"))

    def test_open_lobby_uses_its_own_remaining_quota_without_world_navigation(self):
        for count in (0, 1, 2, 3):
            session = Session(self.clock, count=count, skill=False, result=False)
            session.scene = "lobby"
            runner = self.runner(session)
            with patch.object(runner, "select_daily_tracker", side_effect=AssertionError("Already in lobby")), \
                    patch.object(runner, "enter", side_effect=AssertionError("No NPC navigation")):
                result = runner.run()
            self.assertEqual(result["reason"], "completed")
            self.assertEqual(result["completed"], count)
            self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), count)
            self.assertEqual(session.count, 0)
            self.assertFalse(any(c[0] in ("world", "npc") for c in session.clicks))

    def test_matching_resumes_current_round_then_only_starts_verified_remaining_matches(self):
        for count in (1, 2, 3):
            session = Session(self.clock, count=count, skill=False, result=False)
            session.scene = "matching"
            session.ready_at = self.clock.now + 12
            runner = self.runner(session)
            with patch.object(runner, "select_daily_tracker", side_effect=AssertionError("Already matching")), \
                    patch.object(runner, "enter", side_effect=AssertionError("Do not restart")):
                result = runner.run()
            self.assertEqual(result["reason"], "completed")
            self.assertEqual(result["completed"], count)
            self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), count - 1)
            self.assertEqual(sum(c[0] == "combat" for c in session.clicks), count)
            self.assertEqual(session.count, 0)
            self.assertFalse(any(c[0] in ("matching", "world", "npc") for c in session.clicks))
            captures = [t for scene, t in session.captures if scene == "matching"]
            self.assertTrue(any(abs(b - a - 5) < .01 for a, b in zip(captures, captures[1:])))

    def test_resumed_match_loads_current_battle_only_once_and_does_not_reopen_page(self):
        session = Session(self.clock, count=1, skill=False, result=False)
        session.scene = "matching"
        session.ready_at = self.clock.now + 1
        runner = self.runner(session)
        original = session.current_view
        entered = []
        def current_view():
            previous = session.scene
            current = original()
            if previous == "matching" and session.scene == "combat":
                entered.append(self.clock.now)
            return current
        with patch.object(session, "current_view", side_effect=current_view), \
                patch.object(runner, "wait_battle_controls", wraps=runner.wait_battle_controls) as load:
            result = runner.run()
        self.assertEqual(result["completed"], 1)
        load.assert_called_once()
        first_combat_capture = next(t for scene, t in session.captures if scene == "combat")
        self.assertAlmostEqual(first_combat_capture - entered[0], 5, delta=.01)
        self.assertEqual([c[0] for c in session.clicks], ["combat"])

    def test_missing_lobby_quota_pauses_without_clicks_or_navigation(self):
        current = view("lobby")
        current.blocks = [b for b in current.blocks if not b.text.startswith("剩余")]
        session = Mock()
        runner = self.runner(session)
        with patch.object(runner, "start_view", return_value=current), patch.object(runner, "save"), \
                patch.object(runner, "enter") as enter:
            with self.assertRaisesRegex(QuizError, "剩余次数"):
                runner.run()
        session.click.assert_not_called()
        enter.assert_not_called()

    def test_matching_timeout_or_stop_does_not_cancel_match_or_start_another(self):
        for stop_at in (None, 2):
            self.clock.now = 0
            session = Session(self.clock, skill=False, result=False)
            session.scene = "matching"
            session.ready_at = 10000
            runner = self.runner(session, should_stop=lambda: stop_at is not None and self.clock.now >= stop_at)
            with self.subTest(stop_at=stop_at), patch.object(runner, "save"):
                if stop_at is None:
                    with self.assertRaises(DailyTimeout):
                        runner.run()
                else:
                    self.assertEqual(runner.run()["reason"], "stopped")
            self.assertEqual(session.clicks, [])

    def test_matching_resume_cannot_restart_when_return_quota_is_unreadable_or_still_three(self):
        for count in (None, 3):
            session = Session(self.clock, skill=False, result=False)
            session.scene = "matching"
            session.ready_at = self.clock.now + 1
            original = session.current_view
            def current_view():
                current = original()
                if session.scene == "lobby":
                    return view("lobby", count=count)
                return current
            with self.subTest(count=count), patch.object(session, "current_view", side_effect=current_view):
                with self.assertRaisesRegex(QuizError, "剩余次数"):
                    self.runner(session).run()
            self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), 0)
            self.assertEqual(sum(c[0] == "combat" for c in session.clicks), 1)

    def test_open_lobby_first_match_keeps_fresh_count_check_and_stop_protection(self):
        for fault in ("changed", "stop", "stale"):
            session = Mock()
            runner = self.runner(session)
            current = view("lobby", count=2)
            if fault == "stale":
                current.captured_at = self.clock.now - 11
            def sleep(_):
                if fault == "stop":
                    runner.should_stop = lambda: True
            with self.subTest(fault=fault), patch.object(runner, "start_view", return_value=current), \
                    patch.object(runner, "read", side_effect=lambda: view("lobby", count=1)), \
                    patch.object(runner, "sleep", side_effect=sleep), patch.object(runner, "save"):
                if fault == "stop":
                    self.assertEqual(runner.run()["reason"], "stopped")
                else:
                    with self.assertRaises(QuizError):
                        runner.run()
            session.click.assert_not_called()

    def test_unrecognized_page_still_pauses_instead_of_assuming_open_wuyao(self):
        session = Mock()
        runner = self.runner(session)
        with patch.object(runner, "start_view", return_value=view("unknown")), patch.object(runner, "save"):
            with self.assertRaises(QuizError):
                runner.run()
        session.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
