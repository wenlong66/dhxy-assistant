"""Real 15:00:23 close-button crop; no device connection or game input."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyTimeout, DailyView
from pet_battle import CLOSE_BUTTON, PetBattle, lobby_target, template
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock
from test_pet_battle import FIXTURE, view


def real_lobby(size=(1600, 900)):
    original = Image.new("RGB", (1600, 900))
    with Image.open(Path(__file__).parent / "fixtures/pet_battle_close_1600.png") as crop:
        original.paste(crop, (1315, 65))
    width, height = size
    frame = np.asarray(original.resize(size, Image.Resampling.BILINEAR))[:, :, ::-1].copy()
    blocks = [TextBlock(b["text"], b["score"], tuple(value * factor for value, factor in
              zip(b["box"], (width / 834, height / 470, width / 834, height / 470))))
              for b in FIXTURE["lobby"]]
    return DailyView(frame, blocks)


class PetBattleCloseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = Clock()
        self.session = Mock()
        self.runner = DailyRunner(self.session, Path(folder.name), lambda: False)
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)

    def test_real_pause_screenshot_accepts_close_at_native_and_scaled_sizes(self):
        for size in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            with self.subTest(size=size):
                current = real_lobby(size)
                self.assertEqual(lobby_target(current, close=True), CLOSE_BUTTON)

    def test_real_close_is_rechecked_once_then_navigation_continues(self):
        initial, fresh, cleared = real_lobby(), real_lobby(), view("world")
        with patch.object(self.runner, "read", side_effect=[fresh, cleared]) as read:
            self.assertIs(self.runner.dismiss_task_window(initial), cleared)
        self.assertEqual(read.call_count, 2)
        self.session.click.assert_called_once()
        px, py = self.session.click.call_args.args
        self.assertTrue(1346 < px < 1386 and 93 < py < 133)

    def test_close_relocates_after_pause_and_randomizes_inside_fresh_button(self):
        points, delays = [], []
        self.session.click.side_effect = lambda *point: points.append(point)
        locate = lambda current: lobby_target(current, close=True)
        for scale in (1, 2):
            initial = view("lobby", scale=scale)
            x, y, w, h = CLOSE_BUTTON
            frame = np.zeros_like(initial.frame)
            frame[(y+3)*scale:(y+3+h)*scale, (x+3)*scale:(x+3+w)*scale] = np.repeat(
                np.repeat(template("close"), scale, 0), scale, 1)
            blocks = [TextBlock(b.text, b.score, tuple(value*scale for value in b.box)) for b in initial.blocks]
            for _ in range(12):
                old = view("lobby", scale=scale)
                fresh = DailyView(frame, blocks)
                box = locate(fresh)
                self.assertNotEqual(box[:2], CLOSE_BUTTON[:2])
                with patch.object(self.runner, "read", return_value=fresh), \
                        patch.object(self.runner, "sleep", side_effect=delays.append):
                    PetBattle(self.runner).tap(old, locate)
                px, py = points[-1]
                bx, by, bw, bh = box
                self.assertTrue(bx*scale < px < (bx+bw)*scale)
                self.assertTrue(by*scale < py < (by+bh)*scale)
        self.assertGreater(len(set(points)), 1)
        self.assertGreater(len(set(delays)), 1)
        self.assertTrue(all(.3 <= delay <= 1 for delay in delays))

    def test_close_missing_shifted_too_far_or_wrong_page_never_authorizes_input(self):
        for problem in ("missing", "out_of_range", "wrong_page", "matching"):
            with self.subTest(problem=problem):
                current = view("lobby")
                frame = np.zeros_like(current.frame)
                if problem == "out_of_range":
                    x, y, w, h = CLOSE_BUTTON
                    frame[y:y+h, x-12:x-12+w] = template("close")
                blocks = current.blocks if problem in ("missing", "out_of_range") else view(problem).blocks
                with self.assertRaises(QuizError):
                    lobby_target(DailyView(frame, blocks), close=True)
                self.session.click.assert_not_called()

    def test_stop_stale_changed_page_size_or_missing_close_during_pause_never_clicks(self):
        for problem in ("stop", "stale", "fresh_stale", "page", "size", "missing"):
            with self.subTest(problem=problem):
                old, fresh = real_lobby(), real_lobby()
                self.runner.should_stop = lambda: False
                if problem == "stale":
                    old.captured_at -= 11
                elif problem == "fresh_stale":
                    fresh.captured_at -= 11
                elif problem == "page":
                    fresh = DailyView(fresh.frame, [])
                elif problem == "size":
                    fresh = real_lobby((834, 470))
                elif problem == "missing":
                    fresh = DailyView(np.zeros_like(fresh.frame), fresh.blocks)
                def pause(_):
                    if problem == "stop":
                        self.runner.should_stop = lambda: True
                with patch.object(self.runner, "read", return_value=fresh), \
                        patch.object(self.runner, "sleep", side_effect=pause):
                    with self.assertRaises((QuizError, DailyStopped)):
                        self.runner.dismiss_task_window(old)
                self.session.click.assert_not_called()

    def test_real_close_timeout_does_not_repeat_input(self):
        with patch.object(self.runner, "read", side_effect=real_lobby):
            with self.assertRaises(DailyTimeout):
                self.runner.dismiss_task_window(real_lobby())
        self.session.click.assert_called_once()


if __name__ == "__main__":
    unittest.main()
