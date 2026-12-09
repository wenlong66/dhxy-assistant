"""Mount welfare safety checks with synthetic OCR and cropped artwork; no device access."""
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from daily_tasks import DailyRunner, DailyStopped, DailyView
from daily_welfare import (CLOSE_BUTTON, MOUNT_EMPTY, MOUNT_LAST_ICON, MOUNT_LAST_NAME, WASH_BUTTON,
                           WASH_CLOSE_BUTTON, DailyWelfare, free_wash_target, last_mount_target,
                           mount_card, template, wash_close_target, wash_paid)
from quiz_core import QuizError
from quiz_vision import TextBlock


def view(scene, scale=1):
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    if scene == "activity":
        labels = [("本日经验", (130, 65, 80, 20)), ("日常", (720, 100, 30, 35)),
                  ("每日福利", (260, 115, 70, 20)), ("坐骑福利", (495, 280, 90, 20)),
                  ("前往", (655, 310, 40, 20))]
        crops = []
    elif scene == "mount":
        labels = [("坐骑福利", (375, 70, 95, 20)),
                  ("今日一次免费洗炼，请选择坐骑", (165, 102, 280, 20)),
                  ("梦魇", (230, 300, 55, 20))]
        crops = [("mount_last", MOUNT_LAST_ICON), ("mount_empty", MOUNT_EMPTY), ("close", CLOSE_BUTTON)]
    else:
        labels = [("洗炼", (375, 70, 55, 20)), ("原天资", (235, 105, 65, 20)),
                  ("新天资", (515, 105, 65, 20)), ("普通", (695, 120, 25, 40)),
                  ("0" if scene == "free" else "200,000", (555, 360, 80, 22))]
        crops = [("wash_close", WASH_CLOSE_BUTTON)]
        if scene == "free":
            labels = [*labels, ("本次免费洗炼", (550, 330, 105, 20))]
            crops = [*crops, ("wash_free", WASH_BUTTON)]
    for name, (x, y, w, h) in crops:
        frame[y:y+h, x:x+w] = template(name)
    blocks = [TextBlock(text, .99, tuple(v * scale for v in box)) for text, box in labels]
    return DailyView(np.repeat(np.repeat(frame, scale, 0), scale, 1), blocks)


class DailyMountTests(unittest.TestCase):
    def test_last_mount_and_free_vs_paid_state_at_two_scales(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertIsNone(mount_card(view("activity", scale)).current)
                self.assertEqual(last_mount_target(view("mount", scale)), MOUNT_LAST_NAME)
                self.assertEqual(free_wash_target(view("free", scale)), WASH_BUTTON)
                self.assertFalse(wash_paid(view("free", scale)))
                self.assertTrue(wash_paid(view("paid", scale)))
                self.assertEqual(wash_close_target(view("paid", scale)), WASH_CLOSE_BUTTON)
                with self.assertRaises(QuizError):
                    free_wash_target(view("paid", scale))
                with self.assertRaises(QuizError):
                    wash_close_target(view("free", scale))

    def test_mount_clicks_stay_inside_name_band_and_never_enter_portrait_at_two_scales(self):
        for scale in (1, 2):
            with self.subTest(scale=scale), tempfile.TemporaryDirectory() as folder:
                session = MagicMock()
                runner = DailyRunner(session, Path(folder), lambda: False)
                seeded = random.Random(7)
                with patch.object(runner, "read", side_effect=lambda: view("mount", scale)), \
                        patch.object(runner, "sleep") as sleep, \
                        patch("quiz_vision.random.randint", side_effect=seeded.randint), \
                        patch("daily_tasks.random.uniform", side_effect=seeded.uniform):
                    for _ in range(32):
                        DailyWelfare(runner).tap(view("mount", scale), last_mount_target)
                points = [call.args for call in session.click.call_args_list]
                self.assertEqual(len(points), 32)
                self.assertGreater(len(set(points)), 1)
                nx, ny, nw, nh = MOUNT_LAST_NAME
                ix, iy, iw, ih = MOUNT_LAST_ICON
                for x, y in points:
                    self.assertTrue(nx*scale < x < (nx+nw)*scale)
                    self.assertTrue(ny*scale < y < (ny+nh)*scale)
                    self.assertFalse(ix*scale <= x < (ix+iw)*scale and iy*scale <= y < (iy+ih)*scale)
                self.assertTrue(all(.3 <= call.args[0] <= 1 for call in sleep.call_args_list))

    def test_mount_stop_stale_page_or_size_change_during_pause_never_clicks(self):
        for scenario in ("stop", "stale", "changed", "resized"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as folder:
                session = MagicMock()
                runner = DailyRunner(session, Path(folder), lambda: scenario == "stop" and runner.sleep.called)
                runner.sleep = MagicMock()
                fresh = view("free" if scenario == "changed" else "mount", 2 if scenario == "resized" else 1)
                if scenario == "stale":
                    fresh = DailyView(fresh.frame, fresh.blocks, captured_at=0)
                with patch.object(runner, "read", return_value=fresh):
                    with self.assertRaises((QuizError, DailyStopped)):
                        DailyWelfare(runner).tap(view("mount"), last_mount_target)
                session.click.assert_not_called()

    def test_only_one_free_action_then_close_or_skip_when_already_paid(self):
        for is_paid in (False, True):
            with self.subTest(is_paid=is_paid):
                runner = MagicMock()
                welfare = DailyWelfare(runner)
                welfare.inspect = MagicMock(return_value=(view("activity"), mount_card(view("activity"))))
                welfare.tap = MagicMock()
                pages = [view("mount"), view("paid" if is_paid else "free")]
                runner.until.side_effect = [*pages, *([] if is_paid else [view("paid")]), view("activity")]
                self.assertEqual(welfare.mount(), not is_paid)
                targets = [call.args[1] for call in welfare.tap.call_args_list]
                self.assertEqual(targets.count(free_wash_target), int(not is_paid))
                self.assertEqual(targets[-1], wash_close_target)
                self.assertEqual(len(targets), 3 if is_paid else 4)

    def test_cost_change_during_pause_prevents_any_refinement_input(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            runner.sleep = MagicMock()
            with patch.object(runner, "read", return_value=view("paid")):
                with self.assertRaises(QuizError):
                    runner.tap(view("free"), WASH_BUTTON, locate=free_wash_target)
            session.click.assert_not_called()

    def test_missing_cost_transition_does_not_retry_free_action(self):
        runner = MagicMock()
        welfare = DailyWelfare(runner)
        welfare.inspect = MagicMock(return_value=(view("activity"), mount_card(view("activity"))))
        welfare.tap = MagicMock()
        runner.until.side_effect = [view("mount"), view("free"), QuizError("未确认后续消耗")]
        with self.assertRaises(QuizError):
            welfare.mount()
        targets = [call.args[1] for call in welfare.tap.call_args_list]
        self.assertEqual(targets.count(free_wash_target), 1)
        self.assertNotIn(wash_close_target, targets)


if __name__ == "__main__":
    unittest.main()
