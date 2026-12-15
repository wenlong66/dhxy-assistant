"""Replay only the event controls, never the player or ranking data."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyView, DailyTimeout
from local_vision import scaled_roi
from peak_report import BUTTONS, press, report_card, report_page
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock

FIXTURES = Path(__file__).parent / "fixtures/peak_report"
OCR = json.loads((FIXTURES / "ocr.json").read_text(encoding="utf-8"))


def scene(name, *, omit="", size=(1600, 900), stale=False, hide=""):
    art = "turn" if name in ("first", "second", "third") else name
    with Image.open(FIXTURES / f"{art}.png") as im:
        image = im.convert("RGB").resize(size)
    if hide in BUTTONS:
        x, y, w, h = scaled_roi(BUTTONS[hide], *size)
        image.paste((0, 0, 0), (x, y, x + w, y + h))
    factors = (size[0] / 834, size[1] / 470) * 2
    blocks = [TextBlock(b["text"], b["score"], tuple(a * s for a, s in zip(b["box"], factors)))
              for b in OCR[name] if b["text"] != omit]
    return DailyView(np.asarray(image)[:, :, ::-1], blocks, -11 if stale else None)


class PeakReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        for name in ("monotonic", "sleep"):
            timer = patch("daily_tasks.time." + name, getattr(self.clock, name))
            timer.start()
            self.addCleanup(timer.stop)
        self.stop = Event()
        self.session = Mock()
        self.runner = DailyRunner(self.session, Path(self.tmp.name), self.stop.is_set)

    def run_scenes(self, sequence, **kwargs):
        def read():
            return scene(sequence[self.session.click.call_count], **kwargs)
        with patch.object(self.runner, "read", side_effect=read):
            return self.runner.run(["巅峰日报"])

    def test_real_navigation_then_three_turns_one_claim_and_close(self):
        seq = ("leisure", "folded", "expanded", "first", "second", "third", "gift", "stamp", "leisure")
        for size in ((1600, 900), (834, 470), (1280, 720)):
            with self.subTest(size=size):
                self.session.click.reset_mock()
                result = self.run_scenes(seq, size=size)
                self.assertEqual(result, {"reason": "completed", "completed": ["巅峰日报"], "pending": []})
                self.assertEqual(self.session.click.call_count, 8)
                regions = [(715, 126, 904, 179), (834, 287, 876, 315), (803, 423, 911, 479),
                           *[(1370, 722, 1455, 799)] * 3, (1335, 694, 1450, 810), (1425, 89, 1494, 157)]
                for call, (left, top, right, bottom) in zip(self.session.click.call_args_list, regions):
                    x, y = call.args
                    self.assertTrue(left < x * 1600 / size[0] < right and top < y * 900 / size[1] < bottom)
        self.session.swipe.assert_not_called()

    def test_turn_and_close_wait_but_same_page_claim_keeps_its_original_checks(self):
        for name, stage, button in (("first", "飞升骁龙组", "turn"), ("stamp", "已领取", "close"),
                                    ("gift", "领取奖励", "gift")):
            with self.subTest(button=button), patch.object(self.runner, "tap") as tap, \
                    patch.object(self.runner, "sleep") as wait:
                press(self.runner, scene(name), stage, button)
                tap.assert_called_once()
                if button == "gift":
                    wait.assert_not_called()
                else:
                    wait.assert_called_once_with(1)

    def test_moved_group_and_no_reward_skip_even_with_other_badges(self):
        self.assertEqual(self.run_scenes(("moved", "empty"))["reason"], "completed")
        self.session.click.assert_called_once()
        x, y = self.session.click.call_args.args
        self.assertTrue(1278 < x < 1328 and 437 < y < 477)
        self.assertIsNone(report_card(scene("empty")))
        with self.assertRaises(QuizError):
            report_card(scene("expanded", omit="奖"))
        with self.assertRaises(QuizError):
            report_card(scene("expanded", omit="查看"))

    def test_started_on_final_page_or_already_claimed_never_replays_the_report(self):
        self.run_scenes(("gift", "stamp", "leisure"))
        self.assertEqual(self.session.click.call_count, 2)
        self.session.click.reset_mock()
        self.run_scenes(("stamp", "leisure"))
        self.session.click.assert_called_once()
        self.assertGreater(self.session.click.call_args.args[0], 1425)

    def test_no_next_page_no_stamp_or_wrong_transition_never_retries(self):
        for first, second in (("first", "first"), ("first", "third"), ("gift", "gift"), ("gift", "loading")):
            with self.subTest(first=first, second=second):
                self.session.click.reset_mock()
                with self.assertRaises(DailyTimeout):
                    self.run_scenes((first, second))
                self.session.click.assert_called_once()

    def test_changed_page_stop_size_or_stale_before_click(self):
        for case in ("stop", "stale", "size", "turn", "badge", "gift", "stamp", "tab", "group"):
            first, changed = {"turn": ("second", "third"), "badge": ("expanded", "empty"),
                              "stamp": ("gift", "stamp"), "tab": ("leisure", "folded"),
                              "group": ("folded", "expanded")}.get(case, ("gift", "gift"))
            paused = Event()
            def wait(seconds):
                if seconds >= .3:
                    paused.set()
                    if case == "stop":
                        self.stop.set()
            def read():
                if not paused.is_set():
                    return scene(first)
                return scene(changed, stale=case == "stale", hide=case, size=(834, 470) if case == "size" else (1600, 900))
            with self.subTest(case=case), patch.object(self.runner, "read", side_effect=read), \
                    patch.object(self.runner, "sleep", side_effect=wait):
                if case == "stop":
                    self.assertEqual(self.runner.run(["巅峰日报"])["reason"], "stopped")
                    self.stop.clear()
                else:
                    with self.assertRaises(QuizError):
                        self.runner.run(["巅峰日报"])
                self.session.click.assert_not_called()

    def test_unconfirmed_button_or_blank_loading_page_is_not_a_stage(self):
        for name, hide in (("loading", ""), ("first", "turn"), ("stamp", "stamp"), ("gift", "gift"), ("second", "close")):
            self.assertIsNone(report_page(scene(name, hide=hide)))
        self.assertIsNone(report_page(scene("third", omit="翻页有奖")))
        self.assertIsNone(report_page(scene("gift", omit="我的关注")))

    def test_only_report_and_activity_rewards_in_that_order(self):
        with patch.object(self.runner, "read", side_effect=lambda: scene("empty")), \
                patch("activity_rewards.collect_rewards") as finish, patch.object(self.runner, "stable_list") as broom:
            result = self.runner.run(["活跃度奖励", "巅峰日报"])
        self.assertEqual(result["completed"], ["巅峰日报", "活跃度奖励"])
        self.session.click.assert_not_called()
        broom.assert_not_called()
        finish.assert_called_once_with(self.runner, None)
