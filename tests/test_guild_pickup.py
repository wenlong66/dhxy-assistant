"""Guild pickup replays; no device input or live resource use."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyView
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock, view


def guild_dialog(is_sliding=False, size=(1600, 900), *, dx=0, captured_at=None, npc="帮派总管"):
    with Image.open(Path(__file__).parent / "fixtures/guild_pickup_1600.png") as crop:
        image = Image.new("RGB", (1600, 900))
        image.paste(crop, (1224 if is_sliding else 996, 320))
    # Moving boxes: 13:55:35 native log. Settled boxes: new screenshot ROI OCR.
    boxes = ((1445, 340, 116, 35), (1444, 562, 117, 38)) if is_sliding else (
        (1216, 341, 118, 32), (1215 + dx, 563, 120, 36))
    width, height = size
    blocks = [TextBlock(text, .999, tuple(v * factor for v, factor in
                        zip(box, (width / 1600, height / 900) * 2)))
              for text, box in zip((npc, "帮派任务"), boxes)]
    frame = np.asarray(image.resize(size))[:, :, ::-1].copy()
    return DailyView(frame, blocks, captured_at)


def right_inside(box):
    x, y, w, h = box
    return x + w - max(1, w // 10) - 1, y + h // 2


class GuildPickupTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.clock = Clock()
        self.session = Mock()
        self.runner = DailyRunner(self.session, Path(self.folder.name), lambda: False)
        for name in ("monotonic", "sleep"):
            timer = patch("daily_tasks.time." + name, getattr(self.clock, name))
            timer.start()
            self.addCleanup(timer.stop)
        self.initial = view("after_arena")
        self.card = next(c for c in self.initial.cards() if c.name == "帮派任务")

    def test_sliding_menu_is_not_clicked_using_its_old_right_edge(self):
        def read():
            if self.session.click.call_count >= 2:
                return view("guild_active")
            return guild_dialog(is_sliding=self.runner.read.call_count == 1)
        def click(x, y):
            if self.session.click.call_count == 2:
                self.assertTrue(1057 <= x < 1495 and 548 <= y < 618,
                                f"NPC click {(x, y)} missed the settled 1600x900 button")
        self.session.click.side_effect = click
        with patch.object(self.runner, "read", side_effect=read) as capture, \
                patch("daily_tasks.random_click_point", side_effect=right_inside):
            self.assertFalse(self.runner.pickup(self.initial, self.card))
        self.assertEqual(self.session.click.call_count, 2)
        self.assertGreaterEqual(capture.call_count, 4)

    def test_new_calibration_scales_and_clicks_the_fresh_text_box_once(self):
        for size in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            with self.subTest(size=size):
                self.session.click.reset_mock()
                def read():
                    if self.session.click.call_count >= 2:
                        return view("guild_active")
                    return guild_dialog(size=size, dx=40 if self.runner.read.call_count == 1 else 0)
                with patch.object(self.runner, "read", side_effect=read), \
                        patch("daily_tasks.random_click_point", side_effect=right_inside):
                    self.assertFalse(self.runner.pickup(view("after_arena"), self.card))
                self.assertEqual(self.session.click.call_count, 2)
                px, py = self.session.click.call_args.args
                x, y = px * 1600 / size[0], py * 900 / size[1]
                self.assertTrue(1215 <= x < 1335 and 563 <= y < 599)

    def test_stop_stale_resize_or_changed_npc_before_delivery_never_clicks_old_option(self):
        for scenario in ("stop", "stale", "size", "npc", "clipped"):
            with self.subTest(scenario=scenario):
                self.session.click.reset_mock()
                menu_at = None
                def read():
                    nonlocal menu_at
                    if self.runner.read.call_count == 1:
                        menu_at = self.clock.now
                        return guild_dialog()
                    if scenario == "stale":
                        return guild_dialog(captured_at=self.clock.now - 11)
                    if scenario == "size":
                        return guild_dialog(size=(834, 470))
                    if scenario == "npc":
                        return guild_dialog(npc="其他NPC")
                    return guild_dialog(dx=230 if scenario == "clipped" else 0)
                self.runner.should_stop = lambda: scenario == "stop" and menu_at is not None and self.clock.now > menu_at + .1
                with patch.object(self.runner, "read", side_effect=read), \
                        patch("daily_tasks.random.uniform", return_value=.3), \
                        self.assertRaises(DailyStopped if scenario == "stop" else QuizError):
                    self.runner.pickup(view("after_arena"), self.card)
                self.session.click.assert_called_once()

    def test_ambiguous_option_waits_without_delivery(self):
        def read():
            current = guild_dialog()
            return DailyView(current.frame, [*current.blocks, current.blocks[-1]], self.clock.now)
        with patch.object(self.runner, "read", side_effect=read), \
                self.assertRaisesRegex(QuizError, "领取对话超时"):
            self.runner.pickup(self.initial, self.card)
        self.session.click.assert_called_once()

    def test_failed_delivery_does_not_repeat_pickup(self):
        self.session.click.side_effect = [None, QuizError("模拟输入结果未知")]
        with patch.object(self.runner, "read", side_effect=lambda: guild_dialog()), \
                self.assertRaisesRegex(QuizError, "结果未知"):
            self.runner.pickup(self.initial, self.card)
        self.assertEqual(self.session.click.call_count, 2)

    def test_menu_that_never_settles_times_out_without_clicking_the_npc(self):
        with patch.object(self.runner, "read", side_effect=lambda: guild_dialog(is_sliding=True)), \
                self.assertRaisesRegex(QuizError, "领取对话超时"):
            self.runner.pickup(self.initial, self.card)
        self.session.click.assert_called_once()
