"""Wuyao must select the right-hand daily tracker before inspecting tasks."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyStopped, DailyTimeout, DailyView
from quiz_core import QuizError
from quiz_vision import TextBlock
from ring_tasks import daily_tracker_selected
from wuyao_tasks import WuyaoRunner, tracker_target
from test_daily_tasks import Clock
from test_wuyao_tasks import view


def world(*, selected=True, title=True, scale=1):
    source = view("world", scale=scale)
    frame = source.frame.copy()
    frame[83 * scale:86 * scale, 688 * scale:743 * scale] = 0
    frame[83 * scale:86 * scale, 760 * scale:815 * scale] = 0
    left = 688 if selected is True else 760
    if selected is not None:
        frame[83 * scale:86 * scale, left * scale:(left + 55) * scale] = (200, 220, 235)
    blocks = [TextBlock(b.text, b.score, tuple(v * scale for v in b.box)) for b in source.blocks
              if title or b.text not in ("争锋武耀台", "争锋武曜台")]
    return DailyView(frame, blocks)


class WuyaoDailyTabTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = Clock()
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)
        self.session = Mock()
        self.runner = WuyaoRunner(self.session, Path(folder.name), lambda: False)

    def test_run_selects_daily_before_reporting_wuyao_missing(self):
        events, fresh, daily = world(selected=False, title=False), world(selected=False, title=False), world()
        with patch.object(self.runner, "start_view", return_value=events), \
                patch.object(self.runner, "read", side_effect=(fresh, daily)), \
                patch.object(self.runner, "enter", return_value=view("lobby", count=0)) as enter:
            result = self.runner.run()
        self.assertEqual(result["reason"], "completed")
        enter.assert_called_once_with(daily)
        self.session.click.assert_called_once()
        x, y = self.session.click.call_args.args
        self.assertTrue(704 < x < 729 and 85 < y < 99)

    def test_real_selected_daily_crop_at_four_sizes_does_not_repeat_tab_click(self):
        original = Image.new("RGB", (1600, 900))
        with Image.open(Path(__file__).parent / "fixtures/wuyao_daily_tabs_1600.png") as crop:
            original.paste(crop, (1300, 150))
        for width, height in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            frame = np.asarray(original.resize((width, height), Image.Resampling.BILINEAR))[:, :, ::-1].copy()
            blocks = [TextBlock(b.text, b.score, tuple(v * factor for v, factor in
                      zip(b.box, (width / 834, height / 470, width / 834, height / 470)))) for b in view("world").blocks]
            current = DailyView(frame, blocks)
            with self.subTest(size=(width, height)):
                self.assertIs(daily_tracker_selected(current), True)
                self.assertIs(self.runner.select_daily_tracker(current), current)
        self.session.click.assert_not_called()

    def test_return_to_world_selects_daily_before_reentering_npc(self):
        daily, npc, lobby = world(), view("npc"), view("lobby")
        with patch.object(self.runner, "read", side_effect=(world(selected=False), world(), view("npc"))), \
                patch.object(self.runner, "until", side_effect=(daily, npc, lobby)):
            self.assertIs(self.runner.enter(world(selected=False)), lobby)
        self.assertEqual(self.session.click.call_count, 3)
        boxes = ((704, 85, 25, 14), (684, 108, 61, 17), (618, 293, 93, 19))
        for call, (bx, by, w, h) in zip(self.session.click.call_args_list, boxes):
            x, y = call.args
            self.assertTrue(bx < x < bx + w and by < y < by + h)

    def test_events_or_unknown_selection_cannot_authorize_tracker_click(self):
        for selected in (False, None):
            with self.subTest(selected=selected), self.assertRaisesRegex(QuizError, "日常"):
                tracker_target(world(selected=selected))

    def test_already_daily_does_not_click_tab(self):
        current = world()
        self.assertIs(self.runner.select_daily_tracker(current), current)
        self.session.click.assert_not_called()

    def test_switch_pause_relocates_and_keeps_random_delay_and_points(self):
        points, delays = [], []
        for _ in range(16):
            old = world(selected=False)
            fresh = world(selected=False)
            blocks = [TextBlock(b.text, b.score, (710, 85, 20, 14)) if b.text == "日常" else b for b in fresh.blocks]
            relocated = DailyView(fresh.frame, blocks)
            selected = world()
            with patch.object(self.runner, "read", side_effect=(relocated, selected)), \
                    patch.object(self.runner, "sleep", side_effect=delays.append):
                self.assertIs(self.runner.select_daily_tracker(old), selected)
            points.append(self.session.click.call_args.args)
        self.assertTrue(all(.3 <= delay <= 1 for delay in delays))
        self.assertGreater(len(set(delays)), 1)
        self.assertGreater(len(set(points)), 1)
        self.assertTrue(all(710 < x < 730 and 85 < y < 99 for x, y in points))

    def test_first_tab_check_is_delayed_and_stop_during_settle_does_not_read_again(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                self.clock.now = 0
                captures = []
                runner = WuyaoRunner(Mock(), self.runner.folder.parent,
                                     lambda: stopped and self.clock.now >= .8)
                def read():
                    captures.append(self.clock.now)
                    return world(selected=len(captures) > 1)
                with patch.object(runner, "read", side_effect=read), \
                        patch("wuyao_tasks.random.uniform", return_value=.6):
                    if stopped:
                        with self.assertRaises(DailyStopped):
                            runner.select_daily_tracker(world(selected=False))
                    else:
                        runner.select_daily_tracker(world(selected=False))
                expected = (.6,) if stopped else (.6, 1.6)
                for actual, timestamp in zip(captures, expected, strict=True):
                    self.assertAlmostEqual(actual, timestamp, delta=.002)
                runner.session.click.assert_called_once()

    def test_switch_cancels_if_daily_becomes_selected_during_pause(self):
        fresh = world()
        with patch.object(self.runner, "read", return_value=fresh):
            self.assertIs(self.runner.select_daily_tracker(world(selected=False)), fresh)
        self.session.click.assert_not_called()

    def test_unknown_selection_pauses_without_claiming_task_missing(self):
        for current in (world(selected=None), view("npc")):
            with self.subTest(page=current.blocks):
                with patch.object(self.runner, "start_view", return_value=current), \
                        patch.object(self.runner, "save") as save:
                    with self.assertRaises(QuizError):
                        self.runner.run()
                self.assertNotIn("未找到", save.call_args.args[0])
        self.session.click.assert_not_called()

    def test_switch_wait_stop_stale_resized_or_changed_page_never_clicks(self):
        for fault in ("stop", "stale", "fresh_stale", "size", "unknown", "npc"):
            with self.subTest(fault=fault):
                session = Mock()
                runner = WuyaoRunner(session, self.runner.folder.parent, lambda: False)
                current, fresh = world(selected=False), world(selected=False)
                if fault == "stale":
                    current.captured_at = self.clock.now - 11
                if fault == "fresh_stale":
                    fresh.captured_at = self.clock.now - 11
                elif fault == "size":
                    fresh = world(selected=False, scale=2)
                elif fault == "unknown":
                    fresh = world(selected=None)
                elif fault == "npc":
                    fresh = view("npc")
                def pause(_):
                    if fault == "stop":
                        runner.should_stop = lambda: True
                with patch.object(runner, "read", return_value=fresh), patch.object(runner, "sleep", side_effect=pause):
                    with self.assertRaises((QuizError, DailyStopped)):
                        runner.select_daily_tracker(current)
                session.click.assert_not_called()

    def test_stop_after_tab_click_cancels_task_lookup_without_another_input(self):
        self.session.click.side_effect = lambda *_: setattr(self.runner, "should_stop", lambda: True)
        with patch.object(self.runner, "start_view", return_value=world(selected=False, title=False)), \
                patch.object(self.runner, "read", side_effect=lambda: world(selected=False, title=False)):
            result = self.runner.run()
        self.assertEqual(result["reason"], "stopped")
        self.session.click.assert_called_once()

    def test_switch_timeout_clicks_tab_only_once_and_never_claims_no_task(self):
        with patch.object(self.runner, "read", side_effect=lambda: world(selected=False, title=False)):
            with self.assertRaisesRegex(DailyTimeout, "日常"):
                self.runner.select_daily_tracker(world(selected=False, title=False))
        self.session.click.assert_called_once()

    def test_tracker_refresh_to_events_never_clicks_event_content(self):
        with patch.object(self.runner, "read", return_value=world(selected=False)):
            with self.assertRaises(QuizError):
                self.runner.tap_target(world(), tracker_target)
        self.session.click.assert_not_called()

    def test_selected_daily_without_task_still_returns_not_available(self):
        with patch.object(self.runner, "start_view", return_value=world(title=False)), \
                patch.object(self.runner, "save") as save:
            result = self.runner.run()
        self.assertEqual(result["reason"], "not_available")
        save.assert_called_once_with(result["message"])
        self.session.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
