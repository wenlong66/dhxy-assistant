"""Quick treasure completion accepts either the calibrated teal button or Go text."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from daily_tasks import DailyRunner, DailyView, TOTALS, choose_task
from local_vision import VisionOptions
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock, assert_clicks_in_boxes, view


GO = (421, 98, 46, 18)
TEAL = (420, 94, 48, 30)


def list_view(scene, scale=1, *, treasure_count=15, signal="color", shift=0):
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    blocks = [TextBlock("金扫帚", .99, (284, 361, 39, 14)),
              TextBlock("返回", .99, (716, 443, 31, 16))]
    names = ("师门任务", "宝图任务", "帮派任务", "五环任务", "卓越竞技场", "大理寺答题")
    for index, name in enumerate(names):
        left, top = 250 + index % 2 * 233, 64 + index // 2 * 80
        count = TOTALS[name]
        if name == "师门任务" and scene != "finished":
            count = 0
        elif name == "宝图任务":
            count = 0 if scene == "initial" else treasure_count
        blocks.extend((TextBlock(name, .99, (left + 10, top, 80, 17)),
                       TextBlock(f"日次数：{count}/{TOTALS[name]}", .99, (left + 63, top + 28, 95, 16))))
    if scene != "finished":
        if scene == "initial" or signal in ("color", "both"):
            x, y, w, h = TEAL
            frame[y:y + h, x + shift:x + shift + w] = (180, 200, 50)
        if scene == "initial" or signal in ("text", "both"):
            blocks.append(TextBlock("前注", .99, (GO[0] + shift, *GO[1:])))
        if scene == "initial":
            blocks.append(TextBlock("立即完成", .99, (653, 106, 46, 18)))
        else:
            blocks.append(TextBlock("活跃度自动导路中", .87, (309, 102, 173, 31)))
    frame = np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)
    return DailyView(frame, [TextBlock(b.text, b.score, tuple(v * scale for v in b.box)) for b in blocks])


class TreasureNavigationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        for timer in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                      patch("daily_tasks.time.sleep", self.clock.sleep)):
            timer.start()
            self.addCleanup(timer.stop)

    def make_runner(self, mode="roi", scale=1, *, signal="color", treasure_count=15):
        self.scene, self.signal, self.shift = "initial", signal, 0
        self.inputs = []
        self.is_go_pending = False

        def current():
            if self.scene in ("npc", "active"):
                return view("school_dialog" if self.scene == "npc" else "school_active", scale)
            if self.scene == "unknown":
                return DailyView(np.zeros((470 * scale, 834 * scale, 3), dtype=np.uint8), [])
            return list_view(self.scene, scale, treasure_count=treasure_count,
                             signal=self.signal, shift=self.shift)

        def ocr(frame, roi):
            if 400 < roi[0] / scale < 430 and roi[2] / scale < 100 and 70 < roi[1] / scale < 100:
                raise AssertionError("Must not perform supplemental button OCR")
            return [TextBlock(b.text, b.score, tuple(v * scale for v in b.box)) for b in current().blocks]

        def click(x, y):
            self.inputs.append((self.scene, x, y, self.clock.now))
            if self.scene == "initial":
                assert_clicks_in_boxes(self, [(x, y)], (653, 106, 46, 18), scale=scale)
                self.scene = "after"
            elif self.scene == "after":
                box = TEAL if self.signal == "color" else GO
                assert_clicks_in_boxes(self, [(x, y)], (box[0] + self.shift, *box[1:]), scale=scale)
                self.scene = "npc"
            elif self.scene == "npc":
                self.scene = "active"
            else:
                raise AssertionError(f"Unexpected input during {self.scene}")

        session = SimpleNamespace(capture=lambda: current().frame, ocr=Mock(side_effect=ocr),
                                  click=Mock(side_effect=click))
        runner = DailyRunner(session, Path(self.tmp.name), lambda: False,
                             vision_options=VisionOptions(mode=mode, cache_seconds=0))
        runner.save, runner.save_metrics = Mock(), Mock()

        original_tap = runner.tap

        def tap(current_view, box, **kwargs):
            self.is_go_pending = self.scene == "after"
            return original_tap(current_view, box, **kwargs)

        runner.tap = Mock(side_effect=tap)

        def finish(name):
            self.assertEqual(name, "师门任务")
            self.scene = "finished"

        runner.on_result = Mock()
        runner.wait_task = Mock(side_effect=finish)
        return runner, session

    def test_either_teal_or_go_text_continues_without_supplemental_ocr(self):
        for signal in ("color", "text", "both"):
            for mode in ("roi", "full"):
                for scale in (1, 2):
                    with self.subTest(signal=signal, mode=mode, scale=scale):
                        runner, _ = self.make_runner(mode, scale, signal=signal)
                        with patch("daily_tasks.random.uniform", side_effect=lambda low, high: (low + high) / 2) as pauses:
                            result = runner.run(["宝图任务", "师门任务"])
                        self.assertEqual(result["reason"], "completed")
                        pauses.assert_any_call(.3, 1.)
                        self.assertTrue(all(call.args == (.3, 1.) for call in pauses.call_args_list))
                        self.assertEqual([item[0] for item in self.inputs], ["initial", "after", "npc"])

    def test_neither_teal_nor_go_text_pauses_without_another_input(self):
        runner, session = self.make_runner(signal="none")
        with self.assertRaisesRegex(QuizError, "15 秒.*师门任务的领取/扫帚按钮无法确认"):
            runner.run(["宝图任务", "师门任务"])
        session.click.assert_called_once()
        runner.wait_task.assert_not_called()

    def test_unconfirmed_treasure_completion_does_not_enable_teal_fallback(self):
        for count in (14, "*"):
            with self.subTest(count=count):
                runner, session = self.make_runner(treasure_count=count)
                with self.assertRaisesRegex(QuizError, "按钮无法确认"):
                    runner.run(["宝图任务", "师门任务"])
                session.click.assert_called_once()

    def test_no_quick_treasure_keeps_the_original_unknown_button_protection(self):
        runner, session = self.make_runner()
        self.scene = "after"
        with self.assertRaisesRegex(QuizError, "按钮无法确认"):
            runner.run(["师门任务"])
        session.click.assert_not_called()

    def test_teal_fallback_never_enables_ordinary_arena_go(self):
        runner, _ = self.make_runner()
        runner.treasure_quick_used = True
        current = list_view("finished")
        frame = current.frame.copy()
        frame[247:296, 415:478] = (180, 200, 50)
        blocks = [TextBlock("日次数：0/3", b.score, b.box) if b.text == "日次数：3/3" else b
                  for b in current.blocks]
        cards = runner.list_cards(DailyView(frame, blocks))
        self.assertIsNone(choose_task(cards, {"卓越竞技场"}))
        self.assertIsNone(next(c for c in cards if c.name == "卓越竞技场").button)

    def test_teal_target_is_relocated_after_the_random_pause(self):
        points = set()
        for delay in (.3, .6, 1.):
            runner, _ = self.make_runner()
            original_sleep = runner.sleep

            def sleep(seconds):
                original_sleep(seconds)
                if self.scene == "after" and self.is_go_pending and .3 <= seconds <= 1:
                    self.shift = 5

            with patch.object(runner, "sleep", side_effect=sleep), \
                    patch("daily_tasks.random.uniform", side_effect=lambda low, high: delay if high == 1. else 11.5):
                self.assertEqual(runner.run(["宝图任务", "师门任务"])["reason"], "completed")
            point = self.inputs[1][1:3]
            assert_clicks_in_boxes(self, [point], (TEAL[0] + 5, *TEAL[1:]))
            points.add(point)
        self.assertGreater(len(points), 1)

    def test_stop_stale_frame_or_changed_page_target_size_or_count_during_pause_prevents_input(self):
        for change in ("stop", "page", "button", "size", "count", "stale"):
            with self.subTest(change=change):
                runner, session = self.make_runner()
                original_sleep = runner.sleep

                def sleep(seconds):
                    original_sleep(seconds)
                    if self.scene == "after" and self.is_go_pending and .3 <= seconds <= 1:
                        if change == "stop":
                            runner.should_stop = lambda: True
                        elif change == "button":
                            self.signal = "none"
                        elif change == "size":
                            session.capture = lambda: np.zeros((940, 1668, 3), dtype=np.uint8)
                        elif change == "stale":
                            stale = list_view("after")
                            runner.read = Mock(return_value=DailyView(stale.frame, stale.blocks, self.clock.now - 11))
                        else:
                            self.scene = "unknown" if change == "page" else "finished"

                with patch.object(runner, "sleep", side_effect=sleep):
                    if change == "stop":
                        self.assertEqual(runner.run(["宝图任务", "师门任务"])["reason"], "stopped")
                    else:
                        with self.assertRaises(QuizError):
                            runner.run(["宝图任务", "师门任务"])
                session.click.assert_called_once()
                runner.wait_task.assert_not_called()


if __name__ == "__main__":
    unittest.main()
