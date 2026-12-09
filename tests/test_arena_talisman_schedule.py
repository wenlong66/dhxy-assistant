"""Offline scheduling checks for the first-card arena holiday talisman."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from arena_talisman import ARENA, first_arena
from daily_tasks import Card, DailyRunner, DailyView
from local_vision import VisionOptions
from quiz_vision import TextBlock
from test_daily_tasks import Clock


ARENA_GO = (420, 100, 46, 18)


def arena_view(*, first=True):
    return DailyView(np.zeros((470, 834, 3), dtype=np.uint8), [
        TextBlock("金扫帚", .99, (284, 361, 39, 14)),
        TextBlock("返回", .99, (716, 443, 31, 16)),
        TextBlock(ARENA, .99, (260 if first else 493, 64, 80, 18)),
    ])


def arena_card(count=0, *, sweep=False):
    return Card(ARENA, count, 3, "立即完成" if sweep else "仅金扫帚", ARENA_GO if sweep else None)


class ArenaTalismanScheduleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        for timer in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                      patch("daily_tasks.time.sleep", self.clock.sleep)):
            timer.start()
            self.addCleanup(timer.stop)
        self.view = arena_view()
        self.session = SimpleNamespace(click=Mock())
        self.runner = DailyRunner(self.session, Path(self.tmp.name), lambda: False,
                                  vision_options=VisionOptions(mode="full"))
        self.runner.start_view = Mock(return_value=self.view)
        self.runner.read = Mock(return_value=self.view)
        self.runner.tap = Mock()
        self.runner.pickup = Mock(return_value=False)
        self.runner.wait_task = Mock()
        self.runner.save, self.runner.save_metrics = Mock(), Mock()

    def feed(self, *cards):
        self.runner.stable_list = Mock(side_effect=[(self.view, items) for items in cards])

    def test_only_selected_unfinished_arena_in_the_visible_first_slot_is_eligible(self):
        for count in (0, 1, 2):
            card = arena_card(count)
            self.assertEqual(first_arena(self.view, [card], {ARENA}), card)
        other = Card("帮派任务", 0, 20, "前往", ARENA_GO)
        for current, cards, selected in (
                (self.view, [arena_card(3)], {ARENA}),
                (self.view, [arena_card(None)], {ARENA}),
                (self.view, [arena_card()], {"帮派任务"}),
                (self.view, [other, arena_card()], {ARENA}),
                (arena_view(first=False), [arena_card()], {ARENA}),
                (DailyView(self.view.frame, []), [arena_card()], {ARENA}),
                (self.view, [], {ARENA})):
            with self.subTest(cards=cards, selected=selected):
                self.assertIsNone(first_arena(current, cards, selected))

    def test_first_arena_talisman_precedes_dali_then_returns_to_existing_scheduling(self):
        arena, done = arena_card(), arena_card(3)
        dali = Card("大理寺答题", 0, 10, "前往", ARENA_GO)
        dali_done = Card("大理寺答题", 10, 10, "前往", ARENA_GO)
        self.feed([arena, dali], [done, dali], [done, dali_done])
        with patch("arena_talisman.use_arena_talisman", return_value=True) as use:
            result = self.runner.run([ARENA, "大理寺答题"])
        self.assertEqual(result["reason"], "completed")
        use.assert_called_once_with(self.runner, self.view, arena)
        self.assertEqual(self.runner.pickup.call_args.args[1], dali)
        self.runner.tap.assert_not_called()

    def test_missing_card_continues_the_original_arena_broom_path_without_reopening(self):
        arena, done = arena_card(sweep=True), arena_card(3)
        self.feed([arena], [arena], [done], [done])
        with patch("arena_talisman.use_arena_talisman", return_value=False) as use:
            result = self.runner.run([ARENA])
        self.assertEqual(result["reason"], "completed")
        use.assert_called_once()
        self.runner.tap.assert_called_once_with(self.view, ARENA_GO)

    def test_missing_card_without_broom_continues_other_daily_tasks(self):
        arena = arena_card()
        guild = Card("帮派任务", 0, 20, "前往", ARENA_GO)
        guild_done = Card("帮派任务", 20, 20, "", None)
        self.feed([arena, guild], [arena, guild], [arena, guild_done])
        with patch("arena_talisman.use_arena_talisman", return_value=False) as use:
            result = self.runner.run([ARENA, "帮派任务"])
        self.assertEqual(result["reason"], "needs_attention")
        self.assertEqual(result["pending"], [ARENA])
        self.assertEqual(result["completed"], ["帮派任务"])
        use.assert_called_once()
        self.runner.wait_task.assert_called_once_with("帮派任务")

    def test_actual_use_is_not_repeated_or_followed_by_another_arena_consumption(self):
        arena = arena_card(sweep=True)
        guild = Card("帮派任务", 0, 20, "前往", ARENA_GO)
        guild_done = Card("帮派任务", 20, 20, "", None)
        self.feed([arena, guild], [arena, guild], [arena, guild_done])
        with patch("arena_talisman.use_arena_talisman", return_value=True) as use:
            result = self.runner.run([ARENA, "帮派任务"])
        self.assertEqual(result["reason"], "needs_attention")
        self.assertEqual(result["pending"], [ARENA])
        use.assert_called_once()
        self.runner.tap.assert_not_called()
        self.runner.wait_task.assert_called_once_with("帮派任务")

    def test_completed_or_unselected_arena_never_opens_the_pouch(self):
        done = arena_card(3)
        for selected in ([ARENA], ["帮派任务"]):
            with self.subTest(selected=selected):
                guild_done = Card("帮派任务", 20, 20, "", None)
                self.feed([done, guild_done])
                with patch("arena_talisman.use_arena_talisman") as use:
                    self.assertEqual(self.runner.run(selected)["reason"], "completed")
                use.assert_not_called()


if __name__ == "__main__":
    unittest.main()
