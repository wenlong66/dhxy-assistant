"""Offline transition timing for the calibrated Mingyuan routes; no device input."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from daily_tasks import DailyRunner, DailyStopped
from mingyuan_tasks import collect_rewards, enter_normal, fight, next_island, open_tracker
from test_daily_tasks import Clock


class MingyuanWaitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = Clock()
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)
        self.runner = DailyRunner(Mock(), Path(folder.name), lambda: False)
        self.runner.tap = Mock()

    def test_tracker_expand_and_daily_tab_wait_one_second_before_new_frame(self):
        collapsed, events, daily = Mock(), Mock(), Mock()
        daily.find.return_value = events.find.return_value = (700, 85, 30, 15)
        captured = []
        frames = iter((events, daily))
        def read():
            captured.append(self.clock.now)
            return next(frames)
        with patch.object(self.runner, "read", side_effect=read), \
                patch("mingyuan_tasks.require_world"), \
                patch("mingyuan_tasks.matches", side_effect=lambda v, *args: v is collapsed), \
                patch("mingyuan_tasks.daily_tracker_selected", side_effect=lambda v: None if v is collapsed else v is daily):
            self.assertIs(open_tracker(self.runner, collapsed, 1), daily)
        for actual, expected in zip(captured, (1, 2), strict=True):
            self.assertAlmostEqual(actual, expected, delta=.002)
        self.assertEqual(self.runner.tap.call_count, 2)

    def test_island_map_and_normal_route_wait_one_second_before_first_check(self):
        for action in (next_island, enter_normal):
            with self.subTest(action=action.__name__):
                self.clock.now = 0
                initial, fresh = Mock(), Mock()
                captured = []
                def read():
                    captured.append(self.clock.now)
                    return fresh
                with patch.object(self.runner, "read", side_effect=read), \
                        patch("mingyuan_tasks.open_tracker", return_value=initial), \
                        patch("mingyuan_tasks.completed_target", return_value=(700, 120, 50, 20)), \
                        patch("mingyuan_tasks.normal_route", return_value=(300, 200, 16, 16)), \
                        patch("mingyuan_tasks.on_island", side_effect=lambda v, n: v is fresh), \
                        patch("mingyuan_tasks.matches", return_value=True), \
                        patch("mingyuan_tasks.monster_box", return_value=(700, 200, 14, 16)):
                    self.assertIs(action(self.runner, initial, 1), fresh)
                self.assertEqual(captured, [1])

    def test_fight_checks_npc_after_one_second_and_battle_after_single_five_seconds(self):
        initial, npc, combat, active, loot = (Mock(scene=s) for s in ("island", "npc", "combat", "active", "loot"))
        npc.text.return_value = "休想阻拦我退出"
        frames = iter((npc, combat, active, loot))
        captured = []
        def read():
            captured.append(self.clock.now)
            return next(frames)
        with patch.object(self.runner, "read", side_effect=read), \
                patch.object(self.runner, "sleep", wraps=self.runner.sleep) as sleep, \
                patch.object(self.runner, "until", wraps=self.runner.until) as until, \
                patch("mingyuan_tasks.matches", side_effect=lambda v, *args: v is npc), \
                patch("mingyuan_tasks.monster_target", return_value=(700, 200, 14, 16)), \
                patch("mingyuan_tasks.challenge_target", return_value=(600, 290, 100, 30)), \
                patch("mingyuan_tasks.page_number", side_effect=lambda v: 1 if v is loot else None), \
                patch("mingyuan_tasks.auto_active", side_effect=lambda v: v is active), \
                patch("mingyuan_tasks.combat_visible", side_effect=lambda v: v is combat), \
                patch("mingyuan_tasks.locate_button", return_value=(783, 417, 31, 31)), \
                patch("mingyuan_tasks.auto_target", return_value=(783, 417, 31, 31)):
            self.assertIs(fight(self.runner, initial, 1), loot)
        self.assertEqual(captured, [1, 6, 7, 7])
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 5, 1])
        self.assertEqual(until.call_args.kwargs, {"poll_seconds": 5})
        self.assertEqual(until.call_args.args[2], 600)
        self.assertEqual(self.runner.tap.call_count, 3)

    def test_stop_during_npc_or_battle_wait_does_not_read_or_click_again(self):
        for seconds in (1, 5):
            with self.subTest(seconds=seconds):
                self.clock.now = 0
                self.runner.should_stop = lambda: False
                self.runner.tap.reset_mock()
                initial = Mock()
                sleep = self.runner.sleep
                captured = []
                def pause(delay):
                    if delay == seconds:
                        deadline = self.clock.now + .2
                        self.runner.should_stop = lambda: self.clock.now >= deadline
                    sleep(delay)
                def read():
                    captured.append(self.clock.now)
                    return initial
                initial.text.return_value = "休想阻拦我退出"
                with patch.object(self.runner, "sleep", side_effect=pause), \
                        patch.object(self.runner, "read", side_effect=read), \
                        patch("mingyuan_tasks.matches", return_value=seconds == 5), \
                        patch("mingyuan_tasks.monster_target", return_value=(700, 200, 14, 16)), \
                        patch("mingyuan_tasks.challenge_target", return_value=(600, 290, 100, 30)):
                    with self.assertRaises(DailyStopped):
                        fight(self.runner, initial, 1)
                self.assertEqual(captured, [])
                self.runner.tap.assert_called_once()

    def test_reward_pages_keep_one_second_loading_and_final_return_waits_one_second(self):
        pages = [Mock(page=page) for page in range(1, 7)]
        island = Mock()
        frames = iter((*pages[1:], island))
        captured, chosen = [], []
        def read():
            captured.append(self.clock.now)
            return next(frames)
        with patch.object(self.runner, "read", side_effect=read), \
                patch("mingyuan_tasks.loot_progress", side_effect=lambda v: (v.page, 6)), \
                patch("mingyuan_tasks.select_loot", side_effect=lambda r, v, p: chosen.append((p, self.clock.now))), \
                patch("mingyuan_tasks.on_island", side_effect=lambda v, n: v is island), \
                patch("mingyuan_tasks.open_tracker", return_value=island), \
                patch("mingyuan_tasks.completed_target"):
            self.assertIs(collect_rewards(self.runner, pages[0], 1), island)
        self.assertEqual([p for p, _ in chosen], list(range(1, 7)))
        for index, expected in enumerate((1, 1, 1, 1, 1, 1)):
            self.assertAlmostEqual(captured[index] - chosen[index][1], expected, delta=.01)

    def test_boss_resumes_after_soul_then_selects_all_six_remaining_rewards_once(self):
        pages = [Mock(page=page) for page in range(2, 8)]
        island = Mock()
        frames = iter((*pages[1:], island))
        with patch.object(self.runner, 'read', side_effect=lambda: next(frames)), \
                patch('mingyuan_tasks.loot_progress', side_effect=lambda v: (v.page, 7)), \
                patch('mingyuan_tasks.select_loot') as select, \
                patch('mingyuan_tasks.on_island', side_effect=lambda v, n: v is island), \
                patch('mingyuan_tasks.open_tracker', return_value=island), \
                patch('mingyuan_tasks.completed_target'):
            self.assertIs(collect_rewards(self.runner, pages[0], 6), island)
        self.assertEqual([call.args[2] for call in select.call_args_list], list(range(2, 8)))
        self.assertAlmostEqual(self.clock.now, 6, delta=.01)

    def test_stop_after_final_reward_selection_does_not_inspect_return_or_repeat(self):
        reward = Mock()
        self.runner.should_stop = lambda: self.clock.now >= .2
        with patch("mingyuan_tasks.loot_progress", return_value=(6, 6)), \
                patch("mingyuan_tasks.select_loot") as select, \
                patch.object(self.runner, "read") as read:
            with self.assertRaises(DailyStopped):
                collect_rewards(self.runner, reward, 1)
        select.assert_called_once_with(self.runner, reward, 6)
        read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
