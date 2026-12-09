"""Task-switch intervals follow the four ordinary Go-entry routes only."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from daily_tasks import Card, DailyRunner, TOTALS
from test_arena_talisman_schedule import arena_view
from test_daily_tasks import view


class DailyIntervalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.scene = view("initial")

    def runner(self, specs, maximum=None):
        completed = frozenset()
        cards = [Card(name, 0, TOTALS[name], action, (420, 95 + index * 80, 40, 20))
                 for index, (name, action) in enumerate(specs)]
        kwargs = {} if maximum is None else {"task_interval_max": maximum}
        runner = DailyRunner(Mock(), Path(self.tmp.name), lambda: False, **kwargs)

        def finish(name):
            nonlocal completed
            completed = completed | {name}

        def pickup(current, card):
            finish(card.name)
            return card.name == "大理寺答题"

        def sweep(current, box):
            finish(next(card.name for card in cards if card.button == box))

        def read_list():
            return self.scene, [Card(c.name, c.total, c.total, "", None) if c.name in completed else c
                                for c in cards]

        runner.five_ring_ready = True
        runner.read = Mock(side_effect=lambda: self.scene)
        runner.stable_list = Mock(side_effect=read_list)
        runner.pickup = Mock(side_effect=pickup)
        runner.wait_task = Mock(side_effect=finish)
        runner.tap = Mock(side_effect=sweep)
        runner.sleep, runner.save, runner.save_metrics = Mock(), Mock(), Mock()
        return runner, finish

    def test_default_maximum_is_120_and_only_four_go_routes_add_an_interval(self):
        for name in ("师门任务", "帮派任务", "五环任务", "宝图任务"):
            with self.subTest(name=name):
                next_name = "帮派任务" if name == "师门任务" else "师门任务"
                runner, _ = self.runner([(name, "前往"), (next_name, "前往")])
                self.assertEqual(runner.task_interval_max, 120)
                with patch("daily_tasks.random.uniform", return_value=15) as delay:
                    self.assertEqual(runner.run([name, next_name])["reason"], "completed")
                delay.assert_called_once_with(10, 120)

    def test_immediate_completion_and_quiz_never_add_task_intervals(self):
        routes = [(name, "立即完成") for name in
                  ("师门任务", "帮派任务", "五环任务", "宝图任务", "卓越竞技场", "大理寺答题")]
        for name, action in [*routes, ("大理寺答题", "前往")]:
            with self.subTest(name=name, action=action):
                next_name = "帮派任务" if name == "师门任务" else "师门任务"
                runner, _ = self.runner([(name, action), (next_name, "前往")])
                with patch("daily_tasks.random.uniform", return_value=10) as delay:
                    self.assertEqual(runner.run([name, next_name])["reason"], "completed")
                delay.assert_not_called()

    def test_go_entry_treasure_document_does_not_add_a_task_interval(self):
        runner, _ = self.runner([("宝图任务", "前往"), ("师门任务", "前往")])
        original_pickup = runner.pickup.side_effect

        def pickup(current, card):
            original_pickup(current, card)
            return card.name == "宝图任务"

        runner.pickup.side_effect = pickup
        with patch("daily_tasks.random.uniform", return_value=10) as delay:
            self.assertEqual(runner.run(["宝图任务", "师门任务"])["reason"], "completed")
        delay.assert_not_called()

    def test_welfare_does_not_create_an_interval_before_other_daily_tasks(self):
        runner, _ = self.runner([("师门任务", "前往")])
        with patch("daily_welfare.DailyWelfare.run", return_value=True) as welfare, \
                patch("daily_tasks.random.uniform", return_value=10) as delay:
            self.assertEqual(runner.run(["每日福利", "师门任务"])["reason"], "completed")
        welfare.assert_called_once_with(completed_interval=None)
        delay.assert_not_called()

    def test_arena_talisman_does_not_create_an_interval(self):
        self.scene = arena_view()
        runner, finish = self.runner([("卓越竞技场", "仅金扫帚"), ("师门任务", "前往")])

        def use(*args):
            finish("卓越竞技场")
            return True

        with patch("arena_talisman.use_arena_talisman", side_effect=use) as talisman, \
                patch("daily_tasks.random.uniform", return_value=10) as delay:
            self.assertEqual(runner.run(["卓越竞技场", "师门任务"])["reason"], "completed")
        talisman.assert_called_once()
        delay.assert_not_called()

    def test_resumed_ordinary_interval_is_not_recreated_after_welfare(self):
        for performed in (False, True):
            with self.subTest(performed=performed):
                self.scene = view("guild_active")
                runner, _ = self.runner([("帮派任务", "前往"), ("师门任务", "前往")])
                with patch("daily_welfare.DailyWelfare.run", return_value=performed) as welfare, \
                        patch("daily_tasks.random.uniform", return_value=10) as delay:
                    result = runner.run(["帮派任务", "每日福利", "师门任务"])
                self.assertEqual(result["reason"], "completed")
                welfare.assert_called_once_with(completed_interval=(10, 120))
                if performed:
                    delay.assert_not_called()
                else:
                    delay.assert_called_once_with(10, 120)

    def test_custom_maximum_remains_supported(self):
        runner, _ = self.runner([("帮派任务", "前往"), ("师门任务", "前往")], maximum=180)
        with patch("daily_tasks.random.uniform", return_value=25) as delay:
            self.assertEqual(runner.run(["帮派任务", "师门任务"])["reason"], "completed")
        delay.assert_called_once_with(10, 180)


if __name__ == "__main__":
    unittest.main()
