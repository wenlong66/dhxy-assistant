"""Visible-only welfare scheduling; card positions and OCR below are controlled inputs."""
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np

from daily_tasks import Card, DailyRunner, DailyStopped, DailyView
from daily_welfare import NAME, DailyWelfare, WelfareCardHidden, donation_card, mount_card, welfare_page_confirmed
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_welfare_completion import completed_view


def visible_view(*titles, done=(), clipped=False):
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    frame[58:101, 250:360] = (170, 190, 40)
    labels = [("本日经验", (130, 65, 80, 20)), ("日常", (720, 100, 30, 35)),
              ("日常", (295, 71, 30, 18))]
    for index, title in enumerate(titles):
        left, top = (250 if index % 2 == 0 else 483), 113 + 77 * (index // 2)
        if clipped:
            top = 320
        labels = [*labels, (title, (left+14, top+6, 95, 18))]
        if title in done:
            sample = completed_view(title, column=index % 2)
            frame[top:top+77, left:left+229] = sample.frame[190:267, left:left+229]
        else:
            action = "查看" if title == "养育奖励" else "前往"
            labels = [*labels, (action, (left+170, top+35, 40, 20))]
            if title in ("街坊捐献", "每日抽卡"):
                labels = [*labels, ("日次数：0/1", (left+55, top+28, 95, 20))]
    return DailyView(frame, [TextBlock(text, .99, box) for text, box in labels])


class WelfareVisibleTests(unittest.TestCase):
    def test_missing_welfare_entry_on_confirmed_daily_tab_continues_other_tasks(self):
        name = "帮派任务"
        for disappears_during_pause in (False, True):
            with self.subTest(disappears_during_pause=disappears_during_pause), tempfile.TemporaryDirectory() as folder:
                session = MagicMock()
                runner = DailyRunner(session, Path(folder), lambda: False)
                missing = visible_view()
                collapsed = DailyView(missing.frame, [*missing.blocks, TextBlock(NAME, .99, (260, 115, 70, 20))])
                views = [collapsed, missing] if disappears_during_pause else [missing]
                pending = Card(name, 0, 20, "前往", (425, 310, 40, 20))
                done = Card(name, 20, 20, "", None)
                with patch.object(runner, "start_view", return_value=missing), \
                        patch.object(runner, "read", side_effect=views), patch.object(runner, "sleep"), \
                        patch.object(runner, "stable_list", side_effect=[(missing, [pending]), (missing, [done])]), \
                        patch.object(runner, "pickup", return_value=False) as pickup, \
                        patch.object(runner, "wait_task") as wait_task:
                    result = runner.run([NAME, name])
                self.assertEqual(result, {"reason": "completed", "completed": [NAME, name], "pending": []})
                pickup.assert_called_once_with(missing, pending)
                wait_task.assert_called_once_with(name)
                session.click.assert_not_called()
                session.swipe.assert_not_called()

    def test_missing_header_is_not_a_skip_on_an_unconfirmed_page_or_with_duplicate_titles(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            missing = visible_view()
            header = TextBlock(NAME, .99, (260, 115, 70, 20))
            collapsed = DailyView(missing.frame, [*missing.blocks, header])
            duplicate = DailyView(missing.frame, [*collapsed.blocks, TextBlock(NAME, .99, (260, 145, 70, 20))])
            unknown = DailyView(missing.frame, [])
            for views in ([duplicate], [collapsed, unknown]):
                with patch.object(runner, "read", side_effect=views), patch.object(runner, "sleep"):
                    with self.assertRaises(QuizError):
                        DailyWelfare(runner).run()
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_only_visible_tasks_run_once_without_post_checks_or_scrolling(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            welfare = DailyWelfare(runner)
            current = visible_view("坐骑福利", "家园灵修")
            with patch.object(runner, "read", return_value=current), \
                    patch.object(welfare, "donate") as donate, \
                    patch.object(welfare, "draw") as draw, \
                    patch.object(welfare, "mount", return_value=True) as mount, \
                    patch.object(welfare, "home", return_value=True) as home, \
                    patch.object(welfare, "parenting") as parenting:
                self.assertTrue(welfare.run(completed_interval=(10, 180)))
            mount.assert_called_once_with(completed_interval=(10, 180))
            home.assert_called_once_with(completed_interval=None)
            donate.assert_not_called()
            draw.assert_not_called()
            parenting.assert_not_called()
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_rescans_returned_visible_tasks_in_screen_order_without_rechecking_handled_cards(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            welfare = DailyWelfare(runner)
            current = visible_view("每日抽卡", "街坊捐献")
            events = []

            def draw(**kwargs):
                nonlocal current
                events.append("抽卡")
                current = visible_view("街坊捐献", "坐骑福利")
                return True

            def donate(**kwargs):
                nonlocal current
                events.append("捐献")
                returned = visible_view("坐骑福利", "街坊捐献")
                # Executed cards deliberately lose their count and button; never parse them again.
                current = DailyView(returned.frame, [b for b in returned.blocks
                                    if b.box[0] < 483 or b.text not in ("前往", "日次数：0/1")])
                return True

            with patch.object(runner, "read", side_effect=lambda: current), \
                    patch.object(welfare, "draw", side_effect=draw), \
                    patch.object(welfare, "donate", side_effect=donate), \
                    patch.object(welfare, "mount", side_effect=lambda **kwargs: events.append("坐骑") or True), \
                    patch.object(welfare, "home") as home, \
                    patch.object(welfare, "parenting") as parenting:
                self.assertTrue(welfare.run())
            self.assertEqual(events, ["抽卡", "捐献", "坐骑"])
            home.assert_not_called()
            parenting.assert_not_called()
            session.swipe.assert_not_called()

    def test_completed_visible_subset_finishes_without_requiring_all_five(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            current = visible_view("坐骑福利", "家园灵修", done=("坐骑福利", "家园灵修"))
            with patch.object(runner, "read", return_value=current):
                self.assertFalse(DailyWelfare(runner).run())
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_bottom_clipped_card_is_not_entered_or_scrolled_into_view(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", return_value=visible_view("坐骑福利", clipped=True)):
                self.assertFalse(DailyWelfare(runner).run())
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_single_visible_task_does_not_require_the_group_header(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            current = visible_view("街坊捐献")
            self.assertTrue(welfare_page_confirmed(current))
            with patch.object(runner, "read", return_value=current), patch.object(runner, "sleep"):
                self.assertEqual(DailyWelfare(runner).inspect()[1].current, 0)
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_tab_changes_during_entry_pause_never_send_input(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            original = visible_view("坐骑福利", "家园灵修")
            changed_frame = original.frame.copy()
            changed_frame[58:101, 250:360] = (190, 210, 220)
            changed = DailyView(changed_frame, [*original.blocks,
                                TextBlock("每日福利", .99, (260, 105, 70, 20))])
            with patch.object(runner, "read", return_value=changed), patch.object(runner, "sleep"):
                with self.assertRaises(QuizError):
                    runner.tap(original, mount_card(original).button, locate=lambda v: mount_card(v).button)
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_missing_task_inspection_does_not_scroll_to_find_it(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", return_value=visible_view("坐骑福利", "家园灵修")):
                with self.assertRaises(WelfareCardHidden):
                    DailyWelfare(runner).inspect(donation_card)
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_stop_after_one_task_does_not_enter_the_next_task(self):
        with tempfile.TemporaryDirectory() as folder:
            stopped = Event()
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), stopped.is_set)
            welfare = DailyWelfare(runner)
            with patch.object(runner, "read", return_value=visible_view("坐骑福利", "家园灵修")), \
                    patch.object(welfare, "mount", side_effect=lambda **kwargs: stopped.set() or True), \
                    patch.object(welfare, "home") as home:
                with self.assertRaises(DailyStopped):
                    welfare.run()
            home.assert_not_called()
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_visible_unhandled_task_without_a_button_or_mark_still_pauses(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            current = visible_view("坐骑福利")
            broken = DailyView(current.frame, [b for b in current.blocks if b.text != "前往"])
            with patch.object(runner, "read", return_value=broken):
                with self.assertRaises(QuizError):
                    DailyWelfare(runner).run()
            session.click.assert_not_called()
            session.swipe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
