"""Synthetic states plus button crops; no device access or OCR calibration claims."""
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from daily_tasks import Card, DailyRunner, DailyStopped, DailyTimeout, DailyView
from daily_welfare import (CARD_FLIP_WAIT_SECONDS, CLOSE_BUTTON, DONATE_BUTTON, DRAW_CARDS,
                           DRAW_CLOSE_BUTTON, DRAW_GRID, FIRST_ITEM_TEXT, NAME, PLUS_BUTTON,
                           SELECTED_EDGE, DailyWelfare, donate_target, donation_card,
                           draw_card, draw_target, expand_target, first_item_target, plus_target, template)
from quiz_core import QuizError
from quiz_vision import TextBlock


def view(scene, *, done=False, selected=False, scale=1):
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    labels = [("本日经验", (130, 65, 80, 20)), ("日常", (720, 100, 30, 35)),
              (NAME, (260, 115, 70, 20))] if scene == "activity" else [("街坊捐献", (375, 70, 95, 20))]
    crops = []
    if scene == "activity":
        labels = [*labels, ("街坊捐献", (495, 200, 90, 20)),
                  (f"日次数：{int(done)}/1", (540, 230, 95, 20)), ("前往", (655, 230, 40, 20)),
                  ("每日抽卡", (260, 280, 90, 20)),
                  (f"日次数：{int(done)}/1", (310, 309, 105, 20)), ("前往", (425, 309, 40, 20))]
    elif scene == "overview":
        labels = [*labels, ("选择捐献道具", (370, 303, 100, 20))]
        crops = [("plus", PLUS_BUTTON), ("close", CLOSE_BUTTON)]
    elif scene == "selection":
        labels = [*labels, (f"选择需求道具({int(selected)}/1)", (445, 105, 165, 20)),
                  ("护甲符", (350, 188, 60, 20)), ("捐献", (480, 360, 50, 20))]
        crops = [("donate", DONATE_BUTTON), ("close", CLOSE_BUTTON)]
        if selected:
            x, y, w, h = SELECTED_EDGE
            frame[y:y+h, x:x+w] = (160, 200, 40)
    elif scene == "draw":
        labels = [("组合奖励", (185, 70, 80, 18)), ("从上方翻开一张卡片", (440, 385, 180, 20))]
        crops = [("draw_backs", DRAW_GRID), ("draw_close", DRAW_CLOSE_BUTTON)]
    for name, (x, y, w, h) in crops:
        frame[y:y+h, x:x+w] = template(name)
    blocks = [TextBlock(text, .99, tuple(v * scale for v in box)) for text, box in labels]
    return DailyView(np.repeat(np.repeat(frame, scale, 0), scale, 1), blocks)


class DailyWelfareTests(unittest.TestCase):
    def test_only_donation_counter_and_calibrated_targets_are_used(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                activity = view("activity", scale=scale)
                self.assertEqual(donation_card(activity).current, 0)
                self.assertTrue(donation_card(view("activity", done=True, scale=scale)).done)
                with self.assertRaises(QuizError):
                    expand_target(activity)
                self.assertEqual(plus_target(view("overview", scale=scale)), PLUS_BUTTON)
                selected = view("selection", selected=True, scale=scale)
                self.assertEqual(first_item_target(selected), FIRST_ITEM_TEXT)
                self.assertEqual(donate_target(selected), DONATE_BUTTON)
                with self.assertRaises(QuizError):
                    donate_target(view("selection", scale=scale))
        activity = view("activity")
        for count in ("", "日次数：0/10"):
            blocks = [TextBlock(count if "日次数" in b.text else b.text, b.score, b.box) for b in activity.blocks]
            for read_card in (donation_card, draw_card):
                with self.subTest(count=count, reader=read_card.__name__):
                    card = read_card(DailyView(activity.frame, blocks))
                    self.assertIsNone(card.current)
                    self.assertFalse(card.done)
                    self.assertEqual(card.action, "前往")

    def test_unreadable_counter_never_borrows_neighbor_button_or_accepts_duplicates(self):
        original = view("activity")
        for read_card in (donation_card, draw_card):
            own = read_card(original).button
            for scenario in ("missing", "duplicate"):
                with self.subTest(reader=read_card.__name__, scenario=scenario):
                    blocks = [b for b in original.blocks if "日次数" not in b.text
                              and (scenario != "missing" or b.box != own)]
                    if scenario == "duplicate":
                        blocks = [*blocks, TextBlock("前往", .99, own)]
                    with self.assertRaisesRegex(QuizError, "前往按钮无法唯一确认"):
                        read_card(DailyView(original.frame, blocks))

    def test_counter_dropout_does_not_block_pending_card_stability(self):
        original = view("activity")
        missing = DailyView(original.frame, [b for b in original.blocks if "日次数" not in b.text])
        for read_card in (donation_card, draw_card):
            with self.subTest(reader=read_card.__name__), tempfile.TemporaryDirectory() as folder:
                runner = DailyRunner(MagicMock(), Path(folder), lambda: False)
                with patch.object(runner, "read", side_effect=[original, missing]) as read, \
                        patch.object(runner, "sleep"):
                    current, card = DailyWelfare(runner).inspect(read_card)
                self.assertIs(current, missing)
                self.assertIsNone(card.current)
                self.assertFalse(card.done)
                self.assertEqual(read.call_count, 2)

    def test_pending_entry_rechecks_button_not_counter_readability_before_click(self):
        for method, read_card in (("donate", donation_card), ("draw", draw_card)):
            for scenario in ("missing_to_zero", "zero_to_missing", "completed", "no_button", "duplicate_button"):
                with self.subTest(method=method, scenario=scenario), tempfile.TemporaryDirectory() as folder:
                    session = MagicMock()
                    runner = DailyRunner(session, Path(folder), lambda: False)
                    welfare = DailyWelfare(runner)
                    known = view("activity")
                    missing = DailyView(known.frame, [b for b in known.blocks if "日次数" not in b.text])
                    original = known if scenario == "zero_to_missing" else missing
                    fresh = missing if scenario == "zero_to_missing" else known
                    if scenario == "completed":
                        fresh = view("activity", done=True)
                    elif scenario == "no_button":
                        fresh = DailyView(known.frame, [b for b in known.blocks if b.text != "前往"])
                    elif scenario == "duplicate_button":
                        button = next(b for b in known.blocks if b.text == "前往")
                        fresh = DailyView(known.frame, [*known.blocks, button,
                                          TextBlock("前往", .99, (425, 309, 40, 20))])
                    with patch.object(welfare, "inspect", return_value=(original, read_card(original))), \
                            patch.object(runner, "read", return_value=fresh), patch.object(runner, "sleep"), \
                            patch.object(runner, "until", side_effect=DailyTimeout("入口点击后测试结束")):
                        if scenario in ("missing_to_zero", "zero_to_missing"):
                            with self.assertRaisesRegex(DailyTimeout, "入口点击后测试结束"):
                                getattr(welfare, method)()
                            session.click.assert_called_once()
                        else:
                            with self.assertRaises(QuizError):
                                getattr(welfare, method)()
                            session.click.assert_not_called()

    def test_item_selection_clicks_name_band_never_icon_at_two_scales(self):
        icon_box = (356, 138, 44, 44)
        for scale in (1, 2):
            with self.subTest(scale=scale), tempfile.TemporaryDirectory() as folder:
                session = MagicMock()
                runner = DailyRunner(session, Path(folder), lambda: False)
                seeded = random.Random(7)
                with patch.object(runner, "read", side_effect=lambda: view("selection", scale=scale)) as read, \
                        patch.object(runner, "sleep") as sleep, \
                        patch("quiz_vision.random.randint", side_effect=seeded.randint), \
                        patch("daily_tasks.random.uniform", side_effect=seeded.uniform):
                    for _ in range(32):
                        DailyWelfare(runner).tap(view("selection", scale=scale), first_item_target)
                points = [call.args for call in session.click.call_args_list]
                self.assertEqual(len(points), 32)
                self.assertEqual(read.call_count, 32)
                self.assertEqual(sleep.call_count, 32)
                self.assertGreater(len(set(points)), 1)
                nx, ny, nw, nh = FIRST_ITEM_TEXT
                ix, iy, iw, ih = icon_box
                for x, y in points:
                    self.assertTrue(nx*scale < x < (nx+nw)*scale)
                    self.assertTrue(ny*scale < y < (ny+nh)*scale)
                    self.assertFalse(ix*scale <= x < (ix+iw)*scale and iy*scale <= y < (iy+ih)*scale)
                self.assertTrue(all(.3 <= call.args[0] <= 1 for call in sleep.call_args_list))

    def test_item_selection_exact_1600x900_clicks_only_below_icon(self):
        base = view("selection")
        factors = (1600/834, 900/470)*2
        blocks = [TextBlock(b.text, b.score, tuple(v*f for v, f in zip(b.box, factors)))
                  for b in base.blocks]

        def native_view():
            return DailyView(np.zeros((900, 1600, 3), dtype=np.uint8), blocks)

        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            seeded = random.Random(7)
            with patch.object(runner, "read", side_effect=native_view) as read, \
                    patch.object(runner, "sleep"), \
                    patch("quiz_vision.random.randint", side_effect=seeded.randint):
                for _ in range(32):
                    DailyWelfare(runner).tap(native_view(), first_item_target)
            points = [call.args for call in session.click.call_args_list]
            self.assertEqual(len(points), 32)
            self.assertEqual(read.call_count, 32)
            self.assertGreater(len(set(points)), 1)
            for x, y in points:
                self.assertTrue(649 < x < 802 and 345 < y < 403)
                self.assertFalse(682 <= x < 768 and 264 <= y < 349)

    def test_item_selection_stop_stale_page_name_or_size_change_during_pause_never_clicks(self):
        for scenario in ("stop", "stale", "changed", "renamed", "resized"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as folder:
                session = MagicMock()
                runner = DailyRunner(session, Path(folder), lambda: scenario == "stop" and runner.sleep.called)
                runner.sleep = MagicMock()
                fresh = view("overview" if scenario == "changed" else "selection",
                             scale=2 if scenario == "resized" else 1)
                if scenario == "stale":
                    fresh = DailyView(fresh.frame, fresh.blocks, captured_at=0)
                if scenario == "renamed":
                    fresh = DailyView(fresh.frame, [TextBlock("其他道具" if b.text == "护甲符" else b.text,
                                      b.score, b.box) for b in fresh.blocks])
                with patch.object(runner, "read", return_value=fresh):
                    with self.assertRaises((QuizError, DailyStopped)):
                        DailyWelfare(runner).tap(view("selection"), first_item_target)
                session.click.assert_not_called()

    def test_one_donation_and_completed_entry_is_skipped(self):
        runner = MagicMock()
        welfare = DailyWelfare(runner)
        welfare.tap = MagicMock()
        pending = Card(NAME, 0, 1, "前往", (655, 230, 40, 20))
        done = Card(NAME, 1, 1, "", None)
        welfare.inspect = MagicMock(return_value=(view("activity"), pending))
        runner.until.side_effect = [view("overview"), view("selection"), view("selection", selected=True),
                                   view("activity", done=True)]
        self.assertTrue(welfare.donate())
        targets = [call.args[1] for call in welfare.tap.call_args_list]
        self.assertEqual(targets[1:], [plus_target, first_item_target, donate_target])
        with self.assertRaises(QuizError):
            targets[0](view("activity", done=True))
        welfare.tap.reset_mock()
        welfare.inspect = MagicMock(return_value=(view("activity", done=True), done))
        self.assertFalse(welfare.donate())
        welfare.tap.assert_not_called()

    def test_auto_return_does_not_reinspect_or_repeat_donation(self):
        runner = MagicMock()
        welfare = DailyWelfare(runner)
        welfare.tap = MagicMock()
        pending = Card(NAME, 0, 1, "前往", (655, 230, 40, 20))
        welfare.inspect = MagicMock(return_value=(view("activity"), pending))
        runner.until.side_effect = [view("overview"), view("selection"), view("selection", selected=True),
                                   view("activity", done=True)]
        self.assertTrue(welfare.donate())
        welfare.inspect.assert_called_once()
        self.assertEqual(sum(call.args[1] is donate_target for call in welfare.tap.call_args_list), 1)

    def test_refresh_stop_staleness_and_page_change_prevent_donation(self):
        with tempfile.TemporaryDirectory() as folder:
            for scenario in ("stop", "stale", "changed", "resized", "valid"):
                with self.subTest(scenario=scenario):
                    session = MagicMock()
                    stopped = scenario == "stop"
                    runner = DailyRunner(session, Path(folder), lambda: stopped and runner.sleep.called)
                    runner.sleep = MagicMock()
                    original = view("selection", selected=True)
                    fresh = view("selection", selected=scenario != "changed", scale=2 if scenario == "resized" else 1)
                    if scenario == "stale":
                        fresh = DailyView(fresh.frame, fresh.blocks, captured_at=0)
                    with patch.object(runner, "read", return_value=fresh), \
                            patch("daily_tasks.random.uniform", return_value=.4) as pause:
                        if scenario == "valid":
                            runner.tap(original, DONATE_BUTTON, locate=donate_target)
                            x, y = session.click.call_args.args
                            bx, by, w, h = DONATE_BUTTON
                            self.assertTrue(bx < x < bx+w and by < y < by+h)
                            pause.assert_called_once_with(.3, 1.0)
                        else:
                            with self.assertRaises((QuizError, DailyStopped)):
                                runner.tap(original, DONATE_BUTTON, locate=donate_target)
                            session.click.assert_not_called()

    def test_draw_targets_require_six_backs_and_use_their_own_daily_count(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertFalse(draw_card(view("activity", scale=scale)).done)
                self.assertTrue(draw_card(view("activity", done=True, scale=scale)).done)
                ready = view("draw", scale=scale)
                for box in DRAW_CARDS:
                    self.assertEqual(draw_target(ready, box), box)
                changed = DailyView(np.zeros_like(ready.frame),
                                    [TextBlock(b.text, b.score, tuple(v * scale for v in b.box))
                                     for b in ready.blocks])
                with self.assertRaises(QuizError):
                    draw_target(changed, DRAW_CARDS[0])

    def test_draw_waits_eight_seconds_then_chooses_one_and_skips_completed(self):
        runner = MagicMock()
        welfare = DailyWelfare(runner)
        welfare.tap = MagicMock()
        pending = Card(NAME, 0, 1, "前往", (425, 309, 40, 20))
        done = Card(NAME, 1, 1, "", None)
        welfare.inspect = MagicMock(side_effect=[(view("activity"), pending), (view("activity", done=True), done)])
        runner.until.return_value = view("draw")
        runner.read.side_effect = [view("draw"), view("activity", done=True)]
        events = []
        runner.sleep.side_effect = lambda seconds: events.append(("sleep", seconds))
        welfare.tap.side_effect = lambda current, locate: events.append(("tap", locate))
        with patch("daily_welfare.random.choice", return_value=DRAW_CARDS[-1]) as choose:
            self.assertTrue(welfare.draw())
        choose.assert_called_once_with(DRAW_CARDS)
        self.assertEqual(events[1:3], [("sleep", 1), ("sleep", CARD_FLIP_WAIT_SECONDS)])
        self.assertEqual(CARD_FLIP_WAIT_SECONDS, 8)
        pick = welfare.tap.call_args_list[1].args[1]
        self.assertEqual(pick(view("draw")), DRAW_CARDS[-1])
        self.assertEqual(welfare.tap.call_count, 2)
        welfare.inspect.assert_called_once_with(draw_card)
        welfare.tap.reset_mock()
        welfare.inspect = MagicMock(return_value=(view("activity", done=True), done))
        self.assertFalse(welfare.draw())
        welfare.tap.assert_not_called()

    def test_stop_during_eight_second_wait_never_flips_a_card(self):
        runner = MagicMock()
        welfare = DailyWelfare(runner)
        welfare.tap = MagicMock()
        welfare.inspect = MagicMock(return_value=(view("activity"),
                                    Card(NAME, 0, 1, "前往", (425, 309, 40, 20))))
        runner.until.return_value = view("draw")
        runner.sleep.side_effect = [None, DailyStopped()]
        with self.assertRaises(DailyStopped), patch("daily_welfare.random.choice") as choose:
            welfare.draw()
        self.assertEqual([call.args[0] for call in runner.sleep.call_args_list], [1, 8])
        self.assertEqual(welfare.tap.call_count, 1)
        choose.assert_not_called()

    def test_draw_rechecks_the_grid_after_the_random_pause(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            runner.sleep = MagicMock()
            ready = view("draw")
            changed = DailyView(np.zeros_like(ready.frame), ready.blocks)
            with patch.object(runner, "read", return_value=changed):
                with self.assertRaises(QuizError):
                    runner.tap(ready, DRAW_CARDS[0], locate=lambda v: draw_target(v, DRAW_CARDS[0]))
            session.click.assert_not_called()

    def test_completed_interval_only_precedes_first_performed_visible_task(self):
        from test_welfare_visible import visible_view
        welfare = DailyWelfare(MagicMock())
        welfare.list_view = MagicMock(side_effect=lambda _view=None: visible_view(
            "街坊捐献", "每日抽卡", "坐骑福利", "家园灵修", "养育奖励"))
        for donated in (False, True):
            with patch.object(welfare, "donate", return_value=donated) as donate, \
                    patch.object(welfare, "draw", return_value=True) as draw, \
                    patch.object(welfare, "mount", return_value=False) as mount, \
                    patch.object(welfare, "home", return_value=False) as home, \
                    patch.object(welfare, "parenting", return_value=False) as parenting:
                self.assertTrue(welfare.run(completed_interval=(10, 180)))
            donate.assert_called_once_with(completed_interval=(10, 180))
            draw.assert_called_once_with(completed_interval=None if donated else (10, 180))
            mount.assert_called_once_with(completed_interval=None)
            home.assert_called_once_with(completed_interval=None)
            parenting.assert_called_once_with(completed_interval=None)

    def test_parenting_claims_left_gift_once_or_only_closes_when_already_claimed(self):
        from daily_welfare import parenting_claim_target, parenting_close_target
        for already_claimed in (False, True):
            with self.subTest(already_claimed=already_claimed):
                runner = MagicMock()
                welfare = DailyWelfare(runner)
                welfare.inspect = MagicMock(return_value=(view("activity"),
                                            Card(NAME, None, 1, "查看", (655, 230, 40, 20))))
                welfare.tap = MagicMock()
                runner.until.return_value = MagicMock()
                with patch("daily_welfare.parenting_claimed", return_value=already_claimed):
                    self.assertEqual(welfare.parenting(), not already_claimed)
                targets = [call.args[1] for call in welfare.tap.call_args_list]
                self.assertEqual(targets[1:], [*([] if already_claimed else [parenting_claim_target]),
                                              parenting_close_target])
                self.assertEqual(runner.until.call_count, 2 if already_claimed else 3)

    def test_home_starts_once_waits_five_seconds_and_only_closes_training(self):
        from daily_welfare import home_close_target, home_npc_target, home_start_target
        for was_training in (False, True):
            with self.subTest(was_training=was_training):
                runner = MagicMock()
                welfare = DailyWelfare(runner)
                welfare.inspect = MagicMock(return_value=(view("activity"),
                                            Card(NAME, None, 1, "前往", (425, 310, 40, 20))))
                welfare.tap = MagicMock()
                runner.until.return_value = MagicMock()
                with patch("daily_welfare.home_selected", return_value=True), \
                        patch("daily_welfare.home_training", side_effect=[was_training, True]):
                    self.assertEqual(welfare.home(), not was_training)
                targets = [call.args[1] for call in welfare.tap.call_args_list]
                self.assertEqual(targets[1:], [home_npc_target,
                                 *([] if was_training else [home_start_target]), home_close_target])
                waits = [1, 1, *([] if was_training else [5]), 1]
                self.assertEqual([call.args[0] for call in runner.sleep.call_args_list], waits)

    def test_welfare_only_and_mixed_selection_do_not_enter_broom_for_welfare(self):
        with tempfile.TemporaryDirectory() as folder:
            for selected in ([NAME], [NAME, "召唤兽比斗：单人"]):
                runner = DailyRunner(MagicMock(), Path(folder), lambda: False)
                with patch.object(runner, "start_view", return_value=DailyView(np.zeros((470, 834, 3)), [])), \
                        patch.object(runner, "save"), patch.object(runner, "save_metrics"), \
                        patch.object(DailyWelfare, "run", return_value=True) as run, \
                        patch.object(runner, "stable_list", return_value=(view("activity"),
                                     [Card("召唤兽比斗：单人", 3, 3, "", None)])) as stable:
                    result = runner.run(selected)
                self.assertEqual(set(result["completed"]), set(selected))
                run.assert_called_once()
                self.assertNotIn(NAME, runner.selected)
                self.assertEqual(stable.call_count, int(len(selected) > 1))


if __name__ == "__main__":
    unittest.main()
