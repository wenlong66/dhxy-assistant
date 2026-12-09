"""Replay real per-ROI OCR when donation rewards cover the selected daily tab."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import Card, DailyRunner, DailyStopped, DailyTimeout, LocalDailyView
from daily_welfare import (NAME, WELFARE_TITLES, DailyWelfare, daily_tab_selected,
                           donate_target, draw_card, first_item_target, plus_target)
from local_vision import RegionOCR, VisionMetrics, VisionOptions
from quiz_vision import TextBlock
from test_daily_welfare import view as popup_view
from test_welfare_navigation import navigation_view

FOLDER = Path(__file__).parent / "fixtures"
OCR = json.loads((FOLDER / "welfare_return_toast_ocr.json").read_text(encoding="utf-8"))


def returned_view(*, with_welfare=True):
    class Session:
        def ocr(self, frame, roi):
            records = [call for call in OCR["ocr_calls"] if tuple(call["roi"]) == tuple(roi)]
            if len(records) != 1:
                raise AssertionError(f"Unexpected replay OCR region: {roi}")
            return [TextBlock(b["text"], b["score"], tuple(b["box"])) for b in records[0]["blocks"]
                    if with_welfare or b["text"] not in WELFARE_TITLES]
    with Image.open(FOLDER / "welfare_return_toast.png") as image:
        frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    reader = RegionOCR(Session(), VisionOptions(cache_seconds=0), VisionMetrics())
    return LocalDailyView(frame, reader, time.monotonic())


class WelfareReturnTests(unittest.TestCase):
    def test_reward_toast_does_not_renavigate_an_already_confirmed_welfare_list(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            current = returned_view()
            self.assertFalse(daily_tab_selected(current))
            self.assertIs(DailyWelfare(runner).open_activity(current), current)
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_returned_list_still_passes_card_stability_while_tab_text_is_covered(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            current = returned_view()
            card = draw_card(current)
            with patch.object(runner, "sleep"), patch.object(runner, "read", side_effect=returned_view):
                _, fresh = DailyWelfare(runner).stable_card(current, draw_card, card)
            self.assertEqual((fresh.current, fresh.action), (0, "前往"))
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_unreadable_tab_without_confirmed_welfare_waits_instead_of_clicking(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            clear = navigation_view("daily", size=(1600, 900))
            with patch.object(runner, "until", return_value=clear) as wait:
                result = DailyWelfare(runner).open_activity(returned_view(with_welfare=False))
            self.assertIs(result, clear)
            wait.assert_called_once()
            ready = wait.call_args.args[0]
            self.assertFalse(ready(returned_view(with_welfare=False)))
            self.assertTrue(ready(clear))
            session.click.assert_not_called()

    def test_unconfirmed_navigation_timeout_never_attempts_a_tab_click(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "until", side_effect=DailyTimeout("导航仍被遮挡")):
                with self.assertRaises(DailyTimeout):
                    DailyWelfare(runner).open_activity(returned_view(with_welfare=False))
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_wait_for_navigation_can_stop_without_any_input(self):
        with tempfile.TemporaryDirectory() as folder:
            stopped = Event()
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), stopped.is_set)
            with patch.object(runner, "read", side_effect=lambda: returned_view(with_welfare=False)), \
                    patch("daily_tasks.time.sleep", side_effect=lambda seconds: stopped.set()):
                with self.assertRaises(DailyStopped):
                    DailyWelfare(runner).open_activity(returned_view(with_welfare=False))
            session.click.assert_not_called()

    def test_missing_auto_return_pauses_without_close_or_repeat_donation(self):
        runner = MagicMock()
        welfare = DailyWelfare(runner)
        welfare.tap = MagicMock()
        welfare.inspect = MagicMock(return_value=(None, Card(NAME, 0, 1, "前往", (655, 230, 40, 20))))
        runner.until.side_effect = [popup_view("overview"), popup_view("selection"),
                                   popup_view("selection", selected=True), DailyTimeout("未自动返回")]
        with self.assertRaises(DailyTimeout):
            welfare.donate()
        self.assertEqual(welfare.tap.call_count, 4)
        self.assertIs(welfare.tap.call_args.args[1], donate_target)
        self.assertEqual(welfare.inspect.call_count, 1)
        self.assertEqual(runner.until.call_args.args[-1], 15)
        runner.open_list.assert_not_called()

    def test_donation_waits_for_auto_return_without_closing_or_reopening(self):
        runner = MagicMock()
        welfare = DailyWelfare(runner)
        welfare.tap = MagicMock()
        pending = Card(NAME, 0, 1, "前往", (655, 230, 40, 20))
        returned = returned_view()
        welfare.inspect = MagicMock(return_value=(None, pending))
        before_return = popup_view("overview")
        pages = iter([before_return, popup_view("selection"), popup_view("selection", selected=True)])
        def wait(predicate, message, timeout):
            if runner.until.call_count <= 3:
                return next(pages)
            self.assertFalse(predicate(before_return))
            self.assertTrue(predicate(returned))
            return returned
        runner.until.side_effect = wait
        with patch.object(welfare, "list_view", side_effect=[popup_view("activity"), returned, returned, returned, returned]), \
                patch.object(welfare, "draw", return_value=False) as draw, \
                patch.object(welfare, "mount", return_value=False) as mount, \
                patch.object(welfare, "home", return_value=False) as home, \
                patch.object(welfare, "parenting") as parenting:
            self.assertTrue(welfare.run())
        draw.assert_called_once_with(completed_interval=None)
        mount.assert_called_once_with(completed_interval=None)
        home.assert_called_once_with(completed_interval=None)
        parenting.assert_not_called()
        self.assertEqual(runner.until.call_count, 4)
        targets = [call.args[1] for call in welfare.tap.call_args_list]
        self.assertEqual(targets[1:], [plus_target, first_item_target, donate_target])
        self.assertEqual(welfare.inspect.call_count, 1)
        runner.open_list.assert_not_called()


if __name__ == "__main__":
    unittest.main()
