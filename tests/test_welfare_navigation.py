"""Replay the actual weekly-tab startup failure without connecting to a device."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyTimeout, DailyView
from daily_welfare import DailyWelfare, daily_tab_selected
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_welfare_completion import all_done_view

FOLDER = Path(__file__).parent / "fixtures"


def navigation_view(page="weekly", size=None):
    record = json.loads((FOLDER / f"welfare_{page}_ocr.json").read_text(encoding="utf-8"))
    with Image.open(FOLDER / f"welfare_{page}_tab.png") as image:
        rgb = image.convert("RGB")
        if size is not None:
            rgb = rgb.resize(size, Image.Resampling.NEAREST)
        frame = np.asarray(rgb)[:, :, ::-1].copy()
    height, width = frame.shape[:2]
    ref_width, ref_height = record["reference_size"]
    factors = (width/ref_width, height/ref_height)*2
    blocks = [TextBlock(b["text"], b["score"], tuple(v * factor for v, factor in zip(b["box"], factors)))
              for b in record["blocks"]]
    return DailyView(frame, blocks)


def daily_view():
    return all_done_view()


class WelfareNavigationTests(unittest.TestCase):
    def test_real_daily_and_weekly_tabs_are_distinguished(self):
        self.assertTrue(daily_tab_selected(navigation_view("daily")))
        self.assertFalse(daily_tab_selected(navigation_view("weekly")))

    def test_page_changed_during_pause_does_not_send_tab_input(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", side_effect=[navigation_view(), navigation_view("daily", size=(1600, 900))]), \
                    patch.object(runner, "sleep"):
                with self.assertRaisesRegex(QuizError, "页签.*变化"):
                    DailyWelfare(runner).inspect()
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_captured_weekly_page_switches_top_daily_tab_before_finding_welfare(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", side_effect=[navigation_view(), navigation_view(), daily_view(), daily_view()]), \
                    patch.object(runner, "sleep"):
                _, card = DailyWelfare(runner).inspect()
            self.assertTrue(card.done)
            session.click.assert_called_once()
            x, y = session.click.call_args.args
            self.assertTrue(250*1600/834 < x < 360*1600/834)
            self.assertTrue(58*900/470 < y < 101*900/470)
            session.swipe.assert_not_called()

    def test_already_selected_daily_page_does_not_click_top_tab_again(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", side_effect=daily_view), patch.object(runner, "sleep"):
                self.assertTrue(DailyWelfare(runner).inspect()[1].done)
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_stop_during_tab_click_pause_does_not_send_input(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            stopped = Event()
            runner = DailyRunner(session, Path(folder), stopped.is_set)
            with patch.object(runner, "read", side_effect=navigation_view), \
                    patch.object(runner, "sleep", side_effect=lambda seconds: stopped.set()):
                with self.assertRaises(DailyStopped):
                    DailyWelfare(runner).inspect()
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_failed_tab_switch_times_out_without_repeated_clicks(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", side_effect=navigation_view), patch.object(runner, "sleep"), \
                    patch.object(runner, "until", side_effect=DailyTimeout("日常页签未切换")):
                with self.assertRaises(DailyTimeout):
                    DailyWelfare(runner).inspect()
            session.click.assert_called_once()
            session.swipe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
