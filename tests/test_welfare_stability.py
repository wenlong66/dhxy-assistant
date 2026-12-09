"""Replay saved donation state; coordinate/count variants are controlled perturbations."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyView
from daily_welfare import DailyWelfare, donation_card
from local_vision import VisionOptions
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock
from test_welfare_navigation import navigation_view

FOLDER = Path(__file__).parent / "fixtures"
OCR = json.loads((FOLDER / "welfare_stability_ocr.json").read_text(encoding="utf-8"))


def view(*, current=0, jitter=0):
    with Image.open(FOLDER / "welfare_stability_frame.png") as image:
        frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    height, width = frame.shape[:2]
    blocks = []
    for block in OCR["blocks"]:
        text, box = block["text"], block["box"]
        if text in ("前往", "前注"):
            box = (box[0] + jitter*834/width, box[1], box[2], box[3])
        if text.startswith("日次数"):
            text = f"日次数：{current}/1"
        factors = (width/834, height/470)*2
        blocks = [*blocks, TextBlock(text, block["score"], tuple(v*f for v,f in zip(box,factors)))]
    return DailyView(frame, blocks)


class WelfareStabilityTests(unittest.TestCase):
    def test_one_pixel_button_ocr_jitter_keeps_state_and_returns_the_fresh_target(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            first, second = view(), view(jitter=1)
            old, fresh = donation_card(first), donation_card(second)
            self.assertEqual((old.current, old.action), (fresh.current, fresh.action))
            self.assertNotEqual(old.button, fresh.button)
            with patch.object(runner, "read", side_effect=[first, second]), patch.object(runner, "sleep"):
                returned_view, card = DailyWelfare(runner).inspect()
            self.assertIs(returned_view, second)
            self.assertEqual(card.button, fresh.button)
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_real_state_change_waits_for_two_matching_states_before_returning(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", side_effect=[view(current=0), view(current=1), view(current=1)]) as read, \
                    patch.object(runner, "sleep"):
                _, card = DailyWelfare(runner).inspect()
            self.assertTrue(card.done)
            self.assertEqual(read.call_count, 3)
            session.click.assert_not_called()

    def test_continuously_changing_state_times_out_without_clicking(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = Clock()
            counts = itertools.cycle((0, 1))
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False,
                                 vision_options=VisionOptions(poll_seconds=2))
            with patch("daily_tasks.time.monotonic", clock.monotonic), \
                    patch.object(runner, "sleep", side_effect=clock.sleep), \
                    patch.object(runner, "read", side_effect=lambda: view(current=next(counts))):
                with self.assertRaisesRegex(QuizError, "15秒.*未稳定"):
                    DailyWelfare(runner).inspect()
            self.assertEqual(clock.now, 15)
            session.click.assert_not_called()
            session.swipe.assert_not_called()

    def test_stop_during_stability_wait_never_reads_or_clicks_again(self):
        with tempfile.TemporaryDirectory() as folder:
            stopped = Event()
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), stopped.is_set)
            with patch("daily_tasks.time.sleep", side_effect=lambda seconds: stopped.set()), \
                    patch.object(runner, "read", side_effect=view) as read:
                with self.assertRaises(DailyStopped):
                    DailyWelfare(runner).inspect()
            self.assertEqual(read.call_count, 1)
            session.click.assert_not_called()

    def test_tab_change_during_stability_wait_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "sleep"), \
                    patch.object(runner, "read", side_effect=[view(), navigation_view()]):
                with self.assertRaises(QuizError):
                    DailyWelfare(runner).inspect()
            session.click.assert_not_called()
            session.swipe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
