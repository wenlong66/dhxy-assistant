"""Real checkmark pixels, supplied crop; OCR boxes below are explicit test geometry."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyView
from daily_welfare import (NAME, donation_card, draw_card, home_card,
                           mount_card, parenting_card)
from quiz_core import QuizError
from quiz_vision import TextBlock

FIXTURE = Path(__file__).parent / "fixtures/welfare_done_cards.png"
READERS = (donation_card, draw_card, mount_card, home_card, parenting_card)
TITLES = ("街坊捐献", "每日抽卡", "坐骑福利", "家园灵修", "养育奖励")


def completed_view(title="坐骑福利", *, column=0, scale=1, marked=True):
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    left = 250 if column == 0 else 483
    with Image.open(FIXTURE) as image:
        crop = image.convert("RGB").crop((4 + 233 * column, 3, 233 + 233 * column, 80))
        pixels = np.asarray(crop)[:, :, ::-1]
    frame[190:267, left:left+229] = pixels
    if not marked:
        frame[220:267, left+175:left+229] = (205, 220, 235)
    labels = [("本日经验", (130, 65, 80, 20)), ("日常", (720, 100, 30, 35)),
              (NAME, (260, 115, 70, 20)), (title, (left+14, 196, 95, 18))]
    blocks = [TextBlock(text, .99, tuple(v * scale for v in box)) for text, box in labels]
    return DailyView(np.repeat(np.repeat(frame, scale, 0), scale, 1), blocks)


def all_done_view(*, missing=None):
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    frame[58:101, 250:360] = (170, 190, 40)
    labels = [("本日经验", (130, 65, 80, 20)), ("日常", (720, 100, 30, 35)),
              ("日常", (295, 71, 30, 18)), (NAME, (260, 105, 70, 20))]
    with Image.open(FIXTURE) as image:
        for index, title in enumerate(TITLES):
            column = index % 2
            left, top = (250 if column == 0 else 483), 113 + 77 * (index // 2)
            crop = image.convert("RGB").crop((4 + 233 * column, 3, 233 + 233 * column, 80))
            frame[top:top+77, left:left+229] = np.asarray(crop)[:, :, ::-1]
            if title == missing:
                frame[top+30:top+77, left+175:left+229] = (205, 220, 235)
            labels = [*labels, (title, (left+14, top+6, 95, 18))]
    return DailyView(frame, [TextBlock(text, .99, box) for text, box in labels])


class WelfareCompletionTests(unittest.TestCase):
    def test_real_gold_checkmarks_complete_every_supported_task_without_a_counter(self):
        for scale in (1, 2):
            for column in (0, 1):
                for title, read_card in zip(TITLES, READERS):
                    with self.subTest(scale=scale, column=column, title=title):
                        self.assertTrue(read_card(completed_view(title, column=column, scale=scale)).done)

    def test_missing_button_without_checkmark_is_not_completion(self):
        for title, read_card in zip(TITLES, READERS):
            with self.subTest(title=title):
                with self.assertRaises(QuizError):
                    read_card(completed_view(title, marked=False))

    def test_five_completed_cards_finish_without_any_device_input(self):
        with tempfile.TemporaryDirectory() as folder:
            session = MagicMock()
            runner = DailyRunner(session, Path(folder), lambda: False)
            with patch.object(runner, "read", side_effect=all_done_view), \
                    patch.object(runner, "sleep"), patch.object(runner, "save"), \
                    patch.object(runner, "save_metrics"):
                result = runner.run([NAME])
            self.assertEqual(result, {"reason": "completed", "completed": [NAME], "pending": []})
            session.click.assert_not_called()
            session.swipe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
