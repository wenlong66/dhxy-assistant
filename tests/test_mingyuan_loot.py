"""Real reward OCR, button art and offline click checks; no account or chat data."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyView
from mingyuan_loot import choose, select_loot
from quiz_core import QuizError
from quiz_vision import TextBlock

FIXTURES = Path(__file__).parent / "fixtures"
PAGES = json.loads((FIXTURES / "mingyuan_loot.json").read_text(encoding="utf-8"))


def screen(page, *, change=None, hide=False, stale=False):
    image = Image.new("RGB", (1600, 900))
    with Image.open(FIXTURES / "mingyuan_select.png") as button:
        for x in (294, 668, 1042):
            image.paste("white", (x, 320, x+202, 590))
            if not hide:
                image.paste(button, (x, 687))
    if page <= 5:
        with Image.open(FIXTURES / "mingyuan_stats.png") as stats:
            image.paste(stats.crop((0, (page-1)*74, 1040, page*74)), (267, 516))
    blocks = [TextBlock((change or {}).get(text, text), score,
                        tuple(a * s for a, s in zip(box, (1600/834, 900/470)*2)))
              for text, score, box in PAGES[page-1]]
    return DailyView(np.asarray(image)[:, :, ::-1], blocks, -11 if stale else None)


class LootTests(unittest.TestCase):
    def test_relic_by_beneficiary_and_pet_by_speed_not_attack(self):
        for page, expected in enumerate((2, 1, 1, 0, 1, 0, 0), 1):
            with self.subTest(page=page):
                self.assertEqual(choose(screen(page), min(page, 6))[2], expected)
        self.assertEqual(choose(screen(6, change={"660": "1260"}), 6)[2], 2)

    def test_ignore_grey_text_reject_negative_speed_and_prefer_resistance(self):
        for change in ({"速度": "负速度"}, {"+231": "-200"}):
            role, cards, index = choose(screen(1, change=change), 1)
            self.assertEqual((role, cards[1][1], cards[2][1], index), ("虎头怪", ("抗仙法",), (), 0))
        self.assertEqual(choose(screen(2, change={"忽视抗仙法": "负速度"}), 2)[2], 2)

    def test_confirmed_zero_is_not_missing_speed(self):
        self.assertEqual(choose(screen(7), 6)[1][1], ("小黑熊", 0))
        for speed in ("", "?", "8B0", "-1"):
            with self.assertRaises(QuizError):
                choose(screen(7, change={"0": speed}), 6)

    def test_recheck_prevents_changed_or_missing_input(self):
        for fresh in (screen(5), screen(7), screen(6, change={"880": "1540"}),
                      screen(6, hide=True), screen(6, stale=True), screen(6, change={"选择": "刷新"})):
            runner = DailyRunner(Mock(), FIXTURES, lambda: False)
            with patch.object(runner, "sleep"), patch.object(runner, "read", return_value=fresh), self.assertRaises(QuizError):
                select_loot(runner, screen(6), 6)
            runner.session.click.assert_not_called()

    def test_fresh_button_interior_and_interruptible_random_pause(self):
        runner = DailyRunner(Mock(), FIXTURES, lambda: False)
        with patch.object(runner, "sleep") as wait, patch.object(runner, "read", side_effect=lambda: screen(6)):
            for _ in range(6):
                select_loot(runner, screen(6), 6)
            delays = [c.args[0] for c in wait.call_args_list]
            self.assertTrue(all(.3 <= t <= 1 for t in delays))
            self.assertGreater(len(set(delays)), 1)
            points = [c.args for c in runner.session.click.call_args_list]
            self.assertEqual(len(points), 6)
            self.assertGreater(len(set(points)), 1)
            self.assertTrue(all(294 < x < 540 and 687 < y < 760 for x, y in points))
            wait.side_effect = DailyStopped
            with self.assertRaises(DailyStopped):
                select_loot(runner, screen(6), 6)
            self.assertEqual(runner.session.click.call_count, 6)
