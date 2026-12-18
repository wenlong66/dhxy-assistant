"""Count parsing stays inside the confirmed single-pet-battle card's count row."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from daily_tasks import DailyRunner, DailyView
from pet_battle import PetBattle, battle_card
from quiz_vision import TextBlock
from quiz_core import QuizError
from test_daily_tasks import Clock
from test_pet_battle import view


class PetBattleCountTests(unittest.TestCase):
    def test_real_omitted_label_reaches_two_frame_stability_and_leaves_one_round(self):
        fixture = json.loads((Path(__file__).parent / "fixtures/pet_battle_count_ocr.json").read_text(encoding="utf8"))
        for width, height in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            with self.subTest(size=(width, height)):
                blocks = [TextBlock(b["text"], b["score"], tuple(v * s for v, s in
                          zip(b["box"], (width / 834, height / 470) * 2))) for b in fixture["blocks"]]
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                clock, session = Clock(), Mock()
                with tempfile.TemporaryDirectory() as folder, \
                        patch("daily_tasks.time.monotonic", clock.monotonic), \
                        patch("daily_tasks.time.sleep", clock.sleep):
                    runner = DailyRunner(session, Path(folder), lambda: False)
                    with patch.object(runner, "read", side_effect=lambda: DailyView(frame, blocks)):
                        _, card = PetBattle(runner).stable_card(DailyView(frame, blocks))
                self.assertEqual(card.current, 2)
                self.assertEqual(card.total - card.current, 1)
                self.assertFalse(card.done)
                session.click.assert_not_called()

    def test_numeric_ratio_does_not_require_a_daily_count_label(self):
        for scale in (1, 2):
            for count in range(4):
                for label in ("", "次数：", "日次数：", "日次 "):
                    with self.subTest(scale=scale, count=count, label=label):
                        original = view("activity", count, scale)
                        blocks = [replace(b, text=f"{label}{count}/3")
                                  if b.text == f"日次数：{count}/3" else b for b in original.blocks]
                        raw = [replace(b, box=tuple(v * scale for v in b.box)) for b in blocks]
                        card = battle_card(DailyView(original.frame, raw))
                        self.assertEqual(card.current, count)
                        self.assertEqual(card.done, count == 3)

    def test_invalid_or_ambiguous_ratios_and_activity_are_rejected(self):
        original = view("activity")
        for text in ("4/3", "12/3", "02/3", "-1/3", "2/15", "2/30", "?/3", "2/3、1/3", "2/3、1/15", "活跃度：3/3"):
            with self.subTest(text=text), self.assertRaises(QuizError):
                blocks = [replace(b, text=text) if b.text == "日次数：0/3" else b for b in original.blocks]
                battle_card(DailyView(original.frame, blocks))

    def test_numbers_on_other_rows_or_cards_do_not_replace_missing_count(self):
        original = view("activity", 2)
        count = next(b for b in original.blocks if b.text == "日次数：2/3")
        for box in ((count.box[0], count.box[1] + 30, count.box[2], count.box[3]),
                    (count.box[0] - 233, count.box[1], count.box[2], count.box[3])):
            with self.subTest(box=box), self.assertRaises(QuizError):
                blocks = [replace(b, text="2/3", box=box) if b is count else b for b in original.blocks]
                battle_card(DailyView(original.frame, blocks))
