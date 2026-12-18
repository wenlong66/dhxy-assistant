"""首领实录的七项奖励与无价三属性回放，不包含账号和聊天。"""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyView
from mingyuan_loot import choose, page_number, select_loot
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_mingyuan_loot import screen

FIXTURES = Path(__file__).parent / 'fixtures/mingyuan_boss'


def priceless(*, change=None):
    with Image.open(FIXTURES / 'priceless.png') as image:
        frame = np.asarray(image.convert('RGB'))[:, :, ::-1]
    rows = json.loads((FIXTURES / 'priceless.json').read_text(encoding='utf8'))
    blocks = [TextBlock((change or {}).get(b['text'], b['text']), b['score'],
                        tuple(a * s for a, s in zip(b['box'], (1600/834, 900/470)*2))) for b in rows]
    return DailyView(frame, blocks)


class BossLootTests(unittest.TestCase):
    def test_seven_reward_pages_and_priceless_third_attribute(self):
        view = priceless()
        self.assertEqual(page_number(view), 2)
        self.assertEqual(choose(view, 2)[2], 2)
        self.assertIn('伤害抵抗', choose(view, 2)[1][2][1])
        self.assertNotIn('忽视控制', choose(view, 2)[1][2][1])
        self.assertEqual(choose(screen(6, change={'选择战利品(6/6)': '选择战利品(7/7)'}), 7)[2], 0)

    def test_bad_totals_soul_page_or_negative_third_row_never_click(self):
        for text in ('选择战利品(8/7)', '选择战利品(2/8)', '选择战利品(0/7)'):
            self.assertIsNone(page_number(priceless(change={'选择战利品(2/7)': text})))
        with self.assertRaises(QuizError):
            choose(priceless(change={'选择战利品(2/7)': '选择战利品(1/7)'}), 1)
        cards = choose(priceless(change={'伤害抵抗': '负速度', '+20.0%': '-200'}), 2)[1]
        self.assertEqual(cards[0][1], ())
        self.assertEqual(cards[2][1], ())

    def test_changed_total_even_with_same_recipient_and_cards_cancels(self):
        original = priceless()
        current = priceless(change={'选择战利品(2/7)': '选择战利品(2/6)'})
        runner = DailyRunner(Mock(), FIXTURES, lambda: False)
        with patch.object(runner, 'sleep'), patch.object(runner, 'read', return_value=current), self.assertRaises(QuizError):
            select_loot(runner, original, 2)
        runner.session.click.assert_not_called()
