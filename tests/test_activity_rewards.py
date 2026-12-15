"""Replay the 30-point activity bar before and after claiming the 25-point reward."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import Card, DailyRunner, DailyTimeout, DailyView
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock

FIXTURES = Path(__file__).parent / 'fixtures'
OCR = json.loads((FIXTURES / 'activity_rewards_ocr.json').read_text(encoding='utf-8'))


def image(state):
    with Image.open(FIXTURES / f'activity_rewards_{state}.png') as pic:
        return pic.convert('RGB')


READY, CLAIMED = image('ready'), image('claimed')


def view(pic=READY, *, size=(1600, 900), score=30, omit='', captured_at=None):
    scale = (size[0] / 834, size[1] / 470) * 2
    blocks = [TextBlock(str(score) if b['text'] == '30' else b['text'], b['score'],
                        tuple(a * s for a, s in zip(b['box'], scale))) for b in OCR if b['text'] != omit]
    return DailyView(np.asarray(pic.resize(size))[:, :, ::-1], blocks, captured_at)


class ActivityRewardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clock = Clock()
        for fn in ('monotonic', 'sleep'):
            timer = patch('daily_tasks.time.' + fn, getattr(self.clock, fn))
            timer.start()
            self.addCleanup(timer.stop)
        self.stop = Event()
        self.session = Mock()
        self.runner = DailyRunner(self.session, Path(tmp.name), self.stop.is_set)
        self.receipt = self.runner.folder / 'activity_rewards.log'

    def test_real_bar_only_claims_25_then_restarting_skips_it(self):
        def read():
            return view(CLAIMED if self.session.click.called else READY)

        with patch.object(self.runner, 'read', side_effect=read), patch.object(self.runner, 'open_list') as broom:
            for _ in range(2):
                result = self.runner.run(['活跃度奖励'])
                self.assertEqual(result, {'reason': 'completed', 'completed': ['活跃度奖励'], 'pending': []})
        broom.assert_not_called()
        self.session.click.assert_called_once()
        self.session.swipe.assert_not_called()
        self.assertEqual(self.receipt.read_text(encoding='utf-8').count('25档已领取'), 1)

    def test_real_crops_scale_and_randomize_only_inside_first_icon(self):
        points, delays = set(), set()
        for size in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            for _ in range(3):
                self.session.click.reset_mock()
                def read():
                    return view(CLAIMED if self.session.click.called else READY, size=size)
                with patch.object(self.runner, 'read', side_effect=read), patch.object(self.runner, 'sleep') as sleep:
                    self.runner.run(['活跃度奖励'])
                self.session.click.assert_called_once()
                x, y = self.session.click.call_args.args
                self.assertTrue(580 < x * 1600 / size[0] < 662 and 695 < y * 900 / size[1] < 754)
                pause = sleep.call_args_list[-1].args[0]
                self.assertTrue(.3 <= pause <= 1)
                points.add((round(x * 834 / size[0]), round(y * 470 / size[1])))
                delays.add(pause)
        self.assertGreater(len(points), 1)
        self.assertGreater(len(delays), 1)

    def test_stop_or_change_during_input_pause_never_clicks(self):
        for case in ('stop', 'stale', 'page', 'size', 'claimed', 'score', 'tick'):
            with self.subTest(case=case):
                paused = Event()
                def wait(delay):
                    if delay >= .3:
                        paused.set()
                        if case == 'stop':
                            self.stop.set()
                def read():
                    if not paused.is_set():
                        return view()
                    return view(CLAIMED if case == 'claimed' else READY,
                                omit={'page': '日常', 'tick': '25]'}.get(case, ''),
                                score=31 if case == 'score' else 30,
                                size=(834, 470) if case == 'size' else (1600, 900),
                                captured_at=-11 if case == 'stale' else None)
                with patch.object(self.runner, 'read', side_effect=read), patch.object(self.runner, 'sleep', side_effect=wait):
                    if case == 'stop':
                        self.assertEqual(self.runner.run(['活跃度奖励'])['reason'], 'stopped')
                        self.stop.clear()
                    else:
                        with self.assertRaises(QuizError):
                            self.runner.run(['活跃度奖励'])
                self.session.click.assert_not_called()

    def test_glow_disappearing_without_check_never_confirms_or_retries(self):
        # Simulate the short transition between the glow and the check, then hold it there.
        pixels = np.asarray(CLAIMED)
        y, x = np.ogrid[:900, :1600]
        missing = Image.fromarray(np.where(((x < 612) & (y > 701) & (y < 724))[:, :, None], 0, pixels))
        with patch.object(self.runner, 'read', side_effect=lambda: view(missing if self.session.click.called else READY)):
            with self.assertRaisesRegex(DailyTimeout, '25档'):
                self.runner.run(['活跃度奖励'])
        self.session.click.assert_called_once()
        self.assertNotIn('已领取', self.receipt.read_text(encoding='utf-8'))

    def test_only_one_highlight_or_score_below_threshold_is_not_enough(self):
        y, x = np.ogrid[:900, :1600]
        masked = Image.fromarray(np.where(((x < 605) & (y > 680) & (y < 703))[:, :, None], 0, np.asarray(READY)))
        for current in (view(masked), view(score=24), view(omit='30'), view(omit='活跃度')):
            with patch.object(self.runner, 'read', return_value=current), self.assertRaises(QuizError):
                self.runner.run(['活跃度奖励'])
        self.session.click.assert_not_called()

    def test_synthetic_second_tier_requires_new_confirmations_in_order(self):
        # Only the first tier was actually available on the device. Move its markers for this simulation.
        y, x = np.ogrid[:900, :1600]
        second = ((x >= 692) & (x < 802) & (y >= 686) & (y < 825))[:, :, None]
        def read():
            first_icon = CLAIMED if self.session.click.called else READY
            second_icon = CLAIMED if self.session.click.call_count >= 2 else READY
            pic = Image.fromarray(np.where(second, np.roll(np.asarray(second_icon), 126, axis=1), np.asarray(first_icon)))
            return view(pic, score=55)
        with patch.object(self.runner, 'read', side_effect=read):
            self.runner.run(['活跃度奖励'])
        self.assertEqual(self.session.click.call_count, 2)
        first, last = self.session.click.call_args_list
        self.assertTrue(580 < first.args[0] < 662 and 706 < last.args[0] < 788)

    def test_normal_task_interval_only_applies_before_an_actual_claim(self):
        start = Card('师门任务', 0, 20, '前往', (410, 100, 30, 15))
        done = Card('师门任务', 20, 20, '', None)
        for ready in (False, True):
            self.session.click.reset_mock()
            def read():
                return view(READY if ready and not self.session.click.called else CLAIMED)
            with patch.object(self.runner, 'read', side_effect=read), \
                    patch.object(self.runner, 'stable_list', side_effect=[(view(), [start]), (view(), [done])]), \
                    patch.object(self.runner, 'pickup', return_value=False), patch.object(self.runner, 'wait_task') as wait, \
                    patch.object(self.runner, 'sleep', wraps=self.clock.sleep) as sleep:
                result = self.runner.run(['师门任务', '活跃度奖励'])
            self.assertEqual(result['completed'], ['师门任务', '活跃度奖励'])
            wait.assert_called_once_with('师门任务')
            intervals = [c.args[0] for c in sleep.call_args_list if 10 <= c.args[0] <= 120]
            self.assertEqual(len(intervals), int(ready))
            self.assertEqual(self.session.click.call_count, int(ready))

    def test_optional_cleanup_does_not_hide_pending_arena(self):
        card = Card('卓越竞技场', None, 3, '仅金扫帚', None)
        with patch.object(self.runner, 'read', side_effect=lambda: view(CLAIMED)), \
                patch.object(self.runner, 'stable_list', return_value=(view(), [card])) as listing:
            result = self.runner.run(['活跃度奖励', '卓越竞技场'])
        listing.assert_called_once()
        self.assertEqual(result, {'reason': 'needs_attention', 'completed': ['活跃度奖励'], 'pending': ['卓越竞技场']})
        self.session.click.assert_not_called()
