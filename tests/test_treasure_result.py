"""Sanitized treasure-result crop and OCR replay; never send device input."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyView, WAIT_SECONDS
from local_vision import VisionOptions
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock, assert_clicks_in_boxes, view


CONFIRM = (355, 370, 125, 35)
SUMMARY = "本次挖宝使用了 23 张藏宝图，寻得宝物如下"


def result_view(scale=1, *, summary=SUMMARY, confirm=("确", "定"), score=.970092):
    crop = np.asarray(Image.open(Path(__file__).parent / "fixtures/treasure_result.png").convert("RGB"))[:, :, ::-1]
    frame = np.pad(crop, ((130, 56), (200, 190), (0, 0)))
    frame = np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)
    blocks = [TextBlock(summary, score, (257, 171, 302, 18)),
              *[TextBlock(text, .99, box) for text, box in zip(confirm, ((383, 370, 26, 23), (420, 375, 20, 15)))]]
    return DailyView(frame, [TextBlock(b.text, b.score, tuple(v * scale for v in b.box)) for b in blocks])


def assert_confirm_click(case, point, scale=1):
    x, y = point
    normalized = (x * 834 / (830 * scale), y * 470 / (466 * scale))
    assert_clicks_in_boxes(case, [normalized], CONFIRM)


class TreasureResultTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = Clock()
        self.session = SimpleNamespace(click=MagicMock())
        self.runner = DailyRunner(self.session, Path(folder.name), lambda: False,
                                  vision_options=VisionOptions(mode="full"))
        for timer in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                      patch("daily_tasks.time.sleep", self.clock.sleep)):
            timer.start()
            self.addCleanup(timer.stop)
        self.runner.save = MagicMock()
        self.runner.save_metrics = MagicMock()

    def test_result_recognition_uses_summary_not_treasure_count_or_reward_icons(self):
        for scale in (1, 2):
            for count in (1, 23, 200):
                with self.subTest(scale=scale, count=count):
                    self.assertTrue(result_view(scale, summary=SUMMARY.replace("23", str(count))).dig_result_popup)
        self.assertFalse(result_view(summary="是否使用藏宝图开始挖宝？").dig_result_popup)
        self.assertFalse(result_view(score=.2).dig_result_popup)
        self.assertFalse(view("dig_popup").dig_result_popup)

    def test_optional_result_is_acknowledged_once_and_daily_task_completes(self):
        for present in (False, True):
            with self.subTest(present=present):
                self.session.click.reset_mock()
                frames = ([result_view(), result_view(), result_view()] if present else []) + [view("finished"), view("finished"), view("finished")]
                with patch.object(self.runner, "read", side_effect=frames):
                    result = self.runner.run(["宝图任务"])
                self.assertEqual(result["reason"], "completed")
                if present:
                    assert_confirm_click(self, self.session.click.call_args.args)
                else:
                    self.session.click.assert_not_called()

    def test_result_after_automatic_digging_ends_task_wait_early(self):
        frames = iter([result_view, result_view, result_view,
                       lambda: view("finished"), lambda: view("finished")])
        with patch.object(self.runner, "read", side_effect=lambda **kwargs: next(frames)()):
            self.runner.wait_task("宝图任务")
        self.assertLess(self.clock.now, WAIT_SECONDS["宝图任务"])
        assert_confirm_click(self, self.session.click.call_args.args)

    def test_result_appearing_during_list_stability_check_is_dismissed(self):
        frames = [view("finished"), result_view(), result_view(), result_view(),
                  view("finished"), view("finished")]
        with patch.object(self.runner, "read", side_effect=frames):
            _, cards = self.runner.stable_list()
        self.assertTrue(next(card for card in cards if card.name == "宝图任务").done)
        assert_confirm_click(self, self.session.click.call_args.args)

    def test_confirmation_has_random_pause_fresh_recheck_and_interior_points(self):
        points = set()
        for scale in (1, 2):
            for delay in (.3, .6, 1.):
                self.session.click.reset_mock()
                initial, fresh, closed = result_view(scale), result_view(scale), view("finished", scale)
                started = self.clock.now
                def read():
                    self.assertGreaterEqual(self.clock.now - started + .001, delay)
                    return fresh if not self.session.click.called else closed
                with patch.object(self.runner, "read", side_effect=read), \
                        patch("daily_tasks.random.uniform", return_value=delay) as pause:
                    self.assertIs(self.runner.dismiss_dig_result(initial), closed)
                pause.assert_called_once_with(.3, 1.)
                self.assertAlmostEqual(self.clock.now - started, delay + 1, delta=.01)
                point = self.session.click.call_args.args
                assert_confirm_click(self, point, scale)
                points.add(point)
        self.assertGreater(len(points), 1)

    def test_stop_during_pause_and_stale_images_never_click(self):
        initial = result_view()
        self.runner.should_stop = lambda: self.clock.now >= .1
        with patch.object(self.runner, "read") as read, self.assertRaises(DailyStopped):
            self.runner.dismiss_dig_result(initial)
        read.assert_not_called()
        self.session.click.assert_not_called()
        self.runner.should_stop = lambda: False
        stale = result_view()
        stale.captured_at = self.clock.now - 11
        with self.assertRaises(QuizError):
            self.runner.dismiss_dig_result(stale)
        self.session.click.assert_not_called()

    def test_disappeared_popup_is_not_clicked_after_pause(self):
        initial = result_view()
        closed = DailyView(np.zeros_like(initial.frame), [])
        with patch.object(self.runner, "read", return_value=closed):
            self.assertIs(self.runner.dismiss_dig_result(initial), closed)
        self.session.click.assert_not_called()

    def test_changed_or_unconfirmed_button_and_resized_frame_never_click(self):
        for current in (result_view(confirm=("取消",)), result_view(confirm=("确定", "确定")), result_view(2)):
            with self.subTest(size=current.frame.shape), patch.object(self.runner, "read", return_value=current), \
                    self.assertRaises(QuizError):
                self.runner.dismiss_dig_result(result_view())
            self.session.click.assert_not_called()

    def test_result_that_stays_open_is_not_clicked_repeatedly(self):
        with patch.object(self.runner, "read", side_effect=lambda: result_view()), \
                self.assertRaisesRegex(QuizError, "未重复点击"):
            self.runner.dismiss_dig_result(result_view())
        self.session.click.assert_called_once()


if __name__ == "__main__":
    unittest.main()
