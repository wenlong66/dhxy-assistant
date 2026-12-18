"""Real victory calibration, one screen tap, and verified return to the arena flow."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyStopped, DailyTimeout, DailyView
from quiz_core import QuizError
from quiz_vision import TextBlock
from wuyao_tasks import RESULT_TARGET, VICTORY_TITLE, WuyaoRunner, result_target, result_visible, template
from wuyao_navigation import prepare_priority
from test_daily_tasks import Clock
from test_pet_battle import view as pet_view
from test_wuyao_tasks import Session, view

FIXTURES = Path(__file__).parent / "fixtures"
OCR = json.loads((FIXTURES / "wuyao_result_ocr.json").read_text(encoding="utf-8"))


def real_result(size=(1600, 900)):
    with Image.open(FIXTURES / "wuyao_result_1600.png") as source:
        frame = np.asarray(source.convert("RGB").resize(size, Image.Resampling.BILINEAR))[:, :, ::-1].copy()
    factors = (size[0] / 1600, size[1] / 900, size[0] / 1600, size[1] / 900)
    blocks = [TextBlock(b["text"], b["score"], tuple(value * factor for value, factor in zip(b["box"], factors)))
              for b in OCR["blocks"]]
    return DailyView(frame, blocks)


class WuyaoResultTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = Clock()
        for name in ("monotonic", "sleep"):
            timer = patch("daily_tasks.time." + name, getattr(self.clock, name))
            timer.start()
            self.addCleanup(timer.stop)
        self.session = Mock()
        self.runner = WuyaoRunner(self.session, Path(folder.name), lambda: False)

    def test_real_victory_page_recognized_at_four_sizes(self):
        for size in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            with self.subTest(size=size):
                current = real_result(size)
                self.assertTrue(result_visible(current))
                self.assertEqual(result_target(current), RESULT_TARGET)

    def test_template_shape_matches_its_reference_region(self):
        self.assertEqual(template("victory").shape[:2], (VICTORY_TITLE[3], VICTORY_TITLE[2]))

    def test_reward_text_without_victory_or_victory_without_reward_never_authorizes_tap(self):
        current = real_result()
        for frame, blocks in ((np.zeros_like(current.frame), current.blocks), (current.frame, [])):
            with self.subTest(has_blocks=bool(blocks)):
                altered = DailyView(frame, blocks)
                self.assertFalse(result_visible(altered))
                with self.assertRaises(QuizError):
                    result_target(altered)
        self.session.click.assert_not_called()

    def test_one_random_tap_rechecks_result_and_stays_within_safe_area(self):
        points, delays = [], []
        self.session.click.side_effect = lambda *p: points.append(p)
        for _ in range(16):
            current = real_result()
            with patch.object(self.runner, "read", side_effect=real_result), \
                    patch.object(self.runner, "sleep", side_effect=delays.append):
                self.runner.tap_target(current, result_target)
        self.assertEqual(len(points), 16)
        self.assertGreater(len(set(points)), 1)
        self.assertTrue(all(.3 <= d <= 1 for d in delays))
        self.assertGreater(len(set(delays)), 1)
        bx, by, w, h = RESULT_TARGET
        self.assertTrue(all(bx * 1600 / 834 < x < (bx+w) * 1600 / 834
                            and by * 900 / 470 < y < (by+h) * 900 / 470 for x, y in points))

    def test_stop_stale_page_or_size_change_never_taps_old_result(self):
        for fault in ("stop", "stale", "page", "size"):
            session = Mock()
            runner = WuyaoRunner(session, self.runner.folder.parent, lambda: False)
            current = real_result()
            if fault == "stale":
                current.captured_at = self.clock.now - 11
            def sleep(_):
                if fault == "stop":
                    runner.should_stop = lambda: True
            with self.subTest(fault=fault), patch.object(runner, "sleep", side_effect=sleep), \
                    patch.object(runner, "read", side_effect=lambda: real_result((834, 470)) if fault == "size" else view("unknown")):
                with self.assertRaises((QuizError, DailyStopped)):
                    runner.tap_target(current, result_target)
            session.click.assert_not_called()

    def test_result_tap_waits_one_second_before_new_return_frame_then_continues(self):
        reward = real_result((834, 470))
        frames, clicks = [], []
        self.session.click.side_effect = lambda *_: clicks.append(self.clock.now)
        lobby = view("lobby", count=0)
        def read():
            frames.append(self.clock.now)
            return real_result((834, 470)) if not clicks else lobby
        with patch.object(self.runner, "read", side_effect=read), \
                patch.object(self.runner, "wait_battle_controls", return_value=reward):
            returned = self.runner.finish_round(view("combat"), expected=1)
        self.assertIs(returned, lobby)
        self.session.click.assert_called_once()
        self.assertAlmostEqual(frames[-1] - clicks[0], 1, delta=.002)

    def test_persistent_result_with_background_daily_tabs_never_counts_as_return_and_retries_only_once(self):
        def reward_with_background():
            current = real_result((834, 470))
            blocks = [*current.blocks, TextBlock("日常", .99, (704, 85, 25, 14)),
                      TextBlock("活动", .99, (778, 85, 25, 14))]
            return DailyView(current.frame, blocks)
        with patch.object(self.runner, "read", side_effect=reward_with_background), \
                patch.object(self.runner, "wait_battle_controls", return_value=reward_with_background()), \
                patch.object(self.runner, "enter") as enter:
            with self.assertRaisesRegex(DailyTimeout, "结算后"):
                self.runner.finish_round(view("combat"), expected=2)
        self.assertEqual(self.session.click.call_count, 2)
        enter.assert_not_called()

    def test_starting_on_victory_closes_once_before_reading_actual_remaining_rounds(self):
        for remaining in (0, 1, 2):
            with self.subTest(remaining=remaining):
                session = Session(self.clock, count=remaining + 1, skill=False)
                session.scene = "result"
                runner = WuyaoRunner(session, self.runner.folder.parent, lambda: False)
                result = runner.run()
                self.assertEqual(result["reason"], "completed")
                self.assertEqual(result["completed"], remaining)
                self.assertEqual(session.clicks[0][0], "result")
                self.assertEqual(sum(c[0] == "result" for c in session.clicks), remaining + 1)
                self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), remaining)
                self.assertFalse(any(c[0] in ("world", "npc") for c in session.clicks))
                clicked = session.clicks[0][1]
                captured = next(t for _, t in session.captures if t > clicked)
                self.assertAlmostEqual(captured - clicked, 1, delta=.002)

    def test_starting_on_persistent_victory_never_clicks_background_tracker_and_retries_only_once(self):
        def reward_with_background():
            current = real_result((834, 470))
            return DailyView(current.frame, [*current.blocks, *view("world").blocks])
        with patch.object(self.runner, "read", side_effect=reward_with_background), \
                patch.object(self.runner, "enter") as enter:
            with self.assertRaisesRegex(DailyTimeout, "结算后"):
                self.runner.run()
        self.assertEqual(self.session.click.call_count, 2)
        enter.assert_not_called()

    def test_stop_during_starting_result_close_wait_never_captures_or_clicks_again(self):
        session = Session(self.clock, count=3, skill=False)
        session.scene = "result"
        runner = WuyaoRunner(session, self.runner.folder.parent, lambda: session.scene != "result")
        self.assertEqual(runner.run()["reason"], "stopped")
        self.assertEqual([c[0] for c in session.clicks], ["result"])
        self.assertTrue(all(t <= session.clicks[0][1] for _, t in session.captures))

    def test_first_close_not_effective_retries_once_with_one_second_checks(self):
        clicks, captures = [], []
        self.session.click.side_effect = lambda *_: clicks.append(self.clock.now)
        def read():
            captures.append((self.clock.now, len(clicks)))
            return real_result((834, 470)) if len(clicks) < 2 else view("lobby", count=0)
        with patch.object(self.runner, "read", side_effect=read), \
                patch.object(self.runner, "wait_battle_controls", return_value=real_result((834, 470))):
            returned = self.runner.finish_round(view("combat"), expected=1)
        self.assertEqual(returned.text((485, 350, 72, 48)), "剩余0次")
        self.assertEqual(len(clicks), 2)
        for index, clicked in enumerate(clicks, 1):
            checked = next(t for t, count in captures if count == index and t > clicked)
            self.assertAlmostEqual(checked - clicked, 1, delta=.002)
        self.assertGreaterEqual(clicks[1] - clicks[0], 1.3)

    def test_retry_stopped_stale_resized_or_changed_page_never_sends_second_click(self):
        for fault in ("stop", "stale", "size", "page"):
            session = Mock()
            runner = WuyaoRunner(session, self.runner.folder.parent, lambda: False)
            reads = []
            sleep = runner.sleep
            def read():
                runner.check_stop()
                reads.append(self.clock.now)
                current = real_result((1600, 900) if session.click.called and fault == "size" else (834, 470))
                if session.click.called and fault == "stale":
                    current.captured_at = self.clock.now - 11
                if len(reads) == 3 and fault == "page":
                    return view("lobby", count=0)
                return current
            def pause(seconds):
                if fault == "stop" and len(reads) == 2:
                    runner.should_stop = lambda: True
                sleep(seconds)
            with self.subTest(fault=fault), patch.object(runner, "read", side_effect=read), \
                    patch.object(runner, "sleep", side_effect=pause):
                with self.assertRaises((QuizError, DailyStopped)):
                    runner.dismiss_result(real_result((834, 470)))
            session.click.assert_called_once()
            if fault == "stop":
                self.assertEqual(len(reads), 2)

    def test_unconfirmed_post_click_page_times_out_without_blind_retry(self):
        def read():
            return real_result((834, 470)) if not self.session.click.called else view("unknown")
        with patch.object(self.runner, "read", side_effect=read):
            with self.assertRaises(DailyTimeout):
                self.runner.dismiss_result(real_result((834, 470)))
        self.session.click.assert_called_once()

    def test_failed_or_ambiguous_input_never_opens_another_retry(self):
        for failed_click in (1, 2):
            session = Mock()
            runner = WuyaoRunner(session, self.runner.folder.parent, lambda: False)
            def click(*_):
                if session.click.call_count == failed_click:
                    raise QuizError("native click result unknown")
            session.click.side_effect = click
            with self.subTest(failed_click=failed_click), \
                    patch.object(runner, "read", side_effect=lambda: real_result((834, 470))):
                with self.assertRaisesRegex(QuizError, "native click"):
                    runner.dismiss_result(real_result((834, 470)))
            self.assertEqual(session.click.call_count, failed_click)

    def test_priority_cleanup_reuses_the_same_two_click_result_close(self):
        def read():
            return real_result((834, 470)) if self.session.click.call_count < 2 else view("world")
        with patch.object(self.runner, "read", side_effect=read):
            returned = prepare_priority(self.runner, real_result((834, 470)))
        self.assertEqual(returned.text((680, 78, 60, 28)), "日常")
        self.assertEqual(self.session.click.call_count, 2)

    def test_priority_start_on_pet_result_keeps_pet_close_behavior_before_wuyao(self):
        def read():
            if self.session.click.call_count == 0:
                return pet_view("result")
            if self.session.click.call_count == 1:
                return pet_view("lobby")
            current = view("world")
            return DailyView(current.frame, [b for b in current.blocks if b.text != "争锋武耀台"])
        with patch.object(self.runner, "read", side_effect=read):
            result = self.runner.run(preempt=True)
        self.assertEqual(result["reason"], "not_available")
        self.assertEqual(self.session.click.call_count, 2)

    def test_result_close_alone_is_not_proof_of_remaining_quota_progress(self):
        reward = real_result((834, 470))
        with patch.object(self.runner, "read", side_effect=lambda: real_result((834, 470)) if not self.session.click.called else view("lobby", count=2)), \
                patch.object(self.runner, "wait_battle_controls", return_value=reward):
            with self.assertRaisesRegex(QuizError, "剩余次数未减少1"):
                self.runner.finish_round(view("combat"), expected=2)
        self.session.click.assert_called_once()


if __name__ == "__main__":
    unittest.main()
