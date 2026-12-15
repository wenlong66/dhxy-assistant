"""Sanitized skill-book NPC and hand-in replays; no inventory or device input."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyStopped, DailyView
from local_vision import VisionOptions, scaled_roi
from quiz_core import QuizError
from quiz_vision import TextBlock
from ring_tasks import RingRunner
from test_daily_tasks import assert_clicks_in_boxes
from test_ring_tasks import events_screen, ring_tracker, screen


FIXTURES = Path(__file__).parent / "fixtures"
SUBMIT = (455, 352, 120, 35)
NPC_FIELDS = (("路人", .999607, (643, 176, 34, 17)),
              ("200环任务链", .999662, (616, 293, 90, 17)))
POPUP_FIELDS = (("上交物品", .997858, (362, 56, 104, 30)),
                ("技能", .851817, (376, 110, 39, 13)),
                ("帐饮东都", .985569, (449, 112, 61, 16)),
                ("增加召唤兽气血上限。", .996558, (442, 139, 134, 15)),
                ("【类型】召唤兽技能书", .997275, (448, 155, 134, 18)),
                ("【品阶】普通", .997442, (449, 173, 78, 15)),
                ("上交数量", .999755, (376, 310, 62, 22)),
                ("1", .994108, (532, 319, 6, 10)),
                ("上交", .999855, (486, 351, 53, 25)))


def book_view(kind="npc", scale=1, *, replace_text=None, enabled=True):
    origin = (515, 155) if kind == "npc" else (135, 55)
    image = Image.new("RGB", (830, 466))
    image.paste(Image.open(FIXTURES / f"ring_skill_book_{'npc' if kind == 'npc' else 'handin'}.png").convert("RGB"), origin)
    frame = np.asarray(image)[:, :, ::-1]
    if not enabled:
        yy, xx = np.indices(frame.shape[:2])
        mask = (xx >= 450) & (xx < 580) & (yy >= 342) & (yy < 392)
        frame = np.where(mask[..., None], 120, frame).astype(np.uint8)
    frame = np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)
    fields = NPC_FIELDS if kind == "npc" else POPUP_FIELDS
    replace_text = replace_text or {}
    blocks = [TextBlock(replace_text.get(text, text), score, tuple(v * scale for v in box))
              for text, score, box in fields if replace_text.get(text, text) is not None]
    return DailyView(frame, blocks)


def navigation_view(events=False, *, kind="world"):
    original = events_screen() if events else screen(kind)
    yy, xx = np.indices((466, 830))
    x, y, w, h = scaled_roi((760 if events else 688, 83, 55, 3), 830, 466)
    selected = (xx >= x) & (xx < x + w) & (yy >= y) & (yy < y + h)
    frame = np.where(selected[..., None], (200, 220, 235), 0).astype(np.uint8)
    blocks = [TextBlock(b.text, b.score, (b.box[0] * 830 / 834, b.box[1] * 466 / 470,
                                        b.box[2] * 830 / 834, b.box[3] * 466 / 470)) for b in original.blocks]
    return DailyView(frame, blocks)


def normalized_click(point, scale=1):
    return point[0] * 834 / (830 * scale), point[1] * 470 / (466 * scale)


class RingSkillBookTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.now = time.monotonic()
        clock = patch("time.monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.session = MagicMock()
        self.runner = RingRunner(self.session, Path(folder.name), lambda: False,
                                 vision_options=VisionOptions(mode="full"))
        self.runner.sleep = lambda seconds: setattr(self, "now", self.now + seconds)
        self.runner.save = MagicMock()
        self.runner.save_metrics = MagicMock()

    def feed(self, *views):
        remaining = iter(views)
        self.runner.read = MagicMock(side_effect=lambda: next(remaining, views[-1]))

    def test_npc_opens_handin_submits_once_and_game_advances_without_tracker_click(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.session.click.reset_mock()
                initial, fresh = book_view(scale=scale), book_view(scale=scale)
                popup = book_view("popup", scale)
                self.feed(initial, fresh, popup, book_view("popup", scale), screen(count=200))
                self.assertEqual(self.runner.run()["reason"], "completed")
                points = [normalized_click(call.args, scale) for call in self.session.click.call_args_list]
                assert_clicks_in_boxes(self, points, fresh.find("200环任务链", (545, 280, 245, 50)), SUBMIT)
                self.session.swipe.assert_not_called()

    def test_dialog_and_handover_wait_one_second_before_first_post_click_capture(self):
        clicked_at, captured_at = [], []
        self.session.click.side_effect = lambda *_: clicked_at.append(self.now)
        scenes = iter(("npc", "popup", "popup", "world"))

        def read():
            captured_at.append(self.now)
            kind = next(scenes)
            return screen(count=200) if kind == "world" else book_view(kind)

        self.runner.read = read
        self.runner.hand_in_skill_book(book_view())
        self.assertEqual(len(clicked_at), 2)
        self.assertAlmostEqual(captured_at[1] - clicked_at[0], 1)
        self.assertAlmostEqual(captured_at[3] - clicked_at[1], 1)

    def test_starting_at_handin_only_submits_once(self):
        self.feed(book_view("popup"), book_view("popup"), screen(count=200))
        self.assertEqual(self.runner.run()["reason"], "completed")
        assert_clicks_in_boxes(self, [normalized_click(self.session.click.call_args.args)], SUBMIT)

    def test_automatic_medicine_handin_is_observed_then_quiz_uses_shared_answerer(self):
        medicine = book_view("popup", replace_text={
            "技能": "药品", "帐饮东都": "海蓝石",
            "增加召唤兽气血上限。": "【功效】恢复70%气血。",
            "【类型】召唤兽技能书": None, "【品阶】普通": None,
        })
        self.runner.answer_quiz = MagicMock(return_value={"click_sent": True})
        self.feed(medicine, medicine, screen("quiz", count=168), screen(count=200))
        self.assertEqual(self.runner.run()["reason"], "completed")
        self.runner.answer_quiz.assert_called_once_with()
        self.session.click.assert_not_called()
        self.session.swipe.assert_not_called()

    def test_non_book_popup_with_background_tracker_never_clicks_navigation(self):
        popup = book_view("popup", replace_text={"【类型】召唤兽技能书": "【类型】药品"})
        background = navigation_view()
        blocks = [TextBlock(b.text, b.score, (b.box[0] * 830 / 834, b.box[1] * 466 / 470,
                                             b.box[2] * 830 / 834, b.box[3] * 466 / 470))
                  for b in [*popup.blocks, *background.blocks]]
        visible = DailyView(popup.frame, blocks)
        self.feed(visible, visible, screen(count=200))
        self.assertEqual(self.runner.run()["reason"], "completed")
        self.session.click.assert_not_called()

    def test_unconfirmed_item_type_keeps_existing_stall_timeout_without_input(self):
        self.feed(book_view("popup", replace_text={"【类型】召唤兽技能书": None}))
        started = self.now
        self.assertEqual(self.runner.run()["reason"], "needs_attention")
        self.assertGreaterEqual(self.now - started, 180)
        self.assertLess(self.now - started, 186)
        self.session.click.assert_not_called()

    def test_npc_option_can_lead_to_another_item_or_quiz_without_forcing_book_validation(self):
        for following in (book_view("popup", replace_text={"【类型】召唤兽技能书": "【类型】药品"}),
                          navigation_view(kind="quiz")):
            with self.subTest():
                self.session.click.reset_mock()
                self.feed(book_view(), following)
                self.assertIs(self.runner.hand_in_skill_book(book_view()), following)
                self.session.click.assert_called_once()
                assert_clicks_in_boxes(self, [normalized_click(self.session.click.call_args.args)],
                                       book_view().find("200环任务链", (545, 280, 245, 50)))

    def test_game_advancing_during_preclick_pause_cancels_old_input_and_answers_quiz(self):
        for initial in (book_view(), book_view("popup")):
            with self.subTest():
                self.runner.answer_quiz = MagicMock(return_value={"click_sent": True})
                self.feed(initial, navigation_view(kind="quiz"), screen(count=200))
                self.assertEqual(self.runner.run()["reason"], "completed")
                self.runner.answer_quiz.assert_called_once_with()
                self.session.click.assert_not_called()

    def test_disabled_submit_pauses_without_clicking(self):
        self.feed(book_view("popup", enabled=False))
        with self.assertRaisesRegex(QuizError, "上交.*不可用|缺少.*技能书"):
            self.runner.run()
        self.session.click.assert_not_called()

    def test_missing_book_after_npc_option_only_clicks_the_option_then_pauses(self):
        self.feed(book_view(), book_view(), book_view("popup", enabled=False))
        with self.assertRaisesRegex(QuizError, "上交.*不可用"):
            self.runner.run()
        self.session.click.assert_called_once()
        point = normalized_click(self.session.click.call_args.args)
        assert_clicks_in_boxes(self, [point], book_view().find("200环任务链", (545, 280, 245, 50)))

    def test_other_item_types_are_observed_without_submitting_or_blocking_quiz(self):
        for override in ({"【类型】召唤兽技能书": "【类型】药品"},
                         {"【类型】召唤兽技能书": "【类型】召唤兽技能书碎片"},
                         {"【类型】召唤兽技能书": "【类型】药品", "增加召唤兽气血上限。": "可兑换召唤兽技能书"}):
            with self.subTest(override=override):
                self.runner.answer_quiz = MagicMock(return_value={"click_sent": True})
                self.feed(book_view("popup", replace_text=override), screen("quiz"), screen(count=200))
                self.assertEqual(self.runner.run()["reason"], "completed")
                self.runner.answer_quiz.assert_called_once_with()
                self.session.click.assert_not_called()

    def test_wrong_quantity_and_missing_submit_label_or_title_never_click(self):
        for override in ({"1": "2"}, {"上交": None}, {"上交物品": None}):
            with self.subTest(override=override):
                self.session.click.reset_mock()
                self.feed(book_view("popup", replace_text=override))
                with self.assertRaises(QuizError):
                    self.runner.run()
                self.session.click.assert_not_called()

    def test_changed_item_or_disabled_submit_after_pause_never_clicks(self):
        for fresh in (book_view("popup", replace_text={"帐饮东都": "另一种技能书"}),
                      book_view("popup", enabled=False), book_view("popup", scale=2)):
            with self.subTest(size=fresh.frame.shape):
                self.feed(fresh)
                with self.assertRaises(QuizError):
                    self.runner.hand_in_skill_book(book_view("popup"))
                self.session.click.assert_not_called()

    def test_changed_npc_or_missing_ring_option_after_pause_never_clicks(self):
        for fresh in (book_view(replace_text={"路人": "其他NPC"}),
                      book_view(replace_text={"200环任务链": "另一项任务"})):
            with self.subTest():
                self.feed(fresh)
                with self.assertRaises(QuizError):
                    self.runner.hand_in_skill_book(book_view())
                self.session.click.assert_not_called()

    def test_stop_during_dialog_or_submit_pause_cancels_input(self):
        for initial in (book_view(), book_view("popup")):
            with self.subTest():
                self.runner.should_stop = lambda: self.now >= deadline
                deadline = self.now + .1
                self.feed(initial)
                with patch("ring_tasks.random.uniform", return_value=.3), self.assertRaises(DailyStopped):
                    self.runner.hand_in_skill_book(initial)
                self.session.click.assert_not_called()

    def test_transient_missing_title_or_empty_ocr_after_submit_does_not_submit_twice(self):
        for blank in (False, True):
            with self.subTest(blank=blank):
                self.session.click.reset_mock()
                missed = book_view("popup", replace_text={"上交物品": None})
                if blank:
                    missed = DailyView(missed.frame, [])
                self.feed(book_view("popup"), book_view("popup"), missed,
                          book_view("popup"), book_view("popup"), screen(count=200))
                self.assertEqual(self.runner.run()["reason"], "completed")
                self.session.click.assert_called_once()

    def test_old_npc_dialog_reappearing_after_submit_does_not_trigger_another_handover(self):
        self.feed(book_view("popup"), book_view())
        with self.assertRaisesRegex(QuizError, "未重复上交"):
            self.runner.hand_in_skill_book(book_view("popup"))
        self.session.click.assert_called_once()

    def test_stale_initial_view_does_not_click(self):
        initial = book_view("popup")
        initial.captured_at = self.now - 11
        with self.assertRaisesRegex(QuizError, "过期"):
            self.runner.hand_in_skill_book(initial)
        self.session.click.assert_not_called()

    def test_dialog_or_submit_staying_open_never_repeats_click(self):
        for kind in ("npc", "popup"):
            with self.subTest(kind=kind):
                initial = book_view(kind)
                self.session.click.reset_mock()
                self.feed(initial)
                with self.assertRaisesRegex(QuizError, "未重复"):
                    self.runner.hand_in_skill_book(initial)
                self.session.click.assert_called_once()

    def test_waits_are_stoppable_random_and_final_frame_is_used(self):
        for delay in (.3, .6, 1.):
            with self.subTest(delay=delay):
                self.session.click.reset_mock()
                started = self.now
                self.feed(book_view("popup"), screen(count=200))
                with patch("ring_tasks.random.uniform", return_value=delay) as pause:
                    self.runner.hand_in_skill_book(book_view("popup"))
                pause.assert_called_once_with(.3, 1.)
                self.assertAlmostEqual(self.now - started, delay + 1)
                self.assertEqual(self.runner.read.call_count, 2)
                self.session.click.assert_called_once()

    def test_opening_book_task_during_tracker_pause_cancels_old_tracker_input(self):
        for fresh in (book_view(), book_view("popup")):
            with self.subTest():
                self.feed(fresh)
                initial = navigation_view()
                current, clicked = self.runner.tap_ring_tracker(initial, ring_tracker(initial))
                self.assertIs(current, fresh)
                self.assertFalse(clicked)
                self.session.click.assert_not_called()

    def test_opening_book_task_during_daily_tab_pause_cancels_tab_input(self):
        for fresh in (book_view(), book_view("popup")):
            with self.subTest():
                self.feed(fresh)
                self.assertIs(self.runner.select_daily_tracker(navigation_view(events=True)), fresh)
                self.session.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
