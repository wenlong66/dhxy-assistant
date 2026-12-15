import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyRunner, DailyStopped, DailyView
from exam_quiz import ExamQuizReader
from exam_tasks import ExamRunner
from gui_backend import DeviceBackend
from quiz_core import QuizError
from quiz_vision import TextBlock
from ring_tasks import RingRunner, quiz_failure_visible
from test_daily_tasks import Clock, assert_clicks_in_boxes, view
from wuyao_tasks import WuyaoRunner


def dialogue_frame(width=834, height=470, fixture="npc_dialogue_1600.png"):
    with Image.open(Path(__file__).parent / "fixtures" / fixture) as crop:
        frame = Image.new("RGB", (1600, 900))
        frame.paste(crop, (80, 550 if fixture == "npc_dialogue_1600.png" else 535))
    return np.asarray(frame.resize((width, height)))[:, :, ::-1].copy()


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.session = Mock()
        self.runner = DailyRunner(self.session, Path("."), lambda: False)
        for name in ("monotonic", "sleep"):
            timer = patch("daily_tasks.time." + name, getattr(self.clock, name))
            timer.start()
            self.addCleanup(timer.stop)

    def test_monitoring_reads_and_until_do_not_inspect_or_close_ordinary_dialogue(self):
        overlay = dialogue_frame()
        self.session.capture.return_value = overlay
        with patch("daily_tasks.dialogue_panel") as detect:
            self.assertIs(self.runner.read().frame, overlay)
            self.assertIs(self.runner.until(lambda v: True, "monitor").frame, overlay)
        detect.assert_not_called()
        self.session.ocr.assert_not_called()
        self.session.click.assert_not_called()
        self.assertEqual(self.clock.now, 0)

    def test_unfinished_daily_does_not_close_unrelated_dialogue_during_ten_second_checks(self):
        overlay = dialogue_frame()
        self.session.capture.return_value = overlay
        self.session.ocr.return_value = [TextBlock("一路平安", .99, (75, 340, 120, 18))]
        self.runner.should_stop = lambda: self.clock.now >= 21
        with patch("daily_tasks.dialogue_panel") as detect, self.assertRaises(DailyStopped):
            self.runner.wait_task("帮派任务")
        detect.assert_not_called()
        self.session.click.assert_not_called()
        self.assertEqual(self.session.capture.call_count, 2)

    def test_dialogue_during_stable_list_returns_to_broom_and_confirms_cards(self):
        listing, activity = view("post_arena_clean"), view("weekly_activity")
        overlay = dialogue_frame()

        def capture():
            if self.session.capture.call_count == 1 or self.session.click.call_count == 2:
                return listing.frame
            return activity.frame if self.session.click.called else overlay

        def ocr(frame, roi):
            if frame is overlay:
                return view("guild_end").blocks + [b for b in activity.blocks if b.box[1] < 160]
            return listing.blocks if frame is listing.frame else activity.blocks

        self.session.capture.side_effect = capture
        self.session.ocr.side_effect = ocr
        _, cards = self.runner.stable_list()
        self.assertTrue(next(c for c in cards if c.name == "帮派任务").done)
        assert_clicks_in_boxes(self, [c.args for c in self.session.click.call_args_list],
                               (260, 395, 290, 55), (713, 405, 40, 30))

    def test_ring_post_quiz_and_completion_are_explicit_cleanup_nodes(self):
        for after_quiz in (True, False):
            with self.subTest(after_quiz=after_quiz):
                session = Mock()
                overlay = dialogue_frame()
                clean = np.zeros_like(overlay)
                session.capture.side_effect = lambda: clean if session.click.called else overlay
                session.ocr.return_value = view("guild_end").blocks
                runner = RingRunner(session, Path("."), lambda: False,
                                    answer_quiz=Mock(return_value={"click_sent": True}))
                if after_quiz:
                    self.assertIs(runner.answer_current_quiz().frame, clean)
                else:
                    runner.read()
                    self.assertEqual(runner.completed("200环结束")["reason"], "completed")
                session.click.assert_called_once()

    def test_shared_dismissal_does_not_require_a_specific_npc_or_completion_phrase(self):
        for kind, size, pause in ((DailyRunner, (834, 470), .3), (WuyaoRunner, (1600, 900), .7),
                                  (RingRunner, (1280, 720), 1.0), (ExamRunner, (1668, 940), .5)):
            with self.subTest(runner=kind, size=size):
                width, height = size
                session = Mock()
                options = {"quiz_reader": Mock(), "answer_quiz": Mock()} if kind is ExamRunner else {}
                runner = kind(session, Path("."), lambda: False, **options)
                overlay = dialogue_frame(*size)
                clean = np.zeros_like(overlay)
                session.capture.side_effect = [overlay, overlay.copy(), clean]
                session.ocr.return_value = [TextBlock(text, .99, (x * width / 834, y * height / 470, 36, 12))
                                            for text, x, y in (("云游大师", 477, 297), ("一路平安", 75, 340))]
                before = self.clock.now
                with patch("daily_tasks.random.uniform", return_value=pause) as delay:
                    self.assertIs(runner.start_view().frame, clean)
                delay.assert_called_once_with(.3, 1.0)
                self.assertAlmostEqual(self.clock.now - before, pause + 1, delta=.002)
                session.click.assert_called_once()
                x, y = session.click.call_args.args
                self.assertTrue(260 < x * 834 / width < 550 and 395 < y * 470 / height < 450)

    def test_ordinary_dismissal_does_not_read_name_or_speech(self):
        overlay = dialogue_frame()
        clean = np.zeros_like(overlay)
        self.session.capture.side_effect = lambda: clean if self.session.click.called else overlay
        self.session.ocr.return_value = []
        self.assertIs(self.runner.dismiss_dialogue(self.runner.read()).frame, clean)
        self.session.click.assert_called_once()
        self.assertEqual(self.runner.dismissed_dialogue, "")
        self.assertEqual([roi for roi, _ in self.runner.view.regions], [])
        self.session.ocr.assert_not_called()

    def test_sidebar_text_does_not_turn_school_or_dali_completion_into_choices(self):
        for fixture in ("school_dialogue_1600.png", "dali_dialogue_1600.png"):
            for width, height in ((834, 470), (1600, 900), (1280, 720), (1668, 940)):
                with self.subTest(fixture=fixture, size=(width, height)):
                    session = Mock()
                    overlay = dialogue_frame(width, height, fixture)
                    clean = np.zeros_like(overlay)
                    session.capture.side_effect = lambda: clean if session.click.called else overlay
                    session.ocr.return_value = [TextBlock("中心处", .99,
                        (740.175 * width / 834, 280.9556 * height / 470,
                         41.7 * width / 834, 13.0556 * height / 470))]
                    runner = DailyRunner(session, Path("."), lambda: False)
                    self.assertIs(runner.dismiss_dialogue(runner.read()).frame, clean)
                    session.click.assert_called_once()
                    session.ocr.assert_not_called()

    def test_school_completion_closes_once_and_checks_list_early(self):
        overlay = dialogue_frame(fixture="school_dialogue_1600.png")
        clean = np.zeros_like(overlay)
        self.session.capture.side_effect = lambda: clean if self.session.click.called else overlay
        self.session.ocr.return_value = [*view("school_end").blocks,
                                       TextBlock("中心处", .99, (740.175, 280.9556, 41.7, 13.0556))]
        listing = view("finished")
        with patch.object(self.runner, "stable_list", return_value=(listing, listing.cards())) as check:
            self.runner.wait_task("师门任务")
        self.session.click.assert_called_once()
        check.assert_called_once()
        self.assertGreaterEqual(self.clock.now, 10)
        self.assertLess(self.clock.now, 12)

    def test_task_speech_changes_do_not_prevent_dismissal_or_fake_completion(self):
        overlay = dialogue_frame()
        fresh = overlay.copy()
        fresh[345:350, 300:320] = 240
        clean = np.zeros_like(overlay)
        self.session.capture.side_effect = [overlay, fresh, clean]
        self.session.ocr.side_effect = lambda frame, roi: view(
            "guild_end" if frame is overlay else "school_end").blocks
        self.assertIs(self.runner.dismiss_dialogue(self.runner.read(), read_dialogue=True).frame, clean)
        self.session.click.assert_called_once()
        self.assertEqual(self.runner.dismissed_dialogue, "")

    def test_two_confirmed_completion_frames_still_trigger_early_list_check(self):
        overlay = dialogue_frame()
        self.session.capture.side_effect = [overlay, overlay.copy(), np.zeros_like(overlay)]
        self.session.ocr.side_effect = lambda frame, roi: view("guild_end").blocks if frame.any() else []
        listing = view("post_arena_clean")
        with patch.object(self.runner, "stable_list", return_value=(listing, listing.cards())) as check:
            self.runner.wait_task("帮派任务")
        self.session.click.assert_called_once()
        check.assert_called_once()
        self.assertGreaterEqual(self.clock.now, 10)
        self.assertLess(self.clock.now, 12)

    def test_ring_failure_stays_with_retry_handler(self):
        self.session.capture.return_value = dialogue_frame()
        self.session.ocr.return_value = [TextBlock("诗词鬼", .99, (478, 297, 45, 16))]
        runner = RingRunner(self.session, Path("."), lambda: False)
        self.assertTrue(quiz_failure_visible(runner.dismiss_dialogue(runner.read())))
        self.session.click.assert_not_called()
        self.session.capture.assert_called_once()
        self.assertEqual(self.clock.now, 0)

    def test_ring_failure_appearing_during_pause_still_uses_retry_handler(self):
        overlay = dialogue_frame()
        first = DailyView(overlay, view("guild_end").blocks)
        failure = DailyView(overlay, [TextBlock("诗词鬼", .99, (478, 297, 45, 16))])
        runner = RingRunner(self.session, Path("."), lambda: False)
        with patch.object(runner, "capture_view", side_effect=[first, failure]):
            self.assertIs(runner.dismiss_dialogue(runner.read()), failure)
        self.session.click.assert_not_called()

    def test_ocr_alone_or_an_ordinary_choice_menu_never_triggers_dismissal(self):
        for scene in ("guild_end", "guild_dialog", "dali_dialog", "dig_popup"):
            self.session.capture.return_value = view(scene).frame
            self.session.ocr.return_value = view(scene).blocks
            self.runner.read()
        self.session.click.assert_not_called()
        self.session.ocr.assert_not_called()

    def test_real_choice_panel_at_start_or_after_pause_is_never_dismissed(self):
        for scale in (1, 2):
            for during_pause in (False, True):
                with self.subTest(scale=scale, during_pause=during_pause):
                    menu = Image.fromarray(dialogue_frame()[:, :, ::-1])
                    with Image.open(Path(__file__).parent / "fixtures/ring_skill_book_npc.png") as crop:
                        menu.paste(crop.convert("RGB"), (530, 160))
                    menu_frame = np.asarray(menu.resize((834 * scale, 470 * scale)))[:, :, ::-1].copy()
                    overlay = dialogue_frame(834 * scale, 470 * scale)
                    session = Mock()
                    session.capture.side_effect = [overlay, menu_frame] if during_pause else [menu_frame]
                    runner = DailyRunner(session, Path("."), lambda: False)
                    self.assertIs(runner.dismiss_dialogue(runner.read()).frame, menu_frame)
                    session.click.assert_not_called()
                    session.ocr.assert_not_called()

    def test_changed_or_stale_dialogue_and_stop_during_pause_do_not_click(self):
        overlay = dialogue_frame()
        blocks = view("guild_end").blocks
        for scenario in ("stop", "stale", "stale_fresh", "size"):
            with self.subTest(scenario=scenario):
                first = DailyView(overlay, blocks, self.clock.now - (11 if scenario == "stale" else 0))
                fresh = DailyView(dialogue_frame(1600, 900) if scenario == "size" else overlay, blocks,
                                  self.clock.now - (11 if scenario == "stale_fresh" else 0))
                start = self.clock.now
                runner = DailyRunner(self.session, Path("."), lambda: scenario == "stop" and self.clock.now > start)
                with patch.object(runner, "capture_view", side_effect=[first, fresh]), \
                        self.assertRaises(DailyStopped if scenario == "stop" else QuizError):
                    runner.dismiss_dialogue(runner.read())
                self.session.click.assert_not_called()

    def test_disappeared_dialogue_returns_new_screen_without_click(self):
        clean = view("weekly_activity").frame
        self.session.capture.side_effect = [dialogue_frame(), clean]
        self.session.ocr.return_value = view("guild_end").blocks
        self.assertIs(self.runner.dismiss_dialogue(self.runner.read()).frame, clean)
        self.session.click.assert_not_called()

    def test_stuck_dialogue_never_repeats_click(self):
        self.session.capture.return_value = dialogue_frame()
        self.session.ocr.return_value = view("guild_end").blocks
        with self.assertRaisesRegex(QuizError, "对白仍未关闭"):
            self.runner.dismiss_dialogue(self.runner.read())
        self.session.click.assert_called_once()

    def test_manual_inspection_is_read_only(self):
        backend = DeviceBackend()
        backend.session = self.session
        backend.cfg = {"runtime_dir": Path(".")}
        self.session.capture.return_value = dialogue_frame()
        self.session.ocr.return_value = view("guild_end").blocks
        with patch.object(DailyRunner, "save"):
            self.assertFalse(backend.inspect_daily()["valid"])
        self.session.capture.assert_called_once()
        self.session.click.assert_not_called()

    def test_dialogue_between_questions_is_not_an_answer_or_a_reason_to_stop(self):
        for exam in (False, True):
            with self.subTest(exam=exam):
                session = Mock()
                overlay = dialogue_frame()
                clear = np.zeros_like(overlay)
                session.ocr.return_value = view("guild_end").blocks
                session.capture.side_effect = [overlay, overlay, overlay.copy(), clear]
                answer = Mock(return_value={"click_sent": True})
                if exam:
                    reader = ExamQuizReader(session, "test")
                    runner = ExamRunner(session, Path("."), lambda: False, quiz_reader=reader, answer_quiz=answer)
                    last = Mock(frame=clear, captured_at=0, question=Mock(stem="第20/20题"))
                    with patch("exam_tasks.read_for_answer", side_effect=lambda r: last if session.click.called else r.read()):
                        result = runner.answer_questions()
                else:
                    backend = DeviceBackend()
                    backend.session = session
                    backend.cfg = {"runtime_dir": Path("."), "layout": "config/dali.layout.json",
                                   "account_scope": "test", "timeout_seconds": 4}
                    last = Mock(question=Mock(stem="第1/1题", view_token="same"))
                    with patch.object(DailyRunner, "start_view"), patch.object(backend, "answer", answer), \
                            patch("gui_backend.read_for_answer", side_effect=lambda r: last if session.click.called else r.read()):
                        result = backend.auto_answer(should_stop=lambda: False)
                    self.assertFalse(session.execute)
                self.assertEqual(result["submitted"], 1)
                session.click.assert_called_once()
                answer.assert_called_once()
