"""Offline screenshot-layout, navigation and fast exam progression checks; no emulator/AI."""
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyStopped, DailyView
from exam_quiz import ExamQuizReader
from exam_tasks import (ExamRunner, accept_exam, agree_notice, expand_exam,
                        question_visible, township_card)
from gui_backend import DeviceBackend
from maa_adapter import ROOT
from quiz_core import QuizError, QuizStore
from quiz_vision import (Layout, ReadError, TextBlock, answer_once, parse_fields, read_for_answer)
from ring_quiz import UnifiedQuizReader


FIXTURES = Path(__file__).parent / "fixtures"
SCOPE = "offline-exam-account"


def source(number=1, count=4, overrides=None):
    fixture = json.loads((FIXTURES / "exam_ocr.json").read_text(encoding="utf-8"))
    data = {name: [TextBlock(b["text"].replace("第1/20题", f"第{number}/20题"), b["score"], tuple(b["box"]))
                   for b in blocks] for name, blocks in fixture["fields"].items()}
    data = {name: blocks if name == "question" or name[-1] in "ABCD"[:count] else []
            for name, blocks in data.items()}
    data = {**data, **(overrides or {})}
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    frame[165:383, 248:642] = np.asarray(Image.open(FIXTURES / "exam_question.png"))[:, :, ::-1]
    layout = Layout.load(ROOT / "config/exam.layout.json")
    rois = layout.scaled(834, 470)
    session = NS(address="offline-exam", capture=MagicMock(return_value=frame), click=MagicMock(), execute=False,
                 ocr=MagicMock(side_effect=lambda image, roi, **kw: data.get(
                     next((name for name, rect in rois.items() if rect == roi), ""), [])))
    return ExamQuizReader(session, SCOPE), data


def view(*blocks):
    return DailyView(np.zeros((470, 834, 3), dtype=np.uint8),
                     [TextBlock(text, .99, box) for text, box in blocks])


def activity(*blocks):
    return view(("本日经验", (130, 63, 70, 20)), ("日常", (721, 99, 30, 30)), *blocks)


def npc():
    return view(("乡试考官", (625, 180, 90, 20)), ("我就是来考的", (610, 296, 100, 20)))


def resume_npc():
    replay = json.loads((FIXTURES / "exam_resume_ocr.json").read_text(encoding="utf-8"))
    return DailyView(np.zeros((470, 834, 3), dtype=np.uint8),
                     [TextBlock(b["text"], b["score"], tuple(b["box"])) for b in replay["blocks"]])


def notice():
    return view(("乡试考生须知", (330, 73, 155, 25)),
                ("通过乡试20道题，答错每题增加30秒，10分钟内通过可获省试资格", (190, 148, 440, 65)),
                ("同意", (530, 351, 50, 22)))


class ExamReaderTests(unittest.TestCase):
    def test_supplied_question_layout_and_two_to_four_options(self):
        for count in (2, 3, 4):
            reader, _ = source(count=count)
            obs = reader.read()
            self.assertEqual(set(obs.buttons), set("ABCD"[:count]))
            self.assertEqual(dict(obs.question.options)["A"], "湖北省")
            self.assertIn("岳阳楼", obs.question.stem)
            self.assertTrue(obs.question.is_readable)
            self.assertLess(obs.question_roi[1], 200)
            self.assertGreaterEqual(obs.question_roi[1], 165)  # Timer is above this region.

    def test_shared_bank_scope_but_separate_submission_identity(self):
        reader, fields = source()
        obs = reader.read()
        plain = parse_fields(fields, reader.layout, obs.size, reader.session.address, SCOPE,
                             obs.captured_at, obs.frame)
        self.assertEqual(obs.question.key, plain.question.key)
        self.assertEqual(obs.question.scope, SCOPE)
        self.assertNotEqual(obs.question.submission_token, plain.question.submission_token)
        self.assertEqual(obs.question.submission_token, source()[0].read().question.submission_token)
        self.assertNotEqual(obs.question.submission_token, source(2)[0].read().question.submission_token)
        timer_frame = reader.session.capture.return_value.copy()
        timer_frame[126:154, 300:600] = 255
        reader.session.capture.return_value = timer_frame
        self.assertEqual(obs.question.view_token, reader.read().question.view_token)

    def test_unified_reader_uses_same_frame_for_exam(self):
        reader, _ = source()
        shared = UnifiedQuizReader(reader.session, Layout.load(ROOT / "config/dali.layout.json"), SCOPE)
        obs = shared.read()
        self.assertIn("岳阳楼", obs.question.stem)
        self.assertEqual(obs.buttons, reader.layout.scaled(834, 470, "buttons"))
        reader.session.capture.assert_called_once()

    def test_missing_labels_bad_number_and_clipped_text_never_authorize(self):
        reader, fields = source()
        cases = ({"label_C": []},
                 {"label_A": [replace(fields["label_A"][0], box=(0, 0, 10, 10))]},
                 {"question": [TextBlock("第21/20题：错误题号", .99, (250, 171, 200, 17))]},
                 {"question": [TextBlock("第1/10题：另一场答题", .99, (250, 171, 200, 17))]})
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ReadError):
                source(overrides=overrides)[0].read()
        reader.session.click.assert_not_called()

    def test_masked_question_and_unreadable_options_use_shared_fallback(self):
        for overrides in ({"question": [TextBlock("第1/20题：岳阳楼*？", .99, (250, 171, 200, 17))]},
                          {"option_D": []}):
            with self.subTest(overrides=overrides):
                reader, _ = source(overrides=overrides)
                obs = read_for_answer(reader)
                self.assertFalse(obs.question.is_readable)
                provider = MagicMock()
                with tempfile.TemporaryDirectory() as tmp:
                    store = QuizStore(Path(tmp) / "quiz.sqlite3")
                    try:
                        decision = store.resolve(obs.question, provider, random_percentage=0, allow_trial=True)
                        self.assertEqual(decision.origin, "random_unreadable")
                        self.assertTrue(decision.can_submit)
                    finally:
                        store.close()
                provider.answer.assert_not_called()

    def test_fast_submission_keeps_fresh_check_random_target_and_dedup(self):
        reader, _ = source()
        sleep = MagicMock()
        with tempfile.TemporaryDirectory() as tmp, patch("quiz_vision.record_revealed_feedback",
                                                       return_value="awaiting_manual_feedback"):
            store = QuizStore(Path(tmp) / "quiz.sqlite3")
            try:
                result = answer_once(reader, reader.session, store, execute=True, layout_confirmed=True,
                                     random_percentage=100, input_pause_seconds=(0, 0), sleep=sleep,
                                     receipt_dir=Path(tmp))
                self.assertTrue(result["click_sent"])
                sleep.assert_not_called()
                self.assertEqual(reader.session.capture.call_count, 2)
                label = result["decision"]["label"]
                x, y = reader.session.click.call_args.args
                left, top, width, height = reader.layout.scaled(834, 470, "buttons")[label]
                self.assertTrue(left < x < left + width - 1)
                self.assertTrue(top < y < top + height - 1)
                with self.assertRaisesRegex(QuizError, "Submission guard"):
                    answer_once(reader, reader.session, store, execute=True, layout_confirmed=True,
                                random_percentage=100, input_pause_seconds=(0, 0), receipt_dir=Path(tmp))
                reader.session.click.assert_called_once()
            finally:
                store.close()

    def test_new_question_stop_during_recheck_or_stale_capture_does_not_click(self):
        for scenario in ("changed", "stop", "stale"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                reader, _ = source()
                initial = reader.read()
                is_stopped = False
                if scenario == "stale":
                    initial = replace(initial, captured_at=time.monotonic() - 21)

                def final_read():
                    nonlocal is_stopped
                    is_stopped = scenario == "stop"
                    return source(2)[0].read() if scenario == "changed" else initial

                reader.read = MagicMock(side_effect=final_read)
                store = QuizStore(":memory:")
                try:
                    with self.assertRaises(QuizError):
                        answer_once(reader, reader.session, store, execute=True, layout_confirmed=True,
                                    initial_observation=initial, random_percentage=100, input_pause_seconds=(0, 0),
                                    should_stop=lambda: is_stopped, receipt_dir=Path(tmp))
                    reader.session.click.assert_not_called()
                finally:
                    store.close()


class ExamRunnerTests(unittest.TestCase):
    def runner(self, folder, **kwargs):
        reader, _ = source()
        session = reader.session
        return ExamRunner(session, Path(folder), kwargs.pop("should_stop", lambda: False),
                          quiz_reader=reader, answer_quiz=kwargs.pop("answer_quiz", MagicMock(return_value={"click_sent": True})),
                          **kwargs)

    def test_all_twenty_questions_have_no_extra_per_question_sleep(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp)
            runner.sleep = MagicMock()
            observations = [source(i)[0].read() for i in range(1, 21)]
            with patch("exam_tasks.read_for_answer", side_effect=observations):
                result = runner.answer_questions()
            self.assertEqual(result["submitted"], 20)
            self.assertEqual(result["reason"], "needs_attention")
            self.assertIn("不进入省试", result["message"])
            self.assertEqual(runner.answer_quiz.call_count, 20)
            runner.sleep.assert_not_called()

    def test_delayed_click_and_blank_refresh_do_not_resubmit_old_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp, poll_seconds=.07)
            runner.sleep = MagicMock()
            old, new = source(19)[0].read(), source(20)[0].read()
            with patch("exam_tasks.read_for_answer", side_effect=[old, old, ReadError("刷题中"), old, new]):
                result = runner.answer_questions()
            self.assertEqual(result["submitted"], 2)
            self.assertEqual(runner.answer_quiz.call_count, 2)
            self.assertEqual(runner.sleep.call_count, 3)
            self.assertTrue(all(call.args == (.07,) for call in runner.sleep.call_args_list))

    def test_custom_poll_is_used_after_final_recheck_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            answer = MagicMock(side_effect=[ReadError("page changed during recheck"), {"click_sent": True}])
            runner = self.runner(tmp, poll_seconds=.25, answer_quiz=answer)
            runner.sleep = MagicMock()
            with patch("exam_tasks.read_for_answer", return_value=source(20)[0].read()):
                result = runner.answer_questions()
            self.assertEqual(result["submitted"], 1)
            self.assertEqual(answer.call_count, 2)
            runner.sleep.assert_called_once_with(.25)

    def test_rewind_timeout_and_stop_never_click_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp)
            with patch("exam_tasks.read_for_answer", side_effect=[source(2)[0].read(), source(1)[0].read()]):
                with self.assertRaisesRegex(QuizError, "题号倒退"):
                    runner.answer_questions()
            self.assertEqual(runner.answer_quiz.call_count, 1)
            runner = self.runner(tmp)
            with patch("exam_tasks.time.monotonic", side_effect=[0, 21]):
                with self.assertRaisesRegex(QuizError, "超时"):
                    runner.answer_questions()
            runner.answer_quiz.assert_not_called()
            runner = self.runner(tmp, should_stop=lambda: True)
            with self.assertRaises(DailyStopped):
                runner.answer_questions()
            runner.answer_quiz.assert_not_called()

    def test_actual_resume_dialogue_accepts_both_parenthesis_styles(self):
        original = resume_npc()
        for label in ("乡试(未完成)", "乡试（未完成）"):
            with self.subTest(label=label):
                current = DailyView(original.frame, [replace(b, text=label) if b.text == "乡试(未完成)" else b
                                                    for b in original.blocks])
                self.assertEqual(accept_exam(current), original.blocks[1].box)

    def test_resume_opens_current_question_directly_or_after_notice(self):
        for has_notice in (False, True):
            with self.subTest(has_notice=has_notice), tempfile.TemporaryDirectory() as tmp:
                runner = self.runner(tmp)
                runner.sleep = MagicMock()
                resume = resume_npc()
                question = view(("第9/20题：继续答题", (250, 171, 200, 17)))
                confirmation = notice()
                runner.read = MagicMock(side_effect=([resume, confirmation, confirmation, question]
                                                    if has_notice else [resume, question]))
                self.assertIs(runner.prepare_exam(resume), question)
                self.assertEqual(runner.session.click.call_count, 2 if has_notice else 1)
                self.assertEqual(runner.read.call_count, 4 if has_notice else 2)
                x, y = runner.session.click.call_args_list[0].args
                left, top, width, height = resume.blocks[1].box
                self.assertTrue(left < x < left + width)
                self.assertTrue(top < y < top + height)

    def test_exam_entry_relocates_from_initial_to_resume_option_after_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp)
            runner.sleep = MagicMock()
            resume = resume_npc()
            runner.read = MagicMock(return_value=resume)
            runner.tap_target(npc(), accept_exam)
            x, y = runner.session.click.call_args.args
            left, top, width, height = resume.blocks[1].box
            self.assertTrue(left < x < left + width)
            self.assertTrue(top < y < top + height)

    def test_resume_rejects_wrong_npc_duplicate_target_and_changed_dialogue(self):
        bad_pages = (view(("省试考官", (625, 180, 90, 20)), ("乡试(未完成)", (620, 295, 100, 20))),
                     view(("乡试考官", (625, 180, 90, 20)), ("乡试(已完成)", (620, 295, 100, 20))),
                     view(("乡试考官", (625, 180, 90, 20)), ("乡试(未完成)", (620, 295, 100, 20)),
                          ("乡试(未完成)", (620, 340, 100, 20))))
        for page in bad_pages:
            with self.subTest(blocks=page.blocks), tempfile.TemporaryDirectory() as tmp:
                runner = self.runner(tmp)
                runner.sleep = MagicMock()
                runner.read = MagicMock(return_value=page)
                with self.assertRaises(QuizError):
                    runner.tap_target(resume_npc(), accept_exam)
                runner.read.assert_called_once_with()
                runner.session.click.assert_not_called()

    def test_calibrated_entry_npc_and_notice_targets(self):
        collapsed = activity(("科举", (260, 192, 38, 17)))
        self.assertEqual(expand_exam(collapsed), (430, 220, 28, 20))
        expanded = activity(("乡试", (260, 192, 38, 17)), ("日次数：0/1", (315, 216, 85, 17)),
                            ("前往", (430, 225, 30, 17)))
        self.assertEqual(township_card(expanded), (430, 225, 30, 17))
        completed = activity(("乡试", (260, 192, 38, 17)), ("日次数：1/1", (315, 216, 85, 17)))
        self.assertIsNone(township_card(completed))
        self.assertEqual(accept_exam(npc()), (610, 296, 100, 20))
        self.assertEqual(agree_notice(notice()), (530, 351, 50, 22))
        with self.assertRaises(QuizError):
            accept_exam(view(("省试考官", (625, 180, 90, 20)), ("我就是来考的", (610, 296, 100, 20))))
        with self.assertRaises(QuizError):
            agree_notice(view(("乡试考生须知", (330, 73, 155, 25)), ("同意", (530, 351, 50, 22))))

    def test_actual_right_column_card_expands_before_township_pickup(self):
        replay = json.loads((FIXTURES / "exam_entry_ocr.json").read_text(encoding="utf-8"))
        collapsed = DailyView(np.zeros((470, 834, 3), dtype=np.uint8),
                              [TextBlock(b["text"], b["score"], tuple(b["box"])) for b in replay["blocks"]])
        expanded = activity(("科举", (493, 113, 38, 17)), ("乡试", (260, 192, 38, 17)),
                            ("日次数：0/1", (315, 216, 85, 17)), ("前往", (430, 225, 30, 17)))
        dialog = npc()
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp)
            runner.sleep = MagicMock()
            runner.read = MagicMock(side_effect=[collapsed, expanded, expanded, dialog])
            self.assertIs(runner.open_exam(collapsed), dialog)
            self.assertEqual(runner.session.click.call_count, 2)
            x, y = runner.session.click.call_args_list[0].args
            self.assertTrue(663 < x < 691)
            self.assertTrue(218 < y < 239)
            x, y = runner.session.click.call_args_list[1].args
            self.assertTrue(430 < x < 460)
            self.assertTrue(225 < y < 242)

    def test_expand_relocates_arrow_when_card_changes_column(self):
        for old_x, new_x, target_left in ((260, 493, 663), (493, 260, 430)):
            with self.subTest(old_x=old_x, new_x=new_x), tempfile.TemporaryDirectory() as tmp:
                runner = self.runner(tmp)
                runner.sleep = MagicMock()
                initial = activity(("科举", (old_x, 192, 38, 17)))
                runner.read = MagicMock(return_value=activity(("科举", (new_x, 192, 38, 17))))
                runner.tap_target(initial, expand_exam)
                x, y = runner.session.click.call_args.args
                self.assertTrue(target_left < x < target_left + 28)
                self.assertTrue(220 < y < 240)

    def test_expand_rejects_ambiguous_card_or_already_expanded_page(self):
        pages = (activity(("科举", (260, 192, 38, 17)), ("科举", (493, 192, 38, 17))),
                 activity(("科举", (493, 113, 38, 17)), ("乡试", (260, 192, 38, 17))))
        with tempfile.TemporaryDirectory() as tmp:
            for page in pages:
                with self.subTest(blocks=page.blocks):
                    runner = self.runner(tmp)
                    runner.sleep = MagicMock()
                    with self.assertRaises(QuizError):
                        runner.tap_target(page, expand_exam)
                    runner.session.click.assert_not_called()

    def test_navigation_refreshes_target_after_pause_and_keeps_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp)
            initial = npc()
            fresh = view(("乡试考官", (625, 180, 90, 20)), ("我就是来考的", (620, 310, 105, 24)))
            runner.read = MagicMock(return_value=fresh)
            runner.sleep = MagicMock()
            with patch("exam_tasks.random.uniform", return_value=.45):
                runner.tap_target(initial, accept_exam)
            runner.sleep.assert_called_once_with(.45)
            x, y = runner.session.click.call_args.args
            self.assertTrue(620 < x < 725)
            self.assertTrue(310 < y < 334)

    def test_stop_stale_view_changed_page_or_size_never_taps(self):
        with tempfile.TemporaryDirectory() as tmp:
            for problem in ("stop", "stale", "page", "size"):
                with self.subTest(problem=problem):
                    runner = self.runner(tmp)
                    initial = npc()
                    changed = npc()
                    runner.sleep = MagicMock()
                    if problem == "stop":
                        runner.sleep.side_effect = DailyStopped()
                    elif problem == "stale":
                        initial.captured_at = time.monotonic() - 11
                    elif problem == "page":
                        changed = view(("我就是来考的", (610, 296, 100, 20)))
                    else:
                        changed.width, changed.height = 1668, 940
                    runner.read = MagicMock(return_value=changed)
                    with self.assertRaises((QuizError, DailyStopped)):
                        runner.tap_target(initial, accept_exam)
                    runner.session.click.assert_not_called()

    def test_full_calibrated_navigation_rechecks_every_input(self):
        world = view(("日常", (690, 82, 40, 20)), ("活动", (770, 82, 40, 20)))
        collapsed = activity(("科举", (260, 192, 38, 17)))
        expanded = activity(("乡试", (260, 192, 38, 17)), ("日次数：0/1", (315, 216, 85, 17)),
                            ("前往", (430, 225, 30, 17)))
        question = view(("第1/20题：岳阳楼", (250, 171, 200, 17)))
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp)
            events = []
            runner.sleep = MagicMock(side_effect=lambda seconds: events.append(("sleep", seconds)))
            runner.session.click.side_effect = lambda *_: events.append(("click",))
            pages = iter((world, collapsed, collapsed, expanded, expanded,
                          npc(), npc(), notice(), notice(), question))

            def read():
                events.append(("read",))
                return next(pages)

            runner.read = MagicMock(side_effect=read)
            self.assertIs(runner.prepare_exam(world), question)
            self.assertEqual(runner.session.click.call_count, 5)
            self.assertEqual(runner.read.call_count, 10)
            self.assertEqual([event[0] for event in events], ["sleep", "read", "click", "sleep", "read"] * 5)
            self.assertEqual([events[index + 1][1] for index, event in enumerate(events) if event[0] == "click"],
                             [1.0] * 5)
            pauses = [call.args[0] for call in runner.sleep.call_args_list[::2]]
            self.assertTrue(all(.3 <= pause <= 1 for pause in pauses))
            self.assertGreater(len(set(pauses)), 1)

    def test_stop_during_each_navigation_delay_skips_the_first_post_click_capture(self):
        initial_pages = (view(("日常", (690, 82, 40, 20)), ("活动", (770, 82, 40, 20))),
                         activity(("科举", (260, 192, 38, 17))),
                         activity(("乡试", (260, 192, 38, 17)), ("日次数：0/1", (315, 216, 85, 17)),
                                  ("前往", (430, 225, 30, 17))), npc(), notice())
        for initial in initial_pages:
            with self.subTest(blocks=initial.blocks), tempfile.TemporaryDirectory() as tmp:
                runner = self.runner(tmp)
                runner.read = MagicMock(return_value=initial)
                runner.save_metrics = MagicMock()

                def sleep(seconds):
                    if runner.session.click.called:
                        raise DailyStopped()

                runner.sleep = sleep
                self.assertEqual(runner.run()["reason"], "stopped")
                self.assertEqual(runner.read.call_count, 2)
                runner.session.click.assert_called_once()
                runner.answer_quiz.assert_not_called()

    def test_npc_notice_then_quiz_and_already_participated_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.runner(tmp)
            runner.tap_target = MagicMock()
            question = view(("第1/20题：岳阳楼", (250, 171, 200, 17)))
            runner.until = MagicMock(side_effect=[notice(), question])
            self.assertIs(runner.prepare_exam(npc()), question)
            self.assertEqual([call.args[1] for call in runner.tap_target.call_args_list], [accept_exam, agree_notice])
            self.assertTrue(question_visible(question))
            runner = self.runner(tmp)
            runner.sleep = MagicMock()
            runner.read = MagicMock(return_value=activity(("乡试", (260, 192, 38, 17)),
                                                         ("日次数：1/1", (315, 216, 85, 17))))
            result = runner.run()
            self.assertEqual(result["reason"], "needs_attention")
            self.assertEqual(result["submitted"], 0)
            runner.session.click.assert_not_called()
            runner.sleep.assert_not_called()


class ExamBackendTests(unittest.TestCase):
    def test_invalid_pacing_is_rejected_before_accessing_the_device(self):
        backend = DeviceBackend()
        for pause, poll in (((.4, .1), .1), ((.1, .3), 0.)):
            with self.subTest(pause=pause, poll=poll), patch.object(backend, "_need_session") as need_session:
                with self.assertRaises(QuizError):
                    backend.auto_exam(should_stop=lambda: False, input_pause_seconds=pause, poll_seconds=poll)
                need_session.assert_not_called()

    def test_real_shared_submission_loop_waits_for_delayed_refresh(self):
        first, first_fields = source(19)
        second, second_fields = source(20, overrides={"question": [
            TextBlock("第20/20题：洞庭湖位于我国哪个省？", .99, (250, 171, 300, 17))]})
        frames = [first.session.capture(), second.session.capture()]
        rois = first.layout.scaled(834, 470)
        state = (0, False, 0)

        def capture():
            nonlocal state
            index, is_pending, remaining = state
            if is_pending:
                state = (index, True, remaining - 1) if remaining else (1, False, 0)
            return frames[state[0]]

        def click(*point):
            nonlocal state
            self.assertTrue(session.execute)
            state = (state[0], True, 2)

        def ocr(image, roi, **kwargs):
            fields = first_fields if image is frames[0] else second_fields
            name = next((name for name, rect in rois.items() if rect == roi), None)
            if name is not None:
                return fields[name]
            x, y, w, h = roi
            return [block for blocks in fields.values() for block in blocks
                    if x <= block.box[0] + block.box[2] / 2 < x + w
                    and y <= block.box[1] + block.box[3] / 2 < y + h]

        session = NS(address="offline-exam", execute=False, capture=capture, click=MagicMock(side_effect=click), ocr=ocr)
        backend = DeviceBackend()
        backend.session = session
        with tempfile.TemporaryDirectory() as tmp:
            backend.cfg = {"account_scope": SCOPE, "runtime_dir": Path(tmp), "database": Path(tmp) / "quiz.sqlite3"}
            with patch("quiz_vision.record_revealed_feedback", return_value="awaiting_manual_feedback"), \
                    patch("exam_tasks.ExamRunner.sleep") as sleep:
                result = backend.auto_exam(should_stop=lambda: False, random_percentage=100)
            self.assertEqual(result["submitted"], 2)
            self.assertEqual(result["reason"], "needs_attention")
            self.assertEqual(session.click.call_count, 2)
            self.assertTrue(all(call.args == (.1,) for call in sleep.call_args_list))
            self.assertFalse(session.execute)

    def test_shared_options_fast_submission_and_execute_cleanup(self):
        reader, _ = source()
        backend = DeviceBackend()
        backend.session = reader.session
        with tempfile.TemporaryDirectory() as tmp:
            backend.cfg = {"account_scope": SCOPE, "runtime_dir": Path(tmp)}
            observation = reader.read()
            with patch("gui_backend.ExamRunner") as factory, patch.object(backend, "answer", return_value={"click_sent": True}) as answer:
                factory.return_value.run.side_effect = lambda: factory.call_args.kwargs["answer_quiz"](observation)
                backend.auto_exam(should_stop=lambda: False)
                self.assertEqual(answer.call_args.kwargs["input_pause_seconds"], (.1, .3))
                self.assertTrue(answer.call_args.kwargs["overlap_input_pause"])
                self.assertEqual(factory.call_args.kwargs["poll_seconds"], .1)
                backend.auto_exam(should_stop=lambda: False, random_percentage=40, use_ai=True,
                                  model="test-model", api_key="test-only", base_url="https://api.example.invalid/v1",
                                  allow_trial=True, max_daily_calls=7, input_pause_seconds=(.15, .45), poll_seconds=.07)
                self.assertEqual(answer.call_args.kwargs["input_pause_seconds"], (.15, .45))
                self.assertTrue(answer.call_args.kwargs["overlap_input_pause"])
                self.assertEqual(factory.call_args.kwargs["poll_seconds"], .07)
                self.assertTrue(answer.call_args.kwargs["fallback_to_random"])
                self.assertEqual(answer.call_args.kwargs["random_percentage"], 40)
                self.assertTrue(answer.call_args.kwargs["use_ai"])
                self.assertEqual(answer.call_args.kwargs["max_daily_calls"], 7)
                self.assertEqual(answer.call_args.kwargs["base_url"], "https://api.example.invalid/v1")
                self.assertIs(answer.call_args.kwargs["initial_observation"], observation)
                self.assertFalse(reader.session.execute)
                factory.return_value.run.side_effect = QuizError("failure")
                with self.assertRaises(QuizError):
                    backend.auto_exam(should_stop=lambda: False)
                self.assertFalse(reader.session.execute)


if __name__ == "__main__":
    unittest.main()
