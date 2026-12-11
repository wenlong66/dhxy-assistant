"""Real two-choice calibration and exam-only random recovery; no device or AI service."""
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

from exam_quiz import ExamQuizReader
from exam_tasks import ExamRunner
from gui_backend import DeviceBackend
from quiz_core import AIAnswer, QuizError, QuizStore
from quiz_vision import ReadError, TextBlock, answer_once
from test_exam import source


FIXTURES = Path(__file__).parent / "fixtures"


def actual_reader():
    replay = json.loads((FIXTURES / "exam_two_options_ocr.json").read_text(encoding="utf-8"))
    width, height = replay["size"]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    crop = np.asarray(Image.open(FIXTURES / "exam_two_options.png"))[:, :, ::-1]
    x, y = replay["crop_origin"]
    frame[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    fields = {tuple(replay["regions"][name]): [TextBlock(b["text"], b["score"], tuple(b["box"])) for b in blocks]
              for name, blocks in replay["fields"].items()}
    rechecks = {tuple(item["roi"]): [TextBlock(b["text"], b["score"], tuple(b["box"])) for b in item["blocks"]]
                for item in replay["label_rechecks"]}
    results = {**fields, **rechecks}
    session = NS(address="offline-exam-recovery", capture=MagicMock(return_value=frame), click=MagicMock(),
                 ocr=MagicMock(side_effect=lambda image, roi, **kw: results.get(tuple(roi), [])))
    return ExamQuizReader(session, "offline-exam-recovery")


class ExamCalibrationRecoveryTests(unittest.TestCase):
    def test_real_low_confidence_a_label_is_read_with_calibrated_crop(self):
        reader = actual_reader()
        observation = reader.read()
        self.assertTrue(observation.question.stem.startswith("第1/20题"))
        self.assertIn("电视遥控器", observation.question.stem)
        self.assertEqual(dict(observation.question.options), {"A": "不可以", "B": "可以"})
        self.assertTrue(observation.question.is_readable)
        reader.session.capture.assert_called_once()

    def test_exam_uses_verified_answer_and_does_not_add_wait_after_slow_recognition(self):
        reader = actual_reader()
        first = replace(reader.read(), captured_at=time.monotonic() - 1.)
        backend = DeviceBackend()
        backend.session = reader.session
        provider = MagicMock()
        sleep = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            backend.cfg = {"account_scope": first.question.scope, "runtime_dir": Path(tmp),
                           "database": Path(tmp) / "quiz.sqlite3"}
            store = QuizStore(backend.cfg["database"])
            try:
                store.learn_revealed_answer(first.question, "可以", "Offline verified-answer fixture")
            finally:
                store.close()
            with patch("gui_backend.ExamQuizReader", return_value=reader), \
                    patch("gui_backend.ExamRunner") as factory, \
                    patch("gui_backend.OpenAIProvider", return_value=provider), \
                    patch("gui_backend.answer_once", side_effect=lambda *args, **kwargs: answer_once(
                        *args, **kwargs, sleep=sleep)), \
                    patch("quiz_vision.record_revealed_feedback", return_value="awaiting_manual_feedback"):
                factory.return_value.run.side_effect = lambda: factory.call_args.kwargs["answer_quiz"](first)
                result = backend.auto_exam(should_stop=lambda: False, use_ai=True, model="offline",
                                           random_percentage=0, input_pause_seconds=(.2, .2), poll_seconds=.15)
            self.assertTrue(result["click_sent"])
            self.assertEqual(result["decision"]["origin"], "bank")
            self.assertEqual(result["decision"]["label"], "B")
            self.assertEqual(result["decision"]["answer_text"], "可以")
            provider.answer.assert_not_called()
            sleep.assert_not_called()
            self.assertEqual(reader.session.capture.call_count, 2)
            reader.session.click.assert_called_once()
            self.assertFalse(reader.session.execute)

    def test_real_two_choice_question_submits_once_with_fresh_check(self):
        reader = actual_reader()
        with tempfile.TemporaryDirectory() as tmp, patch("quiz_vision.record_revealed_feedback",
                                                       return_value="awaiting_manual_feedback"):
            store = QuizStore(":memory:")
            try:
                result = answer_once(reader, reader.session, store, execute=True, layout_confirmed=True,
                                     random_percentage=100, input_pause_seconds=(0, 0),
                                     fallback_to_random=True, receipt_dir=Path(tmp))
                self.assertTrue(result["click_sent"])
                self.assertEqual(reader.session.capture.call_count, 2)
                label = result["decision"]["label"]
                self.assertIn(label, "AB")
                left, top, width, height = reader.layout.scaled(1600, 900, "buttons")[label]
                x, y = reader.session.click.call_args.args
                self.assertTrue(left < x < left + width - 1)
                self.assertTrue(top < y < top + height - 1)
                with self.assertRaisesRegex(QuizError, "Submission guard"):
                    answer_once(reader, reader.session, store, execute=True, layout_confirmed=True,
                                random_percentage=100, input_pause_seconds=(0, 0),
                                fallback_to_random=True, receipt_dir=Path(tmp))
                reader.session.click.assert_called_once()
            finally:
                store.close()


class ExamStrategyRecoveryTests(unittest.TestCase):
    def submit(self, reader, store, folder, **options):
        return answer_once(reader, reader.session, store, execute=True, layout_confirmed=True,
                           input_pause_seconds=(0, 0), receipt_dir=Path(folder), **options)

    def test_ai_error_randomly_submits_without_retrying_ai(self):
        reader, _ = source(count=2)
        provider = MagicMock()
        provider.answer.side_effect = QuizError("provider unavailable")
        with tempfile.TemporaryDirectory() as tmp, patch("quiz_vision.record_revealed_feedback",
                                                       return_value="awaiting_manual_feedback"):
            store = QuizStore(":memory:")
            try:
                result = self.submit(reader, store, tmp, provider=provider, allow_trial=True,
                                     random_percentage=0, fallback_to_random=True)
                self.assertTrue(result["click_sent"])
                self.assertEqual(result["decision"]["origin"], "random")
                self.assertTrue(result["fallback_reason"])
                provider.answer.assert_called_once()
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 1)
                with self.assertRaisesRegex(QuizError, "Submission guard"):
                    self.submit(reader, store, tmp, provider=provider, allow_trial=True,
                                random_percentage=0, fallback_to_random=True)
                provider.answer.assert_called_once()
                reader.session.click.assert_called_once()
            finally:
                store.close()

    def test_abstention_ineligible_answer_and_daily_limit_fall_back(self):
        for reason in ("abstain", "ineligible", "daily_limit"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp, \
                    patch("quiz_vision.record_revealed_feedback", return_value="awaiting_manual_feedback"):
                reader, _ = source(count=2)
                provider = MagicMock()
                provider.answer.return_value = (AIAnswer("abstain", "", "Unknown", "offline") if reason == "abstain"
                                                else AIAnswer("answer", "湖北省", "Fixture", "offline"))
                store = QuizStore(":memory:")
                try:
                    result = self.submit(reader, store, tmp, provider=provider, random_percentage=0,
                                         max_daily_calls=0 if reason == "daily_limit" else 30,
                                         fallback_to_random=True)
                    self.assertTrue(result["click_sent"])
                    self.assertEqual(result["decision"]["origin"], "random")
                    if reason == "daily_limit":
                        provider.answer.assert_not_called()
                    else:
                        provider.answer.assert_called_once()
                finally:
                    store.close()

    def test_twenty_questions_finish_randomly_despite_ai_errors_and_quota(self):
        cases = [source(number, overrides={"question": [
            TextBlock(f"第{number}/20题：离线回归编号{number}应选择哪个答案？", .99, (250, 171, 370, 17))]})
                 for number in range(1, 21)]
        frames = [reader.session.capture() for reader, _ in cases]
        rois = cases[0][0].layout.scaled(834, 470)
        index = 0
        def click(*args):
            nonlocal index
            self.assertTrue(session.execute)
            index += 1
        def ocr(image, roi, **kwargs):
            fields = cases[next(i for i, frame in enumerate(frames) if image is frame)][1]
            name = next((name for name, box in rois.items() if box == roi), None)
            if name is not None:
                return fields[name]
            x, y, w, h = roi
            return [block for blocks in fields.values() for block in blocks
                    if x <= block.box[0] + block.box[2] / 2 < x + w
                    and y <= block.box[1] + block.box[3] / 2 < y + h]
        session = NS(address="offline-exam-recovery", execute=False, click=MagicMock(side_effect=click),
                     capture=lambda: frames[min(index, 19)], ocr=ocr)
        backend = DeviceBackend()
        backend.session = session
        provider = MagicMock()
        provider.answer.side_effect = QuizError("provider unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            backend.cfg = {"account_scope": "offline-exam-recovery", "runtime_dir": Path(tmp),
                           "database": Path(tmp) / "quiz.sqlite3"}
            with patch("gui_backend.OpenAIProvider", return_value=provider), \
                    patch("quiz_vision.record_revealed_feedback", return_value="awaiting_manual_feedback"):
                result = backend.auto_exam(should_stop=lambda: False, use_ai=True, model="offline",
                                           allow_trial=True, max_daily_calls=2, random_percentage=0)
            self.assertEqual(result["submitted"], 20)
            self.assertEqual(result["last_question"], 20)
            self.assertEqual(session.click.call_count, 20)
            self.assertEqual(provider.answer.call_count, 2)
            self.assertFalse(session.execute)
            store = QuizStore(backend.cfg["database"])
            try:
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM attempts WHERE submitted_at IS NOT NULL").fetchone()[0], 20)
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM answers WHERE status='verified'").fetchone()[0], 0)
            finally:
                store.close()

    def test_normal_answering_still_propagates_ai_errors(self):
        reader, _ = source(count=2)
        provider = MagicMock()
        provider.answer.side_effect = QuizError("provider unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            store = QuizStore(":memory:")
            try:
                with self.assertRaisesRegex(QuizError, "provider unavailable"):
                    self.submit(reader, store, tmp, provider=provider, random_percentage=0)
                reader.session.click.assert_not_called()
            finally:
                store.close()

    def test_stop_after_ai_failure_never_clicks_random_fallback(self):
        reader, _ = source(count=2)
        is_stopped = False
        def failed_answer(*args):
            nonlocal is_stopped
            is_stopped = True
            raise QuizError("provider unavailable")
        provider = NS(answer=MagicMock(side_effect=failed_answer))
        with tempfile.TemporaryDirectory() as tmp:
            store = QuizStore(":memory:")
            try:
                with self.assertRaisesRegex(QuizError, "cancelled"):
                    self.submit(reader, store, tmp, provider=provider, random_percentage=0,
                                fallback_to_random=True, should_stop=lambda: is_stopped)
                reader.session.click.assert_not_called()
            finally:
                store.close()

    def test_random_recovery_does_not_click_changed_question(self):
        reader, _ = source(count=2)
        first = reader.read()
        reader.read = MagicMock(side_effect=[first, source(2, count=2)[0].read()])
        provider = MagicMock()
        provider.answer.side_effect = QuizError("provider unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            store = QuizStore(":memory:")
            try:
                with self.assertRaises(ReadError):
                    self.submit(reader, store, tmp, provider=provider, random_percentage=0, fallback_to_random=True)
                reader.session.click.assert_not_called()
            finally:
                store.close()

    def test_post_click_errors_do_not_trigger_another_random_click(self):
        reader, _ = source(count=2)
        with tempfile.TemporaryDirectory() as tmp, patch("quiz_vision.record_revealed_feedback",
                                                       side_effect=QuizError("feedback capture failed")):
            store = QuizStore(":memory:")
            try:
                result = self.submit(reader, store, tmp, random_percentage=100, fallback_to_random=True)
                self.assertTrue(result["click_sent"])
                self.assertTrue(result["feedback_error"])
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM answers WHERE status='verified'").fetchone()[0], 0)
                with self.assertRaisesRegex(QuizError, "Submission guard"):
                    self.submit(reader, store, tmp, random_percentage=100, fallback_to_random=True)
                reader.session.click.assert_called_once()
            finally:
                store.close()

    def test_slow_strategy_recheck_restarts_fresh_instead_of_false_timeout(self):
        reader, _ = source(20)
        observation = reader.read()
        now = 0.0
        calls = 0
        def answer(observation):
            nonlocal now, calls
            calls += 1
            if calls == 1:
                now = 31.0
                raise ReadError("first capture expired during answer lookup")
            return {"click_sent": True}
        with tempfile.TemporaryDirectory() as tmp:
            runner = ExamRunner(reader.session, Path(tmp), lambda: False,
                                quiz_reader=reader, answer_quiz=answer)
            runner.sleep = MagicMock()
            with patch("exam_tasks.time.monotonic", side_effect=lambda: now), \
                    patch("exam_tasks.read_for_answer", return_value=observation):
                result = runner.answer_questions()
            self.assertEqual(result["last_question"], 20)
            self.assertEqual(result["submitted"], 1)
            self.assertEqual(calls, 2)

    def test_forward_progress_keeps_answering_current_question(self):
        reader, _ = source(18)
        with tempfile.TemporaryDirectory() as tmp:
            answer = MagicMock(return_value={"click_sent": True})
            runner = ExamRunner(reader.session, Path(tmp), lambda: False, quiz_reader=reader, answer_quiz=answer)
            runner.sleep = MagicMock()
            with patch("exam_tasks.read_for_answer", side_effect=[reader.read(), source(20)[0].read()]):
                result = runner.answer_questions()
            self.assertEqual(result["last_question"], 20)
            self.assertEqual(result["submitted"], 2)
            self.assertEqual(answer.call_count, 2)
            runner.sleep.assert_not_called()

    def test_persistent_unconfirmed_buttons_report_real_read_error(self):
        reader, _ = source()
        with tempfile.TemporaryDirectory() as tmp:
            runner = ExamRunner(reader.session, Path(tmp), lambda: False,
                                quiz_reader=reader, answer_quiz=MagicMock())
            runner.sleep = MagicMock()
            runner.emit = MagicMock()
            with patch("exam_tasks.time.monotonic", side_effect=[0, 0, 21]), \
                    patch("exam_tasks.read_for_answer", side_effect=ReadError("label_A missing")):
                with self.assertRaisesRegex(QuizError, "label_A missing"):
                    runner.answer_questions()
            runner.answer_quiz.assert_not_called()
            self.assertTrue(any("label_A missing" in call.args[0] for call in runner.emit.call_args_list))


if __name__ == "__main__":
    unittest.main()
