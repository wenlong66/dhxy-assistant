"""Offline tests for the GUI's headless service and cancellation boundary."""
import json
import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import gui_backend
from gui_backend import DeviceBackend, query_bank, save_local_settings
from quiz_core import AIAnswer, Decision, OpenAIProvider, Question, QuizError, QuizStore
from quiz_vision import Layout, Observation, ReadError, answer_once


class SettingsAndBankTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_config_stores_only_allowlisted_fields_not_key(self):
        target = self.base / "local.json"
        with patch.object(gui_backend, "LOCAL_CONFIG", target):
            data = {"adb_path": "C:/adb/adb.exe", "address": "127.0.0.1:5555",
                    "account_scope": "test:profile", "layout": "config/dali.layout.json"}
            save_local_settings(data)
            saved = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(saved["address"], data["address"])
            self.assertNotIn("OPENAI_API_KEY", saved)
            self.assertNotIn("api_key", saved)
            self.assertEqual(gui_backend.local_settings()["account_scope"], data["account_scope"])

    def test_ai_local_config_missing_valid_and_invalid(self):
        target = self.base / "ai.local.json"
        with patch.object(gui_backend, "LOCAL_AI_CONFIG", target):
            self.assertEqual(gui_backend.ai_settings(), {"model": "", "api_key": ""})
            target.write_text(json.dumps({"model": " test-model ", "api_key": " test-key "}), encoding="utf-8-sig")
            self.assertEqual(gui_backend.ai_settings(), {"model": "test-model", "api_key": "test-key"})
            for content in ("{", "[]", '{"model": "test-model"}', '{"model": "", "api_key": "secret"}',
                            '{"model": 1, "api_key": "secret"}'):
                target.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(QuizError) as error:
                    gui_backend.ai_settings()
                self.assertNotIn("secret", str(error.exception))

    def test_ai_local_config_supports_optional_base_url_without_rewriting_file(self):
        target = self.base / "ai.local.json"
        content = json.dumps({"model": " test-model ", "api_key": " test-key ",
                              "base_url": " https://api.example.invalid/v1/ "})
        target.write_text(content, encoding="utf-8")
        with patch.object(gui_backend, "LOCAL_AI_CONFIG", target):
            self.assertEqual(gui_backend.ai_settings(), {"model": "test-model", "api_key": "test-key",
                                                        "base_url": "https://api.example.invalid/v1"})
        self.assertEqual(target.read_text(encoding="utf-8"), content)

    def test_ai_local_config_rejects_bad_base_url_without_exposing_values(self):
        target = self.base / "ai.local.json"
        for base_url in ("", 42, "not-a-url", "https://user:private-value@example.invalid/v1",
                         "https://example.invalid/v1?key=private-value"):
            with self.subTest(base_url=base_url), patch.object(gui_backend, "LOCAL_AI_CONFIG", target):
                target.write_text(json.dumps({"model": "test-model", "api_key": "private-value",
                                              "base_url": base_url}), encoding="utf-8")
                with self.assertRaises(QuizError) as error:
                    gui_backend.ai_settings()
                self.assertNotIn("private-value", str(error.exception))

    def test_config_unknown_key_cannot_be_saved(self):
        target = self.base / "local.json"
        with patch.object(gui_backend, "LOCAL_CONFIG", target):
            with self.assertRaises(QuizError):
                save_local_settings({"address": "127.0.0.1:5555", "api_key": "SENSITIVE"})
            self.assertFalse(target.exists())

    def test_bank_scoped_search_is_read_only_and_escaped(self):
        db = self.base / "中文.sqlite3"
        store = QuizStore(db)
        with store.transaction() as tx:
            tx.execute("INSERT INTO answers(qkey,scope,stem,options_json,answer_text,status,updated_at) VALUES(?,?,?,?,?,?,?)",
                       ("key-a", "profile-a", "100% 正确的是", "{}", "选项A", "verified", "2026-01-01"))
            tx.execute("INSERT INTO answers(qkey,scope,stem,options_json,answer_text,status,updated_at) VALUES(?,?,?,?,?,?,?)",
                       ("key-b", "profile-b", "别的题", "{}", "选项B", "candidate", "2026-01-01"))
        store.close()
        rows = query_bank(db, "profile-a", "100%")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["qkey"], "key-a")
        self.assertEqual(query_bank(db, "profile-a", "100_"), [])
        self.assertEqual(query_bank(db, "profile-b")[0]["qkey"], "key-b")
        self.assertEqual(query_bank(self.base / "missing.db", "profile-a"), [])

    def test_openai_explicit_secret_is_not_from_env(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-key"}):
            provider = OpenAIProvider("fake-model", api_key="in-memory-secret")
            self.assertEqual(provider._api_key, "in-memory-secret")
            self.assertEqual(os.environ["OPENAI_API_KEY"], "environment-key")


class FakeSession:
    def __init__(self, cfg, *, execute=False):
        self.cfg = cfg
        self.execute = execute
        self.address = "127.0.0.1:5555"
        self.closed = False
        self.connected = False
        self.click_count = 0

    def device_list(self):
        return [{"name": "Mock", "adb_path": "adb", "address": "127.0.0.1:5555"}]

    def connect(self):
        self.connected = True
        return self

    def capture(self):
        import numpy as np
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def click(self, x, y):
        if not self.execute:
            raise QuizError("Not executable")
        self.click_count += 1

    def close(self):
        self.closed = True


class BackendSessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.cfg = {
            "database": self.base / "quiz.sqlite3", "runtime_dir": self.base / "maa",
            "layout": Path(gui_backend.ROOT) / "config/dali.layout.json",
            "account_scope": "test-profile", "timeout_seconds": 4,
            "adb_path": "", "address": ""
        }
        self.backend = DeviceBackend(session_factory=FakeSession)
        self.backend._config = lambda: self.cfg
        self.addCleanup(self.backend.shutdown)

    def test_connect_capture_disconnect_without_click(self):
        self.assertEqual(len(self.backend.devices()), 1)
        self.assertEqual(self.backend.connect()["address"], "127.0.0.1:5555")
        p = self.backend.capture()
        self.assertEqual((p["width"], p["height"]), (1280, 720))
        self.assertTrue(p["png"].startswith(b"\x89PNG"))
        self.assertEqual(self.backend.session.click_count, 0)
        self.assertTrue(self.cfg["database"].with_suffix(".device.lock").exists())
        with self.assertRaises(QuizError):
            self.backend.connect()
        self.backend.disconnect()
        self.assertFalse(self.cfg["database"].with_suffix(".device.lock").exists())

    def test_feedback_cannot_verify_unsubmitted_attempt(self):
        store = QuizStore(self.cfg["database"])
        q = Question("第1/10题:什么？", tuple((k, v) for k, v in zip("ABCD", ["甲", "乙", "丙", "丁"])), "instance", scope="test-profile")
        with store.transaction() as db:
            db.execute("INSERT INTO answers(qkey,scope,stem,options_json,answer_text,status,updated_at) VALUES(?,?,?,?,?,?,?)",
                       (q.key, q.scope, q.stem, '{}', '甲', 'candidate', '2026-01-01'))
        decision = store.resolve(q)
        store.close()
        with self.assertRaises(QuizError):
            self.backend.feedback(decision.attempt_id, "correct", "I saw correct")

    def test_random_answer_ignores_ai_configuration(self):
        self.backend.connect()
        with patch.object(gui_backend, "OpenAIProvider") as provider, patch.object(
            gui_backend, "answer_once", return_value={"click_sent": False}
        ) as answer:
            self.backend.answer(random_answer=True, use_ai=True, model="")
        provider.assert_not_called()
        self.assertTrue(answer.call_args.kwargs["random_answer"])
        self.assertIsNone(answer.call_args.kwargs["provider"])
        self.assertFalse(self.backend.session.execute)

    def test_daily_dali_reuses_random_quiz_and_restores_input_for_daily_navigation(self):
        self.backend.connect()
        progress = MagicMock()
        stopped = lambda: False
        def answer(**options):
            self.backend.session.execute = False
            return {"reason": "completed", "submitted": 10}
        with patch.object(gui_backend, "DailyRunner") as runner, \
                patch.object(self.backend, "auto_answer", side_effect=answer) as auto, \
                patch.object(gui_backend, "OpenAIProvider") as provider:
            def run(selected):
                self.assertEqual(selected, ["大理寺答题"])
                result = runner.call_args.kwargs["answer_quiz"](progress)
                self.assertEqual(result, {"reason": "completed", "submitted": 10})
                self.assertTrue(self.backend.session.execute)
                return {"reason": "completed", "completed": selected, "pending": []}
            runner.return_value.run.side_effect = run
            result = self.backend.auto_daily(selected=["大理寺答题"], should_stop=stopped)
        self.assertEqual(result["reason"], "completed")
        auto.assert_called_once_with(random_percentage=0, use_ai=False, model="", api_key="", base_url=None,
                                     max_daily_calls=30, allow_trial=False, input_pause_seconds=(.1, .3), poll_seconds=.1,
                                     should_stop=stopped, on_result=progress)
        provider.assert_not_called()
        self.assertFalse(self.backend.session.execute)

    def test_custom_quiz_pacing_reaches_submission_and_refresh_poll(self):
        self.backend.connect()
        with patch.object(gui_backend, "DailyRunner"), patch.object(gui_backend, "UnifiedQuizReader") as reader, \
                patch.object(self.backend, "answer", return_value={"click_sent": True}) as answer, \
                patch("gui_backend.time.sleep") as sleep:
            reader.return_value.read.side_effect = [ReadError("refreshing"), self.auto_frame(1, 1)]
            result = self.backend.auto_answer(should_stop=lambda: False,
                                             input_pause_seconds=(.05, .15), poll_seconds=.07)
        self.assertEqual(result["submitted"], 1)
        self.assertEqual(answer.call_args.kwargs["input_pause_seconds"], (.05, .15))
        self.assertTrue(answer.call_args.kwargs["overlap_input_pause"])
        self.assertNotIn("poll_seconds", answer.call_args.kwargs)
        sleep.assert_called_once_with(.07)

    def test_long_custom_quiz_poll_can_be_stopped_without_waiting_whole_interval(self):
        self.backend.connect()
        stopped = False
        def stop_after_first_chunk(seconds):
            nonlocal stopped
            stopped = True
        with patch.object(gui_backend, "DailyRunner"), patch.object(gui_backend, "UnifiedQuizReader") as reader, \
                patch.object(self.backend, "answer") as answer, \
                patch("gui_backend.time.sleep", side_effect=stop_after_first_chunk) as sleep:
            reader.return_value.read.side_effect = ReadError("refreshing")
            result = self.backend.auto_answer(should_stop=lambda: stopped, poll_seconds=2.)
        self.assertEqual(result, {"submitted": 0, "reason": "stopped"})
        sleep.assert_called_once_with(.1)
        reader.return_value.read.assert_called_once()
        answer.assert_not_called()

    def test_invalid_quiz_pacing_is_rejected_before_device_access(self):
        for pause, poll in (((1., .2), .2), ((0., 6.), .2), ((float("nan"), 1.), .2),
                            ((0., 1.), 0.), ((0., 1.), float("inf")), ((0., 1.), True)):
            with self.subTest(pause=pause, poll=poll):
                for command, extra in ((self.backend.auto_answer, {}),
                                       (self.backend.auto_daily, {"selected": ["大理寺答题"]}),
                                       (self.backend.auto_ring, {})):
                    with self.assertRaisesRegex(QuizError, "等待|间隔"):
                        command(should_stop=lambda: False, input_pause_seconds=pause, poll_seconds=poll, **extra)

    def test_daily_task_interval_maximum_is_forwarded_to_runner(self):
        self.backend.connect()
        with patch.object(gui_backend, "DailyRunner") as runner:
            self.backend.auto_daily(selected=["师门任务"], should_stop=lambda: False, task_interval_max=75)
        self.assertEqual(runner.call_args.kwargs["task_interval_max"], 75)
        self.assertFalse(self.backend.session.execute)

    def test_mixed_ai_options_reach_provider_and_daily_quiz(self):
        self.backend.connect()
        with patch.object(gui_backend, "OpenAIProvider") as provider, \
                patch.object(gui_backend, "answer_once", return_value={"click_sent": False}) as answer:
            self.backend.answer(use_ai=True, model="test-model", api_key="test-key",
                                base_url="https://api.example.invalid/v1", random_percentage=40, allow_trial=True)
        provider.assert_called_once_with(model="test-model", api_key="test-key",
                                         base_url="https://api.example.invalid/v1")
        self.assertEqual(answer.call_args.kwargs["random_percentage"], 40)
        self.assertFalse(answer.call_args.kwargs["overlap_input_pause"])
        with patch.object(gui_backend, "DailyRunner") as runner, \
                patch.object(self.backend, "auto_answer", return_value={"reason": "completed"}) as auto:
            runner.return_value.run.side_effect = lambda _: runner.call_args.kwargs["answer_quiz"](None)
            self.backend.auto_daily(selected=["大理寺答题"], should_stop=lambda: False,
                                    random_percentage=40, use_ai=True, model="test-model", api_key="test-key",
                                    base_url="https://api.example.invalid/v1", input_pause_seconds=(.1, .3), poll_seconds=.07)
        self.assertEqual(auto.call_args.kwargs["input_pause_seconds"], (.1, .3))
        self.assertEqual(auto.call_args.kwargs["poll_seconds"], .07)
        self.assertEqual(auto.call_args.kwargs["base_url"], "https://api.example.invalid/v1")
        self.assertTrue(auto.call_args.kwargs["use_ai"])
        self.assertEqual(auto.call_args.kwargs["random_percentage"], 40)
        self.assertEqual(auto.call_args.kwargs["api_key"], "test-key")

    def test_ring_quiz_forwards_custom_base_url_to_shared_answer(self):
        self.backend.connect()
        with patch.object(gui_backend, "RingRunner") as runner, \
                patch.object(self.backend, "answer", return_value={"click_sent": True}) as answer:
            runner.return_value.run.side_effect = lambda: runner.call_args.kwargs["answer_quiz"]()
            self.backend.auto_ring(should_stop=lambda: False, use_ai=True, model="test-model", api_key="test-key",
                                   base_url="https://api.example.invalid/v1", input_pause_seconds=(.1, .3), poll_seconds=.07)
        self.assertEqual(answer.call_args.kwargs["input_pause_seconds"], (.1, .3))
        self.assertEqual(runner.call_args.kwargs["quiz_poll_seconds"], .07)
        self.assertEqual(answer.call_args.kwargs["base_url"], "https://api.example.invalid/v1")
        self.assertTrue(answer.call_args.kwargs["overlap_input_pause"])
        self.assertFalse(self.backend.session.execute)

    def test_guard_uses_the_shared_layout_reader_without_task_title(self):
        self.backend.connect()
        with patch.object(gui_backend, "UnifiedQuizReader") as reader:
            result = self.backend.guard()
        self.assertTrue(result["matched"])
        reader.return_value.read.assert_called_once_with()

    def auto_frame(self, number, total=3):
        question = Question(f"第{number}/{total}题:测试{number}？", (("A", "甲"), ("B", "乙")), f"frame-{number}")
        return Observation(question, (834, 470), {"A": (277, 250, 172, 58), "B": (462, 250, 173, 58)}, time.monotonic())

    def test_daily_ai_native_https_answer_reaches_single_guarded_submission(self):
        import io
        import ssl
        from urllib import request
        self.backend.connect()
        response = {"status": "completed", "output": [{"type": "message", "content": [{
            "type": "output_text", "text": json.dumps({"decision": "answer", "answer_text": "甲",
                                                       "reason_summary": "offline fixture"})}]}]}
        progress = MagicMock()
        with patch.object(gui_backend, "DailyRunner") as runner, \
                patch.object(gui_backend, "UnifiedQuizReader") as reader, \
                patch("quiz_core.request.build_opener") as opener, \
                patch.object(gui_backend, "answer_once", side_effect=lambda *args, **kwargs: answer_once(
                    *args, sleep=lambda _: None, **kwargs)):
            runner.return_value.run.side_effect = lambda _: runner.call_args.kwargs["answer_quiz"](progress)
            reader.return_value.read.side_effect = lambda: self.auto_frame(1, 1)
            opener.return_value.open.return_value = io.StringIO(json.dumps(response))
            options = {"use_ai": True, "model": "test-model", "api_key": "test-key",
                       "base_url": "https://api.example.invalid/v1", "random_percentage": 0}
            result = self.backend.auto_daily(selected=["大理寺答题"], should_stop=lambda: False, **options)
            self.assertEqual(result, {"reason": "completed", "submitted": 1})
            self.assertEqual(self.backend.session.click_count, 1)
            self.assertEqual(progress.call_args.args[0]["decision"]["origin"], "openai")
            handlers = opener.call_args.args
            self.assertTrue(any(isinstance(handler, request.HTTPSHandler)
                                and handler._context.verify_mode == ssl.CERT_REQUIRED
                                and handler._context.check_hostname for handler in handlers))
            self.assertEqual(opener.return_value.open.call_args.args[0].full_url,
                             "https://api.example.invalid/v1/responses")
            with self.assertRaises(QuizError):
                self.backend.answer(execute=True, layout_confirmed=True, allow_trial=True,
                                    reader=reader.return_value, **options)
            self.assertEqual(self.backend.session.click_count, 1)
            opener.return_value.open.assert_called_once()
        self.assertFalse(self.backend.session.execute)

    def test_auto_ten_questions_with_real_submission_guards_and_store(self):
        for random_answer in (True, False):
            with self.subTest(random=random_answer):
                self.cfg["database"] = self.base / f"auto-{random_answer}.sqlite3"
                self.backend.connect()
                provider = MagicMock()
                provider.answer.side_effect = lambda question, rejected, image=None: AIAnswer(
                    "answer", dict(question.options)["A"], "Offline fixture", "test-model")
                if not random_answer:
                    store = QuizStore(self.cfg["database"])
                    first = store.resolve(self.auto_frame(1, 10).question, provider)
                    store.feedback(first.attempt_id, "correct", "Offline cache fixture")
                    store.close()
                    provider.answer.reset_mock()
                progress = []
                with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
                    gui_backend, "OpenAIProvider", return_value=provider
                ), patch.object(gui_backend, "answer_once", side_effect=lambda *args, **kw: answer_once(
                    *args, sleep=lambda _: None, **kw
                )) as submit:
                    reader.return_value.read.side_effect = lambda: self.auto_frame(self.backend.session.click_count + 1, 10)
                    result = self.backend.auto_answer(random_answer=random_answer, model="test-model", layout_confirmed=False,
                                                     should_stop=lambda: False, on_result=progress.append)
                    self.assertTrue(all(call.kwargs["input_pause_seconds"] == (0.1, 0.3)
                                        and call.kwargs["overlap_input_pause"] for call in submit.call_args_list))
                self.assertEqual(result, {"submitted": 10, "reason": "completed"})
                self.assertEqual(self.backend.session.click_count, 10)
                self.assertEqual([r["question_number"] for r in progress], list(range(1, 11)))
                self.assertEqual(provider.answer.call_count, 0)
                self.assertFalse(self.backend.session.execute)
                store = QuizStore(self.cfg["database"])
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM attempts WHERE submitted_at IS NOT NULL").fetchone()[0], 10)
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM answers WHERE status='verified'").fetchone()[0], 0 if random_answer else 1)
                store.close()
                self.backend.disconnect()

    def test_auto_popup_without_question_number_uses_shared_strategy_once(self):
        self.backend.connect()
        popup = self.auto_frame(1, 1)
        popup = Observation(Question("普通任务弹窗题目？", (("A", "甲"), ("B", "乙")), "popup"),
                            popup.size, popup.buttons, popup.captured_at)
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, \
                patch.object(self.backend, "answer", return_value={"click_sent": True}) as answer:
            reader.return_value.read.return_value = popup
            result = self.backend.auto_answer(random_percentage=50, should_stop=lambda: False)
        self.assertEqual(result, {"submitted": 1, "reason": "completed"})
        self.assertEqual(answer.call_args.kwargs["random_percentage"], 50)
        self.assertFalse(answer.call_args.kwargs["use_ai"])
        self.assertEqual(answer.call_args.kwargs["expected_view_token"], popup.question.view_token)

    def test_auto_tolerates_transient_ocr_failure_before_submitting(self):
        self.backend.connect()
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            self.backend, "answer", return_value={"click_sent": True}
        ) as answer, patch("gui_backend.time.sleep") as sleep:
            reader.return_value.read.side_effect = [QuizError("transition"), self.auto_frame(1, 1)]
            self.assertEqual(self.backend.auto_answer(random_answer=True, layout_confirmed=True,
                                                     should_stop=lambda: False)["submitted"], 1)
            answer.assert_called_once()
            sleep.assert_called_once_with(0.1)

    def test_auto_retries_post_ai_ocr_failure_without_rebilling_or_double_click(self):
        self.backend.connect()
        frame = self.auto_frame(1, 1)
        reads = 0
        def read():
            nonlocal reads
            reads += 1
            if reads == 2:
                raise ReadError("temporary unreadable frame after AI returned")
            return frame
        provider = MagicMock()
        provider.answer.return_value = AIAnswer("answer", "甲", "Offline fixture", "test-model")
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            gui_backend, "OpenAIProvider", return_value=provider
        ), patch.object(gui_backend, "answer_once", side_effect=lambda *args, **kw: answer_once(
            *args, sleep=lambda _: None, **kw
        )), patch("gui_backend.time.sleep") as sleep:
            reader.return_value.read.side_effect = read
            result = self.backend.auto_answer(random_answer=False, use_ai=True, allow_trial=True,
                                              model="test-model", should_stop=lambda: False)
        sleep.assert_called_once_with(0.1)
        self.assertEqual(result["submitted"], 1)
        self.assertEqual(reads, 4)
        self.assertEqual(provider.answer.call_count, 1)
        self.assertEqual(self.backend.session.click_count, 1)
        self.assertFalse(self.backend.session.execute)

    def test_auto_waits_for_new_question_and_finishes_last(self):
        self.backend.connect()
        frames = [self.auto_frame(n) for n in (1, 1, 2, 2, 3)]
        results = []
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            self.backend, "answer", side_effect=lambda **kw: {"click_sent": True}
        ) as answer, patch("gui_backend.time.sleep") as sleep:
            reader.return_value.read.side_effect = frames
            result = self.backend.auto_answer(random_answer=True, layout_confirmed=True,
                                             should_stop=lambda: False, on_result=results.append)
        self.assertEqual([call.args for call in sleep.call_args_list], [(0.1,), (0.1,)])
        self.assertEqual(result["submitted"], 3)
        self.assertEqual(result["reason"], "completed")
        self.assertEqual(answer.call_count, 3)
        self.assertEqual([r["question_number"] for r in results], [1, 2, 3])
        self.assertTrue(all(not c.kwargs["use_ai"] for c in answer.call_args_list))
        self.assertEqual(answer.call_args_list[0].kwargs["expected_view_token"], frames[0].question.view_token)

    def test_auto_nonrandom_uses_verified_bank_then_random_without_ai(self):
        self.backend.connect()
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            self.backend, "answer", return_value={"click_sent": True}
        ) as answer:
            reader.return_value.read.return_value = self.auto_frame(1, 1)
            self.backend.auto_answer(random_answer=False, model="test-model", layout_confirmed=True,
                                     should_stop=lambda: False)
        self.assertFalse(answer.call_args.kwargs["use_ai"])
        self.assertEqual(answer.call_args.kwargs["random_percentage"], 0)
        self.assertTrue(answer.call_args.kwargs["execute"])

    def test_auto_stop_prevents_next_question_submission(self):
        self.backend.connect()
        stopped = False
        def on_result(result):
            nonlocal stopped
            stopped = True
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            self.backend, "answer", return_value={"click_sent": True}
        ) as answer:
            reader.return_value.read.return_value = self.auto_frame(1)
            result = self.backend.auto_answer(random_answer=True, layout_confirmed=True,
                                             should_stop=lambda: stopped, on_result=on_result)
        self.assertEqual(result, {"submitted": 1, "reason": "stopped"})
        answer.assert_called_once()

    def test_auto_stops_on_skipped_question_and_on_no_answer(self):
        self.backend.connect()
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            self.backend, "answer", side_effect=lambda **kw: {"click_sent": True}
        ) as answer:
            reader.return_value.read.side_effect = [self.auto_frame(1), self.auto_frame(3)]
            with self.assertRaisesRegex(QuizError, "题号"):
                self.backend.auto_answer(random_answer=True, layout_confirmed=True, should_stop=lambda: False)
            self.assertEqual(answer.call_count, 1)
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            self.backend, "answer", return_value={"click_sent": False, "decision": {"status": "needs_review"}}
        ) as answer:
            reader.return_value.read.return_value = self.auto_frame(1)
            with self.assertRaisesRegex(QuizError, "可提交"):
                self.backend.auto_answer(random_answer=True, layout_confirmed=True, should_stop=lambda: False)
            answer.assert_called_once()

    def test_auto_times_out_without_repeating_click(self):
        self.backend.connect()
        frame = self.auto_frame(1)
        with patch.object(gui_backend, "UnifiedQuizReader") as reader, patch.object(
            self.backend, "answer", return_value={"click_sent": True}
        ) as answer, patch.object(gui_backend.DailyRunner, "start_view"), patch("gui_backend.time.sleep"), patch(
            "gui_backend.time.monotonic", side_effect=[0, 0, 0, 10]
        ):
            reader.return_value.read.return_value = frame
            with self.assertRaisesRegex(QuizError, "等待"):
                self.backend.auto_answer(random_answer=True, layout_confirmed=True, should_stop=lambda: False)
            answer.assert_called_once()


class CancellationTests(unittest.TestCase):
    def test_cancel_after_api_response_prevents_game_click(self):
        cancelled = False
        q = Question("第1/10题:什么？", tuple((k, v) for k, v in zip("ABCD", ["甲", "乙", "丙", "丁"])), "instance")
        obs = Observation(q, (1280, 720), {k: (x * 200, 500, 180, 70) for x, k in enumerate("ABCD")}, time.monotonic())

        class Reader:
            def read(self):
                return obs

        class Store:
            def resolve(self, question, provider, **kwargs):
                nonlocal cancelled
                cancelled = True
                return Decision(q.key, q.view_token, "甲", "A", "candidate", "openai", "", "some-id", True)

            def claim_submission(self, *args):
                raise AssertionError("Cancellation must happen before submission claim")

        class Session:
            def click(self, *args):
                raise AssertionError("Cancellation must prevent all clicks")

        with self.assertRaisesRegex(QuizError, "cancelled"):
            answer_once(Reader(), Session(), Store(), provider=object(), execute=True,
                        layout_confirmed=True, allow_trial=True,
                        should_stop=lambda: cancelled, sleep=lambda _: None)

    def test_cancel_before_work_never_calls_provider(self):
        class Reader:
            def read(self):
                raise AssertionError("Cancelled before screenshot")
        with self.assertRaisesRegex(QuizError, "cancelled"):
            answer_once(Reader(), object(), object(), should_stop=lambda: True)


if __name__ == "__main__":
    unittest.main()
