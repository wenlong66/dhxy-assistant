"""Choice-popup OCR tests; sanitized real OCR replay and synthetic safety cases."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from maa_adapter import ROOT
from quiz_core import QuizError, QuizStore, digest
from quiz_vision import Layout, Observation, ReadError, TextBlock, answer_once, assert_same
from ring_quiz import RingQuizReader, UnifiedQuizReader


STEM = '“海上生明月,天涯共此时”是谁的诗句?'
TITLE = "200环任务链(91/200)"
SCOPE = "synthetic-account:ring200"
FIXTURE = Path(__file__).parent / "fixtures/popup_quiz_ocr.json"


def fields(count=3, *, title=TITLE):
    layout = Layout.load(ROOT / "config/ring.layout.json")
    text = {"question": STEM,
            **{f"label_{k}": k for k in "ABCD"[:count]},
            **{f"option_{k}": v for k, v in zip("ABCD"[:count], ("张九龄", "杜牧", "李白", "王维"))}}
    return {**{name: [TextBlock(value, .99, tuple(layout.data["regions"][name]))]
               for name, value in text.items()},
            "title": [TextBlock(title, .99, (676, 104, 152, 24))]}


def reader(data=None, *, device="offline-device", scope=SCOPE, size=(834, 470), frames=None):
    layout = Layout.load(ROOT / "config/ring.layout.json")
    scale_x, scale_y = size[0] / layout.width, size[1] / layout.height
    rois = {name: (round(x * scale_x), round(y * scale_y), round(w * scale_x), round(h * scale_y))
            for name, (x, y, w, h) in layout.data["regions"].items()}
    frame = NS(shape=(size[1], size[0], 3), fields=fields() if data is None else data)
    session = NS(address=device, capture=MagicMock(side_effect=frames) if frames else lambda: frame,
                 click=MagicMock(), ocr=MagicMock(side_effect=lambda image, roi, **kw: image.fields.get(
                     next(name for name, rect in rois.items() if rect == roi), [])))
    return RingQuizReader(session, scope)


class RingQuizTests(unittest.TestCase):
    def test_real_two_option_popup_reaches_auto_submission_despite_blank_dash(self):
        import gui_backend
        replay = json.loads((FIXTURE.parent / "popup_two_options_ocr.json").read_text(encoding="utf-8"))
        size = tuple(replay["size"])
        rois = Layout.load(ROOT / "config/ring.layout.json").scaled(*size)
        data = {name: [TextBlock(b["text"], b["score"], tuple(b["box"])) for b in blocks]
                for name, blocks in replay["fields"].items()}
        frame = NS(shape=(size[1], size[0], 3))
        session = NS(address="offline-two-options", execute=False, capture=MagicMock(return_value=frame),
                     click=MagicMock(), ocr=lambda image, roi, **kwargs: data.get(
                         next((name for name, rect in rois.items() if roi == rect), ""), []))
        backend = gui_backend.DeviceBackend()
        backend.session = session
        with tempfile.TemporaryDirectory() as folder:
            backend.cfg = {"account_scope": SCOPE, "layout": ROOT / "config/dali.layout.json",
                           "database": Path(folder) / "quiz.sqlite3", "runtime_dir": Path(folder),
                           "timeout_seconds": 2}
            with patch.object(gui_backend.DailyRunner, "start_view"), \
                    patch("gui_backend.answer_once", side_effect=lambda *args, **kwargs: answer_once(
                        *args, **kwargs, sleep=lambda _: None)):
                result = backend.auto_answer(random_percentage=100, should_stop=lambda: False)
        self.assertEqual(result, {"submitted": 1, "reason": "completed"})
        session.click.assert_called_once()
        x, y = session.click.call_args.args
        boxes = Layout.load(ROOT / "config/ring.layout.json").scaled(*size, "buttons")
        self.assertTrue(any(left < x < left + width and top < y < top + height
                            for key, (left, top, width, height) in boxes.items() if key in "AB"))
        self.assertFalse(session.execute)

    def test_low_confidence_real_or_trusted_punctuation_option_is_not_ignored(self):
        layout = Layout.load(ROOT / "config/ring.layout.json")
        source = fields(2)
        for text, score in (("读不清的选项", .1), ("-", .99), ("C", .2)):
            data = {**source, "option_C": [TextBlock(text, score, tuple(layout.data["regions"]["option_C"]))]}
            with self.subTest(text=text, score=score), self.assertRaises(ReadError):
                reader(data).read()

    def test_actual_ocr_replay_without_task_title_or_counter(self):
        replay = json.loads(FIXTURE.read_text(encoding="utf-8"))
        layout = Layout.load(ROOT / "config/ring.layout.json")
        size = tuple(replay["size"])
        regions = layout.scaled(*size)
        data = {name: [TextBlock(b["text"], b["score"], tuple(b["box"])) for b in blocks]
                for name, blocks in replay["fields"].items()}
        session = NS(address="offline", capture=lambda: NS(shape=(size[1], size[0], 3)),
                     ocr=lambda frame, roi, **kwargs: data[next(name for name, rect in regions.items()
                                                              if roi == rect)])
        observed = RingQuizReader(session, SCOPE).read()
        self.assertEqual(dict(observed.question.options), {"A": "杨贵妃", "B": "欧阳修", "C": "苏轼"})
        self.assertIn("一骑红尘妃子笑", observed.question.stem)
        self.assertEqual(set(observed.buttons), set("ABC"))

    def test_unified_reader_chooses_popup_layout_without_a_second_capture(self):
        source = reader()
        source.session.capture = MagicMock(wraps=source.session.capture)
        ocr = source.session.ocr.side_effect
        popup_rois = set(source.layout.scaled(834, 470).values())
        source.session.ocr.side_effect = lambda frame, roi, **kwargs: ocr(frame, roi, **kwargs) if roi in popup_rois else []
        shared = UnifiedQuizReader(source.session, Layout.load(ROOT / "config/dali.layout.json"), SCOPE)
        observed = shared.read()
        self.assertEqual(observed.question.stem, STEM)
        source.session.capture.assert_called_once()
        self.assertEqual(observed.buttons, {k: rect for k, rect in source.layout.scaled(834, 470, "buttons").items()
                                          if k in "ABC"})

    def test_fast_reject_wrong_layout_saves_ocr_without_skipping_two_fresh_reads(self):
        source = reader()
        source.session.capture = MagicMock(wraps=source.session.capture)
        original_ocr = source.session.ocr.side_effect
        popup_rois = set(source.layout.scaled(834, 470).values())
        source.session.ocr.side_effect = lambda frame, roi, **kwargs: (
            original_ocr(frame, roi, **kwargs) if roi in popup_rois else [])
        shared = UnifiedQuizReader(source.session, Layout.load(ROOT / "config/dali.layout.json"), SCOPE)
        first, final = shared.read(), shared.read()
        assert_same(first, final)
        self.assertEqual(first.question.stem, STEM)
        self.assertEqual(source.session.capture.call_count, 2)
        self.assertEqual(source.session.ocr.call_count, 20)
        source.session.click.assert_not_called()

    def test_dali_layout_keeps_all_nine_ocr_regions_and_priority(self):
        from test_device import fields as dali_fields
        data = dali_fields()
        layout = Layout.load(ROOT / "config/dali.layout.json")
        rois = layout.scaled(834, 470)
        frame = NS(shape=(470, 834, 3))
        session = NS(address="offline-dali", capture=MagicMock(return_value=frame), ocr=MagicMock(
            side_effect=lambda image, roi, **kwargs: data.get(
                next(name for name, rect in rois.items() if rect == roi), [])))
        shared = UnifiedQuizReader(session, layout, SCOPE)
        with patch.object(shared.popup, "read_fields") as popup:
            observed = shared.read()
        self.assertIn("34", observed.question.stem)
        self.assertEqual(session.ocr.call_count, 9)
        self.assertEqual(observed.buttons, layout.scaled(834, 470, "buttons"))
        popup.assert_not_called()
        data = {**data, "label_A": []}
        _, _, inspected, _ = shared.dali.inspect()
        self.assertIn("question", inspected)
        self.assertEqual(session.ocr.call_count, 18)

    def test_valid_dali_a_label_alone_does_not_authorize_wrong_layout(self):
        source = reader()
        original_ocr = source.session.ocr.side_effect
        popup_rois = set(source.layout.scaled(834, 470).values())
        dali_a = Layout.load(ROOT / "config/dali.layout.json").scaled(834, 470)["label_A"]
        source.session.ocr.side_effect = lambda frame, roi, **kwargs: (
            [TextBlock("A", .99, dali_a)] if roi == dali_a else
            original_ocr(frame, roi, **kwargs) if roi in popup_rois else [])
        shared = UnifiedQuizReader(source.session, Layout.load(ROOT / "config/dali.layout.json"), SCOPE)
        observed = shared.read()
        self.assertEqual(observed.question.stem, STEM)
        self.assertEqual(observed.buttons, {key: box for key, box in source.layout.scaled(834, 470, "buttons").items()
                                           if key in "ABC"})

    def test_reads_actual_stem_and_two_three_or_four_options(self):
        for count in (2, 3, 4):
            with self.subTest(count=count):
                source = reader(fields(count))
                observed = source.read()
                self.assertIsInstance(observed, Observation)
                self.assertIsInstance(source.layout, Layout)
                self.assertEqual(observed.question.stem, STEM)
                self.assertEqual(observed.question.options, tuple(zip("ABCD"[:count],
                                 ("张九龄", "杜牧", "李白", "王维")[:count])))
                self.assertEqual(set(observed.buttons), set("ABCD"[:count]))
                self.assertEqual(source.session.ocr.call_count, 9)
                self.assertFalse(observed.question.stem.startswith("第"))

    def test_question_roi_excludes_the_changing_countdown(self):
        layout = Layout.load(ROOT / "config/ring.layout.json")
        _, y, _, height = layout.data["regions"]["question"]
        self.assertLessEqual(y + height, 207, "Timer starts below the question and changes every second")
        spaced = reader(fields(title="200环任务链 （91 / 200）")).read()
        self.assertEqual(spaced.signature, reader().read().signature)

    def test_task_titles_and_ring_counts_do_not_gate_popup_answers(self):
        baseline = reader().read()
        for title in ("", "91/200", "200环任务链", "第91/200题", "200环任务链(0/200)",
                      "200环任务链(200/200)", "大理寺答题", "其他活动标题"):
            with self.subTest(title=title):
                source = reader(fields(title=title))
                self.assertEqual(source.read().signature, baseline.signature)
                self.assertNotIn("title", source.layout.scaled(834, 470))
        data = {key: blocks for key, blocks in fields().items() if key != "title"}
        self.assertEqual(reader(data).read().signature, baseline.signature)

    def test_missing_text_low_confidence_and_nonfinite_scores_rejected(self):
        for name in ("question", "label_A", "label_B", "label_C",
                     "option_A", "option_B", "option_C"):
            original = fields()[name][0]
            for blocks in ([], [replace(original, score=.79)], [replace(original, score=float("nan"))]):
                with self.subTest(name=name, blocks=blocks), self.assertRaises(ReadError):
                    reader({**fields(), name: blocks}).read()

    def test_partial_fourth_option_and_gaps_rejected(self):
        fourth = fields(4)
        for override in ({"label_D": []}, {"option_D": []},
                         {"label_D": [replace(fourth["label_D"][0], score=.2)]},
                         {"option_D": [replace(fourth["option_D"][0], score=.2)]},
                         {"label_C": [], "option_C": []}):
            with self.subTest(override=override), self.assertRaises(ReadError):
                reader({**fourth, **override}).read()

    def test_wrong_or_spatially_misaligned_labels_rejected(self):
        for letter in "ABC":
            original = fields()[f"label_{letter}"][0]
            for block in (replace(original, text="D"), replace(original, box=(0, 0, 20, 20))):
                with self.subTest(letter=letter, block=block), self.assertRaises(ReadError):
                    reader({**fields(), f"label_{letter}": [block]}).read()

    def test_duplicate_options_rejected(self):
        block = replace(fields()["option_B"][0], text="张九龄")
        with self.assertRaises(ReadError):
            reader({**fields(), "option_B": [block]}).read()

    def test_instance_is_bound_to_question_and_device_not_task_title(self):
        with patch("ring_quiz.game_day", return_value="2026-11-16"):
            first = reader().read()
            self.assertEqual(first.signature, reader().read().signature)
            self.assertEqual(first.question.instance_id,
                             digest(["2026-11-16", SCOPE, "offline-device", STEM,
                                     sorted(("张九龄", "杜牧", "李白"))]))
            changed = {**fields(), "question": [replace(fields()["question"][0], text="不同的题干?")]}
            self.assertNotEqual(first.question.instance_id, reader(changed).read().question.instance_id)
            self.assertEqual(first.signature, reader(fields(title="其他活动")).read().signature)
            for other in (reader(device="another-device"), reader(scope="other:ring200"), reader(changed)):
                with self.assertRaises(ReadError):
                    assert_same(first, other.read())
        with patch("ring_quiz.game_day", return_value="2026-11-17"):
            self.assertNotEqual(first.question.instance_id, reader().read().question.instance_id)

    def test_multiline_text_joined_and_width_normalized_context_is_stable(self):
        option = fields()["option_A"][0]
        data = {**fields(title="２００环任务链（９１／２００）"), "option_A": [
            replace(option, text="张九", box=(207, 268, 40, 18)),
            replace(option, text="龄", box=(207, 290, 20, 18))]}
        self.assertEqual(dict(reader(data).read().question.options)["A"], "张九龄")
        self.assertEqual(reader(data).read().signature, reader().read().signature)

    def test_layout_scales_buttons_and_rejects_emulator_chrome(self):
        layout = Layout.load(ROOT / "config/ring.layout.json")
        scaled = {name: [replace(block, box=tuple(v * 2 for v in block.box)) for block in blocks]
                  for name, blocks in fields().items()}
        observed = reader(scaled, size=(1668, 940)).read()
        self.assertEqual(observed.buttons, {k: rect for k, rect in layout.scaled(1668, 940, "buttons").items()
                                          if k in "ABC"})
        with self.assertRaises(ReadError):
            reader(size=(879, 510)).read()

    def test_answer_once_rejects_screen_change_without_input(self):
        changed = {**fields(), "question": [replace(fields()["question"][0], text="另一道题?")]}
        source = reader(frames=[NS(shape=(470, 834, 3), fields=fields()),
                                NS(shape=(470, 834, 3), fields=changed)])
        store = QuizStore(":memory:")
        try:
            with self.assertRaises(ReadError):
                answer_once(source, source.session, store, random_answer=True, execute=True,
                            layout_confirmed=True, sleep=lambda _: None)
            source.session.click.assert_not_called()
        finally:
            store.close()

    def test_minor_question_and_option_ocr_drift_keeps_the_selected_answer(self):
        original = fields()
        original = {**original,
                    "question": [replace(original["question"][0], text="你像一个小的太阳有一种温暖")],
                    "option_A": [replace(original["option_A"][0], text="只要天边的明月")]}
        changed = {**original,
                   "question": [replace(original["question"][0], text="你像一个小小的太阳有一种温暖")],
                   "option_A": [replace(original["option_A"][0], text="只要天边的明朋")]}
        frames = iter(NS(shape=(470, 834, 3), fields=data) for data in (original, original, changed))
        last = NS(shape=(470, 834, 3), fields=changed)
        source = reader()
        source.session.capture = lambda: next(frames, last)
        with tempfile.TemporaryDirectory() as folder:
            store = QuizStore(Path(folder) / "quiz.sqlite3")
            try:
                with patch("quiz_core.random.choice", return_value=("A", "只要天边的明月")) as choose:
                    result = answer_once(source, source.session, store, random_percentage=100, execute=True,
                                         layout_confirmed=True, receipt_dir=Path(folder), sleep=lambda _: None)
                    self.assertTrue(result["click_sent"])
                    self.assertEqual(result["decision"]["answer_text"], "只要天边的明月")
                    with self.assertRaises(QuizError):
                        answer_once(source, source.session, store, random_percentage=100, execute=True,
                                    layout_confirmed=True, receipt_dir=Path(folder), sleep=lambda _: None)
                    choose.assert_called_once()
                source.session.click.assert_called_once()
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0], 0)
            finally:
                store.close()

    def test_short_option_ocr_typo_keeps_the_original_mapping(self):
        original = fields()
        original = {**original, "option_A": [replace(original["option_A"][0], text="取暖")]}
        changed = {**original, "option_A": [replace(original["option_A"][0], text="取嗳")]}
        source = reader(frames=[NS(shape=(470, 834, 3), fields=data) for data in (original, changed)])
        first = source.read()
        current = source.read()
        assert_same(first, current)
        self.assertEqual(current.question.label_for("取暖"), "A")

    def test_similar_options_that_actually_swap_are_not_frozen_at_old_positions(self):
        original = fields(2)
        original = {**original,
                    "option_A": [replace(original["option_A"][0], text="北京大学")],
                    "option_B": [replace(original["option_B"][0], text="南京大学")]}
        changed = {**original,
                   "option_A": [replace(original["option_A"][0], text="南京大学")],
                   "option_B": [replace(original["option_B"][0], text="北京大学")]}
        source = reader(frames=[NS(shape=(470, 834, 3), fields=data) for data in (original, changed)])
        first = source.read()
        current = source.read()
        with self.assertRaises(ReadError):
            assert_same(first, current)
        self.assertEqual(current.question.label_for("北京大学"), "B")

    def test_ocr_tolerance_does_not_hide_duplicate_current_options(self):
        original = fields()
        original = {**original, "option_B": [replace(original["option_B"][0], text="张九令")]}
        duplicate = {**original, "option_B": original["option_A"]}
        source = reader(frames=[NS(shape=(470, 834, 3), fields=data) for data in (original, duplicate)])
        source.read()
        with self.assertRaises(ReadError):
            source.read()
        source.session.click.assert_not_called()

    def test_meaningful_changes_are_not_hidden_by_ocr_tolerance(self):
        original = fields()
        original = {**original, "question": [replace(original["question"][0], text="达到34级后不可以领取的任务是？")]}
        for stem in ("达到35级后不可以领取的任务是？", "达到34级后可以领取的任务是？"):
            changed = {**original, "question": [replace(original["question"][0], text=stem)]}
            source = reader(frames=[NS(shape=(470, 834, 3), fields=data) for data in (original, changed)])
            with self.subTest(stem=stem), self.assertRaises(ReadError):
                assert_same(source.read(), source.read())
        source = reader(frames=[NS(shape=(470, 834, 3), fields=data) for data in
                                (fields(3), fields(2), fields(3))])
        first = source.read()
        with self.assertRaises(ReadError):
            assert_same(first, source.read())

    def test_confirmed_retry_creates_new_popup_instance_but_keeps_bank_key_and_stability(self):
        source = reader()
        first = source.read()
        with tempfile.TemporaryDirectory() as folder:
            store = QuizStore(Path(folder) / "quiz.sqlite3")
            try:
                result = answer_once(source, source.session, store, random_percentage=100, execute=True,
                                     layout_confirmed=True, receipt_dir=Path(folder), sleep=lambda _: None)
                with self.assertRaises(QuizError):
                    answer_once(source, source.session, store, random_percentage=100, execute=True,
                                layout_confirmed=True, receipt_dir=Path(folder), sleep=lambda _: None)
                store.feedback(result["decision"]["attempt_id"], "unknown",
                               "已确认失败对话关闭并重新出题；未确认正确答案。", source="game_ui")
                source.confirm_retry()
                retry = source.read()
                self.assertEqual(first.question.key, retry.question.key)
                self.assertNotEqual(first.question.instance_id, retry.question.instance_id)
                self.assertEqual(retry.signature, source.read().signature)
                retried = answer_once(source, source.session, store, random_percentage=100, execute=True,
                                     layout_confirmed=True, receipt_dir=Path(folder), sleep=lambda _: None)
                self.assertTrue(retried["click_sent"])
                self.assertNotEqual(result["decision"]["attempt_id"], retried["decision"]["attempt_id"])
                self.assertEqual(source.session.click.call_count, 2)
                with self.assertRaises(QuizError):
                    answer_once(source, source.session, store, random_percentage=100, execute=True,
                                layout_confirmed=True, receipt_dir=Path(folder), sleep=lambda _: None)
                restarted = reader()
                with self.assertRaises(QuizError):
                    answer_once(restarted, restarted.session, store, random_percentage=100, execute=True,
                                layout_confirmed=True, receipt_dir=Path(folder), sleep=lambda _: None)
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0], 0)
            finally:
                store.close()

    def test_retry_identity_expires_when_question_changes(self):
        changed = {**fields(), "question": [replace(fields()["question"][0], text="另一道题?")]}
        source = reader(frames=[NS(shape=(470, 834, 3), fields=data) for data in (fields(), changed, fields())])
        source.confirm_retry()
        retry = source.read()
        next_question = source.read()
        repeated = source.read()
        self.assertEqual(next_question.question.instance_id, reader(changed).read().question.instance_id)
        self.assertEqual(repeated.question.instance_id, reader().read().question.instance_id)
        self.assertNotEqual(retry.question.instance_id, repeated.question.instance_id)

    def test_confirmed_retry_still_rejects_changed_question_before_click(self):
        changed = {**fields(), "question": [replace(fields()["question"][0], text="另一道题?")]}
        source = reader(frames=[NS(shape=(470, 834, 3), fields=fields()),
                                NS(shape=(470, 834, 3), fields=changed)])
        source.confirm_retry()
        store = QuizStore(":memory:")
        try:
            with self.assertRaises(ReadError):
                answer_once(source, source.session, store, random_percentage=100, execute=True,
                            layout_confirmed=True, sleep=lambda _: None)
            source.session.click.assert_not_called()
        finally:
            store.close()

    def test_unified_reader_forwards_confirmed_retry_only_to_popup_instance(self):
        source = reader()
        ocr = source.session.ocr.side_effect
        popup_rois = set(source.layout.scaled(834, 470).values())
        source.session.ocr.side_effect = lambda frame, roi, **kwargs: ocr(frame, roi, **kwargs) if roi in popup_rois else []
        shared = UnifiedQuizReader(source.session, Layout.load(ROOT / "config/dali.layout.json"), SCOPE)
        first = shared.read()
        shared.confirm_retry()
        current = shared.read()
        self.assertEqual(first.question.key, current.question.key)
        self.assertNotEqual(first.question.instance_id, current.question.instance_id)
        self.assertEqual(current.signature, shared.read().signature)

    def test_confirmed_ring_context_preserves_visual_guard_and_same_ring_retry(self):
        from test_popup_question_icon import source as image_source
        source, _ = image_source(unified=True)
        source.set_ring_progress(12)
        first = source.read().question
        self.assertTrue(first.visual_instance_id)
        source.confirm_retry()
        retry = source.read().question
        source.set_ring_progress(12)
        self.assertEqual(retry.submission_token, source.read().question.submission_token)
        source.set_ring_progress(187)
        current = source.read().question
        self.assertEqual(first.key, current.key)
        self.assertNotEqual(first.view_token, current.view_token)
        self.assertNotEqual(first.submission_token, current.submission_token)
        restarted, _ = image_source(unified=True)
        restarted.set_ring_progress(187)
        self.assertEqual(current.view_token, restarted.read().question.view_token)
        self.assertEqual(current.submission_token, restarted.read().question.submission_token)
        for invalid in (None, True, 0, 201, 186):
            with self.subTest(progress=invalid), self.assertRaises(QuizError):
                source.set_ring_progress(invalid)
        self.assertEqual(current.submission_token, source.read().question.submission_token)

    def test_forward_progress_does_not_clear_same_question_pending_feedback(self):
        source = reader()
        source.set_ring_progress(12)
        store = QuizStore(":memory:")
        self.addCleanup(store.close)
        first = source.read().question
        decision = store.resolve(first, random_percentage=100)
        self.assertTrue(store.claim_submission(decision, first))
        source.set_ring_progress(187)
        current = source.read().question
        second = store.resolve(current, random_percentage=100)
        self.assertNotEqual(decision.attempt_id, second.attempt_id)
        self.assertFalse(store.claim_submission(second, current))
        self.assertEqual(store.db.execute("SELECT outcome FROM attempts WHERE id=?",
                                         (decision.attempt_id,)).fetchone()[0], "pending")

    def test_same_verified_question_in_later_ring_has_a_new_guarded_submission(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        source = reader()
        source.set_ring_progress(12)
        store = QuizStore(folder / "quiz.sqlite3")
        self.addCleanup(store.close)
        options = {"execute": True, "layout_confirmed": True, "receipt_dir": folder,
                   "sleep": lambda _: None, "random_percentage": 0}
        first = answer_once(source, source.session, store, **{**options, "random_percentage": 100})
        store.feedback(first["decision"]["attempt_id"], "correct", "离线唯一正确对勾。", source="game_ui")
        source.set_ring_progress(187)
        second = answer_once(source, source.session, store, **options)
        self.assertTrue(second["click_sent"])
        self.assertEqual(second["decision"]["origin"], "bank")
        self.assertEqual(first["question_key"], second["question_key"])
        self.assertNotEqual(first["decision"]["attempt_id"], second["decision"]["attempt_id"])
        self.assertEqual(source.session.click.call_count, 2)
        with self.assertRaisesRegex(QuizError, "Submission guard rejected"):
            answer_once(source, source.session, store, **options)
        restarted = reader()
        restarted.set_ring_progress(187)
        with self.assertRaisesRegex(QuizError, "Submission guard rejected"):
            answer_once(restarted, restarted.session, store, **options)
        restarted.session.click.assert_not_called()
        self.assertEqual(source.session.click.call_count, 2)

    def test_answer_once_blocks_repeat_after_reader_and_store_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            database = Path(temp) / "quiz.sqlite3"
            source = reader()
            store = QuizStore(database)
            try:
                result = answer_once(source, source.session, store, random_answer=True, execute=True,
                                     layout_confirmed=True, receipt_dir=Path(temp), sleep=lambda _: None)
                self.assertTrue(result["click_sent"])
                self.assertIn(result["decision"]["answer_text"], ("张九龄", "杜牧", "李白"))
                source.session.click.assert_called_once()
            finally:
                store.close()
            restarted = reader()
            store = QuizStore(database)
            try:
                with self.assertRaises(QuizError):
                    answer_once(restarted, restarted.session, store, random_answer=True, execute=True,
                                layout_confirmed=True, receipt_dir=Path(temp), sleep=lambda _: None)
                restarted.session.click.assert_not_called()
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0], 0)
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 0)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
