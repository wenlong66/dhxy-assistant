"""Automatic quiz pacing overlaps recognition/lookup; no device or API calls."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from quiz_core import AIAnswer, QuizError, QuizStore
from quiz_vision import ReadError, answer_once
from test_device import fields, observation


class QuizPacingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def timed_answer(self, ocr_seconds, lookup_seconds, *, overlap):
        now, pauses = 100.0, ()
        store = QuizStore(":memory:")
        self.addCleanup(store.close)
        def read():
            nonlocal now
            current = replace(observation(), captured_at=now)
            now += ocr_seconds
            return current
        def lookup(*args):
            nonlocal now
            now += lookup_seconds
            return AIAnswer("answer", "甲", "offline fixture", "test-model")
        def sleep(seconds):
            nonlocal now, pauses
            now += seconds
            pauses = (*pauses, seconds)
        reader = NS(read=MagicMock(side_effect=read))
        provider = NS(answer=MagicMock(side_effect=lookup))
        session = NS(click=MagicMock())
        with patch("quiz_vision.time.monotonic", side_effect=lambda: now), \
                patch("quiz_vision.random.uniform", return_value=.6):
            result = answer_once(reader, session, store, provider=provider, execute=True,
                                 layout_confirmed=True, allow_trial=True, random_percentage=0,
                                 receipt_dir=self.folder, sleep=sleep, overlap_input_pause=overlap)
        self.assertTrue(result["click_sent"])
        self.assertEqual(result["decision"]["label"], "A")
        self.assertEqual(reader.read.call_count, 2)
        provider.answer.assert_called_once()
        session.click.assert_called_once()
        self.assertTrue(all(seconds <= .1 for seconds in pauses))
        return sum(pauses)

    def test_automatic_recognition_and_lookup_consume_pacing_budget(self):
        for ocr, lookup, expected in ((.35, 1., 0.), (.8, 0., 0.), (.05, .1, .45), (0., 0., .6)):
            with self.subTest(ocr=ocr, lookup=lookup):
                self.assertAlmostEqual(self.timed_answer(ocr, lookup, overlap=True), expected)

    def test_manual_submission_keeps_its_full_random_pause(self):
        self.assertAlmostEqual(self.timed_answer(.35, 1., overlap=False), .6)

    def test_reused_initial_observation_counts_its_recognition_time(self):
        store = QuizStore(":memory:")
        self.addCleanup(store.close)
        with patch("quiz_vision.time.monotonic", return_value=100.8):
            first = replace(observation(), captured_at=100.)
            reader = NS(read=MagicMock(side_effect=lambda: observation()))
            session = NS(click=MagicMock())
            sleep = MagicMock()
            with patch("quiz_vision.random.uniform", return_value=.6):
                result = answer_once(reader, session, store, execute=True, layout_confirmed=True,
                                     random_percentage=100, initial_observation=first,
                                     receipt_dir=self.folder, sleep=sleep, overlap_input_pause=True)
        self.assertTrue(result["click_sent"])
        sleep.assert_not_called()
        reader.read.assert_called_once()
        session.click.assert_called_once()

    def test_stop_after_lookup_without_remaining_pause_still_blocks_click(self):
        stopped = False
        store = QuizStore(":memory:")
        self.addCleanup(store.close)
        def lookup(*args):
            nonlocal stopped
            stopped = True
            return AIAnswer("answer", "甲", "offline fixture", "test-model")
        reader = NS(read=MagicMock(side_effect=lambda: observation()))
        session = NS(click=MagicMock())
        with self.assertRaisesRegex(QuizError, "cancelled"):
            answer_once(reader, session, store, provider=NS(answer=lookup), execute=True,
                        layout_confirmed=True, allow_trial=True, random_percentage=0,
                        receipt_dir=self.folder, should_stop=lambda: stopped, overlap_input_pause=True)
        reader.read.assert_called_once()
        session.click.assert_not_called()
        self.assertIsNone(store.db.execute("SELECT submitted_at FROM attempts").fetchone()[0])

    def test_stop_during_remaining_pause_still_blocks_click(self):
        stopped = False
        store = QuizStore(":memory:")
        self.addCleanup(store.close)
        def sleep(seconds):
            nonlocal stopped
            stopped = True
        reader = NS(read=MagicMock(side_effect=lambda: observation()))
        session = NS(click=MagicMock())
        with patch("quiz_vision.time.monotonic", return_value=100.), self.assertRaisesRegex(QuizError, "cancelled"):
            answer_once(reader, session, store, execute=True, layout_confirmed=True,
                        random_percentage=100, input_pause_seconds=(.6, .6), receipt_dir=self.folder,
                        sleep=sleep, should_stop=lambda: stopped, overlap_input_pause=True)
        reader.read.assert_called_once()
        session.click.assert_not_called()
        self.assertIsNone(store.db.execute("SELECT submitted_at FROM attempts").fetchone()[0])

    def test_stale_pre_read_is_rejected_without_lookup_or_click(self):
        store = QuizStore(":memory:")
        self.addCleanup(store.close)
        reader = NS(read=MagicMock())
        provider = NS(answer=MagicMock())
        session = NS(click=MagicMock())
        with patch("quiz_vision.time.monotonic", return_value=100.):
            stale = replace(observation(), captured_at=40.)
            with self.assertRaises(ReadError):
                answer_once(reader, session, store, provider=provider, execute=True, layout_confirmed=True,
                            initial_observation=stale, receipt_dir=self.folder, overlap_input_pause=True)
        reader.read.assert_not_called()
        provider.answer.assert_not_called()
        session.click.assert_not_called()

    def test_changed_options_after_lookup_are_not_clicked(self):
        store = QuizStore(":memory:")
        self.addCleanup(store.close)
        changed = fields()
        changed = {**changed, "option_A": changed["option_B"], "option_B": changed["option_A"]}
        reader = NS(read=MagicMock(side_effect=[observation(), observation(data=changed)]))
        session = NS(click=MagicMock())
        provider = NS(answer=MagicMock(return_value=AIAnswer("answer", "甲", "offline fixture", "test-model")))
        with self.assertRaises(ReadError):
            answer_once(reader, session, store, provider=provider, execute=True, layout_confirmed=True,
                        allow_trial=True, random_percentage=0, receipt_dir=self.folder,
                        sleep=lambda _: None, overlap_input_pause=True)
        self.assertEqual(reader.read.call_count, 2)
        provider.answer.assert_called_once()
        session.click.assert_not_called()
