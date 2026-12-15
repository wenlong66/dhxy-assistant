"""Offline input safety and one-shot flow checks; never connect to a device."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import arena_talisman as a
from daily_tasks import DailyRunner, DailyStopped, DailyView, TOTALS
from local_vision import VisionOptions, scaled_roi
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock, assert_clicks_in_boxes


def paste(frame, name, roi):
    x, y, w, h = scaled_roi(roi, frame.shape[1], frame.shape[0])
    art = Image.fromarray(a.template(name)[:, :, ::-1]).resize((w, h), Image.Resampling.LANCZOS)
    frame[y:y + h, x:x + w] = np.asarray(art)[:, :, ::-1]


class Session:
    def __init__(self, scale=1, locations=((0, 4),)):
        self.scale, self.locations = scale, locations
        self.scene, self.blank, self.wrong_selection = "list", False, False
        self.clicks, self.captures = [], []

    def current(self):
        frame = np.zeros((470 * self.scale, 834 * self.scale, 3), dtype=np.uint8)
        if self.blank:
            return DailyView(frame, [])
        blocks = []
        if self.scene == "list":
            paste(frame, "purse", a.PURSE)
            blocks = [TextBlock("金扫帚", .99, (284, 361, 39, 14)),
                      TextBlock("返回", .99, (716, 443, 31, 16))]
            for index, name in enumerate((a.ARENA, "帮派任务", "五环任务", "师门任务", "宝图任务", "大理寺答题")):
                left, top = 250 + index % 2 * 233, 64 + index // 2 * 80
                count = 0 if name == a.ARENA else TOTALS[name]
                blocks.extend((TextBlock(name, .99, (left + 10, top, 80, 17)),
                               TextBlock(f"日次数：{count}/{TOTALS[name]}", .99, (left + 63, top + 28, 95, 16))))
        else:
            paste(frame, "close", a.CLOSE)
            for row, column in self.locations if self.scene != "used" else ():
                paste(frame, "arena_mark", (a.MARK[0] + column * a.GRID_STEP[0],
                                            a.MARK[1] + row * a.GRID_STEP[1], *a.MARK[2:]))
            # After use, the item can vanish or the selected description can change.
            name = a.ITEM_NAME if self.scene == "selected" and not self.wrong_selection else "帮派假日符"
            blocks = [TextBlock("符文须弥袋", .99, (365, 67, 105, 17)),
                      TextBlock(name, .99, (530, 150, 100, 17)),
                      TextBlock("使 用", .99, (548, 347, 49, 18))]
        return DailyView(frame, [TextBlock(b.text, b.score, tuple(v * self.scale for v in b.box)) for b in blocks])

    def capture(self):
        self.captures.append(self.scene)
        return self.current().frame

    def ocr(self, frame, roi):
        return [TextBlock(b.text, b.score, tuple(v * self.scale for v in b.box)) for b in self.current().blocks]

    def click(self, x, y):
        point = (x / self.scale, y / self.scale)
        if self.scene == "list":
            assert a.PURSE[0] < point[0] < a.PURSE[0] + a.PURSE[2]
            assert a.PURSE[1] < point[1] < a.PURSE[1] + a.PURSE[3]
            target = "bag"
        elif a.CLOSE[0] < point[0] < a.CLOSE[0] + a.CLOSE[2] and a.CLOSE[1] < point[1] < a.CLOSE[1] + a.CLOSE[3]:
            target = "list"
        elif self.scene == "bag":
            target = "selected"
        elif self.scene == "selected":
            target = "used"
        else:
            raise AssertionError(f"Unexpected input during {self.scene}")
        self.clicks.append((self.scene, x, y))
        self.scene = target


class ArenaTalismanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        for timer in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                      patch("daily_tasks.time.sleep", self.clock.sleep)):
            timer.start()
            self.addCleanup(timer.stop)

    def runner(self, session):
        runner = DailyRunner(session, Path(self.tmp.name), lambda: False,
                             vision_options=VisionOptions(mode="roi", cache_seconds=0))
        runner.selected = frozenset({a.ARENA})
        return runner

    def start(self, runner):
        view = runner.read()
        card = a.first_arena(view, runner.list_cards(view), runner.selected)
        self.assertIsNotNone(card)
        return view, card

    def test_real_popup_calibration_at_reference_native_and_double_sizes(self):
        folder = Path(__file__).parent / "fixtures"
        fixture = json.loads((folder / "arena_talisman_ocr.json").read_text(encoding="utf-8"))
        original = Image.new("RGB", tuple(fixture["source_size"]))
        with Image.open(folder / fixture["window_crop"]["file"]) as crop:
            original.paste(crop, tuple(fixture["window_crop"]["origin"]))
        for width, height in ((834, 470), (1600, 900), (1668, 940)):
            with self.subTest(size=(width, height)):
                frame = np.asarray(original.resize((width, height), Image.Resampling.LANCZOS))[:, :, ::-1].copy()
                blocks = [TextBlock(b["text"], b["score"], (b["box"][0] * width / 834,
                                    b["box"][1] * height / 470, b["box"][2] * width / 834,
                                    b["box"][3] * height / 470)) for b in fixture["popup"]]
                current = DailyView(frame, blocks)
                self.assertTrue(a.popup_visible(current))
                self.assertEqual(a.card_target(current), (397, 150, 43, 24))
                self.assertEqual(a.close_target(current), a.CLOSE)
                expected = next(b["box"] for b in fixture["popup"] if b["text"] == "使用")
                for actual, reference in zip(a.use_target(current), expected):
                    self.assertAlmostEqual(actual, reference)

    def test_card_moves_to_another_grid_slot_and_is_still_selected_once(self):
        for scale in (1, 2):
            for location in ((0, 4), (1, 1), (2, 3)):
                with self.subTest(scale=scale, location=location):
                    session = Session(scale, (location,))
                    runner = self.runner(session)
                    view, card = self.start(runner)
                    self.assertTrue(a.use_arena_talisman(runner, view, card))
                    self.assertEqual([p[0] for p in session.clicks], ["list", "bag", "selected", "used"])
                    row, column = location
                    target = (a.CARD_INTERIOR[0] + column * a.GRID_STEP[0],
                              a.CARD_INTERIOR[1] + row * a.GRID_STEP[1], *a.CARD_INTERIOR[2:])
                    assert_clicks_in_boxes(self, [session.clicks[1][1:]], target, scale=scale)
                    self.assertEqual(session.scene, "list")
                    self.assertEqual(session.captures[-1], "used")

    def test_missing_or_duplicate_mark_closes_without_using_or_retrying(self):
        for locations in ((), ((0, 0), (1, 1))):
            with self.subTest(locations=locations):
                session = Session(locations=locations)
                runner = self.runner(session)
                view, card = self.start(runner)
                self.assertFalse(a.use_arena_talisman(runner, view, card))
                self.assertEqual([p[0] for p in session.clicks], ["list", "bag"])
                assert_clicks_in_boxes(self, [session.clicks[-1][1:]], a.CLOSE)
                self.assertEqual(session.scene, "list")

    def test_mark_disappearing_during_selection_pause_also_closes_and_continues(self):
        session = Session()
        runner = self.runner(session)
        view, card = self.start(runner)
        original_sleep = runner.sleep

        def sleep(seconds):
            original_sleep(seconds)
            if session.scene == "bag":
                session.locations = ()

        with patch.object(runner, "sleep", side_effect=sleep):
            self.assertFalse(a.use_arena_talisman(runner, view, card))
        self.assertEqual([p[0] for p in session.clicks], ["list", "bag"])
        self.assertEqual(session.scene, "list")

    def test_clicks_use_random_pauses_and_interior_points(self):
        points = set()
        for delay in (.3, .6, 1.):
            session = Session()
            runner = self.runner(session)
            view, card = self.start(runner)
            started = self.clock.now
            with patch("daily_tasks.random.uniform", return_value=delay) as pause:
                self.assertTrue(a.use_arena_talisman(runner, view, card))
            self.assertEqual(pause.call_count, 4)
            self.assertTrue(all(call.args == (.3, 1.) for call in pause.call_args_list))
            self.assertAlmostEqual(self.clock.now - started, delay * 4 + 3 * 1, delta=.01)
            assert_clicks_in_boxes(self, [p[1:] for p in session.clicks], a.PURSE,
                                   (397, 150, 43, 24), (548, 347, 49, 18), a.CLOSE)
            points.add(session.clicks[0][1:])
        self.assertGreater(len(points), 1)

    def test_stopped_during_any_input_pause_sends_no_more_input(self):
        for expected_count, stage in enumerate(("list", "bag", "selected", "used")):
            with self.subTest(stage=stage):
                session = Session()
                runner = self.runner(session)
                view, card = self.start(runner)
                original_sleep = runner.sleep

                def sleep(seconds):
                    if session.scene == stage:
                        runner.should_stop = lambda: True
                    original_sleep(seconds)

                with patch.object(runner, "sleep", side_effect=sleep), self.assertRaises(DailyStopped):
                    a.use_arena_talisman(runner, view, card)
                self.assertEqual(len(session.clicks), expected_count)

    def test_stale_start_or_changed_page_before_use_never_consumes(self):
        session = Session()
        runner = self.runner(session)
        current, card = self.start(runner)
        stale = DailyView(current.frame, current.blocks, self.clock.now - 11)
        with self.assertRaisesRegex(QuizError, "过期"):
            a.use_arena_talisman(runner, stale, card)
        self.assertEqual(session.clicks, [])
        for change in ("page", "size", "name", "stale"):
            with self.subTest(change=change):
                session = Session()
                runner = self.runner(session)
                current, card = self.start(runner)
                original_sleep = runner.sleep
                selection_waits = 0

                def sleep(seconds):
                    nonlocal selection_waits
                    original_sleep(seconds)
                    if session.scene != "selected":
                        return
                    selection_waits += 1
                    if selection_waits == 1:  # Skip the post-selection transition wait; change during use recheck.
                        return
                    if change == "page":
                        session.blank = True
                    elif change == "size":
                        session.scale = 2
                    elif change == "name":
                        session.wrong_selection = True
                    else:
                        original_capture = session.capture

                        def capture():
                            self.clock.now += 11
                            return original_capture()

                        session.capture = capture

                with patch.object(runner, "sleep", side_effect=sleep), self.assertRaises(QuizError):
                    a.use_arena_talisman(runner, current, card)
                self.assertEqual([p[0] for p in session.clicks], ["list", "bag"])


if __name__ == "__main__":
    unittest.main()
