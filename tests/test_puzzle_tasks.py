"""Replay only the sanitized artwork crop; no account data or device input."""
import itertools
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyStopped, DailyView
from puzzle_tasks import (BOARD, TILE_BOXES, PuzzleSolver, corner_order, next_swap,
                          puzzle_state, puzzle_tiles, puzzle_visible, same_tiles, swap_plan)
from quiz_core import QuizError
from quiz_vision import TextBlock
from ring_tasks import RingRunner
from test_ring_tasks import screen
from test_daily_tasks import assert_clicks_in_boxes

ART = np.asarray(Image.open(Path(__file__).parent / "fixtures/puzzle_board.png").convert("RGB"))[:, :, ::-1].copy()
RAW = tuple(ART[row * 159:(row + 1) * 159, col * 158:(col + 1) * 158]
            for row in range(2) for col in range(2))
SOLVED = (RAW[0], RAW[3], RAW[2], RAW[1])
PORTRAIT = np.asarray(Image.open(Path(__file__).parent / "fixtures/puzzle_portrait_board.png").convert("RGB"))[:, :, ::-1].copy()
PORTRAIT_RAW = tuple(PORTRAIT[row * 159:(row + 1) * 159, col * 158:(col + 1) * 158]
                     for row in range(2) for col in range(2))
PORTRAIT_SOLVED = (PORTRAIT_RAW[2], PORTRAIT_RAW[0], PORTRAIT_RAW[3], PORTRAIT_RAW[1])
PALACE = np.asarray(Image.open(Path(__file__).parent / "fixtures/puzzle_palace_board.png").convert("RGB"))[:, :, ::-1].copy()
PALACE_RAW = tuple(PALACE[row * 159:(row + 1) * 159, col * 158:(col + 1) * 158]
                   for row in range(2) for col in range(2))
PALACE_SOLVED = (PALACE_RAW[1], PALACE_RAW[2], PALACE_RAW[3], PALACE_RAW[0])
# 16:40 real pause: the bottom-right tile's collar gave its open left edge 0.32.
SIXTEEN_FORTY_BOARD = np.asarray(Image.open(
    Path(__file__).parent / "fixtures/puzzle_board_pause_1640.png").convert("RGB"))[:, :, ::-1].copy()
SIXTEEN_FORTY_ART = np.asarray(Image.fromarray(SIXTEEN_FORTY_BOARD[:, :, ::-1]).resize(
    (316, 318), Image.Resampling.BILINEAR))[:, :, ::-1].copy()
SIXTEEN_FORTY_RAW = tuple(SIXTEEN_FORTY_ART[row * 159:(row + 1) * 159, col * 158:(col + 1) * 158]
                         for row in range(2) for col in range(2))
SIXTEEN_FORTY_SOLVED = tuple(SIXTEEN_FORTY_RAW[i] for i in (0, 3, 1, 2))
ARTWORKS = (("landscape", SOLVED), ("portrait", PORTRAIT_SOLVED), ("palace", PALACE_SOLVED),
            ("portrait_native", SIXTEEN_FORTY_SOLVED))
VARIABLE_EDGE_BOARD = np.asarray(Image.open(
    Path(__file__).parent / "fixtures/puzzle_variable_inner_edge_1600.png").convert("RGB"))[:, :, ::-1].copy()


def puzzle(order=(0, 3, 2, 1), used=0, remaining=None, seconds=115, *, artwork=SOLVED):
    remaining = 10 - used if remaining is None else remaining
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    x, y, w, h = BOARD
    tiles = tuple(artwork[index] for index in order)
    frame[y:y + h, x:x + w] = np.concatenate((np.concatenate(tiles[:2], axis=1),
                                            np.concatenate(tiles[2:], axis=1)), axis=0)
    blocks = [TextBlock("当前进度", .99, (195, 178, 80, 18)),
              TextBlock("第1关/共1关", .99, (180, 210, 95, 18)),
              TextBlock("拼图", .99, (205, 240, 40, 18)),
              TextBlock(f"已操作：{used}次 剩余：{remaining}次", .99, (135, 272, 175, 18)),
              TextBlock("操作规则", .99, (194, 315, 80, 18)),
              TextBlock(f"{seconds}秒", .99, (302, 122, 48, 18))]
    return DailyView(frame, blocks)


def variable_edge_view(dx=0, dy=0):
    # Native 1600x900 capture, cropped at (703,191,1315,805) with a two-pixel margin.
    x, y = 703 + dx, 191 + dy
    height, width = VARIABLE_EDGE_BOARD.shape[:2]
    frame = np.pad(VARIABLE_EDGE_BOARD, ((y, 900 - y - height), (x, 1600 - x - width), (0, 0)))
    return DailyView(frame, [])


def cream_edge_with_missing_samples(supported):
    centers = np.rint(np.linspace(22, 136, 9)).astype(int)
    rows = np.any(np.abs(np.arange(159)[:, None] - centers[supported:]) <= 2, axis=1)
    columns = (np.arange(15) >= 4) & (np.arange(15) < 9)
    missing = rows[:, None] & columns[None, :]
    return np.where(missing[:, :, None], np.uint8(50), np.array([195, 225, 245], np.uint8))


class PuzzleParsingTests(unittest.TestCase):
    def test_real_artwork_has_unique_four_corners(self):
        current = puzzle()
        self.assertEqual(corner_order(puzzle_tiles(current)), (0, 3, 2, 1))
        self.assertEqual(next_swap(corner_order(puzzle_tiles(current))), (1, 3))
        self.assertEqual(puzzle_state(current), (0, 10, 115))

    def test_portrait_artwork_with_pale_clothing_has_unique_corners(self):
        current = puzzle((1, 3, 0, 2), artwork=PORTRAIT_SOLVED)
        self.assertEqual(corner_order(puzzle_tiles(current)), (1, 3, 0, 2))
        self.assertEqual(next_swap(corner_order(puzzle_tiles(current))), (0, 2))

    def test_pale_clouds_do_not_count_as_frame_edges(self):
        current = puzzle((3, 0, 1, 2), artwork=PALACE_SOLVED)
        self.assertEqual(corner_order(puzzle_tiles(current)), (3, 0, 1, 2))
        self.assertEqual(next_swap(corner_order(puzzle_tiles(current))), (0, 1))

    def test_real_ocr_counts_and_timer_are_recognized_at_device_scale(self):
        current = puzzle()
        current.blocks = [TextBlock("当前进度", .9981, (194, 175, 61, 16)),
                          TextBlock("第1关/共1关", .9979, (178, 207, 85, 20)),
                          TextBlock("拼图", .9986, (202, 237, 37, 22)),
                          TextBlock("已操作：0次剩余：10次", .9897, (137, 271, 168, 16)),
                          TextBlock("操作规则", .9993, (192, 313, 64, 19)),
                          TextBlock("115秒", .9985, (298, 116, 42, 23))]
        self.assertEqual(puzzle_state(current), (0, 10, 115))

    def test_all_24_permutations_need_at_most_three_swaps(self):
        for (name, artwork), order in itertools.product(ARTWORKS, itertools.permutations(range(4))):
            with self.subTest(artwork=name, order=order):
                self.assertEqual(corner_order(puzzle_tiles(puzzle(order, artwork=artwork))), order)
                plan = swap_plan(order)
                self.assertLessEqual(len(plan), 3)
                current = order
                for first, second in plan:
                    current = tuple(current[second] if i == first else current[first] if i == second else tile
                                    for i, tile in enumerate(current))
                self.assertEqual(current, (0, 1, 2, 3))
                self.assertEqual(bool(plan), order != (0, 1, 2, 3))

    def test_scaled_artwork_keeps_corner_assignments(self):
        for (name, artwork), order, (width, height) in itertools.product(
                ARTWORKS, itertools.permutations(range(4)), ((830, 466), (1600, 900))):
            with self.subTest(artwork=name, order=order, size=(width, height)):
                current = puzzle(order, artwork=artwork)
                frame = np.array(Image.fromarray(current.frame).resize((width, height), Image.Resampling.BILINEAR))
                blocks = [TextBlock(b.text, b.score, (b.box[0] * width / 834, b.box[1] * height / 470,
                                                     b.box[2] * width / 834, b.box[3] * height / 470))
                          for b in current.blocks]
                scaled = DailyView(frame, blocks)
                self.assertEqual(corner_order(puzzle_tiles(scaled)), order)

    def test_scaled_swaps_preserve_tile_identity(self):
        for (name, artwork), order, size in itertools.product(
                ARTWORKS, itertools.permutations(range(4)), ((830, 466), (1600, 900))):
            pair = next_swap(order)
            if pair is None:
                continue
            swapped = tuple(order[pair[1]] if i == pair[0] else order[pair[0]] if i == pair[1] else tile
                            for i, tile in enumerate(order))
            tiles = tuple(puzzle_tiles(DailyView(np.array(Image.fromarray(
                puzzle(arrangement, artwork=artwork).frame).resize(size, Image.Resampling.BILINEAR)), []))
                          for arrangement in (order, swapped))
            before, after = tiles
            expected = tuple(before[pair[1]] if i == pair[0] else before[pair[0]] if i == pair[1] else tile
                             for i, tile in enumerate(before))
            with self.subTest(artwork=name, order=order, size=size):
                self.assertTrue(same_tiles(expected, after))
                self.assertFalse(same_tiles(before, after))

    def test_sparse_pale_interior_texture_is_not_an_ambiguous_exterior(self):
        # 16:40 real pause: the bottom-right tile's collar gave its open left edge 0.32;
        # that score is texture, not a partially covered frame.
        frame = np.zeros((470, 834, 3), np.uint8)
        x, y, w, h = BOARD
        frame[y:y + h, x:x + w] = np.asarray(
            Image.fromarray(SIXTEEN_FORTY_BOARD[:, :, ::-1]).resize((w, h), Image.Resampling.BILINEAR))[:, :, ::-1]
        blocks = [TextBlock("当前进度", .99, (195, 178, 80, 18)),
                  TextBlock("第1关/共1关", .99, (180, 210, 95, 18)),
                  TextBlock("拼图", .99, (205, 240, 40, 18)),
                  TextBlock("已操作：0次 剩余：10次", .99, (135, 272, 175, 18)),
                  TextBlock("操作规则", .99, (194, 315, 80, 18)),
                  TextBlock("116秒", .99, (302, 122, 48, 18))]
        self.assertEqual(corner_order(puzzle_tiles(DailyView(frame, blocks))), (0, 2, 3, 1))

    def test_native_variable_inner_edge_is_not_a_frame(self):
        self.assertEqual(corner_order(puzzle_tiles(variable_edge_view())), (2, 0, 1, 3))

    def test_native_variable_inner_edge_survives_small_crop_offsets(self):
        for dx, dy in itertools.product(range(-2, 3), repeat=2):
            with self.subTest(offset=(dx, dy)):
                self.assertEqual(corner_order(puzzle_tiles(variable_edge_view(dx, dy))), (2, 0, 1, 3))

    def test_latest_landscape_reference_needs_only_left_column_swap(self):
        order = corner_order(puzzle_tiles(puzzle((2, 1, 0, 3))))
        self.assertEqual(order, (2, 1, 0, 3))
        self.assertEqual(swap_plan(order), ((0, 2),))

    def test_frame_requires_seven_matching_patches_but_allows_two_decorations(self):
        for supported in range(3, 10):
            edge = cream_edge_with_missing_samples(supported)
            tile = np.concatenate((PORTRAIT_SOLVED[1][:, :-15], edge), axis=1)
            tiles = (PORTRAIT_SOLVED[0], tile, *PORTRAIT_SOLVED[2:])
            with self.subTest(supported=supported):
                if supported >= 7:
                    self.assertEqual(corner_order(tiles), (0, 1, 2, 3))
                else:
                    with self.assertRaisesRegex(QuizError, "外边缘不明确"):
                        corner_order(tiles)

    def test_uniform_white_blue_or_cream_images_are_not_guessed(self):
        for color in (230, (235, 225, 215), (195, 225, 245)):
            tiles = tuple(np.full((159, 158, 3), color, np.uint8) for _ in range(4))
            with self.subTest(color=color), self.assertRaises(QuizError):
                corner_order(tiles)

    def test_unknown_or_duplicate_artwork_is_not_guessed(self):
        for tiles in ((SOLVED[0],) * 4, tuple(np.full((159, 158, 3), 100, np.uint8) for _ in range(4))):
            with self.assertRaises(QuizError):
                corner_order(tiles)
        with self.assertRaises(QuizError):
            puzzle_state(puzzle(used=2, remaining=10))
        with self.assertRaises(QuizError):
            puzzle_state(puzzle(seconds=0))
        self.assertFalse(puzzle_visible(screen()))


class PuzzleRunnerTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = MagicMock()
        self.runner = RingRunner(self.session, Path(self.tmp.name), lambda: False)
        self.runner.save_metrics = MagicMock()
        self.runner.save = MagicMock()
        self.now = time.monotonic()
        self.clock = patch("time.monotonic", side_effect=lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.runner.sleep = lambda seconds: setattr(self, "now", self.now + seconds)
        self.solver = PuzzleSolver(self.runner)

    def feed(self, *views):
        script = iter(views)
        last = views[-1]
        def read():
            nonlocal last
            last = next(script, last)
            # Real captures always return a new view and fresh input token.
            self.runner.view = DailyView(last.frame, last.blocks, self.now)
            return self.runner.view
        self.runner.read = read

    def test_success_clicks_two_tiles_then_returns_to_activity(self):
        self.feed(puzzle(), puzzle(), puzzle(), screen())
        started = self.now
        with patch("puzzle_tasks.random.uniform", return_value=.5) as delay:
            returned = self.solver.run(puzzle())
        self.assertFalse(puzzle_visible(returned))
        self.assertAlmostEqual(self.now - started, 2 * .5 + 1)
        self.assertEqual(delay.call_args_list, [unittest.mock.call(.3, 1.0)] * 2)
        assert_clicks_in_boxes(self, [call.args for call in self.session.click.call_args_list],
                               TILE_BOXES[1], TILE_BOXES[3])

    def test_success_transition_with_obscured_timer_waits_for_auto_close(self):
        solved = puzzle((0, 1, 2, 3), used=1)
        transition = DailyView(solved.frame, [b for b in solved.blocks if "秒" not in b.text])
        self.assertTrue(puzzle_visible(transition))
        with self.assertRaisesRegex(QuizError, "倒计时无法确认"):
            puzzle_state(transition)
        self.feed(puzzle(), puzzle(), puzzle(), transition, screen())
        returned = self.solver.run(puzzle())
        self.assertFalse(puzzle_visible(returned))
        self.assertEqual(self.session.click.call_count, 2)

    def test_unreadable_post_swap_state_times_out_without_more_clicks(self):
        current = puzzle((0, 1, 2, 3), used=1)
        unreadable = DailyView(current.frame, [b for b in current.blocks if "秒" not in b.text])
        self.feed(puzzle(), puzzle(), puzzle(), unreadable)
        clicked_at = []
        self.session.click.side_effect = lambda *p: clicked_at.append(self.now)
        with self.assertRaisesRegex(QuizError, "计划已执行完毕.*仍在倒计时"):
            self.solver.run(puzzle())
        self.assertAlmostEqual(self.now - clicked_at[-1], 5)
        self.assertEqual(self.session.click.call_count, 2)

    def test_unreadable_timer_before_click_still_prevents_input(self):
        current = puzzle()
        unreadable = DailyView(current.frame, [b for b in current.blocks if "秒" not in b.text])
        self.feed(unreadable)
        with self.assertRaisesRegex(QuizError, "倒计时无法确认"):
            self.solver.run(current)
        self.session.click.assert_not_called()

    def test_stop_while_waiting_for_success_transition_prevents_more_input(self):
        current = puzzle((0, 1, 2, 3), used=1)
        transition = DailyView(current.frame, [b for b in current.blocks if "秒" not in b.text])
        self.feed(puzzle(), puzzle(), puzzle(), transition, screen())
        sleep = self.runner.sleep

        def wait(seconds):
            sleep(seconds)
            if self.session.click.call_count == 2:
                self.runner.should_stop = lambda: True
            self.runner.check_stop()

        self.runner.sleep = wait
        with self.assertRaises(DailyStopped):
            self.solver.run(puzzle())
        self.assertEqual(self.session.click.call_count, 2)

    def test_executes_both_planned_swaps_before_final_confirmation(self):
        start = puzzle((1, 0, 3, 2))
        middle = puzzle((0, 1, 3, 2), used=1)
        self.feed(start, start, start, middle, middle, middle, middle, screen())
        self.solver.run(start)
        assert_clicks_in_boxes(self, [call.args for call in self.session.click.call_args_list],
                               TILE_BOXES[0], TILE_BOXES[1], TILE_BOXES[2], TILE_BOXES[3])

    def test_waits_after_swap_before_capturing_next_step_baseline(self):
        first = puzzle((1, 0, 3, 2))
        middle = puzzle((0, 1, 3, 2), used=1)
        swapped_at = first_capture_delay = None

        def click(*_):
            nonlocal swapped_at
            if self.session.click.call_count == 2:
                swapped_at = self.now

        def read():
            nonlocal first_capture_delay
            clicks = self.session.click.call_count
            if clicks == 2 and first_capture_delay is None:
                first_capture_delay = self.now - swapped_at
            if clicks >= 4:
                current = screen()
            elif clicks >= 2 and self.now - swapped_at >= .2:
                current = middle
            else:
                current = first
            self.runner.view = DailyView(current.frame, current.blocks, self.now)
            return self.runner.view

        self.session.click.side_effect = click
        self.runner.read = read
        with patch("puzzle_tasks.random.uniform", side_effect=lambda low, high: low):
            self.assertFalse(puzzle_visible(self.solver.run(first)))
        self.assertGreaterEqual(first_capture_delay, 1.0)
        self.assertLessEqual(first_capture_delay, 1.5)
        self.assertEqual(self.session.click.call_count, 4)

    def test_stop_during_swap_settle_wait_prevents_next_baseline_and_click(self):
        current = puzzle((1, 0, 3, 2))
        self.feed(current)
        self.runner.read = MagicMock(wraps=self.runner.read)
        sleep = self.runner.sleep

        def wait(seconds):
            sleep(seconds)
            if self.session.click.call_count == 2:
                self.runner.should_stop = lambda: True

        self.runner.sleep = wait
        with self.assertRaises(DailyStopped):
            self.solver.run(current)
        self.assertEqual(self.runner.read.call_count, 3)
        self.assertEqual(self.session.click.call_count, 2)

    def test_three_swaps_have_two_settle_waits_and_six_normal_click_pauses(self):
        first = puzzle((1, 2, 3, 0))
        second = puzzle((0, 2, 3, 1), used=2)
        third = puzzle((0, 1, 3, 2), used=4)
        self.feed(first, first, first, second, second, second, second,
                  third, third, third, third, screen())
        started = self.now
        with patch("puzzle_tasks.random.uniform", side_effect=(.3, .4, 1.0, .5, .6, 1.5, .7, .8)) as delay:
            self.assertFalse(puzzle_visible(self.solver.run(first)))
        click_pause = unittest.mock.call(.3, 1.0)
        settle_pause = unittest.mock.call(1.0, 1.5)
        self.assertEqual(delay.call_args_list, [click_pause, click_pause, settle_pause,
                                               click_pause, click_pause, settle_pause,
                                               click_pause, click_pause])
        self.assertAlmostEqual(self.now - started, 5.8 + 1)
        self.assertEqual(self.session.click.call_count, 6)

    def test_initial_plan_finishes_before_checking_result_despite_pixel_drift(self):
        shifted = tuple(np.minimum(tile.astype(int) + 8, 255).astype(np.uint8) for tile in PORTRAIT_SOLVED)
        first = puzzle((1, 3, 0, 2), artwork=PORTRAIT_SOLVED)
        views = (first, puzzle((0, 3, 1, 2), used=1, artwork=shifted),
                 puzzle((0, 1, 3, 2), used=2, artwork=shifted), screen())

        def read():
            current = views[min(self.session.click.call_count // 2, 3)]
            self.runner.view = DailyView(current.frame, current.blocks, self.now)
            return self.runner.view

        self.runner.read = read
        with patch("puzzle_tasks.corner_order", wraps=corner_order) as recognize:
            self.assertFalse(puzzle_visible(self.solver.run(first)))
        recognize.assert_called_once()
        assert_clicks_in_boxes(self, [call.args for call in self.session.click.call_args_list],
                               TILE_BOXES[0], TILE_BOXES[2], TILE_BOXES[1], TILE_BOXES[2],
                               TILE_BOXES[2], TILE_BOXES[3])

    def test_three_swaps_finish_with_no_trial_inputs(self):
        first = puzzle((1, 2, 3, 0))
        second = puzzle((0, 2, 3, 1), used=2)
        third = puzzle((0, 1, 3, 2), used=4)
        self.feed(first, first, first, second, second, second, second,
                  third, third, third, third, screen())
        self.solver.run(first)
        self.assertEqual(self.session.click.call_count, 6)

    def test_portrait_replay_computes_and_verifies_three_swaps(self):
        first = puzzle((1, 3, 0, 2), artwork=PORTRAIT_SOLVED)
        second = puzzle((0, 3, 1, 2), used=2, artwork=PORTRAIT_SOLVED)
        third = puzzle((0, 1, 3, 2), used=4, artwork=PORTRAIT_SOLVED)
        self.feed(first, first, first, second, second, second, second,
                  third, third, third, third, screen())
        self.assertFalse(puzzle_visible(self.solver.run(first)))
        assert_clicks_in_boxes(self, [call.args for call in self.session.click.call_args_list],
                               TILE_BOXES[0], TILE_BOXES[2], TILE_BOXES[1], TILE_BOXES[2],
                               TILE_BOXES[2], TILE_BOXES[3])

    def test_palace_replay_computes_and_verifies_three_swaps(self):
        first = puzzle((3, 0, 1, 2), artwork=PALACE_SOLVED)
        second = puzzle((0, 3, 1, 2), used=2, artwork=PALACE_SOLVED)
        third = puzzle((0, 1, 3, 2), used=4, artwork=PALACE_SOLVED)
        self.feed(first, first, first, second, second, second, second,
                  third, third, third, third, screen())
        self.assertFalse(puzzle_visible(self.solver.run(first)))
        assert_clicks_in_boxes(self, [call.args for call in self.session.click.call_args_list],
                               TILE_BOXES[0], TILE_BOXES[1], TILE_BOXES[1], TILE_BOXES[2],
                               TILE_BOXES[2], TILE_BOXES[3])

    def test_scaled_correct_swaps_do_not_pause_verification(self):
        for (name, artwork), (width, height) in itertools.product(ARTWORKS, ((830, 466), (1600, 900))):
            with self.subTest(artwork=name, size=(width, height)):
                views = ()
                for used, order in enumerate(((2, 1, 3, 0), (0, 1, 3, 2))):
                    current = puzzle(order, used=used, artwork=artwork)
                    frame = np.array(Image.fromarray(current.frame).resize(
                        (width, height), Image.Resampling.BILINEAR))
                    blocks = [TextBlock(b.text, b.score,
                                        (b.box[0] * width / 834, b.box[1] * height / 470,
                                         b.box[2] * width / 834, b.box[3] * height / 470))
                              for b in current.blocks]
                    views = (*views, DailyView(frame, blocks))
                first, second = views
                self.session.click.reset_mock()

                def read():
                    current = (first, second, screen())[min(self.session.click.call_count // 2, 2)]
                    blocks = [TextBlock(b.text, b.score,
                                        (b.box[0] * current.width / 834, b.box[1] * current.height / 470,
                                         b.box[2] * current.width / 834, b.box[3] * current.height / 470))
                              for b in current.blocks]
                    self.runner.view = DailyView(current.frame, blocks, self.now)
                    return self.runner.view

                self.runner.read = read
                self.assertFalse(puzzle_visible(self.solver.run(first)))
                self.assertEqual(self.session.click.call_count, 4)
                boxes = tuple((x * width / 834, y * height / 470, w * width / 834, h * height / 470)
                              for x, y, w, h in (TILE_BOXES[i] for i in (0, 3, 2, 3)))
                assert_clicks_in_boxes(self, [call.args for call in self.session.click.call_args_list], *boxes)

    def test_ambiguous_or_extra_pale_edge_prevents_input(self):
        for pale_rows in (95, 159):
            edge = np.concatenate((np.full((pale_rows, 15, 3), (195, 225, 245), np.uint8),
                                   np.full((159 - pale_rows, 15, 3), 50, np.uint8)), axis=0)
            tile = np.concatenate((PORTRAIT_SOLVED[0][:, :-15], edge), axis=1)
            with self.subTest(pale_rows=pale_rows), self.assertRaises(QuizError):
                self.solver.run(puzzle(artwork=(tile, *PORTRAIT_SOLVED[1:])))
        self.session.click.assert_not_called()

    def test_false_cream_samples_and_conflicting_frame_evidence_never_click(self):
        centers = np.rint(np.linspace(22, 136, 9)).astype(int)
        distances = np.abs(np.arange(159)[:, None] - centers[None, :])
        sampled_rows = (distances <= 2).any(axis=1)
        sampled_columns = (np.arange(15) >= 4) & (np.arange(15) < 9)
        dots = sampled_rows[:, None] & sampled_columns[None, :]
        sparse = np.where(dots[:, :, None], np.array([195, 225, 245], np.uint8), np.uint8(40))
        palette = np.array([[195, 225, 245], [160, 180, 235]], np.uint8)
        alternating = np.broadcast_to(palette[distances.argmin(axis=1) % 2][:, None, :], (159, 15, 3))
        edges = (("samples-only", sparse), ("different-cream-colors", alternating),
                 *((f"supported-{count}", cream_edge_with_missing_samples(count)) for count in range(7)))
        self.runner.read = MagicMock(side_effect=AssertionError("Ambiguous first frame must not acquire input targets"))
        for name, edge in edges:
            tile = np.concatenate((PORTRAIT_SOLVED[0][:, :-15], edge), axis=1)
            with self.subTest(edge=name), self.assertRaisesRegex(QuizError, "外边缘不明确"):
                self.solver.run(puzzle(artwork=(tile, *PORTRAIT_SOLVED[1:])))
        self.runner.read.assert_not_called()
        self.session.click.assert_not_called()

    def test_stale_start_and_stop_during_pause_prevent_input(self):
        current = puzzle()
        current.captured_at = self.now - 11
        with self.assertRaises(QuizError):
            self.solver.run(current)
        self.runner.sleep = lambda seconds: setattr(self.runner, "should_stop", lambda: True)
        with self.assertRaises(DailyStopped):
            self.solver.run(puzzle())
        self.session.click.assert_not_called()

    def test_selected_tile_can_increment_the_operation_counter(self):
        self.feed(puzzle(), puzzle(used=1), puzzle(used=1), screen())
        self.solver.run(puzzle())
        self.assertEqual(self.session.click.call_count, 2)

    def test_countdown_after_full_plan_is_never_retried(self):
        self.feed(puzzle())
        with self.assertRaisesRegex(QuizError, "计划已执行完毕.*仍在倒计时"):
            self.solver.run(puzzle())
        self.assertEqual(self.session.click.call_count, 2)

    def test_failed_moves_finish_only_the_initial_plan_then_pause(self):
        current = puzzle((1, 2, 3, 0))
        self.feed(current)
        with patch("puzzle_tasks.corner_order", wraps=corner_order) as recognize:
            with self.assertRaisesRegex(QuizError, "计划已执行完毕.*仍在倒计时"):
                self.solver.run(current)
        recognize.assert_called_once()
        self.assertEqual(self.session.click.call_count, 6)

    def test_insufficient_budget_for_whole_plan_prevents_all_input(self):
        current = puzzle((1, 2, 3, 0), used=5)
        self.feed(current)
        with self.assertRaisesRegex(QuizError, "不足以执行完整计划"):
            self.solver.run(current)
        self.session.click.assert_not_called()

    def test_early_page_exit_cancels_remaining_planned_clicks(self):
        current = puzzle((1, 2, 3, 0))
        self.feed(current, current, current, screen())
        self.assertFalse(puzzle_visible(self.solver.run(current)))
        self.assertEqual(self.session.click.call_count, 2)

    def test_already_solved_waits_for_page_exit_without_clicking(self):
        current = puzzle((0, 1, 2, 3))
        self.feed(current, screen())
        self.assertFalse(puzzle_visible(self.solver.run(current)))
        self.session.click.assert_not_called()

    def test_time_or_operation_budget_shortage_prevents_input(self):
        for current in (puzzle(used=9), puzzle(seconds=3)):
            with self.subTest():
                with self.assertRaisesRegex(QuizError, "不足"):
                    self.solver.run(current)
        self.session.click.assert_not_called()

    def test_changed_page_or_tiles_during_pause_prevents_input(self):
        for current in (screen(), puzzle((1, 0, 3, 2))):
            self.feed(current)
            with self.assertRaises(QuizError):
                self.solver.run(puzzle())
        self.session.click.assert_not_called()

    def test_stop_between_tile_clicks_prevents_second_input(self):
        self.feed(puzzle())
        self.runner.should_stop = lambda: self.session.click.called
        with self.assertRaises(DailyStopped):
            self.solver.run(puzzle())
        self.session.click.assert_called_once()

    def test_ring_continues_after_success_transition_without_reclicking_task(self):
        current = puzzle((0, 1, 2, 3), used=1)
        transition = DailyView(current.frame, [b for b in current.blocks if "秒" not in b.text])
        self.feed(puzzle(), puzzle(), puzzle(), puzzle(), transition, screen(count=100), screen(count=200))
        self.runner.answer_quiz = MagicMock()
        with patch.object(self.runner, "open_ring") as activity:
            result = self.runner.run()
        self.assertEqual(result["reason"], "completed")
        self.assertEqual(result["progress"], 200)
        activity.assert_not_called()
        self.runner.answer_quiz.assert_not_called()
        self.assertEqual(self.session.click.call_count, 2)

    def test_ring_started_on_puzzle_skips_activity_and_quiz(self):
        self.feed(puzzle(), puzzle(), puzzle(), puzzle(), screen(), screen(), screen("battle"))
        self.runner.answer_quiz = MagicMock()
        with patch.object(self.runner, "open_ring") as activity:
            self.runner.run()
        activity.assert_not_called()
        self.runner.answer_quiz.assert_not_called()
        self.assertEqual(self.session.click.call_count, 2)


if __name__ == "__main__":
    unittest.main()
