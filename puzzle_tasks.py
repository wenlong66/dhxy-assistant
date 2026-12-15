"""Calibrated 2x2 click-swap puzzle; no trial swaps or completion guesses."""
from __future__ import annotations

import random
import re

import numpy as np

from daily_tasks import SUBPAGE_WAIT_SECONDS, compact
from quiz_core import QuizError
from quiz_vision import INPUT_PAUSE_SECONDS

BOARD = (368, 101, 316, 318)
PUZZLE_INFO = (120, 165, 230, 210)
TILE_BOXES = tuple((BOARD[0] + col * 158, BOARD[1] + row * 159, 158, 159)
                  for row in range(2) for col in range(2))
CORNERS = ((True, False, False, True), (True, True, False, False),
           (False, False, True, True), (False, True, True, False))
MAX_OPERATIONS = 10
EDGE_BAND = 15
EDGE_MARGIN = 20
FRAME_COVERAGE_MINIMUM = .7
EDGE_SAMPLE_COUNT = 9
EDGE_SAMPLE_SIZE = 5
EDGE_SAMPLE_INSET = 6
EDGE_COLOR_STD_MAXIMUM = 8
EDGE_COLOR_DISTANCE_MAXIMUM = 24
FRAME_SAMPLE_MINIMUM = 7
INTERIOR_SAMPLE_MAXIMUM = 2
FRAME_RED_GREEN_MINIMUM = 10
FRAME_GREEN_BLUE_MINIMUM = 15
SWAP_SETTLE_SECONDS = (1.0, 1.5)


def puzzle_visible(view):
    text = view.text(PUZZLE_INFO)
    return "拼图" in text and "操作规则" in text and "当前进度" in text


def puzzle_state(view):
    if not puzzle_visible(view):
        raise QuizError("未确认拼图界面，未点击。")
    text = compact(view.text(PUZZLE_INFO))
    counts = re.search(r"已操作[:：](\d+)次剩余[:：](\d+)次", text)
    timer = re.search(r"(\d+)秒", view.text((120, 108, 240, 45)))
    if "第1关/共1关" not in text or not counts or not timer:
        raise QuizError("拼图关卡、操作次数或倒计时无法确认，未点击。")
    used, remaining, seconds = int(counts[1]), int(counts[2]), int(timer[1])
    if used + remaining != MAX_OPERATIONS or not 0 <= used <= MAX_OPERATIONS or seconds <= 0:
        raise QuizError("拼图次数或倒计时异常，未点击。")
    return used, remaining, seconds


def puzzle_tiles(view):
    tiles = ()
    for x, y, w, h in TILE_BOXES:
        # Full-frame pixel centers avoid position-dependent shifts from rounded crop origins.
        xs = (x + np.arange(w) + .5) * view.width / 834 - .5
        ys = (y + np.arange(h) + .5) * view.height / 470 - .5
        left, top = np.floor(xs).astype(int), np.floor(ys).astype(int)
        wx, wy = (xs - left)[None, :, None], (ys - top)[:, None, None]
        upper = (view.frame[top[:, None], left] * (1 - wx)
                 + view.frame[top[:, None], left + 1] * wx)
        lower = (view.frame[top[:, None] + 1, left] * (1 - wx)
                 + view.frame[top[:, None] + 1, left + 1] * wx)
        tiles = (*tiles, np.rint(upper * (1 - wy) + lower * wy).astype(np.uint8))
    return tiles


def _cream_pixels(colors):
    signed = colors.astype(float)
    blue, green, red = (signed[..., i] for i in range(3))
    # shortcut: this skin uses warm cream frames; recalibrate if frame colors change.
    return ((red > 180) & (green > 150) & (signed.max(axis=-1) - signed.min(axis=-1) < 80)
            & (red - green > FRAME_RED_GREEN_MINIMUM) & (green - blue > FRAME_GREEN_BLUE_MINIMUM))


def _edge_is_frame(band):
    radius = EDGE_SAMPLE_SIZE // 2
    centers = np.rint(np.linspace(radius, band.shape[1] - radius - 1, EDGE_SAMPLE_COUNT)).astype(int)
    patches = np.stack([band[EDGE_SAMPLE_INSET:EDGE_SAMPLE_INSET + EDGE_SAMPLE_SIZE,
                             center - radius:center + radius + 1] for center in centers])
    colors = np.median(patches, axis=(1, 2))
    supports = (_cream_pixels(colors)
                & (patches.astype(float).std(axis=(1, 2)).max(axis=1) <= EDGE_COLOR_STD_MAXIMUM))
    if supports.any():
        reference = np.median(colors[supports], axis=0)
        supports = supports & (np.abs(colors - reference).max(axis=1) <= EDGE_COLOR_DISTANCE_MAXIMUM)
    votes = int(supports.sum())
    # Full-band support catches obstruction between otherwise convincing sample patches.
    coverage = float(_cream_pixels(band).mean())
    if votes >= FRAME_SAMPLE_MINIMUM and coverage >= FRAME_COVERAGE_MINIMUM:
        return True
    if votes <= INTERIOR_SAMPLE_MAXIMUM and coverage < FRAME_COVERAGE_MINIMUM:
        return False
    return None


def corner_order(tiles):
    if len(tiles) != 4 or any(tile.shape != (159, 158, 3) for tile in tiles):
        raise QuizError("拼图尺寸与已校准的2×2布局不符。")
    order = ()
    for tile in tiles:
        m, n = EDGE_MARGIN, EDGE_BAND
        bands = (tile[:n, m:-m], tile[m:-m, -n:][:, ::-1].transpose(1, 0, 2),
                 tile[-n:, m:-m][::-1], tile[m:-m, :n].transpose(1, 0, 2))
        exterior = tuple(_edge_is_frame(band) for band in bands)
        if any(edge is None for edge in exterior):
            raise QuizError("拼图外边缘不明确，未尝试交换。")
        if exterior not in CORNERS:
            raise QuizError("拼图不是已校准的四角图片，未尝试交换。")
        order = (*order, CORNERS.index(exterior))
    if len(set(order)) != 4:
        raise QuizError("拼图角位无法唯一确认，未尝试交换。")
    return order


def next_swap(order):
    if len(order) != 4 or set(order) != set(range(4)):
        raise QuizError("无效的拼图排列。")
    return next(((slot, order.index(slot)) for slot, tile in enumerate(order) if slot != tile), None)


def swap_plan(order):
    plan = ()
    while pair := next_swap(order):
        first, second = pair
        plan = (*plan, pair)
        order = tuple(order[second] if i == first else order[first] if i == second else tile
                      for i, tile in enumerate(order))
    return plan


def same_tiles(before, after):
    m = EDGE_MARGIN
    return all(a.shape == b.shape and float(np.abs(a[m:-m, m:-m].astype(float) -
                                                  b[m:-m, m:-m].astype(float)).mean()) < 3
               for a, b in zip(before, after))


class PuzzleSolver:
    def __init__(self, runner):
        self.runner = runner

    def tap_tile(self, view, index, before, used):
        self.runner.check_stop()
        self.runner._check_tap_view(view)
        self.runner.sleep(random.uniform(*INPUT_PAUSE_SECONDS))
        self.runner.check_stop()
        current = self.runner.read()
        fresh_used, _, seconds = puzzle_state(current)
        if ((current.width, current.height) != (view.width, view.height) or fresh_used != used
                or seconds < 2 or not same_tiles(before, puzzle_tiles(current))):
            raise QuizError("拼图或操作次数在等待期间变化，未点击。")
        self.runner.tap(current, TILE_BOXES[index], urgent=True)

    def run(self, view):
        _, remaining, seconds = puzzle_state(view)
        plan = swap_plan(corner_order(puzzle_tiles(view)))
        if plan and (remaining < 2 * len(plan) or seconds < 4):
            raise QuizError("拼图剩余次数或时间不足以执行完整计划，未尝试交换。")
        steps = "、".join(f"{first + 1}↔{second + 1}" for first, second in plan)
        self.runner.emit(f"首帧确认2×2拼图，计划{len(plan)}次交换、{2 * len(plan)}次点击：{steps or '已复原'}。")
        for pair in plan:
            if not puzzle_visible(view):
                self.runner.emit("拼图界面已退出，交回活动流程继续检查。")
                return view
            used, remaining, seconds = puzzle_state(view)
            tiles = puzzle_tiles(view)
            if remaining < 2 or seconds < 4:
                raise QuizError("拼图剩余次数或时间不足，未继续执行计划。")
            self.runner.emit(f"按首帧计划交换第{pair[0] + 1}块与第{pair[1] + 1}块。")
            self.tap_tile(view, pair[0], tiles, used)
            current = self.runner.read()
            selected_used, _, _ = puzzle_state(current)
            if not used <= selected_used <= used + 1 or not same_tiles(tiles, puzzle_tiles(current)):
                raise QuizError("选择第一块后拼图已变化，未点击第二块。")
            self.tap_tile(current, pair[1], tiles, selected_used)
            if pair != plan[-1]:
                self.runner.sleep(random.uniform(*SWAP_SETTLE_SECONDS))
                self.runner.check_stop()
                view = self.runner.read()
        if plan:
            self.runner.sleep(SUBPAGE_WAIT_SECONDS)
        view = self.runner.until(lambda v: not puzzle_visible(v),
                                 "拼图计划已执行完毕，但页面仍在倒计时，已暂停，未追加点击或试错。",
                                 5 - SUBPAGE_WAIT_SECONDS if plan else 5)
        self.runner.emit("拼图界面已退出，交回活动流程继续检查。")
        return view
