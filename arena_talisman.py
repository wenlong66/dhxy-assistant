"""First-card arena holiday talisman; no ordinary arena navigation or result polling."""
from functools import lru_cache

import numpy as np
from PIL import Image

from daily_tasks import SUBPAGE_WAIT_SECONDS, compact
from local_vision import scaled_roi, template_matches
from maa_adapter import ROOT
from quiz_core import QuizError


ARENA = "卓越竞技场"
ITEM_NAME = "竞技场假日符"
FIRST_CARD = (250, 58, 229, 80)
PURSE = (635, 408, 41, 40)
TITLE = (355, 58, 125, 34)
ITEM_TITLE = (525, 145, 100, 20)
USE = (505, 335, 140, 42)
CLOSE = (680, 48, 27, 27)
GRID_COLUMNS = 5
GRID_ROWS = 3
GRID_STEP = (57, 66)
MARK = (187, 178, 12, 12)
CARD_INTERIOR = (169, 150, 43, 24)
MARK_SEARCH_RADIUS = 4
ASSETS = ROOT / "assets/arena_talisman"


@lru_cache(maxsize=3)
def template(name):
    return np.asarray(Image.open(ASSETS / f"{name}.png").convert("RGB"))[:, :, ::-1].copy()


def matches(view, name, roi):
    return template_matches(view.frame, template(name), scaled_roi(roi, view.width, view.height))


def popup_visible(view):
    return view.text(TITLE) == "符文须弥袋"


def first_arena(view, cards, selected):
    if ARENA not in selected or not cards or not view.sweep_panel:
        return None
    card = cards[0]
    if card.name != ARENA or card.done or card.current is None or not 0 <= card.current < card.total:
        return None
    titles = [b for b in view.inside(FIRST_CARD) if compact(b.text) == ARENA]
    return card if len(titles) == 1 else None


def purse_target(view):
    if popup_visible(view) or not view.sweep_panel or not matches(view, "purse", PURSE):
        raise QuizError("未确认扫帚列表荷包图标，未点击。")
    return PURSE


class ArenaCardMissing(QuizError):
    pass


def card_target(view):
    if not popup_visible(view):
        raise QuizError("符文须弥袋页面已变化，未选择卡片。")
    # shortcut: only the supplied 3x5 bag grid is calibrated; recalibrate after a layout change.
    candidates = [(CARD_INTERIOR[0] + column * GRID_STEP[0],
                   CARD_INTERIOR[1] + row * GRID_STEP[1], *CARD_INTERIOR[2:])
                  for row in range(GRID_ROWS) for column in range(GRID_COLUMNS)
                  if any(matches(view, "arena_mark", (MARK[0] + column * GRID_STEP[0] + dx,
                                                     MARK[1] + row * GRID_STEP[1] + dy, *MARK[2:]))
                         for dy in range(-MARK_SEARCH_RADIUS, MARK_SEARCH_RADIUS + 1)
                         for dx in range(-MARK_SEARCH_RADIUS, MARK_SEARCH_RADIUS + 1))]
    if len(candidates) != 1:
        raise ArenaCardMissing("未找到唯一竞字卡片，关闭符文袋继续原日常逻辑。")
    return candidates[0]


def use_target(view):
    if not popup_visible(view) or view.text(ITEM_TITLE) != ITEM_NAME:
        raise QuizError("未确认选中竞技场假日符，未使用其他道具。")
    return view.find("使用", USE)


def close_target(view):
    if not popup_visible(view) or not matches(view, "close", CLOSE):
        raise QuizError("未确认符文须弥袋及关闭按钮，未点击。")
    return CLOSE


def use_arena_talisman(runner, view, card):
    def locate_purse(current):
        fresh = first_arena(current, runner.list_cards(current), runner.selected)
        if fresh is None or fresh.current != card.current:
            raise QuizError("首项竞技场或日次数已变化，未打开荷包。")
        return purse_target(current)

    runner.emit("首项为未完成竞技场，打开荷包查找竞字假日符。")
    runner.tap(view, locate_purse(view), locate=locate_purse)
    runner.sleep(SUBPAGE_WAIT_SECONDS)
    current = runner.until(popup_visible, "符文须弥袋未打开，未重复点击荷包。", 10)
    used = False
    try:
        runner.tap(current, card_target(current), locate=card_target)
    except ArenaCardMissing:
        runner.emit("未找到唯一竞字卡片，关闭符文袋继续其他日常判断。")
        current = runner.view
    else:
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        current = runner.read()
        runner.tap(current, use_target(current), locate=use_target)
        used = True
        current = runner.read()
    runner.tap(current, close_target(current), locate=close_target)
    runner.sleep(SUBPAGE_WAIT_SECONDS)
    return used
