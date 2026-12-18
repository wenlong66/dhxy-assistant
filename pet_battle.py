"""Three daily solo pet battles; calibrated navigation, no combat skill selection."""
import random
import re
import time
from functools import lru_cache

import numpy as np
from PIL import Image

from daily_tasks import (BATTLE_ENTRY_WAIT_SECONDS, MAIN_PAGE_WAIT_SECONDS, SUBPAGE_WAIT_SECONDS,
                         Card, DailyTimeout, TABLE, compact)
from local_vision import scaled_roi, template_matches
from maa_adapter import ROOT
from quiz_core import QuizError
from quiz_vision import INPUT_PAUSE_SECONDS

NAME = "召唤兽比斗：单人"
CARD_TITLE = "比斗-单人"
TOTAL = 3
MATCH_POLL_SECONDS = 5
AUTO_RECHECK_SECONDS = 5
BATTLE_POLL_SECONDS = 10
MATCH_TIMEOUT_SECONDS = 120
BATTLE_TIMEOUT_SECONDS = 600
MAX_SCROLLS = 6
SWIPE_MS = 500
AUTO_BUTTON = (783, 417, 31, 31)
AUTO_SEARCH_RADIUS = 4
CLOSE_BUTTON = (702, 49, 20, 20)
CLOSE_SEARCH_RADIUS = 4
BROOM_RETURN_BUTTON = (716, 414, 33, 27)
VICTORY_TITLE = (338, 12, 176, 133)
RESULT_TARGET = (340, 270, 150, 110)
ASSETS = ROOT / "assets/pet_battle"


@lru_cache(maxsize=4)
def template(name):
    try:
        return np.asarray(Image.open(ASSETS / f"{name}.png").convert("RGB"))[:, :, ::-1]
    except OSError as exc:
        raise QuizError(f"比斗校准素材无法读取：{name}，未点击。") from exc


def matches(view, name, box):
    return template_matches(view.frame, template(name), scaled_roi(box, view.width, view.height))


def locate_button(view, name, box, radius):
    x, y, w, h = box
    offsets = sorted(((dx, dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)),
                     key=lambda offset: offset[0] ** 2 + offset[1] ** 2)
    for dx, dy in offsets:
        target = (x + dx, y + dy, w, h)
        if matches(view, name, target):
            return target
    return None


def activity_entry(view):
    if view.activity_panel or "日常" not in view.text((680, 78, 60, 28)) or "活动" not in view.text((755, 78, 65, 28)):
        raise QuizError("未确认主界面活动入口，未点击比斗。")
    return (8, 108, 42, 42)


def broom_return(view):
    if not view.sweep_panel:
        raise QuizError("金扫帚列表已变化，未返回日常页。")
    view.find("返回", (700, 430, 65, 38))
    if not matches(view, "broom_return", BROOM_RETURN_BUTTON):
        raise QuizError("金扫帚返回箭头无法确认，未点击。")
    return BROOM_RETURN_BUTTON


def battle_card(view):
    if not view.activity_panel or view.sweep_panel:
        raise QuizError("未确认普通活动日常页，未领取比斗。")
    title = view.find(CARD_TITLE, TABLE)
    left, y = (250 if title[0] < 480 else 483), title[1]
    if y + 65 > 350:
        raise QuizError("比斗卡片被遮挡，未领取。")
    text = view.text((left + 53, y + 23, 113, 22))
    counts = re.findall(r"(?<![\d/+-])\d+/\d+(?![\d/])", text)
    if len(counts) != 1 or not re.fullmatch(r"[0-3]/3", counts[0]) or "活跃度" in text:
        raise QuizError("比斗日次数无法确认，未点击；不能用活跃度或15场上限代替。")
    current = int(counts[0][0])
    if current == TOTAL:
        return Card(NAME, current, TOTAL, "", None)
    buttons = [b.box for b in view.inside((left + 155, y + 23, 74, 45)) if compact(b.text) in ("前往", "前注")]
    if len(buttons) != 1:
        raise QuizError("比斗前往按钮无法唯一确认，未点击。")
    return Card(NAME, current, TOTAL, "前往", buttons[0])


def npc_visible(view):
    return "小朱雀" in view.text((590, 166, 170, 40))


def npc_option(view):
    if not npc_visible(view):
        raise QuizError("未确认小朱雀，未选择比斗。")
    return view.find("召唤兽比斗（单人）", (545, 282, 235, 42))


def lobby_visible(view):
    return ("本赛季结束时间" in view.text((460, 68, 220, 30))
            and all(word in view.text((140, 380, 550, 35)) for word in ("每日上限15场", "前3次对战"))
            and view.text((575, 337, 115, 40)) == "开始匹配")


def lobby_target(view, close=False):
    if not lobby_visible(view):
        raise QuizError("未确认召唤兽比斗匹配界面，未点击。")
    if close:
        target = locate_button(view, "close", CLOSE_BUTTON, CLOSE_SEARCH_RADIUS)
        if target is None:
            raise QuizError("比斗右上角关闭按钮无法确认，未点击。")
        return target
    return view.find("开始匹配", (575, 337, 115, 40))


def matching_visible(view):
    return "对阵" in view.text((340, 25, 145, 65)) and "匹配中" in view.text((345, 185, 145, 80))


def combat_visible(view):
    text = view.text((0, 20, 100, 45))
    return "回合" in text and "战斗指令" in text


class AutoButtonNotFound(QuizError):
    pass


def auto_target(view):
    if combat_visible(view):
        target = locate_button(view, "auto", AUTO_BUTTON, AUTO_SEARCH_RADIUS)
        if target is not None:
            return target
    raise AutoButtonNotFound("未确认战斗及未开启的自动战斗按钮，未点击。")


def result_visible(view):
    # shortcut: victory art is calibrated; defeat needs readable title until a real defeat crop is supplied.
    return (matches(view, "victory", VICTORY_TITLE)
            or view.text(VICTORY_TITLE) in ("失败", "战败", "败北", "惜败"))


def result_target(view):
    if not result_visible(view) or combat_visible(view) or lobby_visible(view):
        raise QuizError("未确认本场比斗结算，未点击屏幕。")
    return RESULT_TARGET


class PetBattle:
    def __init__(self, runner):
        self.runner = runner

    def tap(self, view, locate):
        self.runner.tap(view, locate(view), locate=locate)

    def scroll(self, view, upward, *, validate=None):
        r = self.runner
        r.check_stop()
        r._check_tap_view(view)
        if not view.activity_panel or view.sweep_panel:
            raise QuizError("未确认普通日常列表，未滑动。")
        if validate is not None:
            validate(view)
        r.sleep(random.uniform(*INPUT_PAUSE_SECONDS))
        r.check_stop()
        current = r.read()
        r._check_tap_view(current)
        if (current.width, current.height) != (view.width, view.height) or not current.activity_panel or current.sweep_panel:
            raise QuizError("等待期间日常列表已变化，未滑动。")
        if validate is not None:
            validate(current)
            r._check_tap_view(current)
        # shortcut: this swipe stays inside the calibrated ordinary card grid; recalibrate if the grid moves.
        start, end = (145, 320) if upward else (320, 145)
        r.check_stop()
        try:
            r.session.swipe(round(600 * current.width / 834), round(start * current.height / 470),
                            round(600 * current.width / 834), round(end * current.height / 470), SWIPE_MS)
        finally:
            r.reader.invalidate()
        r.sleep(SUBPAGE_WAIT_SECONDS)
        return r.read()

    def inspect(self):
        r = self.runner
        view = r.dismiss_task_window(r.read())
        if view.sweep_panel:
            self.tap(view, broom_return)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(lambda v: v.activity_panel and not v.sweep_panel, "未返回普通日常页，未重复点击。", 10)
        elif not view.activity_panel:
            self.tap(view, activity_entry)
            r.sleep(MAIN_PAGE_WAIT_SECONDS)
            view = r.until(lambda v: v.activity_panel, "普通日常页未打开，未重复点击。", 10)
        for upward in (True, False):
            for attempt in range(MAX_SCROLLS + 1):
                if CARD_TITLE in view.text(TABLE) and view.find(CARD_TITLE, TABLE)[1] + 65 <= 350:
                    return self.stable_card(view)
                if attempt < MAX_SCROLLS:
                    view = self.scroll(view, upward)
        r.check_stop()
        r._check_tap_view(view)
        if not view.activity_panel or view.sweep_panel:
            raise QuizError("查找比斗时普通日常页已变化，未判断完成。")
        if CARD_TITLE in view.text(TABLE):
            raise QuizError("比斗卡片仍被遮挡，未判断完成。")
        r.emit("滑动后仍未找到比斗-单人卡片，按已完成处理，继续后续任务；日次数未知。")
        return view, Card(NAME, None, TOTAL, "", None)

    def stable_card(self, view):
        r = self.runner
        deadline = time.monotonic() + 15
        previous = None
        error = "比斗日次数持续变化。"
        while True:
            try:
                card = battle_card(view)
            except QuizError as exc:
                previous = None
                error = str(exc)
            else:
                if card == previous:
                    return view, card
                previous = card
            if time.monotonic() >= deadline:
                raise QuizError("等待比斗卡片稳定超过15秒，未点击。" + error)
            r.sleep(r.options.poll_seconds)
            view = r.read()

    def wait(self, predicate, message, timeout, interval):
        r = self.runner
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            view = r.read()
            if predicate(view):
                return view
            r.sleep(min(interval, max(0, deadline - time.monotonic())))
        raise DailyTimeout(message)

    def enable_auto(self, view):
        r = self.runner
        size = (view.width, view.height)
        for attempt in range(2):
            r.check_stop()
            r._check_tap_view(view)
            if (view.width, view.height) != size:
                raise QuizError("画面分辨率已变化，未点击自动战斗。")
            try:
                self.tap(view, auto_target)
            except AutoButtonNotFound:
                r.check_stop()
                if attempt:
                    r.emit("自动战斗按钮再次未识别，跳过本场自动按钮操作，继续等待结算。")
                    return
                r.emit("自动战斗按钮未识别，等待5秒后重新截图识别一次。")
                r.sleep(AUTO_RECHECK_SECONDS)
                view = r.read()
            else:
                r.sleep(SUBPAGE_WAIT_SECONDS)
                r.emit("已点击自动战斗，不重复切换自动。")
                return

    def play_round(self, view, current):
        r = self.runner
        r.emit(f"召唤兽比斗第 {current + 1}/3 场：开始匹配，每5秒检查。")
        self.tap(view, lobby_target)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        view = self.wait(lambda v: combat_visible(v) and not matching_visible(v),
                         "比斗匹配超过2分钟，已暂停，未重复匹配。",
                         MATCH_TIMEOUT_SECONDS, MATCH_POLL_SECONDS)
        size = (view.width, view.height)
        r.sleep(BATTLE_ENTRY_WAIT_SECONDS)
        view = r.read()
        r._check_tap_view(view)
        if (view.width, view.height) != size:
            raise QuizError("画面分辨率已变化，未点击自动战斗。")
        if combat_visible(view):
            self.enable_auto(view)
        r.emit("每10秒检查本场胜负结算，不操作技能或重复切换自动。")
        view = self.wait(lambda v: result_visible(v) and not combat_visible(v),
                         "比斗战斗超过10分钟，未确认结算，已暂停。",
                         BATTLE_TIMEOUT_SECONDS, BATTLE_POLL_SECONDS)
        self.tap(view, result_target)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        return r.until(lobby_visible, "结算点击后未返回开始匹配界面，未重复点击。", 15)

    def run(self):
        r = self.runner
        view, card = self.inspect()
        if card.done:
            return
        expected = card.current
        def go(v):
            fresh = battle_card(v)
            if fresh.current != expected or fresh.done:
                raise QuizError("比斗日次数在等待期间变化，未领取。")
            return fresh.button
        self.tap(view, go)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        view = r.until(npc_visible, "等待小朱雀对话超时，未重复前往。", 45)
        self.tap(view, npc_option)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        view = r.until(lobby_visible, "NPC选择后未打开比斗界面，未重复点击。", 15)
        for current in range(expected, TOTAL):
            view = self.play_round(view, current)
        self.tap(view, lambda v: lobby_target(v, close=True))
        r.sleep(SUBPAGE_WAIT_SECONDS)
        r.until(lambda v: not lobby_visible(v) and (v.activity_panel or "日常" in v.text((680, 78, 60, 28))),
                "三场后比斗界面尚未关闭，未重复点击。", 10)
        _, verified = self.inspect()
        if not verified.done:
            raise QuizError("已执行剩余比斗，但日次数未确认3/3，已暂停，不追加匹配。")
        if verified.current == TOTAL:
            r.emit("召唤兽比斗已核对日次数3/3，匹配界面已关闭。")
