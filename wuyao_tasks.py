"""Timed Wuyao arena: right-hand daily tracker only, at most three matches."""
import random
import re
import time
from datetime import timedelta
from functools import lru_cache

import numpy as np
from PIL import Image

from daily_tasks import (BATTLE_ENTRY_WAIT_SECONDS, MAIN_PAGE_WAIT_SECONDS, SUBPAGE_WAIT_SECONDS,
                         DailyRunner, DailyStopped, DailyTimeout, compact)
from local_vision import scaled_roi, template_matches
from maa_adapter import ROOT
from pet_battle import AUTO_BUTTON, AutoButtonNotFound, auto_target as battle_auto_target, combat_visible
from quiz_core import QuizError
from quiz_vision import INPUT_PAUSE_SECONDS
from ring_tasks import DAILY_TAB, daily_tracker_selected

NAME = "争锋武耀台"
TRACKER_NAMES = frozenset({NAME, "争锋武曜台"})
WINDOWS = ((12 * 60 + 20, 13 * 60), (18 * 60, 19 * 60))
START_DELAY_MINUTES = 2
MAX_CHECKS = 2
CHECK_INTERVAL_SECONDS = 60
MATCH_POLL_SECONDS = 5
BATTLE_LOAD_SECONDS = BATTLE_ENTRY_WAIT_SECONDS
AUTO_READY_POLL_SECONDS = 1
AUTO_READY_TIMEOUT_SECONDS = 15
BATTLE_POLL_SECONDS = 10
MATCH_TIMEOUT_SECONDS = 120
BATTLE_TIMEOUT_SECONDS = 600
TRACKER = (677, 104, 151, 326)
ACTIVE_BUTTON = (775, 408, 47, 45)
SKILL_BUTTON = (526, 291, 16, 17)
SKILL_CHOICE = (515, 216, 32, 30)
VICTORY_TITLE = (389, 82, 68, 50)
RESULT_TARGET = (365, 320, 110, 100)
RESULT_CLOSE_ATTEMPTS = 2


def window_key(now):
    minute = now.hour * 60 + now.minute
    return next(((now.date(), start) for start, end in WINDOWS if start <= minute < end), None)


class WuyaoSchedule:
    def __init__(self):
        self.checks = {}

    def due(self, now):
        key = window_key(now)
        if key is None or now.hour * 60 + now.minute < key[1] + START_DELAY_MINUTES:
            return False
        count, last = self.checks.get(key, (0, None))
        return count < MAX_CHECKS and (last is None or now >= last + timedelta(seconds=CHECK_INTERVAL_SECONDS))

    def record(self, now, *, finished=False):
        key = window_key(now)
        if key is not None:
            count = MAX_CHECKS if finished else self.checks.get(key, (0, None))[0] + 1
            self.checks = {**{k: v for k, v in self.checks.items() if k[0] == now.date()}, key: (count, now)}
        return key

    def finish(self, key):
        if key in self.checks:
            self.checks = {**self.checks, key: (MAX_CHECKS, self.checks[key][1])}


@lru_cache(maxsize=4)
def template(name):
    try:
        with Image.open(ROOT / "assets/wuyao" / f"{name}.png") as image:
            return np.asarray(image.convert("RGB"))[:, :, ::-1]
    except OSError as exc:
        raise QuizError(f"武耀台校准素材无法读取：{name}，未点击。") from exc


def matches(view, name, box):
    return template_matches(view.frame, template(name), scaled_roi(box, view.width, view.height))


def world_visible(view):
    return (not view.activity_panel and "日常" in view.text((680, 78, 60, 28))
            and "活动" in view.text((755, 78, 65, 28)))


def require_idle_world(view, *, preempt=False):
    if preempt:
        from wuyao_navigation import blocking_popup
        if blocking_popup(view):
            raise QuizError("当前仍有任务弹窗，未点击弹窗后方的武耀台入口。")
    if (not world_visible(view) or (not preempt and view.tracking()) or combat_visible(view) or npc_visible(view)
            or lobby_visible(view) or matching_visible(view) or result_visible(view)):
        raise QuizError("未确认空闲主界面右侧日常，未前往武耀台。")


def tracker_target(view, *, preempt=False):
    require_idle_world(view, preempt=preempt)
    if daily_tracker_selected(view) is not True:
        raise QuizError("未确认右侧日常页签已选中，不能判断武耀台任务是否存在。")
    tracked = view.inside(TRACKER)
    if not preempt and any(re.fullmatch(re.escape(prefix) + r"[^()/]{0,35}\(([1-9]\d*)/([1-9]\d*)\)", compact(b.text))
                           for b in tracked for prefix in ("帮派", "师门", "五环", "宝图", "200环")):
        raise QuizError("右侧另有任务正在执行，未前往武耀台。")
    titles = [b for b in tracked if compact(b.text) in TRACKER_NAMES]
    if not titles:
        return None
    if len(titles) != 1:
        raise QuizError("右侧争锋武耀台任务不唯一，未点击。")
    # shortcut: only the calibrated tracker title is clickable; do not search the activity list.
    return titles[0].box


def require_tracker(view, *, preempt=False):
    box = tracker_target(view, preempt=preempt)
    if box is None:
        raise QuizError("等待期间右侧武耀台任务已消失，未点击。")
    return box


def npc_visible(view):
    return "真武道童" in view.text((585, 168, 180, 35))


def npc_target(view):
    if not npc_visible(view):
        raise QuizError("未确认真武道童，未选择第一个选项。")
    return view.find("我要以武会友", (548, 282, 230, 45))


def lobby_visible(view):
    # OCR reads the illustrated 耀 as 曜 on the supplied lobby screenshot.
    title = view.text((350, 50, 130, 40))
    info = view.text((305, 87, 390, 35))
    return (title in ("武耀台", "武曜台") and "本赛季结束时间" in info
            and view.text((555, 350, 140, 48)) == "开始匹配"
            and "每天首场对战" in view.text((305, 390, 390, 30)))


def remaining(view):
    if not lobby_visible(view):
        raise QuizError("未确认武耀台匹配界面，未点击。")
    count = re.fullmatch(r"剩余([0-3])次", view.text((485, 350, 72, 48)))
    if count is None:
        raise QuizError("武耀台剩余次数无法确认，已暂停，不追加匹配。")
    return int(count[1])


def match_target(view, expected):
    if remaining(view) != expected or expected <= 0:
        raise QuizError("武耀台剩余次数在停顿期间变化，未开始匹配。")
    return view.find("开始匹配", (555, 350, 140, 48))


def matching_visible(view):
    return "匹配中" in view.text((340, 170, 150, 95)) and "取消匹配" in view.text((340, 370, 150, 45))


def auto_active(view):
    return combat_visible(view) and matches(view, "active", ACTIVE_BUTTON)


def auto_target(view):
    if auto_active(view):
        raise QuizError("未确认战斗及未开启的自动战斗按钮，未点击。")
    return battle_auto_target(view)


def skill_target(view, *, choice=False):
    box, name = (SKILL_CHOICE, "skill_choice") if choice else (SKILL_BUTTON, "skill")
    if not auto_active(view) or not matches(view, name, box):
        raise QuizError("武耀台额外技能按钮无法确认，跳过，不影响战斗。")
    return box


def result_visible(view):
    # shortcut: defeat needs a readable title until a real defeat screenshot is supplied.
    return (not combat_visible(view) and "获得奖励" in view.text((360, 172, 130, 34))
            and (matches(view, "victory", VICTORY_TITLE)
                 or view.text((340, 8, 155, 130)) in ("失败", "战败", "败北", "惜败")))


def result_target(view):
    if not result_visible(view):
        raise QuizError("未确认武耀台本场结算，未关闭奖励。")
    return RESULT_TARGET


class WuyaoRunner(DailyRunner):
    preempt = False

    def select_daily_tracker(self, view):
        self.check_stop()
        self._check_tap_view(view)
        require_idle_world(view, preempt=self.preempt)
        selected = daily_tracker_selected(view)
        if selected is None:
            raise QuizError("右侧日常／活动页签状态无法确认，未检查武耀台任务。")
        if selected:
            return view
        self.sleep(random.uniform(*INPUT_PAUSE_SECONDS))
        self.check_stop()
        current = self.read()
        self._check_tap_view(current)
        if (current.width, current.height) != (view.width, view.height):
            raise QuizError("画面分辨率已变化，未切换日常页签。")
        require_idle_world(current, preempt=self.preempt)
        selected = daily_tracker_selected(current)
        if selected is None:
            raise QuizError("右侧页签在等待期间无法确认，未点击。")
        if selected:
            return current
        self.emit("先切换右侧日常页签，确认选中后再检查武耀台任务。")
        self.tap(current, current.find("日常", DAILY_TAB), urgent=True)
        self.sleep(SUBPAGE_WAIT_SECONDS)
        return self.until(lambda v: daily_tracker_selected(v) is True,
                          "右侧日常页签点击后仍未确认选中，已暂停，未重复点击。", 10)

    def tap_target(self, view, locate):
        self.tap(view, locate(view), locate=locate)

    def wait(self, predicate, message, timeout, interval):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            view = self.read()
            if predicate(view):
                return view
            self.sleep(min(interval, max(0, deadline - time.monotonic())))
        raise DailyTimeout(message)

    def enter(self, view):
        view = self.select_daily_tracker(view)
        self.tap_target(view, lambda v: require_tracker(v, preempt=self.preempt))
        self.sleep(MAIN_PAGE_WAIT_SECONDS)
        view = self.until(npc_visible, "前往武耀台后未确认真武道童，未重复前往。", 45)
        self.tap_target(view, npc_target)
        self.sleep(SUBPAGE_WAIT_SECONDS)
        return self.until(lobby_visible, "NPC选择后未打开武耀台匹配页，未重复点击。", 15)

    def try_skill(self, view):
        # shortcut: tiny icon matching may skip low-resolution frames; recalibrate if real-device skips persist.
        try:
            self.tap_target(view, skill_target)
            self.sleep(SUBPAGE_WAIT_SECONDS)
            view = self.until(lambda v: auto_active(v) and matches(v, "skill_choice", SKILL_CHOICE),
                              "额外技能菜单未识别，跳过。", 3)
            self.tap_target(view, lambda v: skill_target(v, choice=True))
            self.sleep(SUBPAGE_WAIT_SECONDS)
            self.emit("已尝试选择技能菜单下排中间技能，继续等待战斗。")
        except QuizError as exc:
            self.check_stop()
            self.emit(f"额外技能操作未完成，继续主任务：{exc}")

    def wait_battle_controls(self, view):
        size = (view.width, view.height)
        self.emit("已进入武耀台战斗，等待5秒加载，再每1秒检查自动按钮，最多追加等待15秒。")
        self.sleep(BATTLE_LOAD_SECONDS)
        deadline = time.monotonic() + AUTO_READY_TIMEOUT_SECONDS
        while True:
            current = self.read()
            self._check_tap_view(current)
            if (current.width, current.height) != size:
                raise QuizError("画面分辨率已变化，未点击自动战斗。")
            if time.monotonic() > deadline:
                break
            if auto_active(current) or result_visible(current) or lobby_visible(current):
                return current
            try:
                auto_target(current)
            except AutoButtonNotFound:
                if time.monotonic() >= deadline:
                    break
                self.sleep(min(AUTO_READY_POLL_SECONDS, max(0, deadline - time.monotonic())))
            else:
                return current
        raise DailyTimeout("战斗加载等待5秒后又检查15秒，仍未确认自动战斗按钮，已暂停，未点击。")

    def play_round(self, view, expected):
        self.emit(f"武耀台剩余 {expected} 场：开始匹配，每5秒检查。")
        self.tap_target(view, lambda v: match_target(v, expected))
        self.sleep(SUBPAGE_WAIT_SECONDS)
        view = self.wait(lambda v: combat_visible(v) and not matching_visible(v),
                         "武耀台匹配超过2分钟，已暂停，未重复匹配。",
                         MATCH_TIMEOUT_SECONDS, MATCH_POLL_SECONDS)
        return self.finish_round(view, expected)

    def dismiss_result(self, view):
        if not result_visible(view):
            return view
        size = (view.width, view.height)
        self.emit("已确认武耀台本场结算，点击屏幕关闭奖励，未关闭时最多再点击一次。")
        for attempt in range(RESULT_CLOSE_ATTEMPTS):
            self.tap_target(view, result_target)
            self.sleep(SUBPAGE_WAIT_SECONDS)
            is_last = attempt + 1 == RESULT_CLOSE_ATTEMPTS
            view = self.until(
                lambda v: (not is_last and result_visible(v))
                or (not result_visible(v) and (lobby_visible(v) or world_visible(v))),
                "结算后未确认页面状态，未继续点击。" if not is_last
                else "结算后重试一次仍未返回匹配页或主界面，已暂停，未继续点击。", 15)
            self.check_stop()
            self._check_tap_view(view)
            if (view.width, view.height) != size:
                raise QuizError("关闭结算期间画面分辨率已变化，未继续点击。")
            if not result_visible(view):
                return view
            self.emit("新截图确认结算页仍未关闭，重新复核后再点击一次；总共最多两次。")

    def finish_round(self, view, expected):
        view = self.wait_battle_controls(view)
        if combat_visible(view) and not auto_active(view):
            self.tap_target(view, auto_target)
            self.sleep(SUBPAGE_WAIT_SECONDS)
        view = self.until(lambda v: auto_active(v) or result_visible(v) or lobby_visible(v),
                          "未确认自动战斗已开启，已暂停，未重复切换。", 10)
        if auto_active(view):
            self.emit(f"已确认自动战斗开启，尝试额外技能；每{BATTLE_POLL_SECONDS}秒检查战斗结束。")
            self.try_skill(view)
            view = self.wait(lambda v: result_visible(v) or lobby_visible(v),
                             "武耀台战斗超过10分钟，未确认结束，已暂停。",
                             BATTLE_TIMEOUT_SECONDS, BATTLE_POLL_SECONDS)
        view = self.dismiss_result(view)
        if world_visible(view) and (expected is None or expected > 1):
            view = self.enter(view)
        if lobby_visible(view):
            count = remaining(view)
            if expected is None and count == 3:
                raise QuizError("续接战斗后剩余次数仍为3，无法确认本场已计次，已暂停，不追加匹配。")
            if expected is not None and count != expected - 1:
                raise QuizError("战斗后武耀台剩余次数未减少1，已暂停，不追加匹配。")
        return view

    def run(self, *, preempt=False):
        self.preempt = preempt
        try:
            view = self.start_view()
            if preempt:
                from wuyao_navigation import prepare_priority
                view = prepare_priority(self, view)
            view = self.dismiss_result(view)
            resumed = 0
            if matching_visible(view):
                self.emit("已在武耀台匹配中，接续当前场，每5秒检查，不重新前往或重复匹配。")
                view = self.wait(lambda v: combat_visible(v) and not matching_visible(v),
                                 "武耀台匹配超过2分钟，已暂停，未重复匹配。",
                                 MATCH_TIMEOUT_SECONDS, MATCH_POLL_SECONDS)
                view = self.finish_round(view, expected=None)
                resumed = 1
            elif not lobby_visible(view):
                view = self.select_daily_tracker(view)
                if tracker_target(view, preempt=self.preempt) is None:
                    message = "已确认右侧日常页签选中，未找到争锋武耀台，本次未前往。"
                    self.save(message)
                    self.emit(message)
                    return {"reason": "not_available", "message": message, "completed": 0}
                view = self.enter(view)
            count = remaining(view)
            for expected in range(count, 0, -1):
                self.check_stop()
                view = self.play_round(view, expected)
            if preempt:
                from wuyao_navigation import leave_priority
                leave_priority(self, view)
            completed = resumed + count
            message = f"武耀台本次已完成 {completed} 场，剩余场次已结束，不追加匹配。"
            self.emit(message)
            return {"reason": "completed", "completed": completed, "message": message}
        except DailyStopped:
            return {"reason": "stopped", "message": "武耀台已停止后续操作。"}
        except QuizError as exc:
            self.save(str(exc))
            raise
        finally:
            self.save_metrics()
