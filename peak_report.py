"""Limited-time 巅峰日报: check its own badge, page through the report and claim once."""
from functools import lru_cache
import random

import numpy as np
from PIL import Image

from activity_rewards import coverage, record
from daily_tasks import MAIN_PAGE_WAIT_SECONDS, SUBPAGE_WAIT_SECONDS, compact
from daily_welfare import (DAILY_TAB_IDLE_BGR_LOWER, DAILY_TAB_IDLE_BGR_UPPER, DAILY_TAB_MIN_COLOR_FRACTION,
                            SELECTED_BGR_LOWER, SELECTED_BGR_UPPER, DailyWelfare)
from local_vision import scaled_roi, template_matches
from maa_adapter import ROOT
from pet_battle import activity_entry, broom_return
from quiz_core import QuizError

TAB = (370, 59, 103, 41)
TAB_BACKGROUND = (379, 68, 88, 19)
GRID = (249, 107, 463, 249)
TITLE = (66, 78, 54, 144)
ACTIONS = (688, 326, 95, 111)
BUTTONS = {"close": (746, 50, 27, 27), "turn": (717, 385, 36, 27),
           "gift": (705, 378, 42, 27), "stamp": (703, 383, 47, 27)}
PAGES = ("飞升骁龙组", "179惊龙组", "159潜龙组", "领取奖励", "已领取")
LOAD_SECONDS = 12


@lru_cache(maxsize=4)
def template(name):
    try:
        with Image.open(ROOT / "assets/peak_report" / f"{name}.png") as image:
            return np.asarray(image.convert("RGB"))[:, :, ::-1]
    except OSError as exc:
        raise QuizError(f"巅峰日报按钮素材无法读取：{name}") from exc


def matches(view, name):
    return template_matches(view.frame, template(name), scaled_roi(BUTTONS[name], view.width, view.height))


def festival_selected(view):
    return (view.activity_panel and not view.sweep_panel
            and sum(compact(b.text) == "节日限时" for b in view.inside(TAB)) == 1
            and coverage(view, TAB_BACKGROUND, SELECTED_BGR_LOWER, SELECTED_BGR_UPPER) >= DAILY_TAB_MIN_COLOR_FRACTION)


def festival_target(view):
    if (not view.activity_panel or view.sweep_panel or festival_selected(view) or
            coverage(view, TAB_BACKGROUND, DAILY_TAB_IDLE_BGR_LOWER, DAILY_TAB_IDLE_BGR_UPPER) < DAILY_TAB_MIN_COLOR_FRACTION):
        raise QuizError("节日限时页签状态不明或已变化，未切换。")
    return view.find("节日限时", TAB)


def row(view, name):
    x, y, _, _ = view.find(name, GRID)
    if y < 107 or y + 65 > 350:
        raise QuizError(f"{name}卡片不完整，未点击。")
    return (250 if x < 480 else 483), y


def expand_target(view):
    if not festival_selected(view):
        raise QuizError("未确认节日限时页，未点击巅峰观赛活动。")
    left, y = row(view, "巅峰观赛活动")
    if view.text((left + 57, y + 30, 109, 26)) != "包含活动:4个":
        raise QuizError("巅峰观赛分组布局已变化。")
    background = (left + 114, y + 15, 47, 16)
    if coverage(view, background, SELECTED_BGR_LOWER, SELECTED_BGR_UPPER) > .8:
        return None
    # The folded card is pale with the teal point of a downward chevron, not a full button.
    if (coverage(view, background, DAILY_TAB_IDLE_BGR_LOWER, DAILY_TAB_IDLE_BGR_UPPER) < .8
            or coverage(view, (left + 191, y + 45, 8, 6), (127, 158, 57), (231, 233, 180)) < .45
            or coverage(view, (left + 188, y + 35, 14, 6), DAILY_TAB_IDLE_BGR_LOWER, DAILY_TAB_IDLE_BGR_UPPER) < .6):
        raise QuizError("巅峰观赛活动展开箭头无法确认。")
    return left + 189, y + 42, 12, 7


def report_card(view):
    if expand_target(view) is not None:
        raise QuizError("巅峰观赛活动未展开，未点击。")
    _, top = row(view, "巅峰观赛活动")
    left, y = row(view, "巅峰日报")
    if not 70 <= y - top <= 90:
        raise QuizError("未确认展开分组内的巅峰日报。")
    target = view.find("查看", (left + 160, y + 24, 67, 36))
    if view.go_button(left, y) is None:
        raise QuizError("巅峰日报查看按钮未亮起。")
    badge = (left + 214, y - 4, 18, 18)
    red = coverage(view, badge, (0, 28, 188), (153, 166, 255))
    if view.text(badge) == "奖" and red > .3:
        return target
    if not view.text(badge) and red < .07 and coverage(view, badge, (147, 180, 214), (255, 255, 255)) > .45:
        return None
    raise QuizError("巅峰日报奖标无法确认，未点击。")


def report_visible(view):
    return matches(view, "close") and view.text(TITLE) == "巅峰战报"


def report_page(view):
    if not report_visible(view):
        return None
    action = view.text(ACTIONS)
    if action == "翻页有奖翻页" and matches(view, "turn"):
        title = view.text((355, 62, 100, 25))
        # The animated portrait can obscure the last character on the third page.
        if title == "159潜龙":
            return "159潜龙组"
        return title if title in PAGES[:3] else None
    if view.text((151, 56, 95, 36)) == "我的关注" and view.text((268, 390, 82, 32)) == "昨日对局":
        if action == "领取奖励" and matches(view, "gift"):
            return "领取奖励"
        if action == "已领取" and matches(view, "stamp"):
            return "已领取"
    return None


def enter_report(runner, view, completed_interval):
    view = runner.dismiss_task_window(view)
    if view.sweep_panel or not view.activity_panel:
        locate = broom_return if view.sweep_panel else activity_entry
        runner.tap(view, locate(view), locate=locate)
        runner.sleep(SUBPAGE_WAIT_SECONDS if view.sweep_panel else MAIN_PAGE_WAIT_SECONDS)
        view = runner.until(lambda v: v.activity_panel and not v.sweep_panel, "活动面板未打开。", LOAD_SECONDS)
    if not festival_selected(view):
        runner.tap(view, festival_target(view), locate=festival_target)
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        view = runner.until(festival_selected, "节日限时未打开，未重复点击。", LOAD_SECONDS)
    if expand_target(view) is not None:
        runner.tap(view, expand_target(view), locate=expand_target)
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        view = runner.until(lambda v: festival_selected(v) and "巅峰日报" in v.text(GRID),
                            "未确认巅峰日报子卡，未重复展开。", LOAD_SECONDS)
    ready = report_card(view) is not None
    delay = random.uniform(*completed_interval) if ready and completed_interval else runner.options.poll_seconds
    runner.sleep(delay)
    fresh = runner.read()
    runner._check_tap_view(fresh)
    if view.frame.shape != fresh.frame.shape or (report_card(fresh) is not None) != ready:
        raise QuizError("巅峰日报卡片状态已变化，未点击。")
    if not ready:
        runner.emit("巅峰日报当前无奖标，跳过，不进入其他活动。")
        if runner.selected:
            DailyWelfare(runner).open_activity(fresh)
        return None
    runner.tap(fresh, report_card(fresh), locate=report_card)
    runner.sleep(SUBPAGE_WAIT_SECONDS)
    return runner.until(report_visible, "巅峰战报未打开，未重复点击。", LOAD_SECONDS)


def press(runner, view, stage, button):
    def locate(current):
        if report_page(current) != stage:
            raise QuizError(f"战报{stage}页面或按钮已变化，未点击。")
        return BUTTONS[button]
    runner.tap(view, locate(view), locate=locate)
    if button in ("turn", "close"):
        runner.sleep(SUBPAGE_WAIT_SECONDS)


def run_report(runner, completed_interval=None):
    view = runner.read()
    if not report_visible(view):
        view = enter_report(runner, view, completed_interval)
        if view is None:
            return False
    if report_page(view) is None:
        view = runner.until(lambda v: report_page(v) is not None, "战报未加载或没有确认可领取的页面。", LOAD_SECONDS)
    first = PAGES.index(report_page(view))
    for stage, expected in zip(PAGES[first:], PAGES[first + 1:]):
        if stage == "领取奖励":
            record(runner, "巅峰日报：准备领取免费礼盒，结果待确认。")
            press(runner, view, stage, "gift")
        else:
            runner.emit(f"巅峰日报：{stage}，翻页一次。")
            press(runner, view, stage, "turn")
        view = runner.until(lambda v: report_page(v) == expected, f"战报未确认{expected}，已暂停，未重复点击。", LOAD_SECONDS)
        runner._check_tap_view(view)
    if first < len(PAGES) - 1:
        record(runner, "巅峰日报礼盒已领取，已确认印章。")
    else:
        runner.emit("巅峰日报已领取，仅关闭战报。")
    press(runner, view, "已领取", "close")
    runner.until(lambda v: not matches(v, "close") and (v.activity_panel or "日常" in v.text((680, 78, 60, 28))),
                 "战报尚未确认关闭，未重复点击。", LOAD_SECONDS)
    return True
