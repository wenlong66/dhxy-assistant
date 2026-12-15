"""Daily welfare: donation, card, free refinement, home training and parenting gift."""
import random
import re
import time
from functools import lru_cache

import numpy as np
from PIL import Image

from daily_tasks import MAIN_PAGE_WAIT_SECONDS, SUBPAGE_WAIT_SECONDS, Card, TABLE, compact
from local_vision import color_fraction, scaled_roi, template_matches
from maa_adapter import ROOT
from pet_battle import activity_entry, broom_return
from quiz_core import QuizError

NAME = "每日福利"
HEADER = (250, 105, 228, 84)
DAILY_TAB = (250, 58, 110, 43)
DAILY_TAB_GREEN = (260, 68, 90, 18)
DAILY_TAB_MIN_COLOR_FRACTION = .5
DAILY_TAB_IDLE_BGR_LOWER = (150, 180, 200)
DAILY_TAB_IDLE_BGR_UPPER = (255, 255, 255)
CARD_STABLE_TIMEOUT_SECONDS = 15
DONATION_RETURN_TIMEOUT_SECONDS = 15
TASK_TITLES = ("街坊捐献", "每日抽卡", "坐骑福利", "家园灵修", "养育奖励")
WELFARE_TITLES = frozenset((*TASK_TITLES, "暴击养成"))
DONE_SEARCH_RADIUS = 4
DONE_TOP_OFFSET = 35
DONE_VERTICAL_SEARCH_RADIUS = 8
HOME_NPC_TITLE = (590, 165, 150, 42)
HOME_NPC_OPTION = (550, 285, 228, 43)
HOME_EXPERIENCE = (285, 68, 105, 40)
HOME_INTIMACY = (395, 68, 103, 40)
HOME_TIMES = (450, 349, 92, 30)
HOME_SECOND_PET = (105, 148, 164, 68)
HOME_SELECTED_EDGE = (254, 156, 7, 52)
HOME_START_BUTTON = (522, 387, 130, 33)
HOME_CLOSE_BUTTON = (709, 39, 34, 34)
HOME_START_WAIT_SECONDS = 5
PARENTING_TAB = (135, 94, 110, 43)
PARENTING_GIFT = (145, 164, 173, 56)
PARENTING_CLAIM = (177, 358, 110, 32)
PARENTING_CLOSE = (705, 64, 34, 34)
MOUNT_PROMPT = (160, 95, 330, 31)
MOUNT_LAST_NAME = (225, 292, 145, 31)
MOUNT_LAST_ICON = (171, 299, 49, 49)
MOUNT_EMPTY = (426, 292, 246, 64)
WASH_TITLE = (363, 66, 80, 29)
WASH_STATS = (220, 100, 360, 30)
WASH_MODE = (680, 105, 50, 72)
WASH_FREE_HINT = (535, 325, 125, 25)
WASH_BUTTON = (532, 356, 130, 34)
WASH_CLOSE_BUTTON = (661, 48, 34, 34)
DRAW_TITLE = (180, 65, 110, 26)
DRAW_PROMPT = (435, 377, 195, 30)
DRAW_GRID = (344, 102, 357, 267)
DRAW_CARDS = tuple((x, y, 100, 120) for y in (106, 244) for x in (348, 473, 598))
DRAW_CLOSE_BUTTON = (715, 44, 34, 34)
CARD_FLIP_WAIT_SECONDS = 8
TITLE = (365, 66, 115, 26)
SELECTION_TITLE = (420, 98, 230, 27)
FIRST_ITEM_TEXT = (338, 180, 80, 30)
SELECTED_EDGE = (340, 135, 6, 84)
SELECTED_BGR_LOWER = (90, 130, 0)
SELECTED_BGR_UPPER = (255, 255, 170)
SELECTED_MIN_FRACTION = .65
PLUS_BUTTON = (385, 329, 46, 45)
DONATE_BUTTON = (445, 353, 130, 34)
CLOSE_BUTTON = (677, 48, 34, 34)
ASSETS = ROOT / "assets/daily_welfare"
WELFARE_PAGE_TASKS = {"donation": "街坊捐献", "selection": "街坊捐献", "draw": "每日抽卡",
                      "mount": "坐骑福利", "wash": "坐骑福利", "home": "家园灵修",
                      "home_npc": "家园灵修", "parenting": "养育奖励"}
WELFARE_CLOSE_TARGETS = {"donation": ("close", CLOSE_BUTTON), "selection": ("close", CLOSE_BUTTON),
                         "mount": ("close", CLOSE_BUTTON), "wash": ("wash_close", WASH_CLOSE_BUTTON),
                         "draw": ("draw_close", DRAW_CLOSE_BUTTON), "home": ("home_close", HOME_CLOSE_BUTTON),
                         "parenting": ("parenting_close", PARENTING_CLOSE)}


@lru_cache(maxsize=16)
def template(name):
    try:
        return np.asarray(Image.open(ASSETS / f"{name}.png").convert("RGB"))[:, :, ::-1]
    except OSError as exc:
        raise QuizError(f"每日福利校准素材无法读取：{name}，未点击。") from exc


def matches(view, name, box):
    return template_matches(view.frame, template(name), scaled_roi(box, view.width, view.height))


def daily_tab_readable(view):
    if not view.activity_panel or view.sweep_panel:
        return False
    return len([b for b in view.inside(DAILY_TAB) if compact(b.text) == "日常"]) == 1


def daily_tab_selected(view):
    return (daily_tab_readable(view)
            and color_fraction(view.frame, scaled_roi(DAILY_TAB_GREEN, view.width, view.height),
                               SELECTED_BGR_LOWER, SELECTED_BGR_UPPER) >= DAILY_TAB_MIN_COLOR_FRACTION)


def daily_tab_inactive(view):
    return (daily_tab_readable(view)
            and color_fraction(view.frame, scaled_roi(DAILY_TAB_GREEN, view.width, view.height),
                               DAILY_TAB_IDLE_BGR_LOWER, DAILY_TAB_IDLE_BGR_UPPER) >= DAILY_TAB_MIN_COLOR_FRACTION)


def daily_tab_target(view):
    if not daily_tab_inactive(view) or welfare_page_confirmed(view):
        raise QuizError("活动页签在等待期间已变化或被遮挡，未重复切换顶部日常。")
    return view.find("日常", DAILY_TAB)


def visible_welfare_titles(view):
    return {compact(b.text) for b in view.inside(TABLE)} & WELFARE_TITLES


def welfare_page_confirmed(view):
    if not view.activity_panel or view.sweep_panel or daily_tab_inactive(view):
        return False
    titles = visible_welfare_titles(view)
    return len(titles) >= 2 or bool(titles) and daily_tab_selected(view)


def require_welfare(view):
    if not view.activity_panel or view.sweep_panel or daily_tab_inactive(view):
        raise QuizError("未确认普通活动日常页，未点击每日福利。")
    if not welfare_page_confirmed(view):
        view.find(NAME, HEADER)


def welfare_expanded(view):
    return view.activity_panel and not view.sweep_panel and bool(visible_welfare_titles(view))


def donation_visible(view):
    return welfare_expanded(view) and "街坊捐献" in visible_welfare_titles(view)


class WelfareHeaderMissing(QuizError):
    pass


def expand_target(view):
    if welfare_expanded(view):
        raise QuizError("每日福利在等待期间已展开，未重复点击。")
    if daily_tab_selected(view) and not any(compact(b.text).rstrip("!！") == NAME for b in view.inside(HEADER)):
        raise WelfareHeaderMissing("已确认普通日常页，未找到每日福利入口。")
    require_welfare(view)
    return view.find(NAME, HEADER)


class WelfareCardHidden(QuizError):
    pass


def welfare_row(view, title):
    require_welfare(view)
    titles = [b.box for b in view.inside(TABLE) if compact(b.text) == title]
    if not titles:
        raise WelfareCardHidden(f"{title}不在当前可见列表中。")
    if len(titles) != 1:
        raise QuizError(f"{title}标题无法唯一确认，未点击。")
    x, y, _, _ = titles[0]
    if y + 65 > 350:
        raise WelfareCardHidden(f"{title}卡片被底部遮挡。")
    return (250 if x < 480 else 483, y - 4, 229, 69)


def welfare_done(view, roi):
    x, y, _, _ = roi
    return any(matches(view, "welfare_done", (x + 195 + dx, y + DONE_TOP_OFFSET + dy, 32, 32))
               for dx in range(-DONE_SEARCH_RADIUS, DONE_SEARCH_RADIUS + 1)
               for dy in range(-DONE_VERTICAL_SEARCH_RADIUS, DONE_VERTICAL_SEARCH_RADIUS + 1))


def welfare_card(view, title):
    roi = welfare_row(view, title)
    if welfare_done(view, roi):
        return Card(NAME, None, 1, "", None)
    count = re.search(r"日次数[:：]?([01])/1(?!\d)", view.text(roi))
    if count is not None and count[1] == "1":
        return Card(NAME, 1, 1, "", None)
    buttons = [b.box for b in view.inside(roi) if compact(b.text) in ("前往", "前注")]
    if len(buttons) != 1:
        raise QuizError(f"{title}前往按钮无法唯一确认，未点击。")
    return Card(NAME, 0 if count is not None else None, 1, "前往", buttons[0])


def donation_card(view):
    return welfare_card(view, "街坊捐献")


def draw_card(view):
    return welfare_card(view, "每日抽卡")


def simple_welfare_card(view, title):
    roi = welfare_row(view, title)
    labels = ("查看",) if title == "养育奖励" else ("前往", "前注")
    buttons = [b.box for b in view.inside(roi) if compact(b.text) in labels]
    if welfare_done(view, roi):
        return Card(NAME, None, 1, "", None)
    if len(buttons) != 1:
        raise QuizError(f"{title}{labels[0]}按钮或完成标记无法确认，未点击。")
    return Card(NAME, None, 1, labels[0], buttons[0])


def mount_card(view):
    return simple_welfare_card(view, "坐骑福利")


def home_card(view):
    return simple_welfare_card(view, "家园灵修")


def parenting_card(view):
    return simple_welfare_card(view, "养育奖励")


def parenting_visible(view):
    return ("养育奖励" in view.text(PARENTING_TAB)
            and matches(view, "parenting_gift", PARENTING_GIFT))


def parenting_claimed(view):
    return parenting_visible(view) and view.text(PARENTING_CLAIM) == "已领取"


def parenting_claim_target(view):
    if (not parenting_visible(view) or view.text(PARENTING_CLAIM) != "领取奖励"
            or not matches(view, "parenting_claim", PARENTING_CLAIM)):
        raise QuizError("未确认左侧亲子礼包领取按钮，未重复领取或点击其他养育奖励。")
    return PARENTING_CLAIM


def parenting_close_target(view):
    if not parenting_claimed(view) or not matches(view, "parenting_close", PARENTING_CLOSE):
        raise QuizError("亲子礼包尚未确认已领取或关闭按钮已变化，未点击。")
    return PARENTING_CLOSE


def mount_visible(view):
    return "坐骑福利" in view.text(TITLE)


def last_mount_target(view):
    if not mount_visible(view) or "今日一次免费洗炼,请选择坐骑" not in view.text(MOUNT_PROMPT).replace("，", ","):
        raise QuizError("未确认坐骑福利选择页，未选择坐骑。")
    # shortcut: the last mount is 梦魇 in the supplied five-mount layout; recalibrate if the list changes.
    names = [b for b in view.inside(MOUNT_LAST_NAME) if compact(b.text) in ("梦魇", "梦魔")]
    if len(names) != 1:
        raise QuizError("末项梦魇名称无法唯一确认，未选择其他坐骑。")
    # Maa reads the supplied 梦魇 label as 梦魔; the icon and empty-slot checks still authorize the choice.
    if not matches(view, "mount_last", MOUNT_LAST_ICON) or not matches(view, "mount_empty", MOUNT_EMPTY):
        raise QuizError("末项梦魇或右侧空位无法确认，未选择其他坐骑。")
    # The portrait opens mount details; select the name band instead.
    return MOUNT_LAST_NAME


def wash_visible(view):
    stats = view.text(WASH_STATS)
    return ("洗炼" in view.text(WASH_TITLE) and "原天资" in stats and "新天资" in stats
            and view.text(WASH_MODE) == "普通")


def free_wash_target(view):
    if (not wash_visible(view) or "本次免费洗炼" not in view.text(WASH_FREE_HINT)
            or not matches(view, "wash_free", WASH_BUTTON)):
        raise QuizError("未确认本次免费洗炼及0消耗按钮，未点击，不进行付费洗炼。")
    return WASH_BUTTON


def wash_paid(view):
    if not wash_visible(view) or "本次免费洗炼" in view.text(WASH_FREE_HINT):
        return False
    cost = view.text(WASH_BUTTON).replace(",", "").replace("，", "")
    return re.fullmatch(r"[1-9]\d*", cost) is not None


def wash_close_target(view):
    if not wash_paid(view) or not matches(view, "wash_close", WASH_CLOSE_BUTTON):
        raise QuizError("洗炼尚未显示后续消耗或关闭按钮未确认，未点击。")
    return WASH_CLOSE_BUTTON


def mount_close_target(view):
    if not mount_visible(view) or not matches(view, "close", CLOSE_BUTTON):
        raise QuizError("坐骑福利窗口或关闭按钮无法确认，未点击。")
    return CLOSE_BUTTON


def donation_popup(view):
    return "街坊捐献" in view.text(TITLE)


def overview_visible(view):
    return donation_popup(view) and "选择捐献道具" in view.text((360, 298, 120, 28))


def plus_target(view):
    if not overview_visible(view) or not matches(view, "plus", PLUS_BUTTON):
        raise QuizError("未确认街坊捐献中间的加号，未点击其他档位。")
    return PLUS_BUTTON


def selection_visible(view):
    return (donation_popup(view)
            and re.search(r"选择需求道具[（(][01]/1[）)]", view.text(SELECTION_TITLE)) is not None)


def first_item_target(view):
    if not selection_visible(view):
        raise QuizError("未确认街坊捐献道具选择页，未选择道具。")
    # shortcut: the first item is 护甲符 in the supplied layout; recalibrate if the item grid changes.
    view.find("护甲符", FIRST_ITEM_TEXT)
    # The icon opens item details; select the name band below it instead.
    return FIRST_ITEM_TEXT


def selection_ready(view):
    return (selection_visible(view) and "1/1" in view.text(SELECTION_TITLE)
            and "护甲符" in view.text(FIRST_ITEM_TEXT)
            and color_fraction(view.frame, scaled_roi(SELECTED_EDGE, view.width, view.height),
                               SELECTED_BGR_LOWER, SELECTED_BGR_UPPER) >= SELECTED_MIN_FRACTION
            and matches(view, "donate", DONATE_BUTTON))


def donate_target(view):
    first_item_target(view)
    if not selection_ready(view):
        raise QuizError("第一个道具未确认选绿或捐献按钮未就绪，未捐献。")
    view.find("捐献", DONATE_BUTTON)
    return DONATE_BUTTON


def draw_visible(view):
    return ("组合奖励" in view.text(DRAW_TITLE)
            and "从上方翻开一张卡片" in view.text(DRAW_PROMPT))


def draw_target(view, box):
    if box not in DRAW_CARDS or not draw_visible(view) or not matches(view, "draw_backs", DRAW_GRID):
        raise QuizError("未确认每日抽卡六张牌已全部翻面，未点击或重复翻牌。")
    return box


def draw_close_target(view):
    if not draw_visible(view) or not matches(view, "draw_close", DRAW_CLOSE_BUTTON):
        raise QuizError("每日抽卡页面或关闭按钮无法确认，未点击。")
    return DRAW_CLOSE_BUTTON


def home_npc_visible(view):
    return view.text(HOME_NPC_TITLE) == "年" and "家园灵修" in view.text(HOME_NPC_OPTION)


def home_npc_target(view):
    if not home_npc_visible(view):
        raise QuizError("未确认家园NPC年及第一项家园灵修，未点击其他选项。")
    return view.find("家园灵修", HOME_NPC_OPTION)


def home_visible(view):
    return ("经验" in view.text(HOME_EXPERIENCE) and "亲密" in view.text(HOME_INTIMACY)
            and "灵修次数" in view.text(HOME_TIMES))


def second_pet_target(view):
    if not home_visible(view):
        raise QuizError("未确认家园灵修页，未选择召唤兽。")
    # shortcut: the second pet is 玄武 in the supplied layout; recalibrate if the list changes.
    return view.find("玄武", HOME_SECOND_PET)


def home_selected(view):
    return (home_visible(view) and "玄武" in view.text(HOME_SECOND_PET)
            and color_fraction(view.frame, scaled_roi(HOME_SELECTED_EDGE, view.width, view.height),
                               SELECTED_BGR_LOWER, SELECTED_BGR_UPPER) >= SELECTED_MIN_FRACTION)


def home_training(view):
    return home_selected(view) and (view.text(HOME_START_BUTTON).startswith("训练中")
                                    or matches(view, "home_training", HOME_START_BUTTON))


def home_start_target(view):
    if (not home_selected(view) or view.text(HOME_START_BUTTON) != "开始"
            or not matches(view, "home_start", HOME_START_BUTTON)):
        raise QuizError("未确认第二只召唤兽及可用开始按钮，未重复启动灵修。")
    return HOME_START_BUTTON


def home_close_target(view):
    if not home_selected(view) or not matches(view, "home_close", HOME_CLOSE_BUTTON):
        raise QuizError("灵修页面、第二只召唤兽或关闭按钮已变化，未点击。")
    return HOME_CLOSE_BUTTON


def welfare_page(view):
    title = view.text(TITLE)
    if "坐骑福利" in title:
        return "mount"
    if "洗炼" in title and wash_visible(view):
        return "wash"
    if "街坊捐献" in title:
        if selection_visible(view):
            return "selection"
        if overview_visible(view):
            return "donation"
    if draw_visible(view):
        return "draw"
    if home_visible(view):
        return "home"
    if home_npc_visible(view):
        return "home_npc"
    if parenting_visible(view):
        return "parenting"
    return None


class DailyWelfare:
    def __init__(self, runner):
        self.runner = runner

    def tap(self, view, locate):
        self.runner.tap(view, locate(view), locate=locate)

    def dismiss_current(self, view):
        r = self.runner
        dismissed = frozenset()
        while True:
            page = welfare_page(view)
            if page not in WELFARE_CLOSE_TARGETS:
                return view
            if page in dismissed:
                raise QuizError("福利窗口再次出现，已暂停，未重复关闭。")
            dismissed = dismissed | {page}
            name, box = WELFARE_CLOSE_TARGETS[page]

            def locate(current):
                if welfare_page(current) != page or not matches(current, name, box):
                    raise QuizError("福利窗口或关闭按钮已变化，未点击。")
                return box

            r.emit(f"识别到{WELFARE_PAGE_TASKS[page]}窗口，仅关闭后继续当前导航，不额外执行或消耗资源。")
            self.tap(view, locate)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(lambda current: welfare_page(current) != page,
                           "福利窗口尚未关闭，未重复点击。", 10)

    def open_activity(self, view):
        r = self.runner
        view = r.dismiss_task_window(view)
        if view.sweep_panel:
            self.tap(view, broom_return)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(lambda v: v.activity_panel and not v.sweep_panel,
                           "每日福利普通活动页未打开，未重复点击。", 10)
        elif not view.activity_panel:
            self.tap(view, activity_entry)
            r.sleep(MAIN_PAGE_WAIT_SECONDS)
            view = r.until(lambda v: v.activity_panel and not v.sweep_panel,
                           "每日福利普通活动页未打开，未重复点击。", 10)
        if welfare_page_confirmed(view) or daily_tab_selected(view):
            return view
        if not daily_tab_inactive(view):
            r.emit("活动导航暂被遮挡或状态不明，只等待识别恢复，不切换页签。")
            view = r.until(lambda v: welfare_page_confirmed(v) or daily_tab_selected(v) or daily_tab_inactive(v),
                           "活动导航仍被遮挡或无法确认，已暂停，未点击。", 10)
            if welfare_page_confirmed(view) or daily_tab_selected(view):
                return view
        r.emit("已确认顶部日常未选中，先切换页签再查找每日福利。")
        self.tap(view, daily_tab_target)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        return r.until(lambda v: welfare_page_confirmed(v) or daily_tab_selected(v),
                       "顶部日常或福利列表未确认，已暂停，未重复点击。", 10)

    def list_view(self, view=None):
        r = self.runner
        view = self.open_activity(r.read() if view is None else view)
        if not welfare_expanded(view):
            self.tap(view, expand_target)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(welfare_expanded, "每日福利尚未展开，未重复点击。", 10)
        return view

    def inspect(self, read_card=donation_card):
        view = self.list_view()
        return self.stable_card(view, read_card, read_card(view))

    def stable_card(self, view, read_card, card):
        r = self.runner
        deadline = time.monotonic() + CARD_STABLE_TIMEOUT_SECONDS
        size = (view.width, view.height)
        previous_state = state = (card.name, card.done, card.total, card.action)
        while time.monotonic() < deadline:
            r.sleep(min(r.options.poll_seconds, max(0, deadline - time.monotonic())))
            r.check_stop()
            current = r.read()
            if (current.width, current.height) != size:
                raise QuizError("等待福利卡片稳定期间分辨率已变化，未点击。")
            if not (welfare_page_confirmed(current) or daily_tab_selected(current)):
                raise QuizError("等待福利卡片稳定期间页面或日常页签已变化，未点击。")
            fresh = read_card(current)
            r.check_stop()
            previous_state = state
            state = (fresh.name, fresh.done, fresh.total, fresh.action)
            if state == previous_state:
                return current, fresh
        raise QuizError(f"每日福利卡片在{CARD_STABLE_TIMEOUT_SECONDS}秒内状态未稳定，已暂停，未点击。"
                        f"最近两次状态：{previous_state} -> {state}")

    def run(self, *, completed_interval=None):
        tasks = {"街坊捐献": (donation_card, self.donate), "每日抽卡": (draw_card, self.draw),
                 "坐骑福利": (mount_card, self.mount), "家园灵修": (home_card, self.home),
                 "养育奖励": (parenting_card, self.parenting)}
        handled = frozenset()
        performed = False
        while True:
            self.runner.check_stop()
            view = self.runner.read()
            page = None if welfare_page_confirmed(view) else welfare_page(view)
            if page is not None and WELFARE_PAGE_TASKS[page] not in handled:
                title = WELFARE_PAGE_TASKS[page]
                self.runner.emit(f"识别到已打开的{title}，从当前页面继续，不重新领取。")
                acted = tasks[title][1](view=view)
                handled = handled | {title}
                performed = performed or acted
                continue
            try:
                view = self.list_view(view)
            except WelfareHeaderMissing as exc:
                self.runner.emit(f"{exc} 按已完成跳过福利，继续其他所选日常。")
                return performed
            for block in sorted(view.inside(TABLE), key=lambda b: (b.box[1], b.box[0])):
                title = compact(block.text)
                if title not in tasks or title in handled:
                    continue
                read_card, action = tasks[title]
                try:
                    card = read_card(view)
                except WelfareCardHidden:
                    continue
                if card.done:
                    continue
                acted = action(completed_interval=None if performed else completed_interval)
                handled = handled | {title}
                performed = performed or acted
                break
            else:
                self.runner.emit("当前可见福利任务已无待执行项，结束福利流程；不滑动、不回查已执行项，忽略暴击养成。")
                return performed

    def donate(self, *, completed_interval=None, view=None):
        r = self.runner
        if view is None:
            view, card = self.inspect()
            if not card.done and completed_interval is not None:
                r.sleep(random.uniform(*completed_interval))
                view, card = self.inspect()
            if card.done:
                r.emit("街坊捐献日次数1/1，跳过捐献，不消耗道具。")
                return False

            def go(v):
                current = donation_card(v)
                if current.done:
                    raise QuizError("街坊捐献在等待期间已完成，未重复前往。")
                return current.button

            r.emit("执行当前可见的街坊捐献，忽略暴击养成。")
            self.tap(view, go)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(overview_visible, "街坊捐献页面未打开，未重复前往。", 15)
        if overview_visible(view):
            self.tap(view, plus_target)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(selection_visible, "中档道具选择页未打开，未重复点击加号。", 10)
        if not selection_ready(view):
            self.tap(view, first_item_target)
            view = r.until(selection_ready, "第一个道具未确认选绿，未点击捐献。", 10)
        self.tap(view, donate_target)
        r.emit("已点击捐献一次，等待自动返回每日福利列表，不重复捐献或手动关闭。")
        r.sleep(SUBPAGE_WAIT_SECONDS)
        r.until(welfare_page_confirmed, "捐献后尚未自动返回每日福利列表，已暂停，未重复捐献。",
                DONATION_RETURN_TIMEOUT_SECONDS)
        r.emit("街坊捐献后已自动返回福利列表，继续当前可见的下一项，不回查捐献状态。")
        return True

    def draw(self, *, completed_interval=None, view=None):
        r = self.runner
        if view is None:
            view, card = self.inspect(draw_card)
            if not card.done and completed_interval is not None:
                r.sleep(random.uniform(*completed_interval))
                view, card = self.inspect(draw_card)
            if card.done:
                r.emit("每日抽卡日次数1/1，跳过，不重复翻牌。")
                return False

            def go(v):
                current = draw_card(v)
                if current.done:
                    raise QuizError("每日抽卡在等待期间已完成，未重复前往。")
                return current.button

            self.tap(view, go)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            r.until(draw_visible, "每日抽卡页面未打开，未重复前往。", 15)
        r.emit("每日抽卡等待8秒翻面，然后随机翻开一张。")
        r.sleep(CARD_FLIP_WAIT_SECONDS)
        view = r.read()
        box = random.choice(DRAW_CARDS)
        self.tap(view, lambda v: draw_target(v, box))
        r.emit("已随机翻开一张卡片，不重复点击。")
        r.sleep(SUBPAGE_WAIT_SECONDS)
        view = r.read()
        if draw_visible(view):
            self.tap(view, draw_close_target)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            r.until(lambda v: not draw_visible(v), "每日抽卡窗口未关闭，未重复点击。", 10)
        r.emit("每日抽卡本轮已执行，继续下一项，不回查日次数或重复翻牌。")
        return True

    def mount(self, *, completed_interval=None, view=None):
        r = self.runner
        if view is None:
            view, card = self.inspect(mount_card)
            if not card.done and completed_interval is not None:
                r.sleep(random.uniform(*completed_interval))
                view, card = self.inspect(mount_card)
            if card.done:
                r.emit("坐骑福利已显示完成对勾，跳过，不重复洗炼。")
                return False
            self.tap(view, lambda v: mount_card(v).button)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(mount_visible, "坐骑福利页面未打开，未重复前往。", 15)
        if mount_visible(view):
            self.tap(view, last_mount_target)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(wash_visible, "选择末项坐骑后未打开普通洗炼页，未重复点击。", 10)
        performed = False
        if not wash_paid(view):
            self.tap(view, free_wash_target)
            performed = True
            r.emit("已点击一次免费洗炼，等待按钮显示后续消耗；不重复点击、不替换天资。")
            view = r.until(wash_paid, "免费洗炼后未确认按钮显示后续消耗，已暂停，不重试。", 10)
        else:
            r.emit("洗炼按钮已显示消耗，本次不洗炼，只关闭窗口。")
        self.tap(view, wash_close_target)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        view = r.until(lambda v: not wash_visible(v), "洗炼窗口尚未关闭，未重复点击。", 10)
        if mount_visible(view):
            self.tap(view, mount_close_target)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            r.until(lambda v: not mount_visible(v), "坐骑福利窗口尚未关闭，未重复点击。", 10)
        r.emit("坐骑福利已结束：未进行付费洗炼，未替换天资。")
        return performed

    def home(self, *, completed_interval=None, view=None):
        r = self.runner
        needs_npc = view is None or home_npc_visible(view)
        if view is None:
            view, card = self.inspect(home_card)
            if not card.done and completed_interval is not None:
                r.sleep(random.uniform(*completed_interval))
                view, card = self.inspect(home_card)
            if card.done:
                r.emit("家园灵修已显示完成对勾，跳过，不重复启动。")
                return False

            def go(v):
                fresh = home_card(v)
                if fresh.done:
                    raise QuizError("家园灵修在等待期间已完成，未重复前往。")
                return fresh.button

            self.tap(view, go)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(home_npc_visible, "前往家园后未确认NPC年，未重复前往。", 45)
        if needs_npc:
            self.tap(view, home_npc_target)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(home_visible, "NPC选择后未打开家园灵修页，未重复点击。", 15)
        if not home_selected(view):
            self.tap(view, second_pet_target)
            view = r.until(home_selected, "未确认第二只召唤兽玄武已选中，未点击开始。", 10)
        was_training = home_training(view)
        if not was_training:
            self.tap(view, home_start_target)
            r.emit("已点击家园灵修开始，保持原次数，可停止地等待5秒后关闭。")
            r.sleep(HOME_START_WAIT_SECONDS)
            view = r.read()
        is_training = home_training(view)
        self.tap(view, home_close_target)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        r.until(lambda v: not home_visible(v), "家园灵修窗口尚未关闭，未重复点击。", 10)
        r.emit("玄武已显示训练中，已关闭窗口，不停止游戏内训练。" if is_training else
               "已按要求在开始后等待5秒并关闭；未确认训练中文字，请手动核对，不重复启动。")
        return not was_training

    def parenting(self, *, completed_interval=None, view=None):
        r = self.runner
        if view is None:
            view, card = self.inspect(parenting_card)
            if not card.done and completed_interval is not None:
                r.sleep(random.uniform(*completed_interval))
                view, card = self.inspect(parenting_card)
            if card.done:
                r.emit("养育奖励已显示完成对勾，跳过，不重复领取。")
                return False

            def go(v):
                fresh = parenting_card(v)
                if fresh.done:
                    raise QuizError("养育奖励在等待期间已完成，未重复查看。")
                return fresh.button

            self.tap(view, go)
            r.sleep(SUBPAGE_WAIT_SECONDS)
            view = r.until(parenting_visible, "养育奖励页面未打开，未重复查看。", 15)
        performed = not parenting_claimed(view)
        if performed:
            self.tap(view, parenting_claim_target)
            view = r.until(parenting_claimed, "亲子礼包尚未确认已领取，已暂停，不重复点击。", 10)
        self.tap(view, parenting_close_target)
        r.sleep(SUBPAGE_WAIT_SECONDS)
        r.until(lambda v: not parenting_visible(v), "养育奖励窗口尚未关闭，未重复点击。", 10)
        r.emit("亲子礼包已确认已领取，已关闭养育奖励；未操作培养或每周奖励。")
        return performed
