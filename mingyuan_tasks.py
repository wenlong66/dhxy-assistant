"""冥渊之下·单人：已校准的营地验队、选岛和普通战斗。不处理奇遇或重置。"""
import re
from functools import lru_cache

import numpy as np
from PIL import Image

from daily_tasks import BATTLE_ENTRY_WAIT_SECONDS, SUBPAGE_WAIT_SECONDS, compact
from local_vision import dialogue_panel, template_matches
from maa_adapter import ROOT
from mingyuan_loot import loot_progress, page_number, select_loot
from pet_battle import AUTO_BUTTON, AUTO_SEARCH_RADIUS, combat_visible, locate_button
from quiz_core import QuizError
from ring_tasks import DAILY_TAB, daily_tracker_selected
from wuyao_tasks import auto_active, auto_target

ISLAND = (374, 97, 88, 53)
TRACKER = (681, 107, 144, 184)
OPTIONS = (545, 277, 235, 156)
COMPLETE = '当前岛屿的事件已完成,可前往下一岛屿'
BATTLE = '普通战斗'
SOUL_ELITES = (9, 15)
PARTY_SLOTS = 5


@lru_cache(maxsize=None)
def template(name):
    try:
        with Image.open(ROOT / 'assets/mingyuan' / f'{name}.png') as image:
            return np.asarray(image.convert('RGB'))[:, :, ::-1]
    except OSError as exc:
        raise QuizError(f'冥渊校准素材无法读取：{name}') from exc


def matches(view, name, x, y):
    # shortcut: only the 1600×900 game viewport is calibrated; validate other sizes before enabling them.
    if (view.width, view.height) != (1600, 900):
        return False
    art = template(name)
    return template_matches(view.frame, art, (x, y, art.shape[1], art.shape[0]))


def on_island(view, number):
    return (not dialogue_panel(view.frame) and matches(view, 'logo', 763, 159)
            and view.text(ISLAND).endswith(f'第{number}/18岛'))


def require_world(view, number):
    if not on_island(view, number) or not matches(view, 'tiger', 1415, 5):
        raise QuizError(f'未确认虎头怪及冥渊第{number}岛，未操作。')


def portrait_target(view):
    require_world(view, 0)
    return 744, 10, 33, 32


def verified_party_close(view):
    if (dialogue_panel(view.frame) or not matches(view, 'close', 1350, 94)
            or '伙伴调整' not in view.text((351, 361, 347, 64))
            or '古遗物' not in view.text((506, 75, 178, 45))):
        raise QuizError('未确认冥渊角色面板及关闭按钮。')
    party = template('party')
    for slot in range(PARTY_SLOTS):
        left = slot * 89
        if not template_matches(view.frame, party[:, left:left+84], (237+left, 710, 84, 88)):
            raise QuizError(f'第{slot+1}个头像与一魔三仙一龙示范阵容不符，未出发。')
    return 705, 51, 15, 16


def completed_target(view, number):
    require_world(view, number)
    if daily_tracker_selected(view) is not True:
        raise QuizError('未确认日常追踪页签。')
    box = view.find('事件完成', TRACKER)
    x, y, w, h = box
    if x < 681 or x+w > 825 or y < 107 or y+h > 291 or view.text((681, y+16, 144, 29)) != COMPLETE:
        raise QuizError('当前岛屿事件尚未确认完成。')
    return box


def tap(runner, view, locate):
    runner.tap(view, locate(view), locate=locate)


def open_tracker(runner, view, number):
    def expand(current):
        require_world(current, number)
        if not matches(current, 'expand', 1548, 201):
            raise QuizError('追踪栏已变化，未展开。')
        return 811, 109, 11, 12

    def daily(current):
        require_world(current, number)
        if daily_tracker_selected(current) is not False:
            raise QuizError('活动页签状态已变化，未切换。')
        return current.find('日常', DAILY_TAB)

    if matches(view, 'expand', 1548, 201):
        tap(runner, view, expand)
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        view = runner.until(lambda v: daily_tracker_selected(v) is not None,
                            '追踪栏未展开，未重复点击。', 8)
    if daily_tracker_selected(view) is False:
        tap(runner, view, daily)
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        view = runner.until(lambda v: daily_tracker_selected(v) is True,
                            '日常页签未选中，未重复点击。', 8)
    return view


def next_island(runner, view, number):
    if not 0 <= number < 18:
        raise QuizError('无已校准的下一岛，未操作。')
    view = open_tracker(runner, view, number)
    tap(runner, view, lambda v: completed_target(v, number))
    runner.sleep(SUBPAGE_WAIT_SECONDS)
    return runner.until(lambda v: on_island(v, number+1) and matches(v, 'expand', 1548, 201),
                        '未确认下一岛地图，未重复前往。', 20)


def normal_route(view, number):
    require_world(view, number)
    if number in SOUL_ELITES:
        raise QuizError('本岛精英战斗有魂器，暂不选择普通路线。')
    if not matches(view, 'expand', 1548, 201):
        raise QuizError('未确认选岛地图。')
    # Labels are 61 native pixels below the icon. The islands move between maps.
    for block in view.inside((85, 102, 662, 260)):
        if compact(block.text) != BATTLE:
            continue
        x, y, w, h = block.box
        cx = round((x+w/2)*1600/834)
        cy = round((y+h/2)*900/470) - 61
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                if matches(view, 'battle', cx+dx-22, cy+dy-22):
                    return (cx+dx)*834/1600-8, (cy+dy)*470/900-8, 16, 16
    raise QuizError('没有可确认的普通战斗，未选择奇遇或其他路线。')


def enter_normal(runner, view, number):
    box = normal_route(view, number)

    def same_route(current):
        fresh = normal_route(current, number)
        if abs(fresh[0]-box[0]) > 8 or abs(fresh[1]-box[1]) > 8:
            raise QuizError('普通战斗节点已变化，未选岛。')
        return fresh

    runner.tap(view, box, locate=same_route)
    runner.sleep(SUBPAGE_WAIT_SECONDS)
    return runner.until(lambda v: on_island(v, number) and monster_box(v) is not None,
                        '未确认进入普通战斗岛屿，未重复选岛。', 20)


def monster_box(view):
    # Only the yellow nameplate's position matters; its text and the NPC's speech vary by island.
    if not matches(view, 'expand', 1548, 201) or not re.fullmatch(r'第[一二三]章[·•]劫道', view.text((53, 12, 98, 24))):
        return None
    blue, green, red = view.frame[490:578, 1330:1550].transpose(2, 0, 1)
    ys, xs = np.nonzero((red > 218) & (green > 201) & (blue < 90))
    if xs.size < 150 or not (35 <= np.ptp(xs) <= 175 and 16 <= np.ptp(ys) <= 29):
        return None
    cx = 1330 + (int(xs.min()) + int(xs.max())) / 2
    cy = 490 + (int(ys.min()) + int(ys.max())) / 2
    if 1410 <= cx <= 1480 and 507 <= cy <= 563:
        return cx * 834 / 1600 - 7, (cy - 130) * 470 / 900 - 8, 14, 16
    return None


def monster_target(view, number):
    require_world(view, number)
    box = monster_box(view)
    if box is None:
        raise QuizError('未确认右侧怪物位置，未点击。')
    return box


def challenge_target(view, number):
    if not on_island(view, number) or not matches(view, 'badge', 1038, 33):
        raise QuizError('普通战斗标识或岛号变化。')
    if view.text(OPTIONS) != '休想阻拦我退出':
        raise QuizError('普通战斗对话选项不符。')
    view.find('退出', (563, 337, 201, 32))
    return view.find('休想阻拦我', (563, 289, 201, 30))


def fight(runner, view, number):
    if not matches(view, 'badge', 1038, 33):
        tap(runner, view, lambda v: monster_target(v, number))
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        view = runner.until(lambda v: matches(v, 'badge', 1038, 33) and '休想阻拦我' in v.text(OPTIONS),
                            '等待普通战斗对话超时，未重复点怪。', 20)
    tap(runner, view, lambda v: challenge_target(v, number))
    runner.sleep(BATTLE_ENTRY_WAIT_SECONDS)
    # The round counter appears before the combat controls finish loading.
    view = runner.until(lambda v: page_number(v) == 1 or auto_active(v) or (combat_visible(v)
                        and locate_button(v, 'auto', AUTO_BUTTON, AUTO_SEARCH_RADIUS)),
                        '未确认战斗状态，不重复挑战。', 30)
    if page_number(view) == 1:
        return view
    if not auto_active(view):
        tap(runner, view, auto_target)
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        runner.until(lambda v: auto_active(v) or page_number(v) == 1, '未确认自动开启，不重复切换。', 10)
    return runner.until(lambda v: page_number(v) == 1, '未确认普通战斗首轮战利品。', 600, poll_seconds=5)


def collect_rewards(runner, view, number):
    progress = loot_progress(view)
    if not progress:
        raise QuizError('未确认当前战利品页。')
    first, total = progress
    for page in range(first, total + 1):
        select_loot(runner, view, page)
        if page < total:
            # The counter advances before the new cards finish appearing.
            runner.sleep(SUBPAGE_WAIT_SECONDS)
            view = runner.until(lambda v: loot_progress(v) == (page+1, total), '战利品页码未按序前进，不补点。', 10)
        else:
            runner.sleep(SUBPAGE_WAIT_SECONDS)
    view = runner.until(lambda v: on_island(v, number), '未确认返回当前岛屿，不重复选择。', 15)
    view = open_tracker(runner, view, number)
    completed_target(view, number)
    return view
