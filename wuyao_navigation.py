"""Verified, non-consuming window cleanup for timed Wuyao priority handoffs only."""
from arena_talisman import close_target as talisman_close, popup_visible as talisman_visible
from daily_tasks import SUBPAGE_WAIT_SECONDS
from daily_welfare import DailyWelfare, WELFARE_CLOSE_TARGETS, welfare_page
from pet_battle import (broom_return, combat_visible, lobby_target as pet_lobby_target,
                        lobby_visible as pet_lobby_visible, matching_visible as pet_matching_visible,
                        result_target as pet_result_target, result_visible as pet_result_visible)
from puzzle_tasks import puzzle_visible
from quiz_core import QuizError
from ring_tasks import MONSTER_TITLE, MONSTER_ACTIONS, claim_npc_visible, handin_visible, quiz_visible
from wuyao_tasks import (BATTLE_TIMEOUT_SECONDS, MATCH_POLL_SECONDS, lobby_visible, matches,
                         matching_visible, result_visible, world_visible)

CLOSE_BUTTON = (700, 60, 18, 18)
ACTIVITY_CLOSE_BUTTON = (718, 46, 16, 16)


def blocking_popup(view):
    # shortcut: ring quiz/puzzle/hand-in closes lack real X calibration; pause until those are supplied.
    return (quiz_visible(view) or puzzle_visible(view) or handin_visible(view)
            or claim_npc_visible(view) or view.text(MONSTER_TITLE) in MONSTER_ACTIONS
            or welfare_page(view) is not None or talisman_visible(view)
            or pet_lobby_visible(view) or pet_matching_visible(view) or pet_result_visible(view)
            or view.dig_popup or view.dig_result_popup)


def lobby_close(view):
    if not lobby_visible(view) or not matches(view, "close", CLOSE_BUTTON):
        raise QuizError("武耀台匹配页或右上角X无法确认，未关闭，原任务暂不恢复。")
    return CLOSE_BUTTON


def activity_close(view):
    if (not view.activity_panel or view.sweep_panel or blocking_popup(view)
            or not matches(view, "activity_close", ACTIVITY_CLOSE_BUTTON)):
        raise QuizError("活动面板或右上角X无法确认，未关闭。")
    return ACTIVITY_CLOSE_BUTTON


def close_once(runner, view, locate, visible):
    runner.tap_target(view, locate)
    runner.sleep(SUBPAGE_WAIT_SECONDS)
    current = runner.until(lambda v: not visible(v), "优先切换的窗口仍未退出，未重复关闭。", 10)
    runner.check_stop()
    runner._check_tap_view(current)
    if (current.width, current.height) != (view.width, view.height):
        raise QuizError("关闭窗口后画面分辨率已变化，未继续切换任务。")
    return current


def prepare_priority(runner, view):
    closed = frozenset()
    size = (view.width, view.height)
    while True:
        runner.check_stop()
        runner._check_tap_view(view)
        if (view.width, view.height) != size:
            raise QuizError("优先切换期间画面分辨率已变化，未继续输入。")
        if lobby_visible(view) or matching_visible(view):
            return view
        if combat_visible(view) or pet_matching_visible(view):
            runner.emit("优先切换武耀台：等待游戏内当前匹配／战斗结束，不强行退出、不发送战斗输入。")
            view = runner.wait(lambda v: not combat_visible(v) and not pet_matching_visible(v),
                               "原匹配／战斗超过10分钟仍未结束，已暂停武耀台切换。",
                               BATTLE_TIMEOUT_SECONDS, MATCH_POLL_SECONDS)
            continue
        if view.dig_popup:
            if "dig_cancel" in closed:
                raise QuizError("挖宝确认再次出现，未重复取消。")
            closed = closed | {"dig_cancel"}
            runner.tap(view, view.find("取消", (250, 280, 160, 50)), urgent=True)
            runner.sleep(SUBPAGE_WAIT_SECONDS)
            view = runner.until(lambda v: not v.dig_popup, "挖宝确认仍未关闭，未重复取消。", 10)
            continue
        page = welfare_page(view)
        if page is not None:
            if page not in WELFARE_CLOSE_TARGETS or "welfare" in closed:
                raise QuizError("当前福利对话未校准关闭入口或窗口再次出现，未盲点切换。")
            closed = closed | {"welfare"}
            view = DailyWelfare(runner).dismiss_current(view)
            continue
        if pet_result_visible(view):
            kind, locate, visible = "pet_result", pet_result_target, pet_result_visible
        elif result_visible(view):
            if "wuyao_result" in closed:
                raise QuizError("武耀台结算再次出现，未继续关闭。")
            closed = closed | {"wuyao_result"}
            view = runner.dismiss_result(view)
            continue
        elif pet_lobby_visible(view):
            kind, locate, visible = "pet_lobby", lambda v: pet_lobby_target(v, close=True), pet_lobby_visible
        elif talisman_visible(view):
            kind, locate, visible = "talisman", talisman_close, talisman_visible
        elif view.sweep_panel:
            kind, locate, visible = "sweep", broom_return, lambda v: v.sweep_panel
        elif view.activity_panel:
            kind, locate, visible = "activity", activity_close, lambda v: v.activity_panel
        elif view.dig_result_popup:
            if "dig_result" in closed:
                raise QuizError("挖宝结果再次出现，未重复关闭。")
            closed = closed | {"dig_result"}
            view = runner.dismiss_dig_result(view)
            continue
        else:
            if blocking_popup(view):
                raise QuizError("当前任务窗口的关闭入口尚未校准，已暂停武耀台切换，未盲点。")
            if not world_visible(view):
                raise QuizError("未确认可安全切换武耀台的主界面，未知弹窗不盲点。")
            return view
        if kind in closed:
            raise QuizError("窗口再次出现，已暂停武耀台切换，未重复关闭。")
        closed = closed | {kind}
        runner.emit(f"优先切换武耀台：关闭已确认窗口（{kind}），不执行原窗口的资源操作。")
        view = close_once(runner, view, locate, visible)


def leave_priority(runner, view):
    runner.check_stop()
    runner._check_tap_view(view)
    if lobby_visible(view):
        runner.emit("武耀台优先流程结束，关闭匹配页并确认返回主界面，再交回原任务。")
        view = close_once(runner, view, lobby_close, lobby_visible)
    runner.check_stop()
    runner._check_tap_view(view)
    if not world_visible(view) or result_visible(view) or combat_visible(view) or blocking_popup(view):
        raise QuizError("武耀台结束后未确认返回主界面，原任务暂不恢复。")
    return view
