"""Collect only currently available rewards on the ordinary daily activity bar."""
import random
import re
from datetime import datetime

from daily_welfare import DailyWelfare, daily_tab_selected
from local_vision import color_fraction, scaled_roi
from quiz_core import QuizError

# shortcut: icon centers on the calibrated six-tier bar; recalibrate if the ticks move.
TIERS = {25: 324, 50: 389, 75: 455, 100: 521, 125: 586, 150: 652}
BAR = (245, 364, 450, 69)
CONFIRM_SECONDS = 10


def coverage(view, box, low, high):
    return color_fraction(view.frame, scaled_roi(box, view.width, view.height), low, high)


def highlighted(view, x):
    # Both pink corners extend above the icon. The 150-point item has a permanent purple rim.
    return all(coverage(view, (x + dx, 358, 9, 5), (212, 105, 205), (255, 213, 255)) > .12
               for dx in (-23, 15))


def checked(view, x):
    def cyan(dx, y, w, h):
        return coverage(view, (x + dx, y, w, h), (163, 184, 0), (255, 255, 120))

    return cyan(-15, 373, 5, 3) > .3 and cyan(-10, 368, 4, 4) > .2 and cyan(-16, 368, 5, 3) < .1


def available(view, score, tier, x):
    # OCR can include the vertical tick as a trailing bracket.
    if view.text((x - 30, 410, 32, 23)).removesuffix("]") != str(tier):
        raise QuizError(f"活跃度{tier}档刻度无法确认，未点击。")
    glow, claimed = highlighted(view, x), checked(view, x)
    if score < tier:
        if glow or claimed:
            raise QuizError(f"活跃度总分与{tier}档状态不符，未点击。")
        return False
    filled = coverage(view, (x - 7, 417, 3, 9), (108, 135, 20), (255, 227, 130))
    if filled < .45 or glow == claimed:
        raise QuizError(f"活跃度{tier}档进度、高亮或领取对勾不明确，未点击。")
    return glow


def reward_state(view):
    if not daily_tab_selected(view):
        raise QuizError("未确认普通活动页顶部日常已选中，未领取活跃度奖励。")
    view.inside(BAR)  # Read the bar once, then use its individual text regions.
    view.find("活跃度", (250, 370, 55, 30))
    scores = view.inside((245, 392, 450, 17))
    if len(scores) != 1 or not re.fullmatch(r"[0-9]{1,3}", scores[0].text.strip()):
        raise QuizError("活跃度总分无法确认，未点击。")
    points = int(scores[0].text)
    return points, tuple(tier for tier, x in TIERS.items() if available(view, points, tier, x))


def record(runner, message):
    try:
        runner.folder.mkdir(parents=True, exist_ok=True)
        with (runner.folder / "activity_rewards.log").open("a", encoding="utf-8") as stream:
            print(datetime.now().isoformat(timespec="seconds"), message, file=stream)
    except OSError as exc:
        raise QuizError(f"奖励领取记录写入失败，已暂停：{message}（{exc}）") from exc
    runner.emit(message)


def claim(runner, view, points, remaining):
    tier = remaining[0]
    x = TIERS[tier]

    def locate(current):
        if reward_state(current) != (points, remaining):
            raise QuizError("活跃度或待领奖励在等待期间变化，未点击。")
        return (x - 10, 374, 20, 15)

    def confirmed(current):
        return (current.frame.shape == view.frame.shape and daily_tab_selected(current)
                and checked(current, x) and not highlighted(current, x))

    record(runner, f"活跃度{points}，准备领取{tier}档，结果待确认。")
    runner.tap(view, locate(view), locate=locate)
    result = runner.until(confirmed, f"活跃度{tier}档点击后未确认青色对勾，已暂停，未重复点击。", CONFIRM_SECONDS)
    runner._check_tap_view(result)
    if reward_state(result) != (points, remaining[1:]):
        raise QuizError(f"活跃度{tier}档点击后奖励栏变化，已暂停，未重复点击。")
    record(runner, f"活跃度{points}，{tier}档已领取，已确认青色对勾。")
    return result


def collect_rewards(runner, completed_interval=None):
    view = DailyWelfare(runner).open_activity(runner.read())
    points, pending = reward_state(view)
    runner._check_tap_view(view)
    delay = runner.options.poll_seconds
    if pending and completed_interval is not None:
        delay = random.uniform(*completed_interval)
        runner.emit(f"上一项日常已完成，随机等待 {delay:.1f} 秒后重新核对活跃度奖励。")
    runner.sleep(delay)
    current = runner.read()
    if current.frame.shape != view.frame.shape or reward_state(current) != (points, pending):
        raise QuizError("活跃度奖励栏两帧不一致，未点击。")
    runner._check_tap_view(current)
    if not pending:
        runner.emit(f"当前活跃度{points}，暂无可领档位，不点击。")
    for index in range(len(pending)):
        current = claim(runner, current, points, pending[index:])
