"""Close only the calibrated noon limited-activity announcement before a task starts."""
from functools import lru_cache

import numpy as np
from PIL import Image

from daily_tasks import SUBPAGE_WAIT_SECONDS
from local_vision import scaled_roi, template_matches
from maa_adapter import ROOT
from quiz_core import QuizError

HEADER = (255, 86, 340, 32)
FOOTER = (315, 375, 240, 28)
CLOSE_BUTTON = (683, 68, 34, 34)
FOOTER_TEXT = "12:00可进场,12:15正式开始"


@lru_cache(maxsize=2)
def template(name):
    try:
        with Image.open(ROOT / "assets/activity_popup" / f"{name}.png") as image:
            return np.asarray(image.convert("RGB"))[:, :, ::-1]
    except OSError as exc:
        raise QuizError(f"限时活动弹窗校准素材无法读取：{name}，未点击。") from exc


def matches(view, name, box):
    return template_matches(view.frame, template(name), scaled_roi(box, view.width, view.height))


def popup_visible(view):
    return matches(view, "header", HEADER)


def close_target(view):
    footer = view.text(FOOTER).replace("，", ",")
    if not popup_visible(view) or footer != FOOTER_TEXT or not matches(view, "close", CLOSE_BUTTON):
        raise QuizError("限时活动弹窗或右上角X无法确认，未关闭。")
    return CLOSE_BUTTON


def dismiss_before_task(runner, view):
    if not popup_visible(view):
        return view
    runner.emit("遇到限时活动提示，关闭右上角X后继续原任务，不参与活动。")
    runner.tap(view, close_target(view), locate=close_target)
    runner.sleep(SUBPAGE_WAIT_SECONDS)
    return runner.until(lambda v: not popup_visible(v), "限时活动提示关闭后仍遮挡，已暂停，未重复点击X。", 5)
