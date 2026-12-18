"""Unlock only the calibrated in-game right-swipe overlay, never login/security screens."""
import random
from functools import lru_cache

import numpy as np
from PIL import Image

from daily_tasks import SUBPAGE_WAIT_SECONDS
from local_vision import scaled_roi, template_matches
from maa_adapter import ROOT
from quiz_core import QuizError
from quiz_vision import INPUT_PAUSE_SECONDS, random_click_point

HANDLE = (339, 216, 38, 38)
PROMPT = (392, 225, 95, 19)
SWIPE_END = (487, 222, 23, 26)
SWIPE_MS = 500
MAX_UNLOCK_ATTEMPTS = 2


@lru_cache(maxsize=2)
def template(name):
    try:
        with Image.open(ROOT / "assets/game_lock" / f"{name}.png") as image:
            return np.asarray(image.convert("RGB"))[:, :, ::-1]
    except OSError as exc:
        raise QuizError(f"游戏锁屏校准素材无法读取：{name}，未滑动。") from exc


def lock_parts(view):
    if not isinstance(view.frame, np.ndarray):
        return False, False
    return tuple(template_matches(view.frame, template(name), scaled_roi(box, view.width, view.height))
                 for name, box in (("handle", HANDLE), ("prompt", PROMPT)))


def unlock(runner, view):
    for attempt in range(MAX_UNLOCK_ATTEMPTS):
        parts = lock_parts(view)
        if not any(parts):
            return view
        runner.check_stop()
        runner._check_tap_view(view)
        if not all(parts):
            raise QuizError("游戏锁块或向右滑动解锁提示无法确认，未滑动。")
        runner.emit("解锁未成功，重新确认后再滑动一次。" if attempt else "遇到游戏锁屏，向右滑动中间锁块后继续。")
        runner.sleep(random.uniform(*INPUT_PAUSE_SECONDS))
        runner.check_stop()
        current = runner.capture_view()
        runner._check_tap_view(current)
        if (current.width, current.height) != (view.width, view.height):
            raise QuizError("锁屏画面分辨率已变化，未滑动。")
        parts = lock_parts(current)
        if not any(parts):
            return current
        if not all(parts):
            raise QuizError("新截图的锁块或解锁提示无法确认，未滑动。")
        start = random_click_point(scaled_roi(HANDLE, current.width, current.height))
        end = random_click_point(scaled_roi(SWIPE_END, current.width, current.height))
        runner.check_stop()
        runner._check_tap_view(current)
        current._click_used = True
        try:
            runner.session.swipe(*start, *end, SWIPE_MS)
        finally:
            runner.reader.invalidate()
        runner.sleep(SUBPAGE_WAIT_SECONDS)
        runner.check_stop()
        cleared = runner.capture_view()
        if (cleared.width, cleared.height) != (current.width, current.height):
            raise QuizError("解锁后画面分辨率已变化，已暂停。")
        if not any(lock_parts(cleared)):
            return cleared
        view = cleared
    raise QuizError("两次滑动后游戏锁屏仍未解除，已暂停，不再重试。")
