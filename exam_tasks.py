"""Township-exam navigation and fast numbered-question progression, without province entry."""
import random
import re
import time

from daily_tasks import (DIALOG, TABLE, MAIN_PAGE_WAIT_SECONDS, SUBPAGE_WAIT_SECONDS,
                         DailyRunner, DailyStopped, DailyView, compact)
from quiz_core import QuizError
from quiz_vision import INPUT_PAUSE_SECONDS, DialogueBlocked, ReadError, read_for_answer


QUESTION_ROI = (248, 165, 394, 69)
NOTICE_TITLE = (300, 65, 230, 40)
NOTICE_BODY = (180, 137, 465, 115)
NOTICE_BUTTONS = (185, 335, 450, 55)
NEXT_QUESTION_POLL_SECONDS = 0.1
NEXT_QUESTION_TIMEOUT_SECONDS = 20
EXAM_TOTAL = 20


def question_visible(view):
    return bool(re.match(r"第\d+/20题", view.text(QUESTION_ROI)))


def notice_visible(view):
    return "乡试考生须知" in view.text(NOTICE_TITLE)


def npc_visible(view):
    return "乡试考官" in view.text((590, 168, 170, 38))


def activity_entry(view):
    if (view.activity_panel or notice_visible(view) or npc_visible(view) or question_visible(view)
            or "日常" not in view.text((680, 78, 60, 28))
            or "活动" not in view.text((755, 78, 65, 28))):
        raise QuizError("未确认游戏主界面的活动入口，未点击。")
    return (8, 108, 42, 42)


def expand_exam(view):
    if not view.activity_panel or view.sweep_panel or "乡试" in view.text(TABLE):
        raise QuizError("未确认普通活动页中折叠的科举卡片，未点击。")
    x, y, _, _ = view.find("科举", TABLE)
    left = 250 if x < 480 else 483
    if not left <= x < left + 228 or y + 50 > 340:
        raise QuizError("科举卡片不在已校准位置，未点击。")
    # shortcut: both calibrated card columns share this relative arrow position; recalibrate if redesigned.
    return (left + 180, y + 28, 28, 20)


def township_card(view):
    if not view.activity_panel or view.sweep_panel:
        raise QuizError("未确认普通活动日常页，未领取乡试。")
    x, y, _, _ = view.find("乡试", TABLE)
    left = 250 if x < 480 else 483
    row = (left, y, 228, 66)
    count = re.search(r"日次数[:：]?([01])/1", view.text(row))
    if count is None:
        raise QuizError("乡试日次数未读清，未领取。")
    if count[1] == "1":
        return None
    buttons = [b.box for b in view.inside(row) if compact(b.text) in ("前往", "前注")]
    if len(buttons) != 1:
        raise QuizError("乡试前往按钮无法唯一确认，未点击。")
    return buttons[0]


def accept_exam(view):
    if not npc_visible(view):
        raise QuizError("未确认乡试考官，未点击对话。")
    resume_option = "乡试（未完成）"
    option = resume_option if compact(resume_option) in view.text(DIALOG) else "我就是来考的"
    return view.find(option, DIALOG)


def agree_notice(view):
    text = view.text(NOTICE_BODY)
    if not notice_visible(view) or not all(word in text for word in ("20道题", "30秒", "10分钟")):
        raise QuizError("乡试考前须知或考试时间未确认，未同意。")
    return view.find("同意", NOTICE_BUTTONS)


class ExamRunner(DailyRunner):
    def __init__(self, session, runtime_dir, should_stop, on_result=None, *, quiz_reader, answer_quiz,
                 poll_seconds=NEXT_QUESTION_POLL_SECONDS):
        super().__init__(session, runtime_dir, should_stop, on_result, answer_quiz=answer_quiz)
        self.folder = runtime_dir / "exam"
        self.quiz_reader = quiz_reader
        self.poll_seconds = poll_seconds

    def tap_target(self, view, locate):
        self.check_stop()
        self._check_tap_view(view)
        if locate(view) is None:
            raise QuizError("乡试目标已不可用，未点击。")
        self.sleep(random.uniform(*INPUT_PAUSE_SECONDS))
        self.check_stop()
        current = self.read()
        if (current.width, current.height) != (view.width, view.height):
            raise QuizError("画面分辨率已变化，未点击乡试入口。")
        box = locate(current)
        if box is None:
            raise QuizError("等待期间乡试目标已不可用，未点击。")
        self.tap(current, box, urgent=True)

    def open_exam(self, view):
        if not view.activity_panel:
            self.tap_target(view, activity_entry)
            self.sleep(MAIN_PAGE_WAIT_SECONDS)
            view = self.until(lambda v: v.activity_panel, "活动日常页未打开，未重复点击。", 10)
        if "乡试" not in view.text(TABLE):
            self.tap_target(view, expand_exam)
            self.sleep(SUBPAGE_WAIT_SECONDS)
            view = self.until(lambda v: v.activity_panel and "乡试" in v.text(TABLE),
                              "科举分类未展开，未重复点击。", 10)
        if township_card(view) is None:
            return None
        self.tap_target(view, township_card)
        self.sleep(SUBPAGE_WAIT_SECONDS)
        return self.until(lambda v: npc_visible(v) or notice_visible(v) or question_visible(v),
                          "等待乡试考官或考试页面超时，未重复领取。", 30)

    def prepare_exam(self, view):
        if not (npc_visible(view) or notice_visible(view) or question_visible(view)):
            view = self.open_exam(view)
        if view is None or question_visible(view):
            return view
        if npc_visible(view):
            self.tap_target(view, accept_exam)
            self.sleep(SUBPAGE_WAIT_SECONDS)
            view = self.until(lambda v: notice_visible(v) or question_visible(v),
                              "乡试考前确认尚未出现，未重复点击考官。", 10)
        if notice_visible(view):
            self.emit("确认乡试须知：20题，答错每题加30秒，10分钟内通过可获省试资格。")
            self.tap_target(view, agree_notice)
            self.sleep(SUBPAGE_WAIT_SECONDS)
            view = self.until(question_visible, "同意后未出现乡试题目，未重复同意。", 10)
        return view

    def answer_questions(self):
        submitted = last_number = 0
        last_error = "尚未识别到可确认题号、标签和按钮的题面。"
        deadline = time.monotonic() + NEXT_QUESTION_TIMEOUT_SECONDS
        while True:
            self.check_stop()
            if time.monotonic() >= deadline:
                raise QuizError("乡试等待可安全提交的新题超时（20秒），未盲点或重复提交：" + last_error)
            try:
                observation = read_for_answer(self.quiz_reader)
            except DialogueBlocked:
                self.dismiss_dialogue(self.read())
                continue
            except ReadError as exc:
                if str(exc) != last_error:
                    self.emit("乡试题面暂未确认，继续识别：" + str(exc))
                last_error = str(exc)
                self.sleep(self.poll_seconds)
                continue
            self.check_stop()
            self.view = DailyView(observation.frame, [], observation.captured_at)
            number = int(re.match(r"^第\s*(\d+)\s*/\s*20\s*题", observation.question.stem)[1])
            if last_number and number < last_number:
                raise QuizError("乡试题号倒退或已进入另一轮，未点击。")
            if number == last_number:
                last_error = f"第{number}/20题已提交，仍未刷新；防重保护未追加点击。"
                self.sleep(self.poll_seconds)
                continue
            if last_number and number > last_number + 1:
                self.emit(f"乡试已前进到第{number}/20题，按新截图继续，不回点旧题。")
            try:
                result = self.answer_quiz(observation)
            except ReadError as exc:
                last_error = str(exc)
                deadline = time.monotonic() + NEXT_QUESTION_TIMEOUT_SECONDS
                self.sleep(self.poll_seconds)
                continue
            self.reader.invalidate()
            self.check_stop()
            if not result.get("click_sent"):
                raise QuizError("乡试本题没有可提交答案，已暂停。")
            for key in ("fallback_reason", "feedback_error"):
                if result.get(key):
                    self.emit(result[key])
            submitted += 1
            last_number = number
            self.emit(f"乡试已提交 {number}/{EXAM_TOTAL} 题，等待游戏刷新后立即处理下一题。")
            if number == EXAM_TOTAL:
                return {"reason": "needs_attention", "submitted": submitted, "last_question": number,
                        "message": "已提交乡试最后一题；成绩页尚未校准，请手动核对通过情况。本次不进入省试。"}
            deadline = time.monotonic() + NEXT_QUESTION_TIMEOUT_SECONDS

    def run(self):
        try:
            if self.prepare_exam(self.start_view()) is None:
                result = {"reason": "needs_attention", "submitted": 0,
                          "message": "活动列表显示乡试日次数1/1；不重复领取，请手动核对成绩及省试资格。"}
            else:
                result = self.answer_questions()
            self.emit(result["message"])
            self.save()
            return result
        except DailyStopped:
            return {"reason": "stopped"}
        except QuizError as exc:
            if self.should_stop():
                return {"reason": "stopped"}
            self.save(str(exc))
            raise
        finally:
            self.save_metrics()
