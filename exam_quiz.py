"""Calibrated township-exam layout; strategy and account question bank stay shared."""
from dataclasses import replace
import re

from local_vision import contains
from maa_adapter import ROOT
from quiz_core import QuizError, digest
from quiz_vision import Layout, QuestionReadError, QuizReader


class ExamQuizReader(QuizReader):
    def __init__(self, session, scope):
        super().__init__(session, Layout.load(ROOT / "config/exam.layout.json"), scope)

    def parse(self, fields, size, captured_at, frame):
        regions = self.layout.scaled(*size)
        for name, blocks in fields.items():
            if any(not contains(regions[name], block.box) for block in blocks):
                raise QuizError(f"乡试 {name} 文字超出已校准区域，未答题。")
        try:
            observation = super().parse(fields, size, captured_at, frame)
        except QuestionReadError as exc:
            observation = exc.observation
        if not re.match(r"^第\s*(\d+)\s*/\s*20\s*题", observation.question.stem):
            raise QuizError("未确认乡试题号（1–20），已暂停。")
        # Keep the shared bank scope, but do not collide with another activity's numbered submissions.
        question = replace(observation.question,
                           instance_id=digest(["township_exam", observation.question.instance_id]))
        observation = replace(observation, question=question)
        if not question.is_readable:
            raise QuestionReadError("乡试题目含未识别文字，交由统一答题兜底。", observation)
        return observation
