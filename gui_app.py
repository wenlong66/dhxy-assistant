"""Windows desktop UI for DHXY Assistant v0.3.

Run: python gui_app.py (after pip install -r requirements-gui.txt).
All device/OCR/OpenAI calls are serialized in one supervised child process.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

try:
    from PySide6.QtCore import QObject, Qt, Signal, QSize, QUrl, QSettings, QTimer
    from PySide6.QtGui import QDesktopServices, QPixmap
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QGroupBox,
        QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
        QPlainTextEdit, QScrollArea, QSpinBox, QSplitter, QTabWidget,
        QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView,
    )
except ImportError:
    print("GUI dependency missing. Run: python -m pip install -r requirements-gui.txt", file=sys.stderr)
    raise SystemExit(2)

from daily_tasks import DEFAULT_TASK_INTERVAL_MAX_SECONDS, TASK_INTERVAL_MIN_SECONDS
from device_worker import ProcessDeviceWorker, WorkerControls
from gui_backend import (
    AUTO_ANSWER_INPUT_PAUSE_SECONDS, AUTO_ANSWER_POLL_SECONDS, QUIZ_PAUSE_MAX_SECONDS,
    QUIZ_POLL_MIN_SECONDS, QUIZ_POLL_MAX_SECONDS, LOCAL_AI_CONFIG, LOCAL_CONFIG, ROOT,
    DeviceBackend, ai_settings, local_settings, preview_png, save_local_settings, validate_quiz_pacing,
)
from quiz_core import QuizError
from wuyao_tasks import WuyaoSchedule

PREVIEW_INTERVAL_SECONDS = 30


class Bridge(QObject):
    message = Signal(str, object)
    bank_ready = Signal(object)


class DeviceWorker(WorkerControls):
    """Serialize device calls inside the supervised device process."""

    def _run(self):
        backend = self.backend_factory()
        if self._is_process_worker:
            backend.on_device_lock = lambda path: self.bridge.message.emit("device_lock", str(path))
        last_preview = float("-inf")
        last_frame = None

        def publish_frame(frame):
            nonlocal last_preview, last_frame
            if (not self.preview_enabled or not self.alive.is_set()
                    or self.cancelled.is_set() or frame is last_frame):
                return
            try:
                png = preview_png(frame)
                self.bridge.message.emit("preview", {"png": png})
                last_preview = time.monotonic()
                last_frame = frame
            except Exception as exc:
                self.preview_enabled = False
                self.bridge.message.emit("preview_error", str(exc))

        def refresh_preview():
            if not self.preview_enabled or not self.alive.is_set() or self.cancelled.is_set():
                return
            try:
                backend.session.capture()
            except Exception as exc:
                self.preview_enabled = False
                self.bridge.message.emit("preview_error", str(exc))

        try:
            while True:
                try:
                    command, args = self.queue.get(timeout=0.20)
                except queue.Empty:
                    if (self.alive.is_set() and self.preview_enabled
                            and backend.session is not None and not self.busy
                            and time.monotonic() - last_preview >= PREVIEW_INTERVAL_SECONDS):
                        refresh_preview()
                    continue

                if command == "exit":
                    break
                if command == "disconnect":
                    try:
                        backend.disconnect()
                        self.bridge.message.emit("disconnected", {})
                    except Exception as exc:
                        self.bridge.message.emit("error", ("disconnect", str(exc)))
                        # DeviceBackend.disconnect releases its lock even on close errors.
                        self.bridge.message.emit("disconnected", {})
                    finally:
                        with self._lock:
                            self.stop_requested = False
                    continue

                self.bridge.message.emit("started", command)
                try:
                    # Cancellation persists for the complete in-flight operation.
                    if self.cancelled.is_set():
                        raise QuizError("Stopped before starting the operation.")
                    if command == "devices":
                        result = backend.devices()
                    elif command == "connect":
                        result = backend.connect()
                        backend.session.on_frame = publish_frame
                        self.preview_enabled = self.alive.is_set() and not self.cancelled.is_set()
                        refresh_preview()
                    elif command == "capture":
                        result = backend.capture(save=True, overlay=True)
                    elif command == "inspect":
                        result = backend.inspect()
                    elif command == "guard":
                        result = backend.guard()
                    elif command == "answer":
                        result = backend.answer(should_stop=self.cancelled.is_set, **args)
                    elif command == "auto_answer":
                        def auto_progress(answer):
                            self.bridge.message.emit("auto_progress", answer)
                        result = backend.auto_answer(
                            should_stop=self.cancelled.is_set,
                            on_result=auto_progress, **args)
                    elif command == "inspect_daily":
                        result = backend.inspect_daily()
                    elif command in ("auto_daily", "auto_ring", "auto_exam", "auto_wuyao"):
                        def daily_progress(progress):
                            # Reuse the runner's fresh frame rather than acquiring another.
                            frame = progress.get("frame")
                            self.bridge.message.emit("daily_progress", {k: v for k, v in progress.items() if k != "frame"})
                            if frame is not None:
                                publish_frame(frame)
                        operation = getattr(backend, command)
                        result = operation(should_stop=self.cancelled.is_set, on_result=daily_progress, **args)
                    elif command == "feedback":
                        result = backend.feedback(**args)
                    else:
                        raise QuizError("Unknown worker command.")
                    outcome = "done"
                    message = (command, result)
                except Exception as exc:
                    # Do not echo request contents, credentials or full stack traces.
                    outcome = "error"
                    message = (command, str(exc))
                finally:
                    with self._lock:
                        if not self._is_process_worker and not self.stop_requested and self.alive.is_set():
                            self.cancelled.clear()
                        self.busy = False
                # Publish after clearing busy: the UI can re-enable controls immediately.
                self.bridge.message.emit(outcome, message)
        finally:
            try:
                backend.shutdown()
            finally:
                self.bridge.message.emit("worker_stopped", None)


def make_button(text: str, callback):
    b = QPushButton(text)
    b.clicked.connect(callback)
    return b


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("大话西游手游助手 · v0.3.0")
        self.resize(1280, 850)
        self.setMinimumSize(1000, 690)
        self.bridge = Bridge()
        self.worker = ProcessDeviceWorker(self.bridge)
        self._closing = False
        self.bridge.message.connect(self.on_event)
        self.connected = False
        self.current_busy = False
        self.current_command = None
        self.was_stopped = False
        self.stopping = False
        self.raw_preview: bytes | None = None
        self.last_inspection_valid = False
        self.wuyao_schedule = WuyaoSchedule()
        self.wuyao_check_key = None
        self.current_arguments = {}
        self.wuyao_pending = False
        self.wuyao_resume = None
        self._make_ui()
        self._load_settings()
        self.ui_settings = QSettings(str(ROOT / "data/gui.ini"), QSettings.Format.IniFormat)
        auto_connect = self.ui_settings.value("auto_connect", "true", type=str)
        if self.ui_settings.status() != QSettings.Status.NoError or auto_connect not in ("true", "false"):
            self.log("自动连接设置读取失败，已关闭自动连接；请检查 data/gui.ini。")
            auto_connect = "false"
        self.auto_connect.setChecked(auto_connect == "true")
        self.auto_connect.toggled.connect(self.save_auto_connect)
        self._load_quiz_pacing()
        for spin in (self.quiz_pause_min, self.quiz_pause_max, self.quiz_poll_interval):
            spin.valueChanged.connect(self.save_quiz_pacing)
        self.wuyao_timer = QTimer(self)
        self.wuyao_timer.timeout.connect(self.check_wuyao_time)
        self.wuyao_timer.start(10000)
        self.log("GUI 已启动。连接后可预览单题、提交一次或启动大理寺自动答题。")
        self._refresh_controls()

    def _make_ui(self):
        root = QWidget()
        root.setObjectName("mainContent")
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)
        main = QVBoxLayout(root)
        main.setContentsMargins(16, 12, 16, 12)
        main.setSpacing(12)

        heading = QHBoxLayout()
        title = QLabel("大话西游 · 日常助手")
        title.setObjectName("mainTitle")
        heading.addWidget(title)
        heading.addStretch()
        self.status = QLabel("未连接")
        self.status.setObjectName("status")
        heading.addWidget(self.status)
        main.addLayout(heading)

        device_group = QGroupBox("Android 模拟器连接")
        devices = QHBoxLayout(device_group)
        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(340)
        self.device_combo.addItem("尚未扫描设备", None)
        self.scan_btn = make_button("扫描设备", lambda: self.run_command("devices"))
        self.auto_connect = QCheckBox("自动连接")
        self.auto_connect.setChecked(True)
        self.auto_connect.setToolTip("记住上次勾选；扫描后连接选中或已配置的实例，多个实例无法确定时请手动选择并连接。")
        self.connect_btn = make_button("连接", self.connect_device)
        self.disconnect_btn = make_button("断开", self.stop_device)
        devices.addWidget(self.device_combo, stretch=1)
        devices.addWidget(self.scan_btn)
        devices.addWidget(self.auto_connect)
        devices.addWidget(self.connect_btn)
        devices.addWidget(self.disconnect_btn)
        main.addWidget(device_group)

        self.tabs = QTabWidget()
        main.addWidget(self.tabs, stretch=1)
        self._make_task_tab()
        self._make_ocr_tab()
        self._make_bank_tab()
        self._make_settings_tab()

        log_group = QGroupBox("运行日志（仅本地显示）")
        log_layout = QVBoxLayout(log_group)
        self.logs = QPlainTextEdit()
        self.logs.setObjectName("logs")
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(500)
        self.logs.setFixedHeight(120)
        log_layout.addWidget(self.logs)
        main.addWidget(log_group)

    def _make_task_tab(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        left = QVBoxLayout()
        right = QVBoxLayout()
        layout.addLayout(left, 3)
        layout.addLayout(right, 1)
        settings_row = QHBoxLayout()
        left.addLayout(settings_row)

        tasks = QGroupBox("任务选择")
        task_l = QVBoxLayout(tasks)
        self.dali_check = QCheckBox("大理寺答题")
        self.dali_check.setChecked(True)
        self.dali_check.setToolTip("日常有扫帚时直接完成，无扫帚时按统一概率查库、可选AI或随机答题；也可在右侧单独启动单题或自动答题。")
        self.daily_checks = {"大理寺答题": self.dali_check}
        for name, label in (("每日福利", "每日福利（5项）"),
                            ("师门任务", "师门任务"), ("帮派任务", "帮派任务"),
                            ("宝图任务", "宝图任务"), ("五环任务", "五环任务"),
                            ("卓越竞技场", "卓越竞技场（仅金扫帚）"),
                            ("召唤兽比斗：单人", "召唤兽比斗：单人（每日3场）"),
                            ("巅峰日报", "巅峰日报（节日限时）"), ("活跃度奖励", "活跃度奖励")):
            check = QCheckBox(label)
            check.setChecked(name not in ("巅峰日报", "活跃度奖励"))
            if name == "每日福利":
                check.setToolTip("只执行当前展开页可见的街坊捐献、每日抽卡、坐骑福利、家园灵修、养育奖励，忽略暴击养成；不滑动查找，执行后继续下一项，本轮不重复执行或回查完成状态；可见任务无待执行项即结束，不要求五项全部打勾。捐献消耗道具；抽卡等8秒随机选一张；坐骑只免费洗炼一次，不付费、不替换天资；灵修选第二只玄武按原次数开始，等5秒关闭，不点停止，会消耗当前显示的训练资源；养育只领左侧亲子礼包，显示已领取后关闭，不培养、不领每周奖励。默认勾选，可手动取消。")
            elif name == "宝图任务":
                check.setToolTip("优先使用已有扫帚；领取时优先文牒通关，否则普通领取后默认每约 5 秒检查完成提示。")
            elif name == "召唤兽比斗：单人":
                check.setToolTip("普通日常页前往小朱雀，只补足每日3场；匹配每5秒检查，进入战斗点击自动战斗，每30秒检查结算，最后关闭匹配界面。")
            elif name == "巅峰日报":
                check.setToolTip("核对巅峰日报自己的奖标，依次翻页领免费礼盒。不参与观战、竞猜、购买或助威。")
            elif name == "活跃度奖励":
                check.setToolTip("只领日常活动页已达标且高亮的奖励，逐档确认对勾，不做任务凑分。混选时在其他日常结束后领取。")
            self.daily_checks[name] = check
        task_grid = QGridLayout()
        for index, check in enumerate(self.daily_checks.values()):
            task_grid.addWidget(check, index // 2, index % 2)
        task_l.addLayout(task_grid, 1)
        task_note = QLabel("扫帚优先竞技场、宝图、大理寺；答题统一按右侧正常答题概率执行。其余按列表顺序，五环先核对50活跃度；不足先做下一项，完成后再判断；不处理野外封妖。")
        task_note.setWordWrap(True)
        task_l.addWidget(task_note)
        interval_row = QHBoxLayout()
        interval_row.addWidget(QLabel("任务最大间隔："))
        self.daily_interval_max = QSpinBox()
        self.daily_interval_max.setMaximum(2147483647)  # QSpinBox's signed integer limit.
        self.daily_interval_max.setMinimum(TASK_INTERVAL_MIN_SECONDS)
        self.daily_interval_max.setValue(DEFAULT_TASK_INTERVAL_MAX_SECONDS)
        self.daily_interval_max.setSuffix(" 秒")
        self.daily_interval_max.setToolTip("仅师门、帮派、五环、宝图通过“前往”普通领取并执行结束后，随机等待 10 秒至此最大值（默认 120 秒）；立即完成、文牒通关、大理寺、竞技场符及福利结束后不加任务间隔。下一项为比斗时上限 30 秒，最后一项不等待。仅本次打开助手有效。")
        interval_row.addWidget(self.daily_interval_max)
        task_l.addLayout(interval_row)
        daily_controls = QHBoxLayout()
        self.daily_inspect_btn = make_button("检查日常列表", lambda: self.run_command("inspect_daily"))
        self.daily_start_btn = make_button("开始日常任务", self.start_daily)
        self.daily_start_btn.setToolTip("从游戏主界面自动打开活动→扫帚列表，再领取、等待和核对次数；会消耗已有金扫帚，答题沿用右侧AI和概率设置。")
        daily_controls.addWidget(self.daily_inspect_btn)
        daily_controls.addWidget(self.daily_start_btn)
        task_l.addLayout(daily_controls)
        self.ring_start_btn = make_button("开始200环", self.start_ring)
        self.ring_start_btn.setToolTip("独立执行周月常200环：自动找入口、滑动和续环；答题沿用右侧设置，不操作战斗或未知NPC，不自动购买、交物品。")
        self.exam_start_btn = make_button("开始科举乡试", self.start_exam)
        self.exam_start_btn.setToolTip("独立执行科举乡试，自动领取和确认后快速连续答题；沿用右侧答题设置，等待实际刷题，不重复点旧题，不进入省试。")
        extra_tasks = QHBoxLayout()
        extra_tasks.addWidget(self.ring_start_btn)
        extra_tasks.addWidget(self.exam_start_btn)
        task_l.addLayout(extra_tasks)
        wuyao_controls = QHBoxLayout()
        self.wuyao_start_btn = make_button("开始耀武台", self.start_wuyao)
        self.wuyao_start_btn.setToolTip("只从右侧日常的争锋武耀台前往真武道童，选择我要以武会友；匹配、自动战斗，最多3场。技能尝试失败继续。")
        self.auto_wuyao = QCheckBox("自动判断耀武台")
        self.auto_wuyao.setToolTip("本地时间12:22–13:00、18:02–19:00，武耀台优先于日常和200环：停止后续输入、等待退出后切换，正常结束再恢复原任务；只关闭已校准窗口，不强退战斗。每时段最多2次、间隔1分钟，仅本次打开助手有效。")
        self.auto_wuyao.toggled.connect(lambda checked: self.check_wuyao_time() if checked else None)
        wuyao_controls.addWidget(self.wuyao_start_btn)
        wuyao_controls.addWidget(self.auto_wuyao)
        task_l.addLayout(wuyao_controls)
        settings_row.addWidget(tasks, 1)

        options = QGroupBox("答题控制")
        options_l = QVBoxLayout(options)
        self.random_answer = QCheckBox("完全随机答题（忽略题库）")
        self.layout_confirmed = QCheckBox("已核对本设备 OCR、选项位置与区域框图")
        self.layout_confirmed.setToolTip("单题手动提交先确认布局；自动答题自行识别并校验按钮。")
        options_l.addWidget(self.random_answer)
        ai_form = QFormLayout()
        self.random_percentage = QSpinBox()
        self.random_percentage.setRange(0, 100)
        self.random_percentage.setValue(100)
        self.random_percentage.setSuffix("%")
        self.random_percentage.setToolTip("60表示60%概率先查题库，未命中且启用AI时问AI，否则随机；另外40%直接随机，不保证60%答对。")
        self.random_answer.toggled.connect(self.random_percentage.setDisabled)
        ai_form.addRow("正常答题概率：", self.random_percentage)
        ai_row = QHBoxLayout()
        self.ai_enabled = QCheckBox("启用 AI（题库未命中时）")
        ai_row.addWidget(self.ai_enabled)
        self.ai_config_btn = make_button("配置 AI", self.open_ai_config)
        self.ai_config_btn.setToolTip("打开本地 config/ai.local.json，填写 base_url、model 和 api_key；地址为 Responses API 基础地址，保存后下次启动答题生效。")
        ai_row.addWidget(self.ai_config_btn)
        ai_form.addRow(ai_row)
        self.max_calls = QSpinBox()
        self.max_calls.setRange(1, 1000)
        self.max_calls.setValue(30)
        ai_form.addRow("AI 每日上限：", self.max_calls)
        self.quiz_pause_min, self.quiz_pause_max, self.quiz_poll_interval = (QDoubleSpinBox() for _ in range(3))
        for spin, minimum, maximum, default in (
            (self.quiz_pause_min, 0., QUIZ_PAUSE_MAX_SECONDS, AUTO_ANSWER_INPUT_PAUSE_SECONDS[0]),
            (self.quiz_pause_max, 0., QUIZ_PAUSE_MAX_SECONDS, AUTO_ANSWER_INPUT_PAUSE_SECONDS[1]),
            (self.quiz_poll_interval, QUIZ_POLL_MIN_SECONDS, QUIZ_POLL_MAX_SECONDS, AUTO_ANSWER_POLL_SECONDS),
        ):
            spin.setDecimals(2)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(.05)
            spin.setSuffix(" 秒")
            spin.setValue(default)
        pause_row = QHBoxLayout()
        pause_row.addWidget(self.quiz_pause_min, 1)
        pause_row.addWidget(QLabel("至"))
        pause_row.addWidget(self.quiz_pause_max, 1)
        ai_form.addRow("提交前等待：", pause_row)
        ai_form.addRow("新题检查间隔：", self.quiz_poll_interval)
        self.quiz_pause_min.setAccessibleName("提交前最小等待秒数")
        self.quiz_pause_max.setAccessibleName("提交前最大等待秒数")
        self.quiz_poll_interval.setAccessibleName("旧题未刷新时的检查间隔秒数")
        pacing_note = "自动答题、日常大理寺、200环和科举乡试的等待预算，范围0–5秒；从首帧截图计时，扣除识题、查答案耗时，只补剩余等待。手动单题不变。"
        for spin in (self.quiz_pause_min, self.quiz_pause_max):
            spin.setToolTip(pacing_note)
        self.quiz_poll_interval.setToolTip("旧题未刷新或识题校验失败后，额外等待0.05–2秒再检查；新题已识别则立即继续。用于自动答题、大理寺、200环答题和科举乡试，不改导航或战斗节奏。")
        options_l.addLayout(ai_form)
        self.ai_enabled.toggled.connect(lambda _: self._refresh_controls())
        self.random_answer.toggled.connect(lambda _: self._refresh_controls())
        options_l.addWidget(self.layout_confirmed)
        learning_note = QLabel("先查已验证题库；未命中按 AI 勾选决定问 AI 或随机。AI 可能收费且答错；明确正确对勾后才收录。")
        learning_note.setWordWrap(True)
        options_l.addWidget(learning_note)
        controls = QGridLayout()
        self.preview_btn = make_button("预览本题答案", self.preview_answer)
        self.execute_btn = make_button("提交本题一次", self.execute_answer)
        self.auto_btn = make_button("开始自动答题", self.start_auto_answer)
        self.auto_btn.setToolTip("所有任务共用2–4选项答题策略；按正常答题概率查库、可选AI或随机，识别正确对勾后收录答案。")
        self.pause_btn = make_button("暂停画面预览", self.toggle_preview)
        controls.addWidget(self.preview_btn, 0, 0)
        controls.addWidget(self.execute_btn, 0, 1)
        controls.addWidget(self.auto_btn, 1, 0)
        controls.addWidget(self.pause_btn, 1, 1)
        options_l.addLayout(controls)

        result_row = QHBoxLayout()
        self.answer_summary = QLineEdit("尚无答题结果")
        self.answer_summary.setReadOnly(True)
        self.answer_summary.setAccessibleName("答题与任务结果摘要")
        self.result_details_btn = make_button("查看详情", self.show_answer_details)
        self.result_details_btn.setEnabled(False)
        result_row.addWidget(self.answer_summary, stretch=1)
        result_row.addWidget(self.result_details_btn)
        options_l.addLayout(result_row)
        settings_row.addWidget(options, 1)
        left.addStretch()

        self.answer_dialog = QDialog(self)
        self.answer_dialog.setWindowTitle("答题与任务结果详情")
        self.answer_dialog.resize(700, 480)
        detail_layout = QVBoxLayout(self.answer_dialog)
        self.answer_out = QPlainTextEdit()
        self.answer_out.setReadOnly(True)
        detail_layout.addWidget(self.answer_out)
        detail_layout.addWidget(make_button("关闭", self.answer_dialog.close))

        video_box = QGroupBox(f"游戏画面（默认 {PREVIEW_INTERVAL_SECONDS} 秒刷新，操作时复用截图）")
        vl = QVBoxLayout(video_box)
        self.preview_label = QLabel("请先扫描并连接 Android 模拟器")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(280, 158)
        self.preview_label.setMaximumHeight(220)
        self.preview_label.setWordWrap(True)
        self.preview_label.setObjectName("preview")
        vl.addWidget(self.preview_label, stretch=1)
        self.stop_btn = make_button("停止", self.stop_task)
        self.stop_btn.setToolTip("仅停止当前自动执行的任务，保留设备连接和画面预览；已发出的点击无法撤回。")
        vl.addWidget(self.stop_btn)
        row = QGridLayout()
        self.screenshot_btn = make_button("保存截图和区域框图", lambda: self.run_command("capture"))
        self.inspect_btn = make_button("OCR 识别当前题", lambda: self.run_command("inspect"))
        self.guard_btn = make_button("校验答题界面", lambda: self.run_command("guard"))
        row.addWidget(self.screenshot_btn, 0, 0, 1, 2)
        row.addWidget(self.inspect_btn, 1, 0)
        row.addWidget(self.guard_btn, 1, 1)
        vl.addLayout(row)
        right.addWidget(video_box)
        right.addStretch()
        self.tabs.addTab(page, "任务与画面")

    def _make_ocr_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel("先手动打开大理寺题目，再点击 OCR 识别；可在本地诊断文件中查看文字及区域框图。")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QHBoxLayout()
        row.addWidget(make_button("重新识别", lambda: self.run_command("inspect")))
        row.addWidget(make_button("打开诊断目录", self.open_diagnostics))
        row.addStretch()
        layout.addLayout(row)
        self.ocr_out = QPlainTextEdit()
        self.ocr_out.setReadOnly(True)
        layout.addWidget(self.ocr_out, stretch=1)
        self.tabs.addTab(page, "OCR 调试")

    def _make_bank_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.bank_search = QLineEdit()
        self.bank_search.setPlaceholderText("按题干／答案筛选（当前账号 scope，最多 200 条）")
        self.bank_search.returnPressed.connect(self.refresh_bank)
        row.addWidget(self.bank_search, stretch=1)
        row.addWidget(make_button("刷新题库", self.refresh_bank))
        layout.addLayout(row)
        self.bank_table = QTableWidget(0, 5)
        self.bank_table.setHorizontalHeaderLabels(["状态", "题干", "答案", "模型", "更新时间"])
        self.bank_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.bank_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.bank_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.bank_table, stretch=1)
        fb = QGroupBox("人工录入真实答题反馈（只对助手已提交的题有效）")
        fl = QFormLayout(fb)
        self.attempt_edit = QLineEdit()
        self.attempt_edit.setPlaceholderText("提交结果返回的 attempt_id")
        self.outcome_combo = QComboBox()
        self.outcome_combo.addItem("实际看到答对", "correct")
        self.outcome_combo.addItem("实际看到答错", "wrong")
        self.outcome_combo.addItem("结果看不清", "unknown")
        self.evidence_edit = QLineEdit()
        self.evidence_edit.setPlaceholderText("填写你在游戏内看到的明确证据")
        fl.addRow("提交记录", self.attempt_edit)
        fl.addRow("实际结果", self.outcome_combo)
        fl.addRow("反馈依据", self.evidence_edit)
        fl.addRow("", make_button("保存反馈并更新题库", self.save_feedback))
        layout.addWidget(fb)
        self._bank_reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="quiz-bank")
        self._bank_query = None
        self.bridge.bank_ready.connect(self._show_bank)
        bank_index = self.tabs.addTab(page, "本地题库")
        self.tabs.currentChanged.connect(lambda index: self.refresh_bank() if index == bank_index else None)

    def _make_settings_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        info = QLabel("本地设置仅保存 ADB 路径、设备地址、题库隔离标识和布局文件。不会保存 OpenAI Key。")
        info.setWordWrap(True)
        layout.addWidget(info)
        self.adb_edit = QLineEdit()
        self.addr_edit = QLineEdit()
        self.scope_edit = QLineEdit()
        self.layout_edit = QLineEdit()
        form = QFormLayout()
        form.addRow("ADB 可执行文件路径（可留空）", self.adb_edit)
        form.addRow("实例地址（如 127.0.0.1:端口）", self.addr_edit)
        form.addRow("账号隔离标识（不要填密码）", self.scope_edit)
        form.addRow("OCR 布局 JSON", self.layout_edit)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.save_settings_btn = make_button("保存设置", self.save_settings)
        row.addWidget(self.save_settings_btn)
        row.addWidget(make_button("查看模拟器接入指南", self.open_guide))
        row.addStretch()
        layout.addLayout(row)
        important = QLabel("设备连接期间不能修改配置；更换模拟器或布局前请先断开。初始 OCR 区域必须在真实画面中校验。")
        important.setWordWrap(True)
        layout.addWidget(important)
        layout.addStretch()
        self.tabs.addTab(page, "连接设置")

    def _load_settings(self):
        try:
            settings = local_settings()
            for key, widget in (("adb_path", self.adb_edit), ("address", self.addr_edit),
                                ("account_scope", self.scope_edit), ("layout", self.layout_edit)):
                widget.setText(settings[key])
        except Exception as exc:
            self.log(f"配置读取失败：{exc}")

    def quiz_pacing_options(self):
        pause, poll = validate_quiz_pacing((self.quiz_pause_min.value(), self.quiz_pause_max.value()),
                                           self.quiz_poll_interval.value())
        return {"input_pause_seconds": pause, "poll_seconds": poll}

    def _load_quiz_pacing(self):
        try:
            values = tuple(float(self.ui_settings.value("quiz_pacing/" + key, str(default), type=str))
                           for key, default in (("min_seconds", AUTO_ANSWER_INPUT_PAUSE_SECONDS[0]),
                                                ("max_seconds", AUTO_ANSWER_INPUT_PAUSE_SECONDS[1]),
                                                ("poll_seconds", AUTO_ANSWER_POLL_SECONDS)))
            pause, poll = validate_quiz_pacing(values[:2], values[2])
            if self.ui_settings.status() != QSettings.Status.NoError:
                raise QuizError("无法读取答题节奏设置。")
        except (QuizError, ValueError, TypeError):
            self.log("答题节奏设置读取失败，已恢复默认值；请检查 data/gui.ini。")
            pause, poll = AUTO_ANSWER_INPUT_PAUSE_SECONDS, AUTO_ANSWER_POLL_SECONDS
        self.quiz_pause_min.setValue(pause[0])
        self.quiz_pause_max.setValue(pause[1])
        self.quiz_poll_interval.setValue(poll)

    def save_quiz_pacing(self):
        try:
            options = self.quiz_pacing_options()
        except QuizError as exc:
            self.log(str(exc) + " 尚未保存答题节奏。")
            return
        for key, value in zip(("min_seconds", "max_seconds", "poll_seconds"),
                              (*options["input_pause_seconds"], options["poll_seconds"])):
            self.ui_settings.setValue("quiz_pacing/" + key, value)
        self.ui_settings.sync()
        if self.ui_settings.status() != QSettings.Status.NoError:
            self.log("答题节奏设置保存失败，重启后可能无法恢复；请检查 data 目录写入权限。")

    def save_auto_connect(self, checked: bool):
        self.ui_settings.setValue("auto_connect", "true" if checked else "false")
        self.ui_settings.sync()
        if self.ui_settings.status() != QSettings.Status.NoError:
            self.log("自动连接设置保存失败，重启后可能无法恢复；请检查 data 目录写入权限。")

    def _settings_data(self):
        return {"adb_path": self.adb_edit.text().strip(), "address": self.addr_edit.text().strip(),
                "account_scope": self.scope_edit.text().strip(), "layout": self.layout_edit.text().strip()}

    def save_settings(self) -> bool:
        if self.connected or self.current_busy or self.worker.busy:
            self.log("请先断开设备并等待任务结束，再修改本地设置。")
            return False
        try:
            save_local_settings(self._settings_data())
        except Exception as exc:
            self.log(f"保存配置失败：{exc}")
            return False
        self.last_inspection_valid = False
        self.layout_confirmed.setChecked(False)
        self.log(f"本地配置已保存：{LOCAL_CONFIG.name}（不包含密钥）。")
        return True

    def connect_device(self):
        if self.current_busy or self.connected:
            return
        data = self.device_combo.currentData()
        if isinstance(data, dict):
            self.adb_edit.setText(data["adb_path"])
            self.addr_edit.setText(data["address"])
        if self.save_settings():
            self.run_command("connect")

    def stop_device(self):
        self.wuyao_pending = False
        self.wuyao_resume = None
        self.stopping = True
        self.worker.disconnect()
        self.was_stopped = True
        self.last_inspection_valid = False
        self.layout_confirmed.setChecked(False)
        self._refresh_controls()

    def stop_task(self):
        if not self.stop_btn.isEnabled():
            return
        if self.wuyao_pending:
            self.wuyao_schedule.record(datetime.now(), finished=True)
        self.wuyao_pending = False
        self.wuyao_resume = None
        self.worker.stop()
        if self.current_command == "auto_wuyao":
            self.wuyao_schedule.finish(self.wuyao_check_key)
        self.last_inspection_valid = False
        self.layout_confirmed.setChecked(False)
        self._refresh_controls()

    def toggle_preview(self):
        if self.worker.preview_enabled:
            self.worker.pause_preview()
            self.pause_btn.setText("继续画面预览")
            self.log("实时画面预览已暂停；此操作不会终止进行中的 AI 请求。")
        else:
            self.worker.resume_preview()
            self.pause_btn.setText("暂停画面预览")
            self.log("实时画面预览已恢复。")

    def answer_params(self, *, execute: bool, automatic=False):
        if execute and not (automatic or self.random_answer.isChecked()) and not self.last_inspection_valid:
            raise QuizError("题目 OCR 尚未通过：请先识别当前题并核对题干和选项。")
        if execute and not (automatic or self.random_answer.isChecked()) and not self.layout_confirmed.isChecked():
            raise QuizError("题目 OCR 已通过，请核对选项和区域框图，再勾选布局确认。")
        return {"execute": execute, **self.quiz_options(),
                **(self.quiz_pacing_options() if automatic else {}),
                "layout_confirmed": execute and (automatic or self.random_answer.isChecked()
                                                  or self.layout_confirmed.isChecked())}

    def quiz_percentage(self):
        return 100 if self.random_answer.isChecked() else 100 - self.random_percentage.value()

    def quiz_options(self):
        percentage = self.quiz_percentage()
        use_ai = self.ai_enabled.isChecked() and percentage < 100
        config = ai_settings() if use_ai else {"model": "", "api_key": ""}
        if use_ai and (not config["model"] or not config["api_key"]):
            raise QuizError("启用 AI 请先填写 config/ai.local.json 中的 model 和 api_key，或取消 AI 勾选。")
        return {"random_percentage": percentage, "use_ai": use_ai,
                **config, "max_daily_calls": self.max_calls.value(), "allow_trial": use_ai}

    def preview_answer(self):
        try:
            params = self.answer_params(execute=False)
        except QuizError as exc:
            self.log(str(exc)); return
        self.run_command("answer", **params)

    def execute_answer(self):
        try:
            params = self.answer_params(execute=True)
        except QuizError as exc:
            self.log(str(exc)); return
        confirmation = QMessageBox.question(
            self, "确认单次点击", "确认已核对当前题目和选项位置？\n\n"
            "本次最多提交一个答案；随机或 AI 答案可能出错，提交后结果仍需人工确认。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if confirmation == QMessageBox.StandardButton.Yes:
            self.run_command("answer", **params)

    def start_auto_answer(self):
        try:
            params = self.answer_params(execute=True, automatic=True)
        except QuizError as exc:
            self.log(str(exc)); return
        fallback = "题库未命中时调用 AI（可能收费）" if params["use_ai"] else "题库未命中时随机"
        mode = f"每题 {100 - params['random_percentage']}% 概率正常答题：先查题库，{fallback}；其余概率直接随机。"
        confirmation = QMessageBox.question(
            self, "开始自动答题", mode + "\n\n将从当前题连续答到本轮最后一题。"
            "程序会自动识别题目并检查布局；看到可靠正确对勾时收录答案，否则不推测对错。\n点击游戏画面下的「停止」可中止后续提交并保留连接；「断开」会释放设备连接。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if confirmation == QMessageBox.StandardButton.Yes:
            self.run_command("auto_answer", **params)

    def refresh_bank(self):
        if self._closing:
            return
        if self._bank_query is not None:
            self._bank_query.cancel()
        self._bank_query = self._bank_reader.submit(DeviceBackend().bank, self.bank_search.text())
        self._bank_query.add_done_callback(self.bridge.bank_ready.emit)

    def _show_bank(self, query):
        # A running read cannot be cancelled; only the latest search may update the table.
        if self._closing or query is not self._bank_query or query.cancelled():
            return
        self._bank_query = None
        try:
            result = query.result()
        except Exception as exc:
            self.bank_table.setRowCount(0)
            self.log(f"题库读取失败：{exc}")
            return
        self.bank_table.setRowCount(len(result))
        for i, row in enumerate(result):
            for col, field in enumerate(("status", "stem", "answer_text", "model", "updated_at")):
                cell = QTableWidgetItem(str(row.get(field) or ""))
                cell.setToolTip(str(row.get("reason") or ""))
                self.bank_table.setItem(i, col, cell)
        self.log(f"题库载入 {len(result)} 条记录（仅当前账号 scope）。")

    def start_daily(self):
        selected = [name for name, check in self.daily_checks.items() if check.isChecked()]
        if not selected:
            self.log("请先勾选要执行的日常任务。")
            return
        try:
            options = {} if set(selected) <= {"巅峰日报", "活跃度奖励"} else {**self.quiz_options(), **self.quiz_pacing_options()}
        except QuizError as exc:
            self.log(str(exc))
            return
        self.run_command("auto_daily", selected=selected, task_interval_max=self.daily_interval_max.value(),
                         **{k: v for k, v in options.items() if k != "allow_trial"})

    def start_ring(self):
        try:
            options = {**self.quiz_options(), **self.quiz_pacing_options()}
        except QuizError as exc:
            self.log(str(exc))
            return
        self.run_command("auto_ring", **options)

    def start_exam(self):
        try:
            options = {**self.quiz_options(), **self.quiz_pacing_options()}
        except QuizError as exc:
            self.log(str(exc))
            return
        self.run_command("auto_exam", **options)

    def start_wuyao(self):
        if not self.connected or self.current_busy or self.worker.busy:
            return
        self.run_command("auto_wuyao")
        if self.current_command == "auto_wuyao":
            self.wuyao_schedule.record(datetime.now(), finished=True)

    def check_wuyao_time(self):
        if self.wuyao_pending:
            self._start_pending_wuyao()
            return
        if (not self.auto_wuyao.isChecked() or not self.connected or self.stopping or self._closing
                or self.was_stopped or self.worker.stop_requested or self.worker.cancelled.is_set()):
            return
        now = datetime.now()
        if not self.wuyao_schedule.due(now):
            return
        if self.current_busy or self.worker.busy:
            if self.current_command in ("auto_daily", "auto_ring"):
                self.wuyao_resume = (self.current_command, dict(self.current_arguments))
                self.wuyao_pending = True
                self.log("武耀台已到时间，优先暂停当前日常／200环；等待当前调用退出后切换，不并行输入。")
                self.worker.stop()
                self._refresh_controls()
            return
        if self.run_command("auto_wuyao", preempt=True):
            self.wuyao_check_key = self.wuyao_schedule.record(now)
            self.log("已到武耀台开放时间（延后2分钟），检查右侧日常；每时段最多2次。")

    def _start_pending_wuyao(self):
        if (not self.wuyao_pending or not self.connected or self.current_busy or self.worker.busy
                or self.stopping or self._closing or self.worker.stop_requested or self.worker.cancelled.is_set()):
            return
        now = datetime.now()
        if not self.auto_wuyao.isChecked() or not self.wuyao_schedule.due(now):
            self.wuyao_pending = False
            self._resume_after_wuyao()
            return
        if self.run_command("auto_wuyao", preempt=True):
            self.wuyao_pending = False
            self.wuyao_check_key = self.wuyao_schedule.record(now)
            self.log("当前任务已退出，优先执行武耀台；正常结束后重新核对并恢复原任务。")

    def _resume_after_wuyao(self):
        job = self.wuyao_resume
        self.wuyao_resume = None
        if job is None or not self.connected or self.stopping or self._closing or self.worker.stop_requested:
            return
        command, arguments = job
        self.log("武耀台优先流程结束，按原设置恢复任务；从新截图核对进度，不复用旧点击位置。")
        if not self.run_command(command, **arguments):
            self.log("原任务未能重新提交，请手动继续。")

    def save_feedback(self):
        result = self.outcome_combo.currentData()
        attempt = self.attempt_edit.text().strip()
        evidence = self.evidence_edit.text().strip()
        if not attempt or not evidence:
            self.log("请填写提交记录 attempt_id 和实际看到的证据。")
            return
        self.run_command("feedback", attempt_id=attempt, outcome=result, evidence=evidence)

    def run_command(self, command: str, **kwargs):
        if self.current_busy:
            self.log("已有任务运行中，请等待或停止。")
            return False
        self.was_stopped = False
        if not self.worker.submit(command, **kwargs):
            self.log("设备工作线程忙碌，无法启动第二个操作。")
            return False
        self.current_busy = True
        self.current_command = command
        self.current_arguments = dict(kwargs)
        self._refresh_controls()
        return True

    def _refresh_controls(self):
        busy = self._closing or self.current_busy or self.worker.busy or self.stopping or self.worker.stop_requested
        self.scan_btn.setEnabled(not busy and not self.connected)
        self.auto_connect.setEnabled(not busy and not self.connected)
        self.connect_btn.setEnabled(not busy and not self.connected)
        self.disconnect_btn.setEnabled(self.connected or busy)
        self.stop_btn.setEnabled(
            busy and self.current_command in ("auto_answer", "auto_daily", "auto_ring", "auto_exam", "auto_wuyao")
            and not self.stopping and (self.wuyao_pending or not self.worker.cancelled.is_set()))
        for btn in (self.preview_btn, self.execute_btn, self.auto_btn, self.inspect_btn, self.guard_btn,
                    self.screenshot_btn, self.daily_inspect_btn, self.daily_start_btn, self.ring_start_btn,
                    self.exam_start_btn, self.wuyao_start_btn):
            btn.setEnabled(self.connected and not busy)
        for check in self.daily_checks.values():
            check.setEnabled(not busy)
        self.daily_interval_max.setEnabled(not busy)
        for spin in (self.quiz_pause_min, self.quiz_pause_max, self.quiz_poll_interval):
            spin.setEnabled(not busy)
        self.pause_btn.setEnabled(self.connected)
        self.save_settings_btn.setEnabled(not busy and not self.connected)
        self.random_answer.setEnabled(not busy)
        self.random_percentage.setEnabled(not busy and not self.random_answer.isChecked())
        self.ai_enabled.setEnabled(not busy and not self.random_answer.isChecked())
        self.max_calls.setEnabled(not busy and self.ai_enabled.isChecked() and not self.random_answer.isChecked())
        self.layout_confirmed.setEnabled(not busy)
        for widget in (self.adb_edit, self.addr_edit, self.scope_edit, self.layout_edit):
            widget.setEnabled(not busy and not self.connected)
        self.status.setText("执行中…" if busy else ("已连接" if self.connected else "未连接"))

    def show_answer_details(self):
        self.answer_dialog.show()
        self.answer_dialog.raise_()
        self.answer_dialog.activateWindow()

    def _show_result(self, summary: str, result=None):
        self.answer_summary.setText(" ".join(summary.split()))
        self.answer_summary.setCursorPosition(0)
        if result is not None:
            self.answer_out.setPlainText(json.dumps(result, ensure_ascii=False, indent=2))
            self.result_details_btn.setEnabled(True)

    def _show_answer_result(self, result):
        decision = result.get("decision") or {}
        state = "已提交" if result.get("click_sent") else ("仅预览" if decision.get("can_submit") else "未提交")
        number = (f" {result['question_number']}/{result['question_total']} 题"
                  if "question_number" in result else "")
        origin = {"bank": "题库", "cache": "缓存", "openai": "AI", "random": "随机",
                  "random_unreadable": "识别不完整，随机兜底", "bank_unreadable": "识别不完整，题库匹配"}.get(
                      decision.get("origin"), "未知来源")
        feedback = {"correct": "答对", "wrong": "答错，已识别正确选项"}.get(result.get("outcome"), "反馈未确认")
        summary = f"{state}{number} · {feedback} · {origin}" if result.get("click_sent") else f"{state}{number} · {origin}"
        if decision.get("answer_text"):
            answer = decision["answer_text"]
            if decision.get("origin") == "random_unreadable" and answer == f"*{decision.get('label')}*":
                answer = "选项文字未识别"
            summary += f" · {decision.get('label') or ''} {answer}"
        self._show_result(summary, result)

    def on_event(self, kind: str, payload):
        if kind == "daily_progress":
            self.log(payload["message"])
            return
        if kind == "auto_progress":
            self._show_answer_result(payload)
            attempt = (payload.get("decision") or {}).get("attempt_id")
            if attempt:
                self.attempt_edit.setText(attempt)
            self.log(f"自动答题：已提交第 {payload['question_number']}/{payload['question_total']} 题，反馈状态：{payload.get('outcome', '未确认')}。")
            return
        if kind == "preview":
            self.show_frame(payload["png"])
            return
        if kind == "preview_error":
            self.log(f"预览暂停：{payload}")
            return
        if kind == "stop_requested":
            if self.stopping or self._closing or self.worker.stop_requested:
                self.log("已请求断开或关闭：停止后续输入，最多等待5秒，超时将终止设备进程。")
            else:
                self.log("已请求停止当前任务：本次任务不再提交输入；后续任务仍可正常启动。")
            return
        if kind == "disconnected":
            self.wuyao_pending = False
            self.wuyao_resume = None
            self.current_arguments = {}
            self.connected = False
            self.stopping = False
            self.current_busy = False
            self.current_command = None
            self.last_inspection_valid = False
            self.layout_confirmed.setChecked(False)
            self.log("设备驱动未响应，已终止设备进程并断开；可重新连接。" if payload.get("forced")
                     else "设备进程已退出，连接已断开；可重新连接。" if payload.get("worker_exited")
                     else "模拟器已断开。")
            self._refresh_controls()
            return
        if kind == "worker_stopped":
            self.log("设备工作线程已退出。")
            return
        if kind == "started":
            self.log("自动答题已启动：正在自动识别与校验，无需手动 OCR 或勾选确认。"
                     if payload == "auto_answer" else "开始操作：" + payload)
            return
        if kind == "error":
            command, message = payload
            self.wuyao_resume = None
            if command == "auto_wuyao":
                self.wuyao_schedule.finish(self.wuyao_check_key)
                self.wuyao_check_key = None
            self.current_busy = False
            self.current_command = None
            self.current_arguments = {}
            self.log(f"{command} 已暂停：{message}")
            self._refresh_controls()
            self._start_pending_wuyao()
            return
        if kind != "done":
            return
        command, result = payload
        if self.wuyao_pending and result.get("reason") != "stopped":
            self.wuyao_resume = None
        self.current_busy = False
        self.current_command = None
        self.current_arguments = {}
        if command == "devices":
            selected = self.device_combo.currentData()
            address = selected["address"] if isinstance(selected, dict) else self.addr_edit.text().strip()
            self.device_combo.clear()
            self.device_combo.addItem("手动配置／选择设备", None)
            for index, d in enumerate(result, 1):
                self.device_combo.addItem(f"{d['name']} · {d['address']}", d)
                if d["address"] == address or len(result) == 1:
                    self.device_combo.setCurrentIndex(index)
            self.log(f"扫描完成：检测到 {len(result)} 个 Android 实例。")
            if (self.auto_connect.isChecked() and isinstance(self.device_combo.currentData(), dict)
                    and not self.was_stopped and not self.stopping and not self.worker.stop_requested):
                self.connect_device()
        elif command == "connect":
            self.connected = True
            self.log("已连接 " + result["address"] + "；开始定时只读截图。")
        elif command == "capture":
            self.show_frame(result["png"])
            self.log(f"截图已保存：{result.get('saved')}；区域框图：{result.get('overlay', '未生成')}")
        elif command == "inspect":
            self.show_frame(result["png"])
            self.last_inspection_valid = bool(result.get("valid"))
            self.layout_confirmed.setChecked(False)
            data = {k: v for k, v in result.items() if k != "png"}
            self.ocr_out.setPlainText(json.dumps(data, ensure_ascii=False, indent=2))
            self.log("OCR 识别有效；请核对题目和区域框图后自行确认布局。" if result.get("valid")
                     else "OCR 未通过严格校验：" + result.get("error", "未知原因"))
        elif command == "guard":
            self.last_inspection_valid = True
            self.layout_confirmed.setChecked(False)
            self.log("题号、题干和选项校验通过；核对布局后勾选确认即可提交。")
        elif command == "answer":
            self._show_answer_result(result)
            decision = result.get("decision") or {}
            if result.get("click_sent") and decision.get("attempt_id"):
                self.attempt_edit.setText(decision["attempt_id"])
                self.log("已点击一次；" + ("识别到正确选项，已处理题库记录。" if result.get("outcome") in ("correct", "wrong")
                                           else "未确认正确选项，可在题库页按实际反馈补录。"))
                self.tabs.setCurrentIndex(0)
            else:
                self.log("本题仅完成查询／预览，未点击游戏。")
        elif command == "auto_answer":
            state = "本轮最后一题已提交" if result["reason"] == "completed" else "已停止"
            self._show_result(f"自动答题{state} · 共提交 {result['submitted']} 题")
            self.log(f"自动答题{state}；本次共提交 {result['submitted']} 题，正确标记的学习结果见逐题回执。")
        elif command == "inspect_daily":
            self.show_frame(result["png"])
            summary = "日常列表识别通过；请核对任务次数与按钮。" if result["valid"] else "日常识别暂停：" + result["error"]
            self._show_result(summary, {k: v for k, v in result.items() if k != "png"})
            self.log(summary)
            self.log("日常诊断目录：" + result["diagnostics"])
        elif command == "auto_daily":
            states = {"completed": "所选日常均已核对完成", "stopped": "当前日常任务已停止",
                      "needs_attention": "竞技场缺少可用金扫帚，仍有未完成项"}
            self._show_result(states[result["reason"]], result)
            self.log(states[result["reason"]])
        elif command == "auto_ring":
            summary = "当前200环已停止。" if result["reason"] == "stopped" else result["message"]
            self._show_result(summary, result)
            self.log(summary)
        elif command == "auto_exam":
            summary = "当前科举乡试已停止。" if result["reason"] == "stopped" else result["message"]
            self._show_result(summary, result)
            self.log(summary)
        elif command == "auto_wuyao":
            if result["reason"] != "not_available":
                self.wuyao_schedule.finish(self.wuyao_check_key)
            self.wuyao_check_key = None
            self._show_result(result["message"], result)
            self.log(result["message"])
            if result["reason"] in ("completed", "not_available"):
                self._resume_after_wuyao()
            else:
                self.wuyao_resume = None
        elif command == "feedback":
            self.log(f"人工反馈已记录：{result['outcome']}；可刷新题库。")
        self._refresh_controls()
        self._start_pending_wuyao()

    def show_frame(self, content: bytes):
        self.raw_preview = content
        self._rescale_preview()

    def _rescale_preview(self):
        if not self.raw_preview:
            return
        pix = QPixmap()
        if pix.loadFromData(self.raw_preview):
            target = self.preview_label.size() - QSize(8, 8)
            self.preview_label.setPixmap(pix.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                                                   Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "preview_label"):
            self._rescale_preview()

    def open_ai_config(self):
        try:
            if not LOCAL_AI_CONFIG.exists():
                template = (ROOT / "config/ai.example.json").read_text(encoding="utf-8")
                LOCAL_AI_CONFIG.parent.mkdir(parents=True, exist_ok=True)
                with LOCAL_AI_CONFIG.open("x", encoding="utf-8") as handle:
                    handle.write(template)
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOCAL_AI_CONFIG)))
        except (OSError, UnicodeError):
            opened = False
        if not opened:
            self.log("无法打开 AI 配置文件，请手动编辑 config/ai.local.json，并检查文件权限及默认打开程序。")
            return
        self.log("已请求打开 config/ai.local.json；保存后下次启动答题生效。请勿分享包含密钥的文件。")

    def open_diagnostics(self):
        folder = ROOT / "data/maa/inspection"
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def open_guide(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT / "docs/EMULATOR.md")))

    def log(self, message):
        stamp = datetime.now().strftime("%H:%M:%S")
        if hasattr(self, "logs"):
            self.logs.appendPlainText(f"[{stamp}] {message}")

    def closeEvent(self, event):
        if not self._closing:
            self.wuyao_pending = False
            self.wuyao_resume = None
            self._closing = True
            self.stopping = True
            self.was_stopped = True
            self.worker.shutdown()
            self._bank_reader.shutdown(wait=False, cancel_futures=True)
            self._refresh_controls()
            self.log("正在停止并关闭；设备驱动超过5秒未响应将终止设备进程。")
        if self.worker.thread.is_alive():
            QTimer.singleShot(50, self.close)
            event.ignore()
            return
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { font-size: 13px; }
        QMainWindow, QWidget#mainContent { background: #f5f7fb; }
        QLabel#mainTitle { font-size: 23px; font-weight: 750; color: #172554; }
        QLabel#status { background: #eef2ff; padding: 7px 14px; border-radius: 8px; color: #3730a3; }
        QGroupBox { border: 1px solid #dbe2ee; border-radius: 10px; margin-top: 14px;
                    background: #ffffff; padding: 11px 7px 7px; font-weight: 600; }
        QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; }
        QPushButton { padding: 7px 10px; background: #e9eefb; border: 1px solid #d1d9ed;
                      border-radius: 6px; color: #172554; }
        QPushButton:hover { background: #dce6ff; }
        QPushButton:disabled { color: #9aa6b8; background: #f1f3f8; }
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { padding: 6px; border: 1px solid #cad4e5; border-radius: 6px; }
        QPlainTextEdit, QTableWidget { background: #fbfcff; border: 1px solid #dbe2ee;
                                     border-radius: 7px; font-weight: 400; }
        QLabel#preview { background: #141c31; color: #c6d4f3; border-radius: 8px; }
        QPlainTextEdit#logs { font-family: Consolas, 'Microsoft YaHei UI', monospace; }
        QTabWidget::pane { border: 1px solid #dbe2ee; border-radius: 8px; }
        QTabBar::tab { padding: 9px 15px; margin-right: 2px; }
        QTabBar::tab:selected { background: #e6edff; border-radius: 6px; }
    """)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
