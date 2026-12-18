"""Priority arena entry uses verified closes and fresh task progress, never parallel input."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyStopped, DailyTimeout, DailyView
from gui_backend import DeviceBackend
from local_vision import VisionOptions
from quiz_core import QuizError
from quiz_vision import TextBlock
from wuyao_tasks import WuyaoRunner, tracker_target
from test_daily_tasks import Clock
from test_daily_mount import view as mount_view
from test_pet_battle import view as pet_view
from test_wuyao_tasks import Session, view
from wuyao_navigation import (ACTIVITY_CLOSE_BUTTON, CLOSE_BUTTON, activity_close,
                              leave_priority, lobby_close, prepare_priority)


FIXTURES = Path(__file__).parent / "fixtures"


def panel(scene, count=0, size=(834, 470)):
    filename = "wuyao_close_830.png" if scene == "lobby" else "wuyao_activity_close_1600.png"
    with Image.open(FIXTURES / filename) as image:
        frame = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR))[:, :, ::-1].copy()
    blocks = (view("lobby", count).blocks if scene == "lobby" else
              [TextBlock("本日经验", .99, (135, 65, 70, 20)), TextBlock("日常", .99, (723, 90, 20, 55))])
    width, height = size
    return DailyView(frame, [TextBlock(b.text, b.score, tuple(v * scale for v, scale in
                            zip(b.box, (width / 834, height / 470) * 2))) for b in blocks])


class PrioritySession(Session):
    def __init__(self, clock, *, count=1, scene="activity"):
        super().__init__(clock, count=count, skill=False)
        self.scene = scene

    def current_view(self):
        current = super().current_view()
        if self.scene in ("activity", "lobby"):
            return panel(self.scene, self.count)
        if self.scene == "world":
            return DailyView(current.frame, [*current.blocks,
                             TextBlock("200环任务链（50/200）", .99, (683, 315, 145, 18))])
        return current

    def click(self, x, y):
        if self.scene == "activity" or (self.scene == "lobby" and y < 100):
            box = ACTIVITY_CLOSE_BUTTON if self.scene == "activity" else CLOSE_BUTTON
            bx, by, width, height = box
            if not bx < x < bx + width or not by < y < by + height:
                raise AssertionError(f"Unsafe close point: {(x, y)}")
            self.clicks.append((self.scene + "_close", self.clock.now, x, y))
            self.scene = "world"
            return
        super().click(x, y)


class WuyaoPreemptTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.clock = Clock()
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)

    def runner(self, session=None, should_stop=lambda: False):
        return WuyaoRunner(session or Mock(), self.folder, should_stop,
                           vision_options=VisionOptions(mode="full"))

    def test_backend_passes_priority_to_runner_and_revokes_input_on_all_exits(self):
        backend = DeviceBackend()
        backend.session = Mock(execute=False)
        backend.cfg = {"runtime_dir": self.folder}
        for outcome in ({"reason": "completed"}, {"reason": "stopped"}, QuizError("blocked")):
            with self.subTest(outcome=outcome), patch("gui_backend.WuyaoRunner") as factory:
                runner = factory.return_value
                if isinstance(outcome, Exception):
                    runner.run.side_effect = outcome
                    with self.assertRaises(QuizError):
                        backend.auto_wuyao(should_stop=lambda: False, preempt=True)
                else:
                    runner.run.return_value = outcome
                    self.assertEqual(backend.auto_wuyao(should_stop=lambda: False, preempt=True), outcome)
                runner.run.assert_called_once_with(preempt=True)
                self.assertFalse(backend.session.execute)

    def test_only_priority_entry_can_switch_away_from_existing_task(self):
        for name in ("帮派教训武官（1/10）", "师门任务（2/20）", "200环任务链（50/200）"):
            current = view("world")
            current = DailyView(current.frame, [*current.blocks, TextBlock(name, .99, (683, 315, 145, 18))])
            with self.subTest(name=name):
                with self.assertRaises(QuizError):
                    tracker_target(current)
                self.assertEqual(tracker_target(current, preempt=True), (684, 108, 61, 17))

    def test_real_close_crops_at_four_resolutions_require_the_corresponding_page(self):
        for size in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            with self.subTest(size=size):
                self.assertEqual(lobby_close(panel("lobby", size=size)), CLOSE_BUTTON)
                self.assertEqual(activity_close(panel("activity", size=size)), ACTIVITY_CLOSE_BUTTON)
                with self.assertRaises(QuizError):
                    lobby_close(panel("activity", size=size))
                with self.assertRaises(QuizError):
                    activity_close(panel("lobby", size=size))

    def test_actual_backend_closes_activity_switches_from_ring_and_leaves_world_after_one_remaining_round(self):
        session = PrioritySession(self.clock)
        backend = DeviceBackend()
        backend.session = session
        backend.cfg = {"runtime_dir": self.folder}
        result = backend.auto_wuyao(should_stop=lambda: False, preempt=True)
        self.assertEqual(result["reason"], "completed")
        self.assertEqual(result["completed"], 1)
        self.assertEqual(session.scene, "world")
        self.assertEqual(sum(c[0] == "activity_close" for c in session.clicks), 1)
        self.assertEqual(sum(c[0] == "lobby_close" for c in session.clicks), 1)
        self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), 1)
        self.assertFalse(session.execute)
        for stage, clicked, *_ in session.clicks:
            if stage.endswith("_close"):
                captured = next(t for _, t in session.captures if t > clicked)
                self.assertAlmostEqual(captured - clicked, 1, delta=.002)

    def test_zero_remaining_closes_lobby_for_priority_but_manual_start_keeps_it_open(self):
        for preempt, final_scene in ((True, "world"), (False, "lobby")):
            with self.subTest(preempt=preempt):
                session = PrioritySession(self.clock, count=0, scene="lobby")
                result = self.runner(session).run(preempt=preempt)
                self.assertEqual(result["completed"], 0)
                self.assertEqual(session.scene, final_scene)
                self.assertEqual(len(session.clicks), int(preempt))

    def test_missing_tracker_returns_not_available_after_safe_cleanup_without_leaving_a_popup(self):
        session = PrioritySession(self.clock)
        original = session.current_view
        def current():
            source = original()
            return DailyView(source.frame, [b for b in source.blocks if b.text != "争锋武耀台"])
        with patch.object(session, "current_view", side_effect=current):
            result = self.runner(session).run(preempt=True)
        self.assertEqual(result["reason"], "not_available")
        self.assertEqual(session.scene, "world")
        self.assertEqual([c[0] for c in session.clicks], ["activity_close"])

    def test_old_combat_waits_without_input_then_checks_fresh_world(self):
        runner = self.runner()
        captures = []
        def read():
            captures.append(self.clock.now)
            return view("combat" if self.clock.now < 10 else "world")
        with patch.object(runner, "read", side_effect=read):
            result = prepare_priority(runner, view("combat"))
        self.assertIsNotNone(tracker_target(result, preempt=True))
        self.assertEqual(len(captures), 3)
        for actual, expected in zip(captures, (0, 5, 10)):
            self.assertAlmostEqual(actual, expected, delta=.002)
        runner.session.click.assert_not_called()

    def test_old_combat_timeout_and_stop_do_not_click_or_capture_after_stop(self):
        runner = self.runner()
        with patch.object(runner, "read", side_effect=lambda: view("combat")):
            with self.assertRaises(DailyTimeout):
                prepare_priority(runner, view("combat"))
        runner.session.click.assert_not_called()
        runner = self.runner(should_stop=lambda: self.clock.now >= 602)
        reads = []
        with patch.object(runner, "read", side_effect=lambda: reads.append(self.clock.now) or view("combat")):
            with self.assertRaises(DailyStopped):
                prepare_priority(runner, view("combat"))
        self.assertTrue(all(t < 602 for t in reads))
        runner.session.click.assert_not_called()

    def test_unknown_or_uncalibrated_ring_popup_never_clicks_background_tracker(self):
        for text, box in (("A", (180, 275, 18, 20)), ("上交物品", (340, 60, 90, 20))):
            background = view("world")
            source = DailyView(background.frame, [*background.blocks, TextBlock(text, .99, box)])
            runner = self.runner()
            with self.subTest(text=text):
                with self.assertRaisesRegex(QuizError, "尚未校准"):
                    prepare_priority(runner, source)
                with self.assertRaises(QuizError):
                    tracker_target(source, preempt=True)
                runner.session.click.assert_not_called()
        runner = self.runner()
        with self.assertRaises(QuizError):
            prepare_priority(runner, view("unknown"))
        runner.session.click.assert_not_called()

    def test_stopped_stale_resized_changed_page_or_missing_x_never_clicks(self):
        for scene, locate in (("activity", activity_close), ("lobby", lobby_close)):
            for failure in ("stop", "old_stale", "fresh_stale", "resized", "page", "missing_x"):
                with self.subTest(scene=scene, failure=failure):
                    runner = self.runner()
                    old = panel(scene)
                    if failure == "old_stale":
                        old.captured_at = self.clock.now - 11
                    def read():
                        current = panel(scene, size=(1668, 940) if failure == "resized" else (834, 470))
                        if failure == "fresh_stale":
                            current.captured_at = self.clock.now - 11
                        if failure == "page":
                            return view("world")
                        if failure == "missing_x":
                            return DailyView(np.zeros_like(current.frame), current.blocks)
                        return current
                    def pause(_):
                        if failure == "stop":
                            runner.should_stop = lambda: True
                    with patch.object(runner, "read", side_effect=read), patch.object(runner, "sleep", side_effect=pause):
                        with self.assertRaises((QuizError, DailyStopped)):
                            runner.tap_target(old, locate)
                    runner.session.click.assert_not_called()

    def test_persistent_close_never_repeats_or_reports_safe_resume(self):
        for scene, locate in (("activity", activity_close), ("lobby", lobby_close)):
            runner = self.runner()
            with self.subTest(scene=scene), patch.object(runner, "read", side_effect=lambda: panel(scene)):
                with self.assertRaises(DailyTimeout):
                    if scene == "lobby":
                        leave_priority(runner, panel(scene))
                    else:
                        prepare_priority(runner, panel(scene))
            self.assertEqual(runner.session.click.call_count, 1)

    def test_stale_or_resized_post_close_frame_never_authorizes_task_resume(self):
        for failure in ("stale", "resized"):
            runner = self.runner()
            returned = view("world", scale=2 if failure == "resized" else 1)
            if failure == "stale":
                returned.captured_at = self.clock.now - 11
            with self.subTest(failure=failure), \
                    patch.object(runner, "read", side_effect=(panel("lobby"), returned)):
                with self.assertRaises(QuizError):
                    leave_priority(runner, panel("lobby"))
            self.assertEqual(runner.session.click.call_count, 1)

    def test_close_pause_and_points_are_random_and_inside_calibrated_interiors(self):
        runner = self.runner()
        pauses, points = [], []
        runner.session.click.side_effect = lambda *p: points.append(p)
        with patch.object(runner, "read", side_effect=lambda: panel("activity")), \
                patch.object(runner, "sleep", side_effect=pauses.append):
            for _ in range(20):
                runner.tap_target(panel("activity"), activity_close)
        self.assertTrue(all(.3 <= delay <= 1 for delay in pauses))
        self.assertGreater(len(set(pauses)), 1)
        self.assertGreater(len(set(points)), 1)
        x, y, width, height = ACTIVITY_CLOSE_BUTTON
        self.assertTrue(all(x < px < x + width and y < py < y + height for px, py in points))

    def test_nested_free_welfare_only_closes_windows_without_refining(self):
        runner = self.runner()
        frames = iter((mount_view("mount"), panel("activity"), view("world")))
        current = mount_view("free")
        def click(*_):
            nonlocal current
            current = next(frames)
        runner.session.click.side_effect = click
        def read():
            return DailyView(current.frame, current.blocks)
        with patch.object(runner, "read", side_effect=read), \
                patch("daily_welfare.DailyWelfare.mount", side_effect=AssertionError("Must only close")):
            result = prepare_priority(runner, current)
        self.assertIsNotNone(tracker_target(result, preempt=True))
        self.assertEqual(runner.session.click.call_count, 3)

    def test_broom_and_pet_result_return_through_verified_close_paths(self):
        for initial, second in ((pet_view("broom"), panel("activity")),
                                (pet_view("result"), pet_view("lobby"))):
            runner = self.runner()
            current = initial
            frames = iter((second, view("world")))
            def click(*_):
                nonlocal current
                current = next(frames)
            runner.session.click.side_effect = click
            with patch.object(runner, "read", side_effect=lambda: DailyView(current.frame, current.blocks)):
                self.assertIsNotNone(tracker_target(prepare_priority(runner, current), preempt=True))
            self.assertEqual(runner.session.click.call_count, 2)

    def test_new_popup_during_tracker_pause_blocks_priority_navigation(self):
        runner = self.runner()
        with patch.object(runner, "read", side_effect=lambda: mount_view("free")):
            with self.assertRaises(QuizError):
                runner.tap_target(view("world"), lambda v: tracker_target(v, preempt=True))
        runner.session.click.assert_not_called()

    def test_stop_during_post_close_wait_prevents_next_capture_or_input(self):
        session = PrioritySession(self.clock, count=0, scene="lobby")
        runner = self.runner(session, lambda: session.scene == "world")
        self.assertEqual(runner.run(preempt=True)["reason"], "stopped")
        closed = session.clicks[-1][1]
        self.assertTrue(all(t <= closed for _, t in session.captures))
        self.assertEqual([c[0] for c in session.clicks], ["lobby_close"])


if __name__ == "__main__":
    unittest.main()
