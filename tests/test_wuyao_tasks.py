"""Real cropped art/OCR plus deterministic offline arena and clock replay."""
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from daily_tasks import DailyStopped, DailyTimeout, DailyView
from gui_backend import DeviceBackend
from local_vision import VisionOptions
from pet_battle import template as battle_template
from quiz_core import QuizError
from quiz_vision import TextBlock
from wuyao_tasks import (ACTIVE_BUTTON, AUTO_BUTTON, NAME, RESULT_TARGET, SKILL_BUTTON, SKILL_CHOICE,
                         VICTORY_TITLE, WuyaoRunner, WuyaoSchedule, auto_active, auto_target, lobby_visible,
                         match_target, matching_visible, npc_target, remaining, require_tracker,
                         result_target, result_visible, skill_target, template, tracker_target, window_key)
from test_daily_tasks import Clock

FIXTURE = json.loads((Path(__file__).parent / "fixtures/wuyao_ocr.json").read_text(encoding="utf-8"))


def view(scene, count=3, scale=1):
    source = "auto" if scene == "skill_missing" else scene
    blocks = [TextBlock(b["text"].replace("剩余3次", f"剩余{count}次"), b["score"],
                        tuple(v * scale for v in b["box"])) for b in FIXTURE.get(source, [])]
    frame = np.zeros((470 * scale, 834 * scale, 3), dtype=np.uint8)
    if scene == "world":
        frame[83 * scale:86 * scale, 688 * scale:743 * scale] = (200, 220, 235)
    crops = {"combat": (("auto", AUTO_BUTTON),),
             "auto": (("active", ACTIVE_BUTTON), ("skill", SKILL_BUTTON)),
             "skill": (("active", ACTIVE_BUTTON), ("skill_choice", SKILL_CHOICE)),
             "skill_missing": (("active", ACTIVE_BUTTON),),
             "result": (("victory", VICTORY_TITLE),)}
    for name, (x, y, w, h) in crops.get(scene, ()):
        art = battle_template("auto") if name == "auto" else template(name)
        frame[y * scale:(y + h) * scale, x * scale:(x + w) * scale] = np.repeat(np.repeat(art, scale, 0), scale, 1)
    return DailyView(frame, blocks)


class Session:
    def __init__(self, clock, *, count=3, skill=True, result=True, return_world=False, scale=1):
        self.clock, self.count, self.scale = clock, count, scale
        self.scene = "world"
        self.skill, self.result, self.return_world = skill, result, return_world
        self.ready_at = 0
        self.execute = True
        self.clicks, self.captures = [], []

    def current_view(self):
        if self.scene == "matching" and self.clock.now >= self.ready_at:
            self.scene = "combat"
        if self.scene in ("auto", "skill", "skill_missing") and self.clock.now >= self.ready_at:
            self.scene = "result" if self.result else "lobby"
            if not self.result:
                self.count -= 1
        return view(self.scene, self.count, self.scale)

    def capture(self):
        self.captures.append((self.scene, self.clock.now))
        return self.current_view().frame

    def ocr(self, frame, roi):
        current = self.current_view()
        return [replace(b, box=tuple(v * self.scale for v in b.box)) for b in current.blocks]

    def click(self, x, y):
        if not self.execute:
            raise AssertionError("Input disabled")
        scene = self.scene
        if scene == "world":
            box, target = (684, 108, 61, 17), "npc"
        elif scene == "npc":
            box, target = (618, 293, 93, 19), "lobby"
        elif scene == "lobby":
            if self.count <= 0:
                raise AssertionError("Fourth match attempted")
            box, target = (576, 362, 92, 18), "matching"
            self.ready_at = self.clock.now + 61
        elif scene == "combat":
            box, target = AUTO_BUTTON, "auto" if self.skill else "skill_missing"
            self.ready_at = self.clock.now + 65
        elif scene == "auto":
            box, target = SKILL_BUTTON, "skill"
        elif scene == "skill":
            box, target = SKILL_CHOICE, "skill_missing"
        elif scene == "result":
            box, target = RESULT_TARGET, "world" if self.return_world else "lobby"
            self.count -= 1
        else:
            raise AssertionError(f"Unexpected click in {scene}")
        bx, by, w, h = (v * self.scale for v in box)
        if not bx < x < bx + w or not by < y < by + h:
            raise AssertionError(f"Point outside {box}: {(x, y)}")
        self.clicks.append((scene, self.clock.now, x, y))
        self.scene = target


class ScheduleTests(unittest.TestCase):
    def test_open_windows_delay_end_boundaries_and_date_rollover(self):
        schedule = WuyaoSchedule()
        for stamp, active, due in (("12:19:59", False, False), ("12:20:00", True, False),
                                   ("12:21:59", True, False), ("12:22:00", True, True),
                                   ("12:59:59", True, True), ("13:00:00", False, False),
                                   ("17:59:59", False, False), ("18:00:00", True, False),
                                   ("18:01:59", True, False), ("18:02:00", True, True),
                                   ("18:59:59", True, True), ("19:00:00", False, False)):
            now = datetime.fromisoformat("2026-12-02T" + stamp)
            with self.subTest(stamp=stamp):
                self.assertEqual(window_key(now) is not None, active)
                self.assertEqual(schedule.due(now), due)

    def test_two_checks_one_minute_apart_and_each_window_is_independent(self):
        schedule = WuyaoSchedule()
        now = datetime(2026, 12, 2, 12, 22)
        schedule.record(now)
        self.assertFalse(schedule.due(now + timedelta(seconds=59)))
        self.assertTrue(schedule.due(now + timedelta(seconds=60)))
        schedule.record(now + timedelta(seconds=60))
        self.assertFalse(schedule.due(now + timedelta(minutes=20)))
        self.assertTrue(schedule.due(now.replace(hour=18, minute=2)))
        self.assertTrue(schedule.due(now + timedelta(days=1)))

    def test_success_or_manual_run_consumes_window_without_mutating_old_state(self):
        schedule = WuyaoSchedule()
        now = datetime(2026, 12, 2, 18, 2)
        key = schedule.record(now)
        previous = schedule.checks
        schedule.finish(key)
        self.assertEqual(previous[key][0], 1)
        self.assertFalse(schedule.due(now + timedelta(minutes=10)))
        schedule = WuyaoSchedule()
        schedule.record(now, finished=True)
        self.assertFalse(schedule.due(now + timedelta(minutes=10)))


class WuyaoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.clock = Clock()
        self.session = Session(self.clock)
        self.runner = self.make_runner(self.session)
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)

    def make_runner(self, session, should_stop=lambda: False, mode="roi"):
        return WuyaoRunner(session, self.folder, should_stop, vision_options=VisionOptions(mode=mode))

    def test_auto_button_uses_latest_game_only_calibration(self):
        original = Image.new("RGB", (1600, 900))
        with Image.open(Path(__file__).parent / "fixtures/pet_battle_auto_1600.png") as image:
            original.paste(image, (1461, 764))
        for width, height in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            with self.subTest(size=(width, height)):
                frame = np.asarray(original.resize((width, height), Image.Resampling.BILINEAR))[:, :, ::-1].copy()
                blocks = [TextBlock(b["text"], b["score"], tuple(value * factor for value, factor in
                          zip(b["box"], (width / 834, height / 470, width / 834, height / 470))))
                          for b in FIXTURE["combat"]]
                current = DailyView(frame, blocks)
                self.assertEqual(auto_target(current)[2:], (31, 31))
                session = Mock()
                runner = self.make_runner(session)
                with patch.object(runner, "read", side_effect=lambda: DailyView(frame, blocks)):
                    runner.tap_target(current, auto_target)
                px, py = session.click.call_args.args
                self.assertTrue(783 * width / 834 < px < 814 * width / 834)
                self.assertTrue(417 * height / 470 < py < 448 * height / 470)

    def test_auto_refresh_to_active_state_never_toggles_back(self):
        session = Mock()
        runner = self.make_runner(session)
        with patch.object(runner, "read", return_value=view("auto")):
            with self.assertRaises(QuizError):
                runner.tap_target(view("combat"), auto_target)
        session.click.assert_not_called()

    def test_real_ocr_and_cropped_art_at_two_scales(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertEqual(tracker_target(view("world", scale=scale)), (684, 108, 61, 17))
                self.assertEqual(npc_target(view("npc", scale=scale)), (618, 293, 93, 19))
                self.assertTrue(lobby_visible(view("lobby", scale=scale)))
                self.assertEqual(remaining(view("lobby", scale=scale)), 3)
                self.assertTrue(matching_visible(view("matching", scale=scale)))
                self.assertEqual(auto_target(view("combat", scale=scale)), AUTO_BUTTON)
                self.assertTrue(auto_active(view("auto", scale=scale)))
                self.assertEqual(skill_target(view("auto", scale=scale)), SKILL_BUTTON)
                self.assertEqual(skill_target(view("skill", scale=scale), choice=True), SKILL_CHOICE)
                self.assertTrue(result_visible(view("result", scale=scale)))

    def test_native_1600_tracker_title_is_not_reported_missing(self):
        # Native ROI OCR from the supplied 18:12 screenshot, in reference coordinates.
        title = TextBlock("争锋武曜台", .993436, (683.88, 110.71111111111111, 60.98625, 14.1))
        current = view("world")
        replay = DailyView(current.frame, [*[b for b in current.blocks if b.text != NAME], title])
        self.assertEqual(tracker_target(replay), title.box)

    def test_complete_tracker_name_variants_still_require_a_unique_high_confidence_title(self):
        current = view("world")
        background = [b for b in current.blocks if b.text != NAME]
        for text in ("争锋武曜", "争锋武曜台比赛中心", "前往真武道童处的武曜台", "武曜台", "比斗升阶奖励：单人"):
            with self.subTest(text=text):
                replay = DailyView(current.frame, [*background, TextBlock(text, .99, (684, 108, 140, 17))])
                self.assertIsNone(tracker_target(replay))
        low_confidence = DailyView(current.frame, [*background, TextBlock("争锋武曜台", .79, (684, 108, 61, 17))])
        self.assertIsNone(tracker_target(low_confidence))
        duplicate = DailyView(current.frame, [*current.blocks, TextBlock("争锋武曜台", .99, (684, 150, 61, 17))])
        with self.assertRaisesRegex(QuizError, "不唯一"):
            tracker_target(duplicate)

    def test_name_variant_recheck_relocates_new_target_and_never_uses_similar_text(self):
        old = view("world")
        for title in ("争锋武曜台", "争锋武曜台比赛中心"):
            blocks = [replace(b, text=title, box=(705, 110, 60, 17)) if b.text == NAME else b for b in old.blocks]
            fresh = DailyView(old.frame, blocks)
            session = Mock()
            runner = self.make_runner(session)
            with self.subTest(title=title), patch.object(runner, "read", return_value=fresh):
                if title == "争锋武曜台":
                    runner.tap_target(old, require_tracker)
                    x, y = session.click.call_args.args
                    self.assertTrue(705 < x < 765 and 110 < y < 127)
                else:
                    with self.assertRaises(QuizError):
                        runner.tap_target(old, require_tracker)
                    session.click.assert_not_called()

    def test_native_tracker_name_variant_completes_existing_three_round_flow(self):
        session = Session(self.clock, skill=False, result=False)
        original = session.current_view
        def current_view():
            current = original()
            blocks = [replace(b, text="争锋武曜台") if b.text == NAME else b for b in current.blocks]
            return DailyView(current.frame, blocks)
        with patch.object(session, "current_view", side_effect=current_view):
            result = self.make_runner(session).run()
        self.assertEqual(result["completed"], 3)
        self.assertEqual(sum(c[0] == "world" for c in session.clicks), 1)
        self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), 3)

    def test_not_available_saves_current_frame_and_ocr_instead_of_leaving_old_error(self):
        current = view("world")
        blocks = [b for b in current.blocks if b.text != NAME]
        session = Mock(capture=lambda: current.frame.copy(), ocr=lambda *_: blocks)
        runner = self.make_runner(session)
        result = runner.run()
        self.assertEqual(result["reason"], "not_available")
        report = json.loads((runner.folder / "ocr.json").read_text(encoding="utf-8"))
        self.assertEqual(report["error"], result["message"])
        self.assertTrue(report["blocks"])
        with Image.open(runner.folder / "screen.png") as image:
            self.assertTrue(np.array_equal(np.asarray(image)[:, :, ::-1], current.frame))
        session.click.assert_not_called()

    def test_three_rounds_and_exact_poll_intervals_with_optional_skill(self):
        for scale, mode in ((1, "roi"), (2, "full")):
            with self.subTest(scale=scale, mode=mode):
                session = Session(self.clock, scale=scale)
                result = self.make_runner(session, mode=mode).run()
                self.assertEqual(result["reason"], "completed")
                self.assertEqual(result["completed"], 3)
                self.assertEqual(session.count, 0)
                for stage in ("lobby", "combat", "auto", "skill", "result"):
                    self.assertEqual(sum(c[0] == stage for c in session.clicks), 3)
                for stage, interval in (("matching", 5), ("skill_missing", 10)):
                    captures = [t for scene, t in session.captures if scene == stage]
                    diffs = [b - a for a, b in zip(captures, captures[1:])]
                    self.assertTrue(any(abs(d - interval) < .01 for d in diffs), (stage, diffs))

    def test_transition_checks_wait_without_changing_matching_or_battle_polls(self):
        session = Session(self.clock, count=1, result=False)
        runner = self.make_runner(session)
        self.assertEqual(runner.run()["completed"], 1)
        for scene, clicked, *_ in session.clicks:
            captured = next(t for _, t in session.captures if t > clicked)
            self.assertAlmostEqual(captured - clicked, 1, delta=.01, msg=scene)
        first_combat = next(i for i, (scene, _) in enumerate(session.captures) if scene == "combat")
        self.assertAlmostEqual(session.captures[first_combat][1] - session.captures[first_combat - 1][1], 5, delta=.01)
        for scene, interval in (("matching", 5), ("skill_missing", 10)):
            captures = [t for current, t in session.captures if current == scene]
            self.assertTrue(any(abs(b - a - interval) < .01 for a, b in zip(captures, captures[1:])))

    def test_stop_in_transition_wait_prevents_followup_capture_or_input(self):
        for seconds, scene in ((1, "npc"), (1, "matching"), (5, "combat")):
            with self.subTest(seconds=seconds):
                session = Session(self.clock, count=1, result=False)
                runner = self.make_runner(session)
                sleep = runner.sleep
                stopped_after = []
                def pause(delay):
                    if delay == seconds and session.scene == scene:
                        stopped_after.append((len(session.captures), len(session.clicks)))
                        deadline = self.clock.now + .2
                        runner.should_stop = lambda: self.clock.now >= deadline
                    sleep(delay)
                with patch.object(runner, "sleep", side_effect=pause):
                    self.assertEqual(runner.run()["reason"], "stopped")
                self.assertEqual(stopped_after, [(len(session.captures), len(session.clicks))])
                self.assertFalse(any(c[0] == "combat" for c in session.clicks))

    def test_result_close_waits_one_second_before_first_return_check(self):
        reward, active = view("unknown"), view("auto")
        checks = []
        def until(*args):
            checks.append(self.clock.now)
            return active if len(checks) == 1 else view("lobby", count=0)
        with patch.object(self.runner, "tap_target"), \
                patch.object(self.runner, "wait", side_effect=(view("combat"), reward)), \
                patch.object(self.runner, "wait_battle_controls", return_value=active), \
                patch.object(self.runner, "try_skill"), \
                patch.object(self.runner, "until", side_effect=until), \
                patch("wuyao_tasks.result_visible", side_effect=lambda v: v is reward):
            self.runner.play_round(view("lobby", count=1), 1)
        for actual, expected in zip(checks, (1, 2), strict=True):
            self.assertAlmostEqual(actual, expected, delta=.002)

    def test_background_tracker_on_npc_battle_or_result_never_authorizes_entry(self):
        for scene in ("npc", "combat", "auto", "result", "lobby", "matching"):
            current = view(scene)
            current.blocks = [*current.blocks, *view("world").blocks]
            with self.subTest(scene=scene), self.assertRaises(QuizError):
                tracker_target(current)

    def test_unknown_quota_auto_state_and_result_do_not_authorize_input(self):
        current = view("lobby")
        current.blocks = [b for b in current.blocks if not b.text.startswith("剩余")]
        with self.assertRaises(QuizError):
            match_target(current, 3)
        with self.assertRaises(QuizError):
            auto_target(view("auto"))
        self.assertFalse(result_visible(view("combat")))
        self.assertFalse(result_visible(view("unknown")))
        current = view("result")
        current.blocks = [b for b in current.blocks if b.text != "获得奖励"]
        self.assertFalse(result_visible(current))

    def test_auto_click_not_effective_pauses_without_retoggling(self):
        session = Session(self.clock, skill=False)
        original = session.click
        def click(x, y):
            scene = session.scene
            original(x, y)
            if scene == "combat":
                session.scene = "combat"
        session.click = click
        with self.assertRaisesRegex(QuizError, "未确认自动战斗已开启"):
            self.make_runner(session).run()
        self.assertEqual(sum(c[0] == "combat" for c in session.clicks), 1)
        self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), 1)

    def test_missing_skill_or_direct_lobby_return_does_not_abort_three_rounds(self):
        for result, return_world in ((True, False), (False, False), (True, True)):
            with self.subTest(result=result, return_world=return_world):
                session = Session(self.clock, skill=False, result=result, return_world=return_world)
                self.assertEqual(self.make_runner(session).run()["completed"], 3)
                self.assertEqual(sum(c[0] == "combat" for c in session.clicks), 3)
                self.assertFalse(any(c[0] in ("auto", "skill") for c in session.clicks))

    def test_existing_count_limits_remaining_rounds(self):
        for count in (0, 1, 2):
            session = Session(self.clock, count=count, skill=False)
            self.assertEqual(self.make_runner(session).run()["completed"], count)
            self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), count)

    def test_absent_tracker_is_read_only_and_other_task_or_wrong_title_cannot_click(self):
        session = Mock(capture=lambda: view("world").frame,
                       ocr=lambda *_: [b for b in view("world").blocks if b.text != NAME])
        self.assertEqual(self.make_runner(session).run()["reason"], "not_available")
        session.click.assert_not_called()
        for text in ("比斗升阶奖励", "争锋武耀", "争锋武耀台比赛中心"):
            current = view("world")
            current.blocks = [replace(b, text=text) if b.text == NAME else b for b in current.blocks]
            self.assertIsNone(tracker_target(current))
        current = view("world")
        current.blocks = [*current.blocks, TextBlock("帮派教训武官（1/10）", .99, (683, 315, 145, 18))]
        with self.assertRaises(QuizError):
            tracker_target(current)

    def test_refresh_relocates_tracker_and_random_pauses_points_are_in_bounds(self):
        old = view("world")
        fresh = view("world")
        fresh.blocks = [replace(b, box=(705, 110, 60, 17)) if b.text == NAME else b for b in fresh.blocks]
        points, delays = [], []
        runner = self.make_runner(Mock(click=lambda *p: points.append(p)))
        with patch.object(runner, "read", side_effect=lambda: view_with_fresh()), \
                patch.object(runner, "sleep", side_effect=delays.append):
            def view_with_fresh():
                return DailyView(fresh.frame, fresh.blocks)
            for _ in range(20):
                runner.tap_target(DailyView(old.frame, old.blocks), require_tracker)
        self.assertTrue(all(.3 <= delay <= 1 for delay in delays))
        self.assertGreater(len(set(delays)), 1)
        self.assertGreater(len(set(points)), 1)
        self.assertTrue(all(705 < x < 765 and 110 < y < 127 for x, y in points))

    def test_stop_stale_or_changed_page_prevents_each_input(self):
        cases = (("world", require_tracker), ("npc", npc_target),
                 ("lobby", lambda v: match_target(v, 3)), ("combat", auto_target),
                 ("auto", skill_target), ("skill", lambda v: skill_target(v, choice=True)),
                 ("result", result_target))
        for scene, locate in cases:
            for failure in ("stop", "stale", "change", "size"):
                with self.subTest(scene=scene, failure=failure):
                    current = view(scene)
                    session = Mock()
                    runner = self.make_runner(session)
                    if failure == "stale":
                        current.captured_at = self.clock.now - 11
                    def pause(_):
                        if failure == "stop":
                            runner.should_stop = lambda: True
                    with patch.object(runner, "sleep", side_effect=pause), \
                            patch.object(runner, "read", side_effect=lambda: view("world", scale=2) if failure == "size" else view("unknown")):
                        with self.assertRaises((QuizError, DailyStopped)):
                            runner.tap_target(current, locate)
                    session.click.assert_not_called()

    def test_optional_input_error_and_menu_timeout_continue_but_stop_propagates(self):
        for error in (QuizError("native click failed"), DailyTimeout("menu not found")):
            with patch.object(self.runner, "tap_target", side_effect=error), patch.object(self.runner, "emit") as emit:
                self.runner.try_skill(view("auto"))
                self.assertIn("继续主任务", emit.call_args.args[0])
        with patch.object(self.runner, "tap_target", side_effect=DailyStopped()):
            with self.assertRaises(DailyStopped):
                self.runner.try_skill(view("auto"))
        with patch.object(self.runner, "tap_target"), patch.object(self.runner, "until", side_effect=DailyTimeout("no menu")):
            self.runner.try_skill(view("auto"))

    def test_matching_battle_wait_and_auto_confirmation_can_stop_without_more_clicks(self):
        for stop_scene in ("matching", "skill_missing", "combat"):
            session = Session(self.clock, skill=False)
            runner = self.make_runner(session, should_stop=lambda: session.scene == stop_scene)
            self.assertEqual(runner.run()["reason"], "stopped")
            self.assertFalse(any(c[0] == stop_scene for c in session.clicks))
        with patch.object(self.runner, "read", return_value=view("unknown")):
            with self.assertRaises(DailyTimeout):
                self.runner.wait(lobby_visible, "timeout", 11, 10)
        self.assertEqual(self.session.clicks, [])

    def test_wrong_remaining_count_after_battle_does_not_start_next_match(self):
        session = Session(self.clock, skill=False)
        runner = self.make_runner(session)
        original = session.click
        def click(x, y):
            scene = session.scene
            original(x, y)
            if scene == "result":
                session.count += 1
        session.click = click
        with self.assertRaisesRegex(QuizError, "剩余次数未减少1"):
            runner.run()
        self.assertEqual(sum(c[0] == "lobby" for c in session.clicks), 1)

    def test_backend_input_permission_is_restored_for_success_stop_and_error(self):
        backend = DeviceBackend()
        backend.session = Mock(execute=False)
        backend.cfg = {"runtime_dir": self.folder}
        for outcome in ({"reason": "completed"}, {"reason": "stopped"}, QuizError("failed")):
            with patch("gui_backend.WuyaoRunner") as factory:
                runner = factory.return_value
                if isinstance(outcome, Exception):
                    runner.run.side_effect = outcome
                    with self.assertRaises(QuizError):
                        backend.auto_wuyao(should_stop=lambda: False)
                else:
                    runner.run.return_value = outcome
                    self.assertEqual(backend.auto_wuyao(should_stop=lambda: False), outcome)
                self.assertFalse(backend.session.execute)
                self.assertEqual(runner.folder, self.folder / "wuyao")


if __name__ == "__main__":
    unittest.main()
