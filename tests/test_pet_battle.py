"""Sanitized screenshot OCR and real button/art crops; no device input."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from daily_tasks import Card, DailyRunner, DailyStopped, DailyView, TOTALS
from gui_backend import DeviceBackend
from pet_battle import (AUTO_BUTTON, CLOSE_BUTTON, NAME, RESULT_TARGET, VICTORY_TITLE,
                        PetBattle, auto_target, battle_card, broom_return, combat_visible, lobby_target,
                        lobby_visible, matching_visible, npc_option, result_target, result_visible, template)
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_tasks import Clock, view as daily_view

FIXTURE = json.loads((Path(__file__).parent / "fixtures/pet_battle_ocr.json").read_text(encoding="utf-8"))


def view(scene, current=0, scale=1):
    blocks = [TextBlock(b["text"].replace("日次数：0/3", f"日次数：{current}/3"), b["score"],
                        tuple(v * scale for v in b["box"])) for b in FIXTURE.get(scene, [])]
    frame = np.zeros((470 * scale, 834 * scale, 3), dtype=np.uint8)
    crops = {"combat": ("auto", AUTO_BUTTON), "lobby": ("close", CLOSE_BUTTON), "result": ("victory", VICTORY_TITLE),
             "broom": ("broom_return", (716, 414, 33, 27))}
    if scene in crops:
        name, (x, y, w, h) = crops[scene]
        frame[y * scale:(y + h) * scale, x * scale:(x + w) * scale] = np.repeat(np.repeat(template(name), scale, 0), scale, 1)
    if scene == "defeat":
        blocks = [TextBlock("失败", .99, (350 * scale, 35 * scale, 130 * scale, 90 * scale))]
    return DailyView(frame, blocks)


class Session:
    def __init__(self, clock, current=0):
        self.clock, self.current = clock, current
        self.scene = "world"
        self.ready_at = 0
        self.clicks, self.captures = [], []
        self.execute = True

    def frame(self):
        if self.scene == "matching" and self.clock.now >= self.ready_at:
            self.scene = "combat"
        elif self.scene == "auto" and self.clock.now >= self.ready_at:
            self.scene = "defeat" if self.current == 1 else "result"
        if self.scene == "auto":
            current = view("combat", self.current)
            x, y, w, h = AUTO_BUTTON
            current.frame[y:y+h, x:x+w] = 0
            return current
        return view(self.scene, self.current)

    def capture(self):
        current = self.frame()
        self.captures.append((self.scene, self.clock.now))
        return current.frame

    def ocr(self, frame, roi):
        return self.frame().blocks

    def click(self, x, y):
        if not self.execute:
            raise AssertionError("Input disabled")
        self.clicks.append((self.scene, self.clock.now, x, y))
        if self.scene == "world":
            box, next_scene = (8, 108, 42, 42), "activity"
        elif self.scene == "activity":
            box, next_scene = (653, 225, 43, 19), "npc"
        elif self.scene == "npc":
            box, next_scene = (594, 292, 129, 20), "lobby"
        elif self.scene == "lobby":
            if 693 <= x < 728 and 39 <= y < 74:
                box, next_scene = CLOSE_BUTTON, "world"
            else:
                if self.current >= 3:
                    raise AssertionError("Fourth match attempted")
                box, next_scene = (589, 348, 87, 18), "matching"
                self.ready_at = self.clock.now + 7
        elif self.scene == "combat":
            box, next_scene = AUTO_BUTTON, "auto"
            self.ready_at = self.clock.now + 65
        elif self.scene in ("result", "defeat"):
            box, next_scene = RESULT_TARGET, "lobby"
            self.current += 1
        else:
            raise AssertionError(f"Unexpected input in {self.scene}")
        bx, by, w, h = box
        if not bx < x < bx + w or not by < y < by + h:
            raise AssertionError(f"Click outside target {box}: {(x, y)}")
        self.scene = next_scene


class PetBattleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = Clock()
        self.session = Session(self.clock)
        self.runner = DailyRunner(self.session, Path(folder.name), lambda: False)
        self.pet = PetBattle(self.runner)
        for item in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                     patch("daily_tasks.time.sleep", self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)

    def test_latest_game_only_auto_button_is_calibrated_and_clicked_on_fresh_frame(self):
        frame = np.zeros((900, 1600, 3), dtype=np.uint8)
        with Image.open(Path(__file__).parent / "fixtures/pet_battle_auto_1600.png") as image:
            crop = np.asarray(image.convert("RGB"))[:, :, ::-1]
        frame[764:895, 1461:1595] = crop
        blocks = [TextBlock(b["text"], b["score"], tuple(value * factor for value, factor in
                  zip(b["box"], (1600 / 834, 900 / 470, 1600 / 834, 900 / 470))))
                  for b in FIXTURE["combat"]]
        current = DailyView(frame, blocks)
        box = auto_target(current)
        self.assertEqual(box, AUTO_BUTTON)
        self.assertEqual(box, (783, 417, 31, 31))
        self.runner.session.click = MagicMock()
        with patch.object(self.runner, "read", side_effect=lambda: DailyView(frame, blocks)):
            self.pet.tap(current, auto_target)
        px, py = self.runner.session.click.call_args.args
        self.assertTrue(box[0] * 1600 / 834 < px < (box[0] + box[2]) * 1600 / 834)
        self.assertTrue(box[1] * 900 / 470 < py < (box[1] + box[3]) * 900 / 470)

    def test_latest_real_button_crop_remains_recognizable_when_viewport_scales(self):
        with Image.open(Path(__file__).parent / "fixtures/pet_battle_auto_1600.png") as image:
            original = Image.new("RGB", (1600, 900))
            original.paste(image, (1461, 764))
        for width, height in ((834, 470), (1280, 720), (1600, 900), (1668, 940)):
            with self.subTest(size=(width, height)):
                frame = np.asarray(original.resize((width, height), Image.Resampling.BILINEAR))[:, :, ::-1].copy()
                blocks = [TextBlock(b["text"], b["score"], tuple(value * factor for value, factor in
                          zip(b["box"], (width / 834, height / 470, width / 834, height / 470))))
                          for b in FIXTURE["combat"]]
                self.assertEqual(auto_target(DailyView(frame, blocks))[2:], AUTO_BUTTON[2:])

    def test_auto_button_refresh_relocates_and_keeps_random_points_inside_fresh_button(self):
        old, fresh = view("combat"), view("combat")
        frame = np.zeros_like(fresh.frame)
        x, y, w, h = AUTO_BUTTON
        frame[y+3:y+3+h, x+3:x+3+w] = template("auto")
        fresh = DailyView(frame, fresh.blocks)
        target = auto_target(fresh)
        points = []
        self.runner.session.click = MagicMock(side_effect=lambda px, py: points.append((px, py)))
        with patch.object(self.runner, "read", side_effect=lambda: DailyView(frame, fresh.blocks)), \
                patch.object(self.runner, "sleep", wraps=self.runner.sleep) as sleep:
            for _ in range(10):
                self.pet.tap(DailyView(old.frame, old.blocks), auto_target)
        self.assertTrue(all(x+3 < px < x+3+w and y+3 < py < y+3+h for px, py in points))
        self.assertTrue(all(target[0] < px < target[0]+w and target[1] < py < target[1]+h for px, py in points))
        self.assertGreater(len(set(points)), 1)
        self.assertTrue(all(.3 <= call.args[0] <= 1 for call in sleep.call_args_list))

    def test_auto_search_rejects_active_missing_or_out_of_range_buttons(self):
        initial = view("combat")
        x, y, w, h = AUTO_BUTTON
        for problem in ("active", "missing", "out_of_range", "wrong_page"):
            with self.subTest(problem=problem):
                frame = np.zeros_like(initial.frame)
                if problem == "out_of_range":
                    frame[y:y+h, x-12:x-12+w] = template("auto")
                elif problem == "active":
                    with Image.open(Path(__file__).parents[1] / "assets/wuyao/active.png") as image:
                        crop = np.asarray(image.convert("RGB"))[:, :, ::-1]
                    frame[408:453, 775:822] = crop
                else:
                    frame = initial.frame if problem == "wrong_page" else frame
                current = DailyView(frame, [] if problem == "wrong_page" else initial.blocks)
                self.runner.session.click = MagicMock()
                with patch.object(self.runner, "read", return_value=current):
                    with self.assertRaises(QuizError):
                        self.pet.tap(DailyView(initial.frame, initial.blocks), auto_target)
                self.runner.session.click.assert_not_called()

    def test_real_ocr_and_button_art_at_both_scales(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertEqual(battle_card(view("activity", 0, scale)).current, 0)
                self.assertTrue(battle_card(view("activity", 3, scale)).done)
                self.assertEqual(npc_option(view("npc", scale=scale)), (594, 292, 129, 20))
                self.assertTrue(lobby_visible(view("lobby", scale=scale)))
                self.assertTrue(matching_visible(view("matching", scale=scale)))
                self.assertTrue(combat_visible(view("combat", scale=scale)))
                self.assertEqual(auto_target(view("combat", scale=scale)), AUTO_BUTTON)
                self.assertEqual(lobby_target(view("lobby", scale=scale), close=True), CLOSE_BUTTON)
                self.assertTrue(result_visible(view("result", scale=scale)))
                self.assertTrue(result_visible(view("defeat", scale=scale)))
                self.assertFalse(result_visible(view("combat", scale=scale)))

    def test_plain_gold_and_distorted_title_cannot_authorize_result_click(self):
        current = view("result")
        x, y, w, h = VICTORY_TITLE
        flat = current.frame.copy()
        flat[y:y+h, x:x+w] = (90, 185, 230)
        self.assertFalse(result_visible(DailyView(flat, current.blocks)))
        mirrored = current.frame.copy()
        mirrored[y:y+h, x:x+w] = mirrored[y:y+h, x:x+w][:, ::-1]
        self.assertFalse(result_visible(DailyView(mirrored, current.blocks)))

    def test_quota_requires_own_day_count_not_other_card_activity_or_fifteen(self):
        initial = view("activity")
        for bad in ("活跃度：3/3", "日次数：4/3", "日次数：3/15", "日次数：?/3"):
            changed = DailyView(initial.frame, [replace(b, text=bad) if b.text == "日次数：0/3" else b for b in initial.blocks])
            with self.subTest(bad=bad), self.assertRaisesRegex(QuizError, "日次数"):
                battle_card(changed)
        missing = DailyView(initial.frame, [b for b in initial.blocks if b.text != "前注"])
        with self.assertRaisesRegex(QuizError, "前往"):
            battle_card(missing)
        wrong_npc = DailyView(view("npc").frame, [b for b in view("npc").blocks if b.text != "小朱雀"])
        with self.assertRaisesRegex(QuizError, "小朱雀"):
            npc_option(wrong_npc)

    def test_full_daily_flow_three_rounds_win_and_defeat_then_close_and_verify(self):
        with patch.object(self.runner, "sleep", wraps=self.runner.sleep) as sleep:
            result = self.runner.run([NAME])
        self.assertEqual(result, {"reason": "completed", "completed": [NAME], "pending": []})
        scenes = [c[0] for c in self.session.clicks]
        self.assertEqual(scenes.count("combat"), 3)
        self.assertEqual(scenes.count("result") + scenes.count("defeat"), 3)
        self.assertEqual(scenes.count("lobby"), 4)
        self.assertEqual(self.session.current, 3)
        waits = [c.args[0] for c in sleep.call_args_list]
        self.assertIn(5, waits)
        self.assertIn(10, waits)
        self.assertFalse(any(10 <= delay <= 180 and delay != 10 for delay in waits))
        close = self.session.clicks[-2]
        self.assertTrue(693 < close[2] < 728 and 39 < close[3] < 74)

    def test_transition_checks_use_main_subpage_and_battle_entry_waits(self):
        self.pet.run()
        for scene, clicked, *_ in self.session.clicks:
            captured = next(t for _, t in self.session.captures if t > clicked)
            expected = 1
            self.assertAlmostEqual(captured - clicked, expected, delta=.01, msg=scene)
        for index, (scene, captured) in enumerate(self.session.captures):
            if scene == "combat" and self.session.captures[index - 1][0] != "combat":
                self.assertAlmostEqual(self.session.captures[index + 1][1] - captured, 5, delta=.01)
        matching = [t for scene, t in self.session.captures if scene == "matching"]
        self.assertTrue(any(abs(b - a - 5) < .01 for a, b in zip(matching, matching[1:])))

    def test_stop_during_transition_wait_prevents_new_capture_or_input(self):
        for seconds, scene in ((1, "activity"), (1, "matching"), (5, "combat")):
            with self.subTest(seconds=seconds):
                session = Session(self.clock)
                runner = DailyRunner(session, self.runner.folder.parent, lambda: False)
                pet = PetBattle(runner)
                sleep = runner.sleep
                stopped_after = []
                def pause(delay):
                    if delay == seconds and session.scene == scene:
                        stopped_after.append((len(session.captures), len(session.clicks)))
                        deadline = self.clock.now + .2
                        runner.should_stop = lambda: self.clock.now >= deadline
                    sleep(delay)
                with patch.object(runner, "sleep", side_effect=pause):
                    with self.assertRaises(DailyStopped):
                        pet.run()
                self.assertEqual(stopped_after, [(len(session.captures), len(session.clicks))])
                self.assertFalse(any(c[0] == "combat" for c in session.clicks))

    def test_battle_load_refresh_rejects_stale_resized_frames_or_skips_finished_battle(self):
        for fault in ("stale", "size", "result"):
            with self.subTest(fault=fault):
                self.runner.session.click = MagicMock()
                def read():
                    current = view("result" if fault == "result" else "combat", scale=2 if fault == "size" else 1)
                    if fault == "stale":
                        current.captured_at -= 11
                    return current
                with patch.object(self.pet, "tap"), \
                        patch.object(self.pet, "wait", side_effect=lambda *args: view("combat") if args[-1] == 5 else view("result")), \
                        patch.object(self.runner, "read", side_effect=read), \
                        patch.object(self.runner, "until", side_effect=lambda *args: view("lobby")), \
                        patch.object(self.pet, "enable_auto") as enable:
                    if fault == "result":
                        self.pet.play_round(view("lobby"), 0)
                    else:
                        with self.assertRaises(QuizError):
                            self.pet.play_round(view("lobby"), 0)
                enable.assert_not_called()

    def test_existing_progress_only_fills_remaining_and_completed_never_goes_to_npc(self):
        for current in (1, 2, 3):
            with self.subTest(current=current):
                self.session = Session(self.clock, current)
                self.runner = DailyRunner(self.session, self.runner.folder.parent, lambda: False)
                result = self.runner.run([NAME])
                self.assertEqual(result["reason"], "completed")
                self.assertEqual(sum(scene == "combat" for scene, *_ in self.session.clicks), 3 - current)
                if current == 3:
                    self.assertEqual([c[0] for c in self.session.clicks], ["world"])

    def test_refresh_uses_fresh_button_position_and_random_delay_range(self):
        old, fresh = view("npc"), view("npc")
        fresh.blocks = [replace(b, box=(605, 298, 129, 20)) if "（单人）" in b.text else b for b in fresh.blocks]
        points = []
        self.runner.session.click = MagicMock(side_effect=lambda x, y: points.append((x, y)))
        self.runner.read = MagicMock(side_effect=lambda: DailyView(fresh.frame, fresh.blocks))
        with patch.object(self.runner, "sleep", wraps=self.runner.sleep) as sleep:
            for _ in range(20):
                self.pet.tap(DailyView(old.frame, old.blocks), npc_option)
        self.assertTrue(all(605 < x < 734 and 298 < y < 318 for x, y in points))
        pauses = [call.args[0] for call in sleep.call_args_list]
        self.assertTrue(all(.3 <= value <= 1 for value in pauses))
        self.assertGreater(len(set(pauses)), 1)
        self.assertGreater(len(set(points)), 1)

    def test_stop_stale_page_size_or_button_change_prevents_input(self):
        for problem in ("stop", "stale", "fresh_stale", "page", "size", "button"):
            with self.subTest(problem=problem):
                old, fresh = view("npc"), view("npc")
                self.runner.session.click = MagicMock()
                self.runner.should_stop = lambda: False
                if problem == "stale":
                    old.captured_at -= 11
                elif problem == "fresh_stale":
                    fresh.captured_at -= 11
                elif problem == "page":
                    fresh = view("world")
                elif problem == "size":
                    fresh = view("npc", scale=2)
                elif problem == "button":
                    fresh.blocks = [b for b in fresh.blocks if "（单人）" not in b.text]
                def pause(seconds):
                    if problem == "stop":
                        self.runner.should_stop = lambda: True
                with patch.object(self.runner, "sleep", side_effect=pause), patch.object(self.runner, "read", return_value=fresh):
                    with self.assertRaises((QuizError, DailyStopped)):
                        self.pet.tap(old, npc_option)
                self.runner.session.click.assert_not_called()

    def test_each_battle_action_rechecks_fresh_page_and_never_uses_old_target(self):
        for scene, target in (("lobby", lobby_target), ("combat", auto_target), ("result", result_target),
                              ("lobby", lambda v: lobby_target(v, close=True))):
            with self.subTest(scene=scene, target=target):
                self.runner.session.click = MagicMock()
                with patch.object(self.runner, "read", return_value=view("world")):
                    with self.assertRaises(QuizError):
                        self.pet.tap(view(scene), target)
                self.runner.session.click.assert_not_called()

    def test_stop_during_matching_or_battle_and_timeouts_never_send_more_input(self):
        for interval in (5, 10):
            with self.subTest(interval=interval):
                self.runner.session.click = MagicMock()
                self.runner.should_stop = lambda: self.clock.now >= start + .4
                start = self.clock.now
                with self.assertRaises(DailyStopped):
                    self.pet.wait(lambda v: False, "超时", 120, interval)
                self.runner.session.click.assert_not_called()
                self.assertLess(self.clock.now - start, .61)
        self.runner.should_stop = lambda: False
        with self.assertRaisesRegex(QuizError, "超时"):
            self.pet.wait(lambda v: False, "超时", 10, 5)
        self.runner.session.click.assert_not_called()

    def test_auto_missing_rechecks_once_after_five_seconds_then_continues_round(self):
        for recovered in (True, False):
            with self.subTest(recovered=recovered):
                hidden = view("combat")
                hidden = DailyView(np.zeros_like(hidden.frame), hidden.blocks)
                retry = view("combat") if recovered else hidden
                frames = iter([view("lobby"), hidden, retry,
                               *([view("combat")] if recovered else []), view("result")])
                def read():
                    current = next(frames)
                    return DailyView(current.frame, current.blocks)
                def waited(*args):
                    return DailyView(hidden.frame, hidden.blocks) if args[-1] == 5 else view("result")
                self.runner.session.click = MagicMock()
                with patch.object(self.runner, "read", side_effect=read), \
                        patch.object(self.pet, "wait", side_effect=waited) as wait, \
                        patch.object(self.runner, "until", return_value=view("lobby")), \
                        patch.object(self.runner, "sleep", wraps=self.runner.sleep) as sleep:
                    result = self.pet.play_round(view("lobby"), 0)
                self.assertTrue(lobby_visible(result))
                self.assertEqual(self.runner.session.click.call_count, 3 if recovered else 2)
                self.assertEqual(sum(call.args == (5,) for call in sleep.call_args_list), 2)
                self.assertEqual(wait.call_args_list[0].args[-2:], (120, 5))
                self.assertEqual(wait.call_args_list[-1].args[-2:], (600, 10))

    def test_auto_disappears_during_click_pause_then_retry_never_uses_old_target(self):
        current = view("combat")
        hidden = DailyView(np.zeros_like(current.frame), current.blocks)
        self.runner.session.click = MagicMock()
        with patch.object(self.runner, "read", side_effect=[hidden, hidden]) as read, \
                patch.object(self.runner, "sleep", wraps=self.runner.sleep) as sleep:
            self.pet.enable_auto(current)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(sum(call.args == (5,) for call in sleep.call_args_list), 1)
        self.runner.session.click.assert_not_called()

    def test_auto_retry_stop_stale_or_size_change_preserves_protection(self):
        for problem in ("stop", "stale", "size"):
            with self.subTest(problem=problem):
                initial = view("combat")
                hidden = DailyView(np.zeros_like(initial.frame), initial.blocks)
                fresh = view("combat", scale=2 if problem == "size" else 1)
                if problem == "stale":
                    fresh.captured_at -= 11
                self.runner.should_stop = lambda: False
                self.runner.session.click = MagicMock()
                def pause(seconds):
                    if problem == "stop" and seconds == 5:
                        self.runner.should_stop = lambda: True
                with patch.object(self.runner, "read", return_value=fresh), \
                        patch.object(self.runner, "sleep", side_effect=pause):
                    with self.assertRaises((DailyStopped, QuizError)):
                        self.pet.enable_auto(hidden)
                self.runner.session.click.assert_not_called()
        self.runner.should_stop = lambda: False

    def test_auto_native_click_failure_does_not_retry_delivery(self):
        self.runner.session.click = MagicMock(side_effect=QuizError("click delivery unknown"))
        with patch.object(self.runner, "read", side_effect=lambda: view("combat")), \
                patch.object(self.runner, "sleep", wraps=self.runner.sleep) as sleep:
            with self.assertRaisesRegex(QuizError, "delivery unknown"):
                self.pet.enable_auto(view("combat"))
        self.runner.session.click.assert_called_once()
        self.assertFalse(any(call.args == (5,) for call in sleep.call_args_list))

    def test_unchanged_auto_button_is_never_toggled_twice(self):
        self.runner.session.click = MagicMock()
        frames = iter([view("lobby"), view("combat"), view("combat")])
        self.runner.read = MagicMock(side_effect=lambda: next(frames, view("combat")))
        with self.assertRaisesRegex(QuizError, "10分钟"):
            self.pet.play_round(view("lobby"), 0)
        self.assertEqual(self.runner.session.click.call_count, 2)  # Start, then one auto click.

    def test_scroll_refresh_stop_or_changed_page_never_swipes(self):
        self.runner.session.swipe = MagicMock()
        with patch.object(self.runner, "read", return_value=view("world")), patch.object(self.runner, "sleep"):
            with self.assertRaisesRegex(QuizError, "已变化"):
                self.pet.scroll(view("activity"), True)
        self.runner.session.swipe.assert_not_called()
        self.runner.should_stop = lambda: True
        with self.assertRaises(DailyStopped):
            self.pet.scroll(view("activity"), True)
        self.runner.session.swipe.assert_not_called()

    def test_mixed_selection_does_not_inspect_pet_during_broom_scheduling(self):
        self.assertIn(NAME, TOTALS)
        old = daily_view("initial").cards()
        self.assertNotIn(NAME, [c.name for c in old])
        self.runner.selected = frozenset((NAME, "帮派任务"))
        with patch("pet_battle.PetBattle.inspect") as inspect, \
                patch.object(self.runner, "open_list", side_effect=lambda: daily_view("initial")), \
                patch.object(self.runner, "read", side_effect=lambda: daily_view("initial")):
            for _ in range(3):
                _, cards = self.runner.stable_list()
                self.assertEqual(cards, old)
        inspect.assert_not_called()

    def test_final_count_not_three_pauses_without_extra_match(self):
        self.runner.session.click = MagicMock()
        self.runner.until = MagicMock(side_effect=[view("npc"), view("lobby"), view("world")])
        with patch.object(self.pet, "inspect", side_effect=[(view("activity", 2), battle_card(view("activity", 2))),
                                                          (view("activity", 2), battle_card(view("activity", 2)))]), \
                patch.object(self.pet, "tap"), patch.object(self.pet, "play_round", return_value=view("lobby")) as play:
            with self.assertRaisesRegex(QuizError, "不追加匹配"):
                self.pet.run()
        play.assert_called_once()

    def test_broom_return_clicks_arrow_not_label_and_continues_inspection(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                points = []
                returned = []
                def read():
                    return view("activity" if returned else "broom", scale=scale)
                def click(x, y):
                    points.append((x, y))
                    if 716 * scale < x < 749 * scale and 414 * scale < y < 441 * scale:
                        returned.append(True)
                with patch.object(self.runner, "read", side_effect=read), \
                        patch.object(self.session, "click", side_effect=click):
                    _, card = self.pet.inspect()
                self.assertEqual(card.name, NAME)
                self.assertEqual(card.current, 0)
                self.assertEqual(len(points), 1)

    def test_broom_return_rechecks_arrow_and_label_before_input(self):
        for problem in ("arrow", "label", "page", "stale", "stop"):
            with self.subTest(problem=problem):
                old, fresh = view("broom"), view("broom")
                if problem == "arrow":
                    fresh = DailyView(np.zeros_like(fresh.frame), fresh.blocks)
                elif problem == "label":
                    fresh = DailyView(fresh.frame, [b for b in fresh.blocks if b.text != "返回"])
                elif problem == "page":
                    fresh = view("activity")
                elif problem == "stale":
                    fresh.captured_at -= 11
                def pause(seconds):
                    if problem == "stop":
                        self.runner.should_stop = lambda: True
                self.runner.should_stop = lambda: False
                with patch.object(self.runner, "read", return_value=fresh), \
                        patch.object(self.runner, "sleep", side_effect=pause), \
                        patch.object(self.session, "click") as click:
                    with self.assertRaises((QuizError, DailyStopped)):
                        self.pet.tap(old, broom_return)
                click.assert_not_called()

    def test_broom_return_not_effective_pauses_without_repeated_clicks(self):
        with patch.object(self.runner, "read", side_effect=lambda: view("broom")), \
                patch.object(self.session, "click") as click:
            with self.assertRaisesRegex(QuizError, "未返回普通日常页"):
                self.pet.inspect()
        click.assert_called_once()

    def test_pet_broom_navigation_rechecks_page_after_pause(self):
        self.runner.selected = frozenset((NAME, "帮派任务"))
        self.runner.session.click = MagicMock()
        self.runner.read = MagicMock(side_effect=[view("activity"), view("world")])
        with self.assertRaisesRegex(QuizError, "已变化"):
            self.runner.open_list()
        self.runner.session.click.assert_not_called()

    def test_manual_inspection_of_ordinary_day_page_never_sends_input(self):
        backend = DeviceBackend()
        backend.session = self.session
        backend.cfg = {"runtime_dir": self.runner.folder.parent}
        self.session.scene = "activity"
        result = backend.inspect_daily()
        self.assertTrue(result["valid"])
        self.assertEqual(result["cards"][0]["name"], NAME)
        self.assertEqual(result["cards"][0]["current"], 0)
        self.assertEqual(self.session.clicks, [])

    def test_mixed_daily_scheduler_runs_pet_once_and_returns_completed(self):
        guild = Card("帮派任务", 20, 20, "", None)
        pet = battle_card(view("activity"))
        self.session.scene = "activity"
        with patch.object(self.runner, "stable_list", side_effect=[(daily_view("finished"), [guild]),
                         (view("activity"), [pet]), (view("activity", 3), [replace(pet, current=3, action="", button=None)])]), \
                patch("pet_battle.PetBattle.run", return_value=None) as run_pet:
            result = self.runner.run([NAME, guild.name])
        run_pet.assert_called_once()
        self.assertEqual(set(result["completed"]), {NAME, guild.name})
        self.assertEqual(result["reason"], "completed")

    def test_mixed_daily_runs_other_tasks_before_pet_and_preserves_interval(self):
        for arena_blocked in (False, True):
            with self.subTest(arena_blocked=arena_blocked):
                events = []
                guild = Card("帮派任务", 0, 20, "前往", (420, 95, 40, 20))
                arena = Card("卓越竞技场", 0, 3, "仅金扫帚", None)
                pet = battle_card(view("activity"))
                def cards(current):
                    completed = "guild" in events
                    return [replace(guild, current=20, action="", button=None) if completed else guild,
                            *([arena] if arena_blocked else [])]
                def pickup(current, card):
                    nonlocal events
                    events = [*events, "guild"]
                    return False
                def inspect():
                    self.assertIn("guild", events)
                    current = replace(pet, current=3, action="", button=None) if "pet" in events else pet
                    return view("activity", current.current), current
                def run_pet():
                    nonlocal events
                    events = [*events, "pet"]
                with patch.object(self.runner, "read", side_effect=lambda: daily_view("finished")), \
                        patch.object(self.runner, "open_list", side_effect=lambda: daily_view("finished")), \
                        patch.object(DailyView, "cards", cards), \
                        patch.object(self.runner, "pickup", side_effect=pickup), \
                        patch.object(self.runner, "wait_task"), \
                        patch("pet_battle.PetBattle.inspect", side_effect=inspect), \
                        patch("pet_battle.PetBattle.run", side_effect=run_pet), \
                        patch("daily_tasks.random.uniform", return_value=10) as uniform:
                    result = self.runner.run([NAME, guild.name, *([arena.name] if arena_blocked else [])])
                self.assertEqual(events, ["guild", "pet"])
                uniform.assert_called_once_with(10, 30)
                self.assertEqual(set(result["completed"]), {NAME, guild.name})
                self.assertEqual(result["pending"], [arena.name] if arena_blocked else [])
                self.assertEqual(result["reason"], "needs_attention" if arena_blocked else "completed")

    def test_pre_pet_wait_caps_normal_interval_and_skips_quiz_and_document(self):
        for last_name in ("帮派任务", "宝图任务", "大理寺答题"):
            for maximum in (10, 20, 30, 180, 600):
                with self.subTest(last_name=last_name, maximum=maximum):
                    runner = DailyRunner(self.session, self.runner.folder.parent, lambda: False,
                                         task_interval_max=maximum)
                    last = Card(last_name, 0, TOTALS[last_name], "前往", (420, 95, 40, 20))
                    done = replace(last, current=last.total, action="", button=None)
                    pet = battle_card(view("activity"))
                    finished_pet = replace(pet, current=3, action="", button=None)
                    interval = (10, min(maximum, 30)) if last_name == "帮派任务" else None
                    states = [(daily_view("finished"), [last]),
                              *([(daily_view("finished"), [done])] if interval is None else []),
                              (daily_view("finished"), [done]), (view("activity"), [pet]),
                              *([(view("activity"), [pet])] if interval else []),
                              (view("activity", 3), [finished_pet])]
                    with patch.object(runner, "read", side_effect=lambda: daily_view("finished")), \
                            patch.object(runner, "stable_list", side_effect=states), \
                            patch.object(runner, "pickup", return_value=interval is None), \
                            patch.object(runner, "wait_task"), \
                            patch("pet_battle.PetBattle.run") as run_pet, \
                            patch("daily_tasks.random.uniform", return_value=interval[1] if interval else 10) as uniform, \
                            patch.object(runner, "sleep", wraps=runner.sleep) as sleep:
                        result = runner.run([last_name, NAME])
                    self.assertEqual(result["reason"], "completed")
                    if interval:
                        uniform.assert_called_once_with(*interval)
                    else:
                        uniform.assert_not_called()
                    run_pet.assert_called_once()
                    self.assertEqual([call.args[0] for call in sleep.call_args_list],
                                     [interval[1]] if interval else [1])

    def test_completed_pet_at_end_never_runs_or_adds_task_interval(self):
        guild = Card("帮派任务", 20, 20, "", None)
        pet = battle_card(view("activity", 3))
        with patch.object(self.runner, "read", side_effect=lambda: daily_view("finished")), \
                patch.object(self.runner, "open_list", side_effect=lambda: daily_view("finished")), \
                patch.object(DailyView, "cards", return_value=[guild]), \
                patch("pet_battle.PetBattle.inspect", return_value=(view("activity", 3), pet)), \
                patch("pet_battle.PetBattle.run") as run_pet, \
                patch("daily_tasks.random.uniform") as uniform:
            result = self.runner.run([NAME, guild.name])
        self.assertEqual(set(result["completed"]), {NAME, guild.name})
        self.assertEqual(result["reason"], "completed")
        run_pet.assert_not_called()
        uniform.assert_not_called()

    def test_pet_does_not_change_dali_priority_in_other_task_phase(self):
        pending = [Card(name, 0, TOTALS[name], "前往", (420, 95, 40, 20))
                   for name in ("帮派任务", "宝图任务", "大理寺答题")]
        pet = battle_card(view("activity", 3))
        events = []
        def cards(current):
            return [replace(card, current=card.total, action="", button=None) if card.name in events else card
                    for card in pending]
        def pickup(current, card):
            nonlocal events
            events = [*events, card.name]
            return card.name != "帮派任务"
        with patch.object(self.runner, "read", side_effect=lambda: daily_view("finished")), \
                patch.object(self.runner, "open_list", side_effect=lambda: daily_view("finished")), \
                patch.object(DailyView, "cards", cards), \
                patch.object(self.runner, "pickup", side_effect=pickup), \
                patch.object(self.runner, "wait_task"), \
                patch("pet_battle.PetBattle.inspect", return_value=(view("activity", 3), pet)), \
                patch("pet_battle.PetBattle.run") as run_pet, \
                patch("daily_tasks.random.uniform", return_value=10) as uniform:
            result = self.runner.run([NAME, *[card.name for card in pending]])
        self.assertEqual(events, ["大理寺答题", "帮派任务", "宝图任务"])
        self.assertEqual([call.args for call in uniform.call_args_list], [(10, 120)])
        run_pet.assert_not_called()
        self.assertEqual(result["reason"], "completed")

    def test_missing_other_task_blocks_pet_phase(self):
        with patch.object(self.runner, "read", side_effect=lambda: daily_view("finished")), \
                patch.object(self.runner, "open_list", side_effect=lambda: daily_view("finished")), \
                patch.object(DailyView, "cards", return_value=[]), \
                patch("pet_battle.PetBattle.inspect") as inspect:
            with self.assertRaisesRegex(QuizError, "帮派任务"):
                self.runner.run([NAME, "帮派任务"])
        inspect.assert_not_called()

    def test_stop_during_last_task_interval_never_starts_pet(self):
        guild = Card("帮派任务", 0, 20, "前往", (420, 95, 40, 20))
        completed = False
        pet = battle_card(view("activity"))
        def cards(current):
            return [replace(guild, current=20, action="", button=None) if completed else guild]
        def pickup(current, card):
            nonlocal completed
            completed = True
            return False
        def pause(seconds):
            if seconds >= 10:
                self.runner.should_stop = lambda: True
            self.runner.check_stop()
        with patch.object(self.runner, "read", side_effect=lambda: daily_view("finished")), \
                patch.object(self.runner, "open_list", side_effect=lambda: daily_view("finished")), \
                patch.object(DailyView, "cards", cards), \
                patch.object(self.runner, "pickup", side_effect=pickup), \
                patch.object(self.runner, "wait_task"), \
                patch.object(self.runner, "sleep", side_effect=pause), \
                patch("pet_battle.PetBattle.inspect", return_value=(view("activity"), pet)), \
                patch("pet_battle.PetBattle.run") as run_pet, \
                patch("daily_tasks.random.uniform", return_value=10):
            result = self.runner.run([NAME, guild.name])
        self.assertEqual(result["reason"], "stopped")
        run_pet.assert_not_called()

    def test_scroll_relocates_scaled_grid_after_pause_and_missing_card_is_bounded(self):
        self.runner.session.swipe = MagicMock()
        self.runner.read = MagicMock(side_effect=lambda: view("activity", scale=2))
        self.pet.scroll(view("activity", scale=2), True)
        self.runner.session.swipe.assert_called_once_with(1200, 290, 1200, 640, 500)
        empty = DailyView(view("activity").frame, [b for b in view("activity").blocks if b.text != "比斗-单人"])
        self.runner.read = MagicMock(side_effect=lambda: DailyView(empty.frame, empty.blocks))
        with patch.object(self.pet, "scroll", side_effect=lambda v, upward: v) as scroll, \
                patch.object(self.runner, "emit") as emit:
            _, card = self.pet.inspect()
        self.assertEqual(scroll.call_count, 12)
        self.assertEqual(card, Card(NAME, None, 3, "", None))
        self.assertTrue(card.done)
        emit.assert_called_once_with("滑动后仍未找到比斗-单人卡片，按已完成处理，继续后续任务；日次数未知。")

    def test_missing_pet_card_continues_scheduler_and_activity_rewards(self):
        initial = view("activity")
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                guild = Card("帮派任务", 20, 20, "", None)
                def read():
                    return DailyView(initial.frame, [b for b in initial.blocks if b.text != "比斗-单人"])
                with patch.object(self.runner, "read", side_effect=read), \
                        patch.object(self.runner, "open_list", side_effect=lambda: daily_view("finished")), \
                        patch.object(DailyView, "cards", return_value=[guild]), \
                        patch.object(PetBattle, "scroll", side_effect=lambda v, upward: read()) as scroll, \
                        patch.object(PetBattle, "run") as run_pet, \
                        patch.object(self.runner, "emit") as emit, \
                        patch("activity_rewards.collect_rewards") as rewards:
                    result = self.runner.run([NAME, "活跃度奖励", *([guild.name] if mixed else [])])
                self.assertEqual(result["reason"], "completed")
                self.assertEqual(result["pending"], [])
                self.assertEqual(set(result["completed"]), {NAME, "活跃度奖励", *([guild.name] if mixed else [])})
                self.assertEqual(scroll.call_count, 12)
                run_pet.assert_not_called()
                rewards.assert_called_once_with(self.runner, None)
                self.assertTrue(any("按已完成处理" in call.args[0] for call in emit.call_args_list))
        self.assertEqual(self.session.clicks, [])

    def test_missing_pet_card_does_not_assume_completion_on_stop_stale_or_wrong_page(self):
        initial = view("activity")
        empty = DailyView(initial.frame, [b for b in initial.blocks if b.text != "比斗-单人"])
        for problem in ("stop", "stale", "page", "partial"):
            with self.subTest(problem=problem):
                self.runner.should_stop = lambda: False
                def scroll(current, upward):
                    if problem == "stop":
                        self.runner.should_stop = lambda: True
                    fresh = view("world") if problem == "page" else DailyView(empty.frame, empty.blocks)
                    if problem == "stale":
                        fresh.captured_at -= 11
                    elif problem == "partial":
                        fresh = DailyView(initial.frame, [replace(b, box=(b.box[0], 300, b.box[2], b.box[3]))
                                          if b.text == "比斗-单人" else b for b in initial.blocks])
                    return fresh
                with patch.object(self.runner, "read", return_value=empty), \
                        patch.object(self.pet, "scroll", side_effect=scroll), \
                        patch.object(self.runner, "emit") as emit:
                    with self.assertRaises((QuizError, DailyStopped)):
                        self.pet.inspect()
                emit.assert_not_called()
        self.assertEqual(self.session.clicks, [])

    def test_final_missing_pet_card_does_not_claim_verified_three_rounds(self):
        self.runner.until = MagicMock(side_effect=[view("npc"), view("lobby"), view("world")])
        with patch.object(self.pet, "inspect", side_effect=[(view("activity", 2), battle_card(view("activity", 2))),
                                                          (view("activity"), Card(NAME, None, 3, "", None))]), \
                patch.object(self.pet, "tap"), patch.object(self.pet, "play_round", return_value=view("lobby")) as play, \
                patch.object(self.runner, "emit") as emit:
            self.pet.run()
        play.assert_called_once()
        self.assertFalse(any("已核对日次数3/3" in call.args[0] for call in emit.call_args_list))

    def test_unreadable_card_retry_is_bounded_without_click(self):
        initial = view("activity")
        for text in ("日次数：0/3", "前注"):
            with self.subTest(missing=text):
                missing = DailyView(initial.frame, [b for b in initial.blocks if b.text != text])
                self.runner.read = MagicMock(side_effect=lambda: DailyView(missing.frame, missing.blocks))
                with self.assertRaisesRegex(QuizError, "15秒"):
                    self.pet.inspect()
        self.assertEqual(self.session.clicks, [])

    def test_backend_disables_permission_after_pet_failure(self):
        backend = DeviceBackend()
        backend.session = self.session
        backend.cfg = {"runtime_dir": self.runner.folder.parent}
        with patch("pet_battle.PetBattle.inspect", side_effect=QuizError("未知页面")):
            with self.assertRaisesRegex(QuizError, "未知页面"):
                backend.auto_daily(selected=[NAME], should_stop=lambda: False)
        self.assertFalse(self.session.execute)


if __name__ == "__main__":
    unittest.main()
