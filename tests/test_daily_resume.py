"""Known welfare popup resume and safe navigation, with the 11:19:38 local frame."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import daily_welfare as w
from daily_tasks import Card, DailyRunner, DailyStopped, DailyView
from local_vision import VisionOptions
from quiz_core import QuizError
from quiz_vision import TextBlock
from test_daily_mount import view as mount_view
from test_daily_tasks import Clock
from test_daily_welfare import view as welfare_view
from test_pet_battle import NAME as PET_NAME, view as pet_view
from test_welfare_visible import visible_view


FIXTURES = Path(__file__).parent / "fixtures"


def real_mount(size=(834, 470)):
    record = json.loads((FIXTURES / "welfare_resume_mount_ocr.json").read_text(encoding="utf-8"))
    image = Image.new("RGB", tuple(record["source_size"]))
    with Image.open(FIXTURES / record["crop_file"]) as crop:
        image.paste(crop, tuple(record["crop_origin"]))
    width, height = size
    frame = np.asarray(image.resize(size, Image.Resampling.LANCZOS))[:, :, ::-1].copy()
    blocks = [TextBlock(b["text"], b["score"], (b["box"][0] * width / 834, b["box"][1] * height / 470,
                        b["box"][2] * width / 834, b["box"][3] * height / 470)) for b in record["blocks"]]
    return DailyView(frame, blocks)


def home_view():
    return DailyView(np.zeros((470, 834, 3), dtype=np.uint8), [
        TextBlock("经验", .99, (300, 75, 50, 20)), TextBlock("亲密", .99, (410, 75, 50, 20)),
        TextBlock("灵修次数", .99, (460, 352, 70, 20)),
    ])


def parenting_view():
    frame = np.zeros((470, 834, 3), dtype=np.uint8)
    x, y, width, height = w.PARENTING_GIFT
    frame[y:y + height, x:x + width] = w.template("parenting_gift")
    return DailyView(frame, [TextBlock("养育奖励", .99, (145, 100, 80, 20))])


class DailyResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        for timer in (patch("daily_tasks.time.monotonic", self.clock.monotonic),
                      patch("daily_tasks.time.sleep", self.clock.sleep)):
            timer.start()
            self.addCleanup(timer.stop)
        self.current = real_mount()
        self.session = Mock()
        self.runner = DailyRunner(self.session, Path(self.tmp.name), lambda: False,
                                  vision_options=VisionOptions(mode="full"))

        def read():
            source = self.current
            current = DailyView(source.frame, source.blocks)
            self.runner.view = current
            return current

        self.runner.read = Mock(side_effect=read)
        self.runner.save, self.runner.save_metrics = Mock(), Mock()

    def test_real_popup_is_recognized_and_retains_existing_mount_targets(self):
        for size in ((834, 470), (1600, 900), (1668, 940)):
            with self.subTest(size=size):
                current = real_mount(size)
                self.assertEqual(w.welfare_page(current), "mount")
                self.assertEqual(w.last_mount_target(current), w.MOUNT_LAST_NAME)
                self.assertEqual(w.mount_close_target(current), w.CLOSE_BUTTON)

    def test_selected_welfare_resumes_the_current_mount_then_runs_pet_task(self):
        events = []
        pet = Card(PET_NAME, 0, 3, "前往", (420, 200, 40, 20))
        done = Card(PET_NAME, 3, 3, "", None)
        current = pet_view("activity", 0)
        self.runner.stable_list = Mock(side_effect=[(current, [pet]), (current, [done])])

        def mount(**kwargs):
            self.assertTrue(w.mount_visible(kwargs["view"]))
            events.append("mount")
            # No completion check is required after this task; its old button may remain visible.
            self.current = visible_view("坐骑福利")
            return True

        with patch.object(w.DailyWelfare, "mount", side_effect=mount) as resume, \
                patch("pet_battle.PetBattle.run", side_effect=lambda: events.append("pet")):
            result = self.runner.run([w.NAME, PET_NAME])
        self.assertEqual(result["reason"], "completed")
        self.assertEqual(events, ["mount", "pet"])
        resume.assert_called_once()
        self.session.click.assert_not_called()

    def test_each_calibrated_welfare_subpage_uses_its_existing_action_without_reentering(self):
        pages = (("donate", "街坊捐献", welfare_view("overview")),
                 ("donate", "街坊捐献", welfare_view("selection", selected=True)),
                 ("draw", "每日抽卡", welfare_view("draw")),
                 ("mount", "坐骑福利", mount_view("free")),
                 ("mount", "坐骑福利", mount_view("paid")),
                 ("home", "家园灵修", home_view()),
                 ("parenting", "养育奖励", parenting_view()))
        for method, title, initial in pages:
            with self.subTest(method=method, title=title):
                self.current = initial

                def resume(**kwargs):
                    self.assertIsNotNone(kwargs["view"])
                    self.current = visible_view(title)
                    return True

                welfare = w.DailyWelfare(self.runner)
                with patch.object(welfare, method, side_effect=resume) as action:
                    self.assertTrue(welfare.run())
                action.assert_called_once()

    def test_unselected_welfare_only_closes_the_known_popup_then_continues_pet(self):
        self.session.click.side_effect = lambda *args: setattr(self, "current", pet_view("activity", 3))
        with patch.object(w.DailyWelfare, "mount") as mount:
            result = self.runner.run([PET_NAME])
        self.assertEqual(result["reason"], "completed")
        mount.assert_not_called()
        self.session.click.assert_called_once()
        x, y = self.session.click.call_args.args
        bx, by, width, height = w.CLOSE_BUTTON
        self.assertTrue(bx < x < bx + width and by < y < by + height)

    def test_paid_or_free_refinement_page_resumes_without_reopening_or_selecting_mount_again(self):
        for paid in (False, True):
            with self.subTest(paid=paid):
                welfare = w.DailyWelfare(self.runner)
                welfare.inspect = Mock(side_effect=AssertionError("Must not navigate back to the card"))
                welfare.tap = Mock()
                self.runner.until = Mock(side_effect=([mount_view("paid")] if not paid else []) +
                                         [visible_view("坐骑福利")])
                self.assertEqual(welfare.mount(view=mount_view("paid" if paid else "free")), not paid)
                targets = [call.args[1] for call in welfare.tap.call_args_list]
                self.assertEqual(targets.count(w.free_wash_target), int(not paid))
                self.assertEqual(targets[-1], w.wash_close_target)
                self.assertNotIn(w.last_mount_target, targets)
                welfare.inspect.assert_not_called()

    def test_selected_donation_ready_page_only_submits_once_without_reentering(self):
        welfare = w.DailyWelfare(self.runner)
        welfare.inspect = Mock(side_effect=AssertionError("Must not navigate back to the card"))
        welfare.tap = Mock()
        self.runner.until = Mock(return_value=visible_view("街坊捐献", done=("街坊捐献",)))
        self.assertTrue(welfare.donate(view=welfare_view("selection", selected=True)))
        welfare.tap.assert_called_once()
        self.assertIs(welfare.tap.call_args.args[1], w.donate_target)
        welfare.inspect.assert_not_called()

    def test_unselected_free_refinement_closes_both_windows_without_refinement(self):
        self.current = mount_view("free")
        scenes = []

        def click(*point):
            if w.wash_visible(self.current):
                scenes.append("wash-close")
                self.current = mount_view("mount")
            else:
                scenes.append("mount-close")
                self.current = pet_view("activity", 3)

        self.session.click.side_effect = click
        with patch.object(w.DailyWelfare, "mount") as mount:
            self.assertEqual(self.runner.run([PET_NAME])["reason"], "completed")
        self.assertEqual(scenes, ["wash-close", "mount-close"])
        mount.assert_not_called()

    def test_stop_stale_changed_page_size_or_missing_x_never_closes_an_old_target(self):
        for fault in ("stop", "stale", "page", "size", "missing_x"):
            with self.subTest(fault=fault):
                self.current = real_mount()
                self.runner.should_stop = lambda: False
                self.session.click.reset_mock()
                self.session.click.side_effect = None
                original = self.runner.read()
                if fault == "stale":
                    original = DailyView(original.frame, original.blocks, self.clock.now - 11)
                elif fault == "missing_x":
                    original = DailyView(np.zeros_like(original.frame), original.blocks)

                def pause(seconds):
                    if fault == "stop":
                        self.runner.should_stop = lambda: True
                    elif fault == "page":
                        self.current = mount_view("free")
                    elif fault == "size":
                        self.current = real_mount((1668, 940))

                with patch.object(self.runner, "sleep", side_effect=pause), self.assertRaises((QuizError, DailyStopped)):
                    self.runner.dismiss_task_window(original)
                self.session.click.assert_not_called()

    def test_unknown_page_still_pauses_without_input(self):
        self.current = DailyView(np.zeros((470, 834, 3), dtype=np.uint8), [])
        with self.assertRaisesRegex(QuizError, "未确认主界面活动入口"):
            self.runner.run([PET_NAME])
        self.session.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
