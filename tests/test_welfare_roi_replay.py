"""Real welfare target pixels and local Maa OCR, with account/chat regions removed."""
import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from daily_tasks import DailyView
from daily_welfare import (HOME_START_BUTTON, MOUNT_LAST_NAME, PARENTING_CLAIM,
                           home_close_target, home_start_target, home_training, last_mount_target,
                           mount_card, parenting_claim_target, parenting_claimed, parenting_close_target,
                           welfare_page_confirmed)
from quiz_core import QuizError
from quiz_vision import TextBlock

FOLDER = Path(__file__).parent / "fixtures"
OCR = json.loads((FOLDER / "welfare_roi_ocr.json").read_text(encoding="utf-8"))


def view(number, scale=1):
    with Image.open(FOLDER / f"welfare_roi_{number}.png") as image:
        frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    raw = { (b["text"], tuple(b["box"])): b
            for region in OCR[str(number)]["regions"].values() for b in region["blocks"] }
    blocks = [TextBlock(b["text"], b["score"], tuple(v * scale for v in b["box"]))
              for b in [*raw.values(), *OCR[str(number)].get("page_blocks", [])]]
    return DailyView(np.repeat(np.repeat(frame, scale, 0), scale, 1), blocks)


class WelfareRoiReplayTests(unittest.TestCase):
    def test_mount_name_ocr_alias_still_requires_real_icon_and_last_empty_slot(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                current = view(7, scale)
                self.assertEqual(last_mount_target(current), MOUNT_LAST_NAME)
                changed = DailyView(np.zeros_like(current.frame),
                                    [TextBlock(b.text, b.score, tuple(v * scale for v in b.box))
                                     for b in current.blocks])
                with self.assertRaises(QuizError):
                    last_mount_target(changed)

    def test_training_art_recognizes_truncated_ocr_but_never_an_enabled_start(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertTrue(home_training(view(13, scale)))
                self.assertFalse(home_training(view(12, scale)))
                self.assertEqual(home_start_target(view(12, scale)), HOME_START_BUTTON)
                home_close_target(view(13, scale))
                with self.assertRaises(QuizError):
                    home_start_target(view(13, scale))

    def test_real_parenting_claim_and_claimed_states_keep_distinct_targets(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertEqual(parenting_claim_target(view(14, scale)), PARENTING_CLAIM)
                self.assertTrue(parenting_claimed(view(15, scale)))
                parenting_close_target(view(15, scale))
                with self.assertRaises(QuizError):
                    parenting_claim_target(view(15, scale))

    def test_scrolled_completed_mount_uses_real_ocr_title_geometry(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.assertTrue(mount_card(view(10, scale)).done)

    def test_still_in_donation_popup_is_not_automatic_return(self):
        self.assertFalse(welfare_page_confirmed(view(4)))


if __name__ == "__main__":
    unittest.main()
