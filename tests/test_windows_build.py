"""Offline checks for portable paths and the release file allowlist."""
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_windows


class WindowsBuildTests(unittest.TestCase):
    def test_source_root_does_not_follow_python_executable(self):
        with patch.object(sys, "frozen", False, create=True):
            module = runpy.run_path(str(build_windows.ROOT / "maa_adapter.py"))
        self.assertEqual(module["ROOT"], build_windows.ROOT)

    def test_frozen_root_and_relative_paths_follow_executable_not_cwd(self):
        with tempfile.TemporaryDirectory(prefix="portable-中文-") as tmp:
            root = Path(tmp)
            (root / "config").mkdir()
            (root / "config/connection.example.json").write_bytes(
                (build_windows.ROOT / "config/connection.example.json").read_bytes())
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", str(root / "DHXY-Assistant.exe")):
                module = runpy.run_path(str(build_windows.ROOT / "maa_adapter.py"))
            self.assertEqual(module["ROOT"], root)
            cfg = module["load_config"]()
            self.assertEqual(cfg["resource_dir"], root / "assets/resource")
            self.assertEqual(cfg["database"], root / "data/quiz.sqlite3")
            self.assertEqual(cfg["runtime_dir"], root / "data/maa")

    def test_source_and_bundle_entries_enable_windows_child_process_bootstrap(self):
        for name in ("gui_app.py", "windows_entry.py"):
            with self.subTest(entry=name), \
                    patch("multiprocessing.freeze_support", side_effect=SystemExit(23)) as bootstrap:
                with self.assertRaises(SystemExit) as raised:
                    runpy.run_path(str(build_windows.ROOT / name), run_name="__main__")
                self.assertEqual(raised.exception.code, 23)
                bootstrap.assert_called_once_with()

    def test_release_copies_only_allowlisted_files_not_private_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source", Path(tmp) / "release"
            for name in (*build_windows.RELEASE_FILES, "config/ai.local.json", "config/local.json",
                         "data/quiz.sqlite3", "assets/resource/model/ocr/private.png"):
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("test-only", encoding="utf-8")
            with patch.object(build_windows, "ROOT", source):
                build_windows.copy_release_files(target)
            actual = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
            self.assertEqual(actual, set(build_windows.RELEASE_FILES))

    def test_pet_battle_calibration_is_in_portable_allowlist(self):
        paths = {f"assets/pet_battle/{name}.png" for name in ("auto", "close", "victory", "broom_return")}
        self.assertTrue(paths <= set(build_windows.RELEASE_FILES))
        self.assertTrue(all((build_windows.ROOT / path).is_file() for path in paths))

    def test_wuyao_calibration_is_in_portable_allowlist(self):
        paths = {f"assets/wuyao/{name}.png" for name in ("active", "skill", "skill_choice", "victory", "close", "activity_close")}
        paths = paths | {"assets/pet_battle/auto.png"}
        self.assertTrue(paths <= set(build_windows.RELEASE_FILES))
        self.assertTrue(all((build_windows.ROOT / path).is_file() for path in paths))

    def test_activity_popup_calibration_is_in_portable_allowlist(self):
        paths = {"assets/activity_popup/header.png", "assets/activity_popup/close.png"}
        self.assertTrue(paths <= set(build_windows.RELEASE_FILES))
        self.assertTrue(all((build_windows.ROOT / path).is_file() for path in paths))

    def test_game_lock_calibration_is_in_portable_allowlist(self):
        paths = {"assets/game_lock/handle.png", "assets/game_lock/prompt.png"}
        self.assertTrue(paths <= set(build_windows.RELEASE_FILES))
        self.assertTrue(all((build_windows.ROOT / path).is_file() for path in paths))

    def test_peak_report_buttons_are_in_portable_allowlist(self):
        paths = {f"assets/peak_report/{name}.png" for name in ("close", "turn", "gift", "stamp")}
        self.assertTrue(paths <= set(build_windows.RELEASE_FILES))
        self.assertTrue(all((build_windows.ROOT / path).is_file() for path in paths))

    def test_arena_talisman_calibration_is_in_portable_allowlist(self):
        paths = {f"assets/arena_talisman/{name}.png" for name in ("purse", "arena_mark", "close")}
        self.assertTrue(paths <= set(build_windows.RELEASE_FILES))
        self.assertTrue(all((build_windows.ROOT / path).is_file() for path in paths))

    def test_native_ai_certificate_dependency_is_declared_for_windows_releases(self):
        self.assertIn("truststore", build_windows.DEPENDENCIES)
        requirements = (build_windows.ROOT / "requirements-device.txt").read_text(encoding="utf-8")
        self.assertIn('truststore>=0.10.5,<1; sys_platform == "win32"', requirements)
        entry = (build_windows.ROOT / "windows_entry.py").read_text(encoding="utf-8")
        self.assertIn("create_api_ssl_context()", entry)
        self.assertIn('"system_tls"', entry)

    def test_missing_vc_runtime_is_rejected_before_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "Missing bundled VC runtime"):
                build_windows.verify_runtime(Path(tmp))

    def test_release_requires_every_declared_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_windows, "ROOT", Path(tmp)):
            with self.assertRaises(FileNotFoundError):
                build_windows.copy_release_files(Path(tmp) / "release")


if __name__ == "__main__":
    unittest.main()
