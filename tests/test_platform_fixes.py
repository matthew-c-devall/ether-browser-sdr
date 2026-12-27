"""Tests for the Windows QtWebEngine GPU workaround (no Qt needed)."""

import ast
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from platform_fixes import (  # noqa: E402
    DISABLE_GPU_FLAG,
    FLAGS_VAR,
    OPT_OUT_VAR,
    apply_windows_gpu_workaround,
)


class GpuWorkaroundTests(unittest.TestCase):
    def test_sets_flag_on_windows(self):
        env = {}
        self.assertTrue(apply_windows_gpu_workaround(env, "win32"))
        self.assertEqual(env[FLAGS_VAR], "--disable-gpu --disable-gpu-compositing")

    def test_appends_to_existing_flags(self):
        env = {FLAGS_VAR: "--enable-logging --v=1"}
        apply_windows_gpu_workaround(env, "win32")
        self.assertEqual(env[FLAGS_VAR],
                         "--enable-logging --v=1 --disable-gpu --disable-gpu-compositing")

    def test_does_not_duplicate(self):
        env = {FLAGS_VAR: "--foo --disable-gpu"}
        self.assertTrue(apply_windows_gpu_workaround(env, "win32"))   # adds the missing one
        self.assertEqual(env[FLAGS_VAR], "--foo --disable-gpu --disable-gpu-compositing")
        self.assertFalse(apply_windows_gpu_workaround(env, "win32"))
        self.assertEqual(env[FLAGS_VAR], "--foo --disable-gpu --disable-gpu-compositing")

    def test_both_flags_present_is_noop(self):
        env = {FLAGS_VAR: "--disable-gpu-compositing --disable-gpu"}
        self.assertFalse(apply_windows_gpu_workaround(env, "win32"))
        self.assertEqual(env[FLAGS_VAR], "--disable-gpu-compositing --disable-gpu")

    def test_idempotent(self):
        env = {FLAGS_VAR: "--v=1"}
        self.assertTrue(apply_windows_gpu_workaround(env, "win32"))
        first = env[FLAGS_VAR]
        for _ in range(3):
            self.assertFalse(apply_windows_gpu_workaround(env, "win32"))
        self.assertEqual(env[FLAGS_VAR], first)
        flags = first.split()
        self.assertEqual(flags.count("--disable-gpu"), 1)
        self.assertEqual(flags.count("--disable-gpu-compositing"), 1)

    def test_only_compositing_missing(self):
        env = {FLAGS_VAR: "--disable-gpu"}
        self.assertTrue(apply_windows_gpu_workaround(env, "win32"))
        self.assertEqual(env[FLAGS_VAR], "--disable-gpu --disable-gpu-compositing")

    def test_similar_flag_is_not_confused(self):
        env = {FLAGS_VAR: "--disable-gpu-compositing"}
        apply_windows_gpu_workaround(env, "win32")
        self.assertEqual(env[FLAGS_VAR].split(),
                         ["--disable-gpu-compositing", DISABLE_GPU_FLAG])

    def test_noop_on_linux_and_mac(self):
        for platform in ("linux", "darwin"):
            env = {}
            self.assertFalse(apply_windows_gpu_workaround(env, platform))
            self.assertNotIn(FLAGS_VAR, env)

    def test_opt_out(self):
        env = {OPT_OUT_VAR: "1"}
        self.assertFalse(apply_windows_gpu_workaround(env, "win32"))
        self.assertNotIn(FLAGS_VAR, env)

    def test_defaults_to_os_environ(self):
        saved = os.environ.get(FLAGS_VAR)
        try:
            os.environ.pop(FLAGS_VAR, None)
            changed = apply_windows_gpu_workaround()
            if sys.platform.startswith("win"):
                self.assertTrue(changed)
            else:
                self.assertFalse(changed)
                self.assertNotIn(FLAGS_VAR, os.environ)
        finally:
            if saved is None:
                os.environ.pop(FLAGS_VAR, None)
            else:
                os.environ[FLAGS_VAR] = saved

    def test_main_applies_fix_before_any_qt_import(self):
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
        call_line = None
        first_qt_line = None
        for node in tree.body:
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and getattr(node.value.func, "id", "") == "apply_windows_gpu_workaround"):
                call_line = call_line or node.lineno
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", None) or node.names[0].name
                if mod.startswith(("PySide6", "browser", "modules")):
                    first_qt_line = first_qt_line or node.lineno
        self.assertIsNotNone(call_line)
        self.assertIsNotNone(first_qt_line)
        self.assertLess(call_line, first_qt_line)


if __name__ == "__main__":
    unittest.main()
