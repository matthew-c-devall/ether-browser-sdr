"""Regression tests for first-run startup SDR Setup window ordering and visibility (v3.8.8)."""

from __future__ import annotations

import os
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RADIO_BROWSER_SOURCE", "sim")
os.environ.setdefault("ETHER_BROWSER_NO_SETUP", "1")

from PySide6.QtCore import Qt
from PySide6.QtGui import QPaintEvent
from PySide6.QtWidgets import QApplication

from browser import RadioBrowserWindow
from modules.sdr_setup import DEMO, USE_SDR


def _drain(app, ms: int = 80) -> None:
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)


class StartupWindowVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self) -> RadioBrowserWindow:
        w = RadioBrowserWindow()
        def _cleanup():
            w.close()
            w.deleteLater()
            _drain(self.app, 30)
        self.addCleanup(_cleanup)
        return w

    def test_startup_setup_waits_for_first_paint_then_fires_once(self) -> None:
        w = self._make_window()
        calls: list[str] = []
        with mock.patch.object(w, "maybe_show_sdr_setup", side_effect=lambda: calls.append("setup") or True):
            w.schedule_startup_sdr_setup(fallback_ms=5000)
            _drain(self.app, 40)
            # Not shown/painted yet -> setup must NOT have opened
            self.assertEqual(calls, [])
            # Deliver first paint while exposed
            w.show()
            _drain(self.app, 60)
            if not w._first_paint_done:
                w.paintEvent(QPaintEvent(w.rect()))
                _drain(self.app, 40)
            self.assertTrue(w._first_paint_done)
            self.assertEqual(calls, ["setup"])
            # Subsequent paints must not fire setup again
            w.paintEvent(QPaintEvent(w.rect()))
            _drain(self.app, 40)
            self.assertEqual(calls, ["setup"])

    def test_startup_setup_fallback_timer_fires_if_paint_never_comes(self) -> None:
        w = self._make_window()
        calls: list[str] = []
        with mock.patch.object(w, "maybe_show_sdr_setup", side_effect=lambda: calls.append("setup") or True):
            w.schedule_startup_sdr_setup(fallback_ms=40)
            self.assertEqual(calls, [])
            _drain(self.app, 120)
            self.assertEqual(calls, ["setup"])

    def test_startup_setup_does_not_fire_if_closed_early(self) -> None:
        w = self._make_window()
        calls: list[str] = []
        with mock.patch.object(w, "maybe_show_sdr_setup", side_effect=lambda: calls.append("setup") or True):
            w.schedule_startup_sdr_setup(fallback_ms=40)
            w.close()
            _drain(self.app, 120)
            self.assertEqual(calls, [])

    def test_window_visible_repainted_raised_active_after_every_dialog_close(self) -> None:
        for choice in (USE_SDR, DEMO, None):
            with self.subTest(choice=choice):
                w = self._make_window()
                w.showMaximized()
                _drain(self.app, 30)
                self.assertTrue(w.isMaximized())

                class _FakeDialog:
                    def __init__(self, parent, settings=None, radio_in_use=None):
                        self.choice = choice
                        self.deleted = False
                    def exec(self):
                        return 1 if choice is not None else 0
                    def deleteLater(self):
                        self.deleted = True

                with mock.patch("modules.sdr_setup.SdrSetupDialog", _FakeDialog), \
                        mock.patch.object(w, "raise_", wraps=w.raise_) as m_raise, \
                        mock.patch.object(w, "activateWindow", wraps=w.activateWindow) as m_act, \
                        mock.patch.object(w, "repaint", wraps=w.repaint) as m_repaint, \
                        mock.patch.object(w, "update", wraps=w.update) as m_update, \
                        mock.patch.object(w, "showNormal") as m_normal:
                    got = w.open_sdr_setup(startup=True)
                    _drain(self.app, 40)
                    self.assertEqual(got, choice)
                    self.assertTrue(w.isVisible())
                    self.assertTrue(w.isMaximized(), "Must not un-maximize a maximized window")
                    m_normal.assert_not_called()
                    self.assertGreaterEqual(m_raise.call_count, 1)
                    self.assertGreaterEqual(m_act.call_count, 1)
                    self.assertGreaterEqual(m_repaint.call_count, 1)
                    self.assertGreaterEqual(m_update.call_count, 1)

    def test_ensure_window_visible_unminimizes_without_unmaximizing(self) -> None:
        w = self._make_window()
        w.show()
        w.setWindowState(Qt.WindowState.WindowMinimized | Qt.WindowState.WindowMaximized)
        w._ensure_window_visible()
        self.assertFalse(bool(w.windowState() & Qt.WindowState.WindowMinimized))
        self.assertTrue(bool(w.windowState() & Qt.WindowState.WindowMaximized))


if __name__ == "__main__":
    unittest.main()