"""Headless GUI smoke test (skipped if PySide6 / QtWebEngine is unavailable)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Keep tests from touching the real ~/.radio_browser folder.
import tempfile  # noqa: E402
os.environ.setdefault(
    "RADIO_BROWSER_PRESETS", os.path.join(tempfile.mkdtemp(), "presets.json"))

try:
    from PySide6.QtWidgets import QApplication
    from browser import BrowserTab, RadioBrowserWindow
    from modules.fm_tab import FmRadioTab
    from modules.generic_tab import GenericRadioTab
    from modules.am_tab import AmRadioTab
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class BrowserSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = RadioBrowserWindow()
        self.tab = self.win.current_tab()

    def tearDown(self):
        self.win.close()

    def test_startup_home(self):
        self.assertEqual(self.win.tabs.count(), 1)
        self.assertEqual(self.tab.address, "home")

    def test_fm_then_retune_then_web_then_back(self):
        w, tab = self.win, self.tab
        w.navigate_tab(tab, "rf.fm.97.9")
        self.assertIsInstance(tab.radio, FmRadioTab)
        self.assertEqual(w.address_bar.text(), "rf.fm.97.9")
        self.assertEqual(w.tabs.tabText(0), "FM 97.9")

        w.navigate_tab(tab, "rf.fm.102.3")  # same mode: re-tune in place
        self.assertEqual(tab.radio.target.freq_hz, 102_300_000)

        w.navigate_tab(tab, "rf.am.1090")  # different mode: AM tab
        self.assertIsInstance(tab.radio, AmRadioTab)  # v3.8.0: AM has its own tab
        self.assertEqual(w.address_bar.text(), "rf.am.1090")

        w.navigate_tab(tab, "example.com")
        self.assertEqual(tab.kind, "web")
        self.assertIsNone(tab.radio)

        w.go_back()
        self.assertIsInstance(tab.radio, AmRadioTab)  # v3.8.0: AM has its own tab
        w.go_back()
        self.assertEqual(tab.address, "rf.fm.102.3")
        w.go_forward()
        self.assertEqual(tab.address, "rf.am.1090")

    def test_preset_updates_address(self):
        w, tab = self.win, self.tab
        w.navigate_tab(tab, "rf.fm.97.9")
        tab.radio._quick_tune("98.9")
        self.assertEqual(w.address_bar.text(), "rf.fm.98.9")
        self.assertEqual(w.tabs.tabText(0), "FM 98.9")

    def test_bad_rf_shows_error(self):
        self.win.navigate_tab(self.tab, "rf.fm.200")
        self.assertEqual(self.tab.kind, "error")

    def test_tabs_and_close(self):
        w = self.win
        w.add_home_tab()
        self.assertEqual(w.tabs.count(), 2)
        w.navigate_tab(w.current_tab(), "rf.fm.97.9")
        w.close_tab(1)
        self.assertEqual(w.tabs.count(), 1)
        w.close_tab(0)
        self.assertEqual(w.tabs.count(), 1)  # last tab replaced by Home
        self.assertEqual(w.current_tab().address, "home")

    def test_switch_tabs_updates_address_bar(self):
        w = self.win
        w.navigate_tab(self.tab, "rf.fm.97.9")
        w.add_home_tab()
        w.navigate_tab(w.current_tab(), "rf.am.1090")
        w.tabs.setCurrentIndex(0)
        self.assertEqual(w.address_bar.text(), "rf.fm.97.9")
        w.tabs.setCurrentIndex(1)
        self.assertEqual(w.address_bar.text(), "rf.am.1090")


if __name__ == "__main__":
    unittest.main()
