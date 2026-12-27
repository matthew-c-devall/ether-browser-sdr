"""v3.1 regression: retuning must not resize the waterfall (RDS card kept a fixed height)."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QEvent, QObject, QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from browser import RadioBrowserWindow
    from modules.fm_tab import SOURCE_RTL, FmRadioTab
    from modules.presets import PresetStore
    from modules.settings import Settings
    from rf_router import parse_address
    from tests.fakes import FakeLibrary
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


class ResizeCounter(QObject if HAVE_QT else object):
    def __init__(self, widget):
        super().__init__()
        self.sizes = []
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() == QEvent.Type.Resize:
            self.sizes.append((obj.width(), obj.height()))
        return False


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class LayoutStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("RADIO_BROWSER_PRESETS")
        os.environ["RADIO_BROWSER_PRESETS"] = str(Path(self.tmp.name) / "presets.json")
        self.win = RadioBrowserWindow()
        self.win.resize(1200, 800)
        self.win.show()
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "rf.fm.97.9")
        self.t = tab.radio
        self.pump(1.0)

    def tearDown(self):
        self.win.close()
        if self.old is None:
            os.environ.pop("RADIO_BROWSER_PRESETS", None)
        else:
            os.environ["RADIO_BROWSER_PRESETS"] = self.old
        self.tmp.cleanup()

    def pump(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def wait_rds(self, timeout=20):
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self.t.rds_ps():
            self.pump(0.05)
        return self.t.rds_ps()

    def click_station(self, mhz):
        wf = self.t.waterfall
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(int(round(wf._x_of(mhz))), wf.height() // 2))

    def check_sim(self):
        t = self.t
        self.assertEqual(self.wait_rds(), "979 XFM")
        card_h = t.rds_stack.parentWidget().height()
        counter = ResizeCounter(t.waterfall)
        self.click_station(98.3)
        self.pump(0.3)
        self.assertAlmostEqual(t.current_mhz(), 98.3, places=1)
        self.assertIs(QApplication.focusWidget(), t.waterfall)
        QTest.keyClick(t.waterfall, Qt.Key.Key_Left)
        self.pump(0.3)
        self.assertAlmostEqual(t.current_mhz(), 98.1, places=1)
        QTest.keyClick(t.waterfall, Qt.Key.Key_Right)
        self.pump(0.3)
        t.clear_rds()
        self.pump(0.2)
        self.assertEqual(t.rds_stack.parentWidget().height(), card_h)
        self.assertTrue(t.rds_fields.isHidden())
        self.wait_rds()
        self.pump(0.3)
        self.assertEqual(t.rds_stack.parentWidget().height(), card_h)
        self.assertEqual(counter.sizes, [], "waterfall resized during retune")

    def test_simulated_click_arrows_and_rds_clear_refill(self):
        self.check_sim()

    def test_fake_live_click_and_arrows(self):
        t = self.t
        t.live_library_factory = lambda: FakeLibrary()
        t.set_source(SOURCE_RTL)
        self.pump(1.5)
        self.assertEqual(t._source_key, SOURCE_RTL)
        counter = ResizeCounter(t.waterfall)
        self.click_station(98.3)
        self.pump(0.8)
        self.assertIs(QApplication.focusWidget(), t.waterfall)
        QTest.keyClick(t.waterfall, Qt.Key.Key_Left)
        self.pump(0.8)
        t.update_rds("979 XFM", "Some long RadioText " * 8, "PI 54A8")
        self.pump(0.2)
        t.clear_rds()
        self.pump(0.2)
        self.assertEqual(counter.sizes, [], "waterfall resized during live retune")

    def test_rds_card_reserves_space(self):
        t = self.t
        self.wait_rds()
        h_full = t.rds_stack.height()
        t.clear_rds()
        self.pump(0.1)
        self.assertEqual(t.rds_stack.height(), h_full)
        self.assertFalse(t.rds_waiting_label.isHidden())
        t._timer.stop()          # keep simulated RDS from replacing the long text
        t.update_rds("X", "Line " * 60, "PI 0000")
        self.pump(0.1)
        self.assertEqual(t.rds_stack.height(), h_full)
        self.assertLessEqual(t.rds_text_value.height(), 2 * t._rt_line_h + 2)
        self.assertTrue(t.rds_text_value.text().endswith("\u2026"))


if __name__ == "__main__":
    unittest.main()
