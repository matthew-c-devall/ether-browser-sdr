"""v3.4.1: no resize/layout feedback loop at startup (froze on a scaled high-DPI Windows screen).

The FM tab's resizeEvent used to restyle the record-row label (setStyleSheet, setToolTip,
setText) on every resize. Each setStyleSheet re-polishes and invalidates layouts. Now resize
only re-elides text, and styles/tooltips are only set when they change.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

try:
    import PySide6  # noqa: F401
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False

PROBE = Path(__file__).with_name("dpi_probe.py")


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class ResizeLoopTests(unittest.TestCase):
    def probe(self, scale):
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", RADIO_BROWSER_SOURCE="sim",
                   QT_SCALE_FACTOR=str(scale))
        out = subprocess.run([sys.executable, str(PROBE)], env=env, capture_output=True,
                             text=True, timeout=120, cwd=str(PROBE.parent.parent))
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
        self.assertTrue(lines, f"probe failed (scale {scale}):\n{out.stderr[-2000:]}")
        return json.loads(lines[-1])

    def check(self, scale):
        r = self.probe(scale)
        idle = r["idle"]
        self.assertIsNotNone(r["first_paint_s"], "the event loop never ran after show()")
        self.assertLess(r["first_paint_s"], 10)
        # Once settled, an idle window must not keep resizing, re-laying out or restyling.
        # (A few events from the 15 fps waterfall / tooltips are fine; a loop gives thousands.)
        self.assertLessEqual(idle["resize"], 2, r)
        self.assertLessEqual(idle["style"], 2, r)
        self.assertLessEqual(idle["polish"], 2, r)
        self.assertLess(idle["layout"], 400, r)       # 15 fps label updates; a loop is thousands
        self.assertLess(r["total"]["resize"], 2000, r)
        # Restyles over the whole run (show + 4 resizes). v3.4 restyled on every resize (14
        # here); now styles are only set when they change.
        self.assertLessEqual(r["total"]["style"], 6, r)

    def test_scale_1(self):
        self.check(1)

    def test_scale_1_5(self):
        self.check(1.5)

    def test_scale_2(self):
        self.check(2)

    def test_resize_does_not_restyle_the_record_row(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.path.insert(0, str(PROBE.parent.parent))
        from PySide6.QtWidgets import QApplication
        from modules.fm_tab import FmRadioTab
        from rf_router import parse_address
        app = QApplication.instance() or QApplication([])
        tab = FmRadioTab(parse_address("rf.fm.97.9"), auto_start=False)
        tab.rec_iq_check.setChecked(True)
        tab.resize(900, 700)
        tab.show()
        app.processEvents()
        calls = []
        orig = type(tab.rec_info).setStyleSheet
        tab.rec_info.setStyleSheet = lambda s: (calls.append(s), orig(tab.rec_info, s))
        tab.status_label.setStyleSheet = lambda s: (calls.append(s), orig(tab.status_label, s))
        for w in (880, 860, 900, 720, 1000):
            tab.resize(w, 700)
            app.processEvents()
        tab._update_rec_ui()
        tab.set_status(tab._status_full, tab._status_warn)
        self.assertEqual(calls, [], "resizing must not call setStyleSheet")
        self.assertIn("14 GB", tab.rec_info.toolTip())
        tab.stop()
        tab.deleteLater()


if __name__ == "__main__":
    unittest.main()
