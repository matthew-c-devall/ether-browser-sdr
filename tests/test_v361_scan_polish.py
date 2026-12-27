"""v3.6.1: scan table sorting, dBFS scaling, default threshold and quality labels."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from modules import scanner as sc

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QPushButton
    from browser import RadioBrowserWindow
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False

DESC = Qt.SortOrder.DescendingOrder if HAVE_QT else None
ASC = Qt.SortOrder.AscendingOrder if HAVE_QT else None


def pump(app, sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


class LevelTests(unittest.TestCase):
    def tone(self, amp, f=None, n=None):
        n = n or sc.FFT_N * 24
        if f is None:
            f = 107 * sc.SCAN_FS / sc.FFT_N   # exactly on an FFT bin (no scalloping loss)
        t = np.arange(n)
        return (amp * np.exp(2j * np.pi * f / sc.SCAN_FS * t)).astype(np.complex64)

    def test_full_scale_tone_is_zero_dbfs_never_positive(self):
        for f in (None, 0.0, 100_000.0, -333_000.0, 123_456.0):
            peak = float(sc.welch_psd_db(self.tone(1.0, f)).max())
            self.assertLessEqual(peak, 0.0 + 1e-6, f)
            if f is None:
                self.assertAlmostEqual(peak, 0.0, delta=0.05)

    def test_half_scale_tone_is_minus_6_db(self):
        peak = float(sc.welch_psd_db(self.tone(0.5)).max())
        self.assertAlmostEqual(peak, -6.02, delta=0.1)

    def test_live_quick_scan_levels_are_negative_dbfs(self):
        from modules.wbfm import OFFSET_HZ, WbfmTestSignal
        from tests.fakes import FakeDevice, FakeLibrary

        class Dev(FakeDevice):
            def __init__(self):
                super().__init__(None)
                self.center = 0
                self.sig = WbfmTestSignal(offset_hz=OFFSET_HZ, amplitude=0.5, noise=0.01)
                self.rng = np.random.default_rng(2)

            def set_center_freq(self, hz):
                self.center = hz

            def read_iq(self, n):
                shift = 97.9e6 - (self.center + OFFSET_HZ)
                x = self.sig.block(n)
                if abs(shift) > sc.SCAN_FS / 2:
                    x = np.zeros(n, np.complex64)
                else:
                    x = x * np.exp(2j * np.pi * shift / sc.SCAN_FS * np.arange(n))
                return (x + 0.02 * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
                        ).astype(np.complex64)

        lib = FakeLibrary()
        lib.device = Dev()
        src = sc.RtlScanSource(lambda: lib)
        src.open()
        res = sc.quick_scan(src)
        src.close()
        self.assertEqual([s["freq_mhz"] for s in res["stations"]], [97.9])
        for c in res["channels"]:
            self.assertLess(c["signal_db"], 0.0, c)
            self.assertAlmostEqual(c["snr_db"], c["signal_db"] - c["noise_floor_db"], places=1)
        st = res["stations"][0]
        self.assertGreater(st["snr_db"], 20.0)

    def test_sim_signals_negative_and_snr_unchanged(self):
        src = sc.SimScanSource()
        src.open()
        res = sc.quick_scan(src)
        for s in res["stations"]:
            self.assertLess(s["signal_db"], 0.0)

    def test_old_v360_live_scan_loads_converted_sim_unchanged(self):
        tmp = tempfile.TemporaryDirectory()
        d = Path(tmp.name)
        shift = float(sc.V360_LIVE_OFFSET_DB)
        self.assertAlmostEqual(shift, 31.35, delta=0.01)
        old_live = {"schema_version": 1, "timestamp_iso": "2026-12-24T10:00:00-06:00", "band": "fm",
                    "scan_mode": "quick", "source": "rtlsdr", "gain_db": "auto", "threshold_db": 8.0,
                    "band_noise_floor_db": -60.0,
                    "stations": [{"freq_mhz": 97.9, "signal_db": 11.6, "noise_floor_db": -60.0,
                                  "snr_db": 71.6, "peak_db": 14.0, "adjacent_max_db": -40.0}],
                    "channels": [{"freq_mhz": 97.9, "signal_db": 11.6, "noise_floor_db": -60.0,
                                  "snr_db": 71.6}]}
        p = d / "2026-12-24_100000_fm_quick.json"
        p.write_text(json.dumps(old_live))
        rec = sc.load_scan(p)
        st = rec["stations"][0]
        self.assertAlmostEqual(st["signal_db"], 11.6 - shift, places=2)
        self.assertLess(st["signal_db"], 0.0)
        self.assertEqual(st["snr_db"], 71.6)
        self.assertAlmostEqual(rec["band_noise_floor_db"], -60.0 - shift, places=2)
        self.assertEqual(json.loads(p.read_text())["stations"][0]["signal_db"], 11.6)  # file untouched
        old_sim = dict(old_live, source="sim")
        p2 = d / "sim.json"
        p2.write_text(json.dumps(old_sim))
        self.assertEqual(sc.load_scan(p2)["stations"][0]["signal_db"], 11.6)
        with mock.patch.dict(os.environ, {"RADIO_BROWSER_SCANS": str(d)}):
            listed = sc.list_scans()
        self.assertEqual(len(listed), 2)
        # new files carry the scale marker and are not shifted again
        src = sc.SimScanSource()
        src.open()
        new = sc.make_record(sc.quick_scan(src), "quick", "rtlsdr", "auto", 12.0)
        self.assertEqual(new["level_scale"], sc.LEVEL_SCALE)
        self.assertIs(sc.normalize_loaded_levels(new), new)
        tmp.cleanup()


class ThresholdQualityTests(unittest.TestCase):
    def test_default_threshold_12(self):
        self.assertEqual(sc.DEFAULT_THRESHOLD_DB, 12.0)

    def test_quality_labels(self):
        cases = [(40, "Strong"), (25, "Strong"), (24.9, "Good"), (16, "Good"), (15.9, "Weak"),
                 (11, "Weak"), (10.9, "Marginal"), (3, "Marginal")]
        for v, q in cases:
            self.assertEqual(sc.quality_label(v), q, v)
        self.assertEqual(sc.quality_label(None), "")


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class SortUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "scans"
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_SCANS": str(self.dir),
            "RADIO_BROWSER_PRESETS": str(Path(self.tmp.name) / "presets.json"),
            "RADIO_BROWSER_SOURCE": "sim"})
        self.env.start()
        src = sc.SimScanSource()
        src.open()
        self.p1 = sc.save_scan(sc.make_record(sc.quick_scan(src, threshold_db=8.0), "quick", "sim",
                                              "auto", 8.0))
        time.sleep(1.05)
        self.p2 = sc.save_scan(sc.make_record(sc.quick_scan(src), "deep", "sim", "auto", 12.0))
        self.win = RadioBrowserWindow()
        self.win.resize(1280, 800)
        self.win.show()
        pump(self.app, 0.2)
        self.win.set_scan_mode(True)
        pump(self.app, 0.2)
        self.scan = self.win.scan
        self.t = self.scan.table

    def tearDown(self):
        self.win.close()
        pump(self.app, 0.1)
        self.env.stop()
        self.tmp.cleanup()

    def col(self, c):
        return [self.t.item(r, c).text() for r in range(self.t.rowCount())]

    def nums(self, c):
        return [float(x) for x in self.col(c)]

    def actions_match_rows(self):
        for r in range(self.t.rowCount()):
            f = float(self.t.item(r, 0).text())
            w = self.t.cellWidget(r, self.scan.COL_ACTIONS)
            self.assertIsNotNone(w)
            tune = [b for b in w.findChildren(QPushButton) if b.text() == "Tune"][0]
            got = []
            self.scan.tune_requested.connect(lambda fr, _l: got.append(fr))
            tune.click()
            self.scan.tune_requested.disconnect()
            self.win.set_scan_mode(True)
            self.assertEqual(got, [f])

    def test_default_sort_is_snr_descending(self):
        self.assertEqual(self.scan.sort_state(), (2, DESC))
        vals = self.nums(2)
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertEqual(self.t.item(0, 0).text(), "97.9")
        self.assertEqual(self.scan.threshold_spin.value(), 12.0)
        self.actions_match_rows()

    def test_numeric_columns_sort_numerically(self):
        for c in (0, 2, self.scan.COL_SIGNAL):
            for order in (ASC, DESC):
                self.t.sortItems(c, order)
                vals = self.nums(c)
                self.assertEqual(vals, sorted(vals, reverse=(order == DESC)), (c, order))
        # 100.5 must come after 98.9 numerically, not by text
        self.t.sortItems(0, ASC)
        f = self.nums(0)
        self.assertLess(f.index(98.9), f.index(100.5))

    def test_quality_column(self):
        q = dict(zip(self.col(0), self.col(self.scan.COL_QUALITY)))
        self.assertEqual(q["97.9"], "Strong")
        self.assertEqual(q["95.7"], "Good")
        self.assertEqual(q["93.9"], "Weak")
        if "104.9" in q:
            self.assertEqual(q["104.9"], "Marginal")

    def choose_history(self, path):
        i = self.scan.history_combo.findData(str(path))
        self.scan.history_combo.setCurrentIndex(i)
        self.scan._history_chosen(i)
        pump(self.app, 0.1)

    def test_user_sort_survives_view_switch_history_and_preset(self):
        self.t.sortItems(0, DESC)
        self.assertEqual(self.scan.sort_state(), (0, DESC))
        row = self.scan._row_for_freq(98.9)
        self.scan.tune(98.9)
        pump(self.app, 0.3)
        self.assertFalse(self.win.is_scan_mode())
        self.win.set_scan_mode(True)
        pump(self.app, 0.3)
        self.assertEqual(self.scan.sort_state(), (0, DESC))
        self.assertEqual(self.nums(0), sorted(self.nums(0), reverse=True))
        self.actions_match_rows()

        self.t.sortItems(self.scan.COL_SIGNAL, ASC)
        row = self.scan._row_for_freq(97.9)
        btn = [b for b in self.t.cellWidget(row, self.scan.COL_ACTIONS).findChildren(QPushButton)
               if "Preset" in b.text() or b.text() == "Saved"][0]
        btn.click()
        pump(self.app, 0.1)
        self.assertEqual(self.scan.sort_state(), (self.scan.COL_SIGNAL, ASC))
        vals = self.nums(self.scan.COL_SIGNAL)
        self.assertEqual(vals, sorted(vals))

        self.choose_history(self.p1)
        self.assertEqual(self.scan.record_path, self.p1)
        self.assertEqual(self.scan.sort_state(), (self.scan.COL_SIGNAL, ASC))
        vals = self.nums(self.scan.COL_SIGNAL)
        self.assertEqual(vals, sorted(vals))
        self.actions_match_rows()

        self.t.sortItems(2, ASC)
        self.win.set_scan_mode(False)
        self.win.set_scan_mode(True)
        pump(self.app, 0.2)
        self.assertEqual(self.scan.sort_state(), (2, ASC))
        self.assertEqual(self.nums(2), sorted(self.nums(2)))


if __name__ == "__main__":
    unittest.main()
