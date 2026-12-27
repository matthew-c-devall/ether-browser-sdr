"""v3.7.2: run Quick / Deep scans directly from the Station Map."""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from modules import scanner as sc
from modules import station_db as sdb
from modules import station_history as hist_mod

try:
    from PySide6.QtWidgets import QApplication
    from browser import RadioBrowserWindow
    from modules import map_view
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False

FCC = [
    {"callsign": "WAAA", "freq_mhz": 97.9, "service": "FM", "station_class": "A", "status": "LIC",
     "city": "A", "state": "IL", "erp_kw": 6.0, "haat_m": 150.0, "lat": 39.4, "lon": -88.5, "pi": "54A8"},
    {"callsign": "WBBB", "freq_mhz": 101.1, "service": "FM", "station_class": "B", "status": "LIC",
     "city": "B", "state": "IL", "erp_kw": 20.0, "haat_m": 100.0, "lat": 38.9, "lon": -88.2, "pi": None},
]


def pump(app, sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class MapScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.scans = base / "scans"
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_LOCATION": str(base / "loc.json"),
            "RADIO_BROWSER_MAP_CACHE": str(base / "map_cache"),
            "RADIO_BROWSER_HISTORY": str(base / "history"),
            "RADIO_BROWSER_SCANS": str(self.scans),
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
            "RADIO_BROWSER_SOURCE": "sim"})
        self.env.start()
        self.scans.mkdir()
        self.prompts = mock.patch.object(map_view.LocationDialog, "exec", lambda dlg: 0)
        self.prompts.start()
        self.fcc_patch = mock.patch.object(
            sdb, "fetch_fcc", lambda lat, lon, r, refresh=False: {"stations": list(FCC), "message": "ok"})
        self.fcc_patch.start()
        self.win = RadioBrowserWindow()
        self.win.resize(1280, 800)
        self.win.show()
        pump(self.app, 0.2)
        self.win.set_map_mode(True)
        self.win.map.set_location({"lat": 39.1, "lon": -88.5, "label": "t"}, session_only=True)
        pump(self.app, 1.0)

    def tearDown(self):
        self.win.map.shutdown()
        self.win.scan.shutdown()
        self.win.close()
        pump(self.app, 0.1)
        self.fcc_patch.stop()
        self.prompts.stop()
        self.env.stop()
        self.tmp.cleanup()

    def wait_map_scan(self, timeout=60):
        t = time.monotonic()
        while self.win.map.is_scanning() and time.monotonic() - t < timeout:
            pump(self.app, 0.02)
        pump(self.app, 0.3)

    def js(self, code):
        out = {}
        self.win.map.web.page().runJavaScript(code, lambda v: out.setdefault("v", v))
        t = time.monotonic()
        while "v" not in out and time.monotonic() - t < 5:
            pump(self.app, 0.02)
        return json.loads(out["v"]) if out.get("v") else None

    def saved(self):
        return sorted(self.scans.glob("*_fm_*.json"))

    # ------------------------------------------------------------------
    def test_buttons_present_and_fit_1280(self):
        m = self.win.map
        for b in (m.quick_scan_button, m.deep_scan_button, m.cancel_scan_button):
            self.assertTrue(b.isVisible())
            self.assertLessEqual(b.geometry().right(), m.width())
        self.assertFalse(m.cancel_scan_button.isEnabled())
        self.assertLessEqual(self.win.minimumSizeHint().width(), 1280)

    def _run_from_map(self, mode):
        m = self.win.map
        self.assertIsNone(m.scan_record)
        btn = m.quick_scan_button if mode == "quick" else m.deep_scan_button
        btn.click()
        self.assertTrue(m.is_scanning())
        self.assertFalse(m.quick_scan_button.isEnabled())
        self.assertFalse(m.deep_scan_button.isEnabled())
        self.assertTrue(m.cancel_scan_button.isEnabled())
        self.assertTrue(m.scan_progress.isVisible())
        self.assertFalse(self.win.scan.quick_button.isEnabled())   # Scan view locked meanwhile
        progress = []
        t = time.monotonic()
        while m.is_scanning() and time.monotonic() - t < 60:
            pump(self.app, 0.02)
            progress.append(m.scan_progress.value())
        pump(self.app, 0.5)
        self.assertTrue(any(0 < v < 1000 for v in progress) or max(progress or [0]) == 1000)
        self.assertFalse(m.is_scanning())
        self.assertTrue(m.quick_scan_button.isEnabled())
        self.assertFalse(m.cancel_scan_button.isEnabled())
        self.assertTrue(self.win.scan.quick_button.isEnabled())
        files = self.saved()
        self.assertEqual(len(files), 1)
        self.assertIn(f"_fm_{mode}.json", files[0].name)
        rec = json.loads(files[0].read_text())
        self.assertEqual(rec["scan_mode"], mode)
        self.assertEqual(rec["threshold_db"], 12.0)
        self.assertEqual(Path(m.scan_combo.currentData()), files[0])
        self.assertEqual(m.scan_path, files[0])
        self.assertGreater(len(rec["stations"]), 0)
        self.assertEqual(m.table.rowCount(), len([s for s in m.stations if m._passes_filter(s)]))
        self.assertGreater(m.table.rowCount(), 0)
        heard = [s for s in m.stations if s.get("heard")]
        self.assertGreater(len(heard), 0)
        if m.web is not None:
            pump(self.app, 1.0)
            st = self.js("debugState()")
            self.assertGreater(st["pins"], 0)
            self.assertGreater(st["rays"], 0)
            self.assertGreater(st["wedges"], 0)
            self.assertEqual(m.console_errors, [])
        self.assertIn("done", m.status_label.text())
        # station history updated
        h = hist_mod.load_history()
        self.assertTrue(h.get("stations") if isinstance(h, dict) else h)
        # Scan view sees the new scan too
        self.assertGreaterEqual(self.win.scan.history_combo.count(), 1)
        return rec

    def test_quick_scan_from_map(self):
        self._run_from_map("quick")

    def test_deep_scan_from_map(self):
        rec = self._run_from_map("deep")
        self.assertTrue(any(s.get("rds_ps") for s in rec["stations"]))

    def test_uses_scan_view_settings(self):
        self.win.scan.threshold_spin.setValue(20.0)
        self.win.scan.set_gain(False, 28.0)
        kind, gain, thr = self.win.map.scan_settings()
        self.assertEqual((kind, thr), ("sim", 20.0))
        self.assertEqual(gain[0], 28.0)
        self.win.map.quick_scan_button.click()
        self.wait_map_scan()
        rec = json.loads(self.saved()[0].read_text())
        self.assertEqual(rec["threshold_db"], 20.0)
        self.assertEqual(rec["gain_db"], 28.0)

    def test_new_scan_replaces_older_selection(self):
        m = self.win.map
        old = {"schema_version": 1, "timestamp_iso": "2026-12-20T10:00:00-06:00", "band": "fm",
               "scan_mode": "quick", "source": "sim", "threshold_db": 12.0, "channels": [],
               "stations": [{"freq_mhz": 101.1, "snr_db": 15.0}]}
        (self.scans / "2026-12-20_100000_fm_quick.json").write_text(json.dumps(old))
        m.on_shown()
        pump(self.app, 0.3)
        self.assertIsNone(m.scan_path)                       # v3.7.2: starts on "No scan selected"
        self.assertEqual(m.scan_combo.currentText(), "No scan selected")
        self.assertEqual(m.scan_combo.count(), 2)            # the old scan is still listed
        m.quick_scan_button.click()
        self.wait_map_scan()
        self.assertEqual(m.scan_combo.count(), 3)
        self.assertEqual(str(m.scan_path), m.last_scan_path)
        self.assertFalse(str(m.scan_path).endswith("2026-12-20_100000_fm_quick.json"))

    def test_cancel_stops_cleanly(self):
        m = self.win.map
        before = set(threading.enumerate())
        m.deep_scan_button.click()
        pump(self.app, 0.3)
        th = m.scan_thread
        self.assertIsNotNone(th)
        m.cancel_scan_button.click()
        t = time.monotonic()
        self.wait_map_scan(timeout=10)
        self.assertLess(time.monotonic() - t, 10)
        self.assertFalse(th.isRunning())
        self.assertIsNone(m.scan_thread)
        self.assertEqual(m.status_label.text(), "Scan cancelled")
        self.assertEqual(self.saved(), [])
        self.assertTrue(m.quick_scan_button.isEnabled())
        self.assertTrue(self.win.scan.quick_button.isEnabled())
        pump(self.app, 0.3)
        leaked = [t for t in threading.enumerate() if t not in before and t.is_alive()
                  and "scan" in t.name.lower()]
        self.assertEqual(leaked, [])

    def test_leaving_map_cancels_running_scan(self):
        m = self.win.map
        m.deep_scan_button.click()
        pump(self.app, 0.2)
        self.win.set_map_mode(False)
        pump(self.app, 0.3)
        self.assertFalse(m.is_scanning())
        self.assertEqual(self.saved(), [])

    def test_no_double_scan(self):
        m = self.win.map
        m.deep_scan_button.click()
        pump(self.app, 0.1)
        self.assertFalse(m.start_scan("quick"))
        self.win.scan.start_scan("quick")
        self.assertIsNone(self.win.scan.thread)
        self.assertIn("Station Map", self.win.scan.status_label.text())
        self.wait_map_scan()
        self.assertEqual(len(self.saved()), 1)
        # and the other way round: a Scan view scan blocks the map
        self.win.scan.start_scan("deep")
        self.assertTrue(self.win.scan.is_scanning())
        m.external_scan_running = self.win.scan.is_scanning
        self.assertFalse(m.start_scan("quick"))
        self.assertIn("Scan view", m.status_label.text())
        self.win.scan.cancel_scan()
        t = time.monotonic()
        while self.win.scan.is_scanning() and time.monotonic() - t < 10:
            pump(self.app, 0.02)

    def test_dongle_handoff_pauses_and_resumes_radio(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "rf.fm.97.9")
        radio = tab.radio
        if not radio.is_running():
            radio.start_stream()
        pump(self.app, 0.3)
        self.win.set_map_mode(True)
        pump(self.app, 0.3)
        paused = []
        orig = radio.pause_for_monitor

        def spy():
            r = orig()
            paused.append(r)
            return r
        radio.pause_for_monitor = spy
        m = self.win.map
        m.scan_settings_provider = lambda: ("rtlsdr", ("auto", 0.0), 12.0)
        # No real dongle in tests: make the live source fail fast instead of touching USB.
        with mock.patch.object(sc, "RtlScanSource", side_effect=RuntimeError("no dongle in test")):
            m.quick_scan_button.click()
            self.assertEqual(paused, [True])
            self.assertTrue(radio.is_suspended())
            self.wait_map_scan(timeout=15)
        self.assertIn("Scan failed", m.status_label.text())
        self.assertFalse(radio.is_suspended())
        self.assertFalse(self.win._map_scan_active)

    def test_startup_blank_and_dark_default(self):
        m = self.win.map
        self.assertEqual(m.scan_combo.currentText(), "No scan selected")
        self.assertIsNone(m.scan_record)
        self.assertEqual(m.tile_style, "dark")
        self.assertEqual(m.style_combo.currentData(), "dark")
        self.assertEqual([m.style_combo.itemData(i) for i in range(m.style_combo.count())],
                         ["dark", "osm", "voyager", "satellite"])
        self.assertEqual(m.band_combo.currentData(), "Commercial FM")
        self.assertEqual(m.scan_range(), ("WBFM", 88.1, 107.9))

    def test_band_presets_and_custom_switch(self):
        m = self.win.map
        expect = {"Commercial FM": ("WBFM", 88.1, 107.9), "Commercial AM": ("AM", 0.53, 1.71),
                  "NOAA Weather": ("NFM", 162.4, 162.55), "2m Ham": ("NFM", 144.0, 148.0),
                  "70cm Ham": ("NFM", 420.0, 450.0), "Airband": ("AM", 118.0, 137.0)}
        self.assertEqual([m.band_combo.itemData(i) for i in range(m.band_combo.count())],
                         list(expect) + ["Custom"])
        for name, want in expect.items():
            m.band_combo.setCurrentIndex(m.band_combo.findData(name))
            m._band_changed()
            mod, lo, hi = m.scan_range()
            self.assertEqual(mod, want[0], name)
            self.assertAlmostEqual(lo, want[1], places=3, msg=name)
            self.assertAlmostEqual(hi, want[2], places=3, msg=name)
        # manual edit of End -> Custom
        m.start_spin.setValue(430.0)
        m._range_edited()
        self.assertEqual(m.band_combo.currentData(), "Custom")
        self.assertEqual(m.scan_range()[1], 430.0)
        # modulation change loads its defaults and picks the matching preset
        m.mod_combo.setCurrentIndex(m.mod_combo.findData("WBFM"))
        m._modulation_edited()
        self.assertEqual(m.band_combo.currentData(), "Commercial FM")
        self.assertEqual(m.scan_range(), ("WBFM", 88.1, 107.9))

    def test_nfm_and_am_scans_from_map_record_range(self):
        m = self.win.map
        for name, mod in (("2m Ham", "NFM"), ("Commercial AM", "AM"), ("NOAA Weather", "NFM")):
            m.band_combo.setCurrentIndex(m.band_combo.findData(name))
            m._band_changed()
            m.quick_scan_button.click()
            self.wait_map_scan()
            rec = json.loads(Path(m.last_scan_path).read_text())
            self.assertEqual(rec["modulation"], mod, name)
            self.assertEqual(m.status_label.text().split(" ")[0], "Quick", m.status_label.text())
        # custom range on FM
        m.band_combo.setCurrentIndex(m.band_combo.findData("Custom"))
        m.mod_combo.setCurrentIndex(0)
        m.start_spin.setValue(95.0)
        m.end_spin.setValue(100.0)
        m._range_edited()
        m.deep_scan_button.click()
        self.wait_map_scan()
        rec = json.loads(Path(m.last_scan_path).read_text())
        self.assertEqual((rec["modulation"], rec["start_mhz"], rec["end_mhz"]), ("WBFM", 95.0, 100.0))
        self.assertTrue(all(95.0 <= s["freq_mhz"] <= 100.0 for s in rec["stations"]))
        self.assertEqual(Path(m.scan_combo.currentData()), Path(m.last_scan_path))


if __name__ == "__main__":
    unittest.main()
