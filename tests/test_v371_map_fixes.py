"""v3.7.1: map pins/tiles fixes, layout, default sort, fast return to Map."""

import json
import os
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from modules import scanner as sc
from modules import station_db as sdb
from modules.map_tiles import MapTileServer, TileStore

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QHeaderView
    from browser import RadioBrowserWindow
    from modules import map_view
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32

FCC = [
    {"callsign": "WAAA", "freq_mhz": 97.9, "service": "FM", "station_class": "A", "status": "LIC",
     "city": "A", "state": "IL", "erp_kw": 6.0, "haat_m": 150.0, "lat": 39.4, "lon": -88.5, "pi": "54A8"},
    {"callsign": "WBBB", "freq_mhz": 101.1, "service": "FM", "station_class": "B", "status": "LIC",
     "city": "B", "state": "IL", "erp_kw": 20.0, "haat_m": 100.0, "lat": 38.9, "lon": -88.2, "pi": None},
    {"callsign": "WCCC", "freq_mhz": 107.9, "service": "FM", "station_class": "A", "status": "LIC",
     "city": "C", "state": "IL", "erp_kw": 3.0, "haat_m": 90.0, "lat": 39.2, "lon": -88.9, "pi": None},
]


class TileStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_download_cache_and_offline_reuse(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return PNG
        store = TileStore(fetcher=fetch, directory=Path(self.tmp.name))
        data, src = store.get("osm", 8, 66, 97)
        self.assertEqual((data, src), (PNG, "osm"))
        self.assertEqual(store.get("osm", 8, 66, 97)[1], "cache")
        self.assertEqual(len(calls), 1)
        self.assertTrue((Path(self.tmp.name) / "osm" / "8" / "66" / "97.png").exists())

    def test_falls_back_to_other_style_then_cache(self):
        def fetch(url):
            if "openstreetmap" in url:
                raise OSError("blocked")
            return PNG
        store = TileStore(fetcher=fetch, directory=Path(self.tmp.name))
        data, src = store.get("osm", 8, 1, 1)
        self.assertEqual(src, "dark")   # v3.7.2: CARTO needs a key now; dark canvas is the fallback

        def dead(url):
            raise OSError("offline")
        store.fetcher = dead
        data, src = store.get("osm", 8, 1, 1)
        self.assertEqual((data, src), (PNG, "cache"))
        self.assertIsNone(store.get("osm", 8, 5, 5)[0])

    def test_local_server_serves_page_and_tiles(self):
        store = TileStore(fetcher=lambda url: PNG, directory=Path(self.tmp.name))
        srv = MapTileServer(lambda: "<html>map</html>", store)
        try:
            page = urllib.request.urlopen(srv.url, timeout=5).read().decode()
            self.assertIn("map", page)
            tile = urllib.request.urlopen(srv.url + "tiles/osm/8/66/97.png", timeout=5)
            self.assertEqual(tile.read(), PNG)
            self.assertEqual(tile.headers["Content-Type"], "image/png")
        finally:
            srv.stop()


def pump(app, sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class MapFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_LOCATION": str(base / "loc.json"),
            "RADIO_BROWSER_MAP_CACHE": str(base / "map_cache"),
            "RADIO_BROWSER_HISTORY": str(base / "history"),
            "RADIO_BROWSER_SCANS": str(base / "scans"),
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
            "RADIO_BROWSER_SOURCE": "sim"})
        self.env.start()
        scans = base / "scans"
        scans.mkdir()
        rec = {"schema_version": 1, "timestamp_iso": "2026-12-24T13:36:35-06:00", "band": "fm",
               "scan_mode": "quick", "source": "sim", "threshold_db": 12.0, "channels": [],
               "stations": [{"freq_mhz": 97.9, "snr_db": 30.0, "rds_pi": "54A8"},
                            {"freq_mhz": 101.1, "snr_db": 18.0}]}
        (scans / "2026-12-24_133635_fm_quick.json").write_text(json.dumps(rec))
        self.prompts = mock.patch.object(map_view.LocationDialog, "exec", lambda dlg: 0)
        self.prompts.start()
        self.fcc_patch = mock.patch.object(
            sdb, "fetch_fcc", lambda lat, lon, r, refresh=False: (time.sleep(0.6) or
                                                                  {"stations": list(FCC), "message": "ok"}))
        self.fcc_patch.start()
        self.win = RadioBrowserWindow()
        self.win.resize(1400, 850)
        self.win.show()
        pump(self.app, 0.2)

    def tearDown(self):
        self.win.map.shutdown()
        self.win.close()
        pump(self.app, 0.1)
        self.fcc_patch.stop()
        self.prompts.stop()
        self.env.stop()
        self.tmp.cleanup()

    def js(self, code):
        out = {}
        self.win.map.web.page().runJavaScript(code, lambda v: out.setdefault("v", v))
        t = time.monotonic()
        while "v" not in out and time.monotonic() - t < 5:
            pump(self.app, 0.02)
        return json.loads(out["v"]) if out.get("v") else None

    def test_first_run_async_flow_draws_pins_rays_overlay(self):
        m = self.win.map
        self.assertIsNone(m.qth)
        self.win.set_map_mode(True)
        pump(self.app, 0.5)
        self.assertEqual(m.web.page().backgroundColor().name(), "#11161f")
        m.set_location({"lat": 39.1, "lon": -88.5, "label": "t"}, session_only=True)
        self.assertEqual(m.scan_combo.currentIndex(), 0)
        self.assertEqual(m.scan_combo.currentText(), "No scan selected")
        m.scan_combo.setCurrentIndex(1)
        m._scan_chosen(1)
        pump(self.app, 0.2)
        self.assertEqual(len(m.fcc), 0)          # still loading in background
        pump(self.app, 3.0)
        self.assertEqual(len(m.fcc), 3)
        st = self.js("debugState()")
        self.assertEqual(st["n"], 3)
        # v3.7.1 default: only stations heard in the scan are drawn
        self.assertFalse(m.layer_known.isChecked())
        self.assertEqual(m.filter_combo.currentText(), "Heard in Scan")
        self.assertEqual(st["pins"], 2)
        self.assertEqual(st["pinDraws"], 2)
        m.layer_known.setChecked(True)
        pump(self.app, 0.8)
        st = self.js("debugState()")
        self.assertEqual(st["pins"], 3)
        self.assertEqual(m.filter_combo.currentText(), "All")
        m.filter_combo.setCurrentText("Heard in Scan")
        m._filter_changed()
        pump(self.app, 0.8)
        self.assertFalse(m.layer_known.isChecked())
        self.assertEqual(self.js("debugState()")["pins"], 2)
        self.assertEqual(st["rays"], 2)
        self.assertGreater(st["wedges"], 0)
        self.assertEqual(st["lastError"], "")
        self.assertTrue(st["local"])
        self.assertEqual(m.console_errors, [])
        self.assertIsNotNone(m.tile_server)

    def test_tiles_load_through_local_server(self):
        m = self.win.map
        self.win.set_map_mode(True)
        m.set_location({"lat": 39.1, "lon": -88.5, "label": "t"}, session_only=True)
        pump(self.app, 6.0)
        st = self.js("debugState()")
        if st["tilesOk"] == 0:
            self.skipTest("no internet access to tile servers from this machine")
        self.assertNotIn("Offline", st["credit"])

    def test_layout_and_default_sort(self):
        m = self.win.map
        self.win.set_map_mode(True)
        m.set_location({"lat": 39.1, "lon": -88.5, "label": "t"}, session_only=True)
        m.scan_combo.setCurrentIndex(1)
        m._scan_chosen(1)
        pump(self.app, 3.0)
        sizes = m.splitter.sizes()
        self.assertGreater(sizes[0] / sum(sizes), 0.60)
        self.assertLess(sizes[0] / sum(sizes), 0.68)
        hh = m.table.horizontalHeader()
        self.assertEqual(hh.sectionResizeMode(6), QHeaderView.ResizeMode.Stretch)
        self.assertEqual(hh.sortIndicatorSection(), 3)
        self.assertEqual(hh.sortIndicatorOrder(), Qt.SortOrder.DescendingOrder)
        snr = [m.table.item(r, 3).data(Qt.ItemDataRole.UserRole) for r in range(m.table.rowCount())]
        self.assertEqual(snr, sorted(snr, reverse=True))
        self.assertEqual(m.table.item(0, 1).text(), "WAAA")

    def test_return_to_map_skips_rebuild_when_unchanged(self):
        m = self.win.map
        self.win.set_map_mode(True)
        m.set_location({"lat": 39.1, "lon": -88.5, "label": "t"}, session_only=True)
        pump(self.app, 3.0)
        before = m.rebuild_count
        m.table.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.win.set_map_mode(False)
        t = time.monotonic()
        self.win.set_map_mode(True)
        elapsed = time.monotonic() - t
        pump(self.app, 0.3)
        self.assertEqual(m.rebuild_count, before)
        self.assertLess(elapsed, 0.5)
        self.assertEqual(m.table.horizontalHeader().sortIndicatorSection(), 0)
        # a new scan file triggers a refresh
        time.sleep(0.01)
        scans = Path(os.environ["RADIO_BROWSER_SCANS"])
        (scans / "2026-12-24_140000_fm_quick.json").write_text(json.dumps(
            {"timestamp_iso": "2026-12-24T14:00:00-06:00", "scan_mode": "quick", "stations": [], "channels": []}))
        self.win.set_map_mode(False)
        self.win.set_map_mode(True)
        pump(self.app, 0.3)
        self.assertEqual(m.scan_combo.count(), 3)
        self.assertGreater(m.rebuild_count, before)

    def test_no_scan_starts_with_no_pins_and_hint(self):
        m = self.win.map
        for f in Path(os.environ["RADIO_BROWSER_SCANS"]).glob("*.json"):
            f.unlink()
        self.win.set_map_mode(True)
        m.set_location({"lat": 39.1, "lon": -88.5, "label": "t"}, session_only=True)
        pump(self.app, 3.0)
        self.assertIsNone(m.scan_record)
        st = self.js("debugState()")
        self.assertEqual(st["pins"], 0)
        self.assertEqual(st["rays"], 0)
        self.assertTrue(self.js("JSON.stringify(!!DATA.has_location && !DATA.has_scan)"))
        m.filter_combo.setCurrentText("All")
        m._filter_changed()
        pump(self.app, 0.8)
        self.assertTrue(m.layer_known.isChecked())
        self.assertEqual(self.js("debugState()")["pins"], 3)
        m.layer_known.setChecked(False)
        pump(self.app, 0.8)
        self.assertEqual(m.filter_combo.currentText(), "Heard in Scan")
        self.assertEqual(self.js("debugState()")["pins"], 0)

    def test_map_toolbar_paints_dark_background(self):
        self.win.set_map_mode(True)
        pump(self.app, 0.3)
        self.assertTrue(self.win.map.testAttribute(Qt.WidgetAttribute.WA_StyledBackground))


if __name__ == "__main__":
    unittest.main()
