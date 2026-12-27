"""v3.7: map-based Visual Station Identifier."""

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

from modules import location as loc
from modules import propagation as prop
from modules import station_db as sdb
from modules import station_history as hist

try:
    from PySide6.QtWidgets import QApplication
    from browser import RadioBrowserWindow
    from modules import map_view
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False

QTH = {"lat": 39.0, "lon": -88.0, "label": "test"}

FCC_SAMPLE = """Some header
|WAAA        |97.9  MHz |FM |250 |ND  |   |A  |-  |LIC    |SAMPLETOWN               |IL |US |BLH-1 |6.     kW |6.     kW |100.0 |100.0 |1 |N |39 |30 |0.0   |W |88  |0  |0.0   |LICENSEE   |  55 km | 34 mi |0 deg |150.  m|150.0  m|-  |-  |-  |  m|1 |a |b |
|KBBB        |97.9  MHz |FM |250 |ND  |   |C  |-  |LIC    |FARAWAY                  |MO |US |BLH-2 |100.   kW |100.   kW |100.0 |100.0 |2 |N |38 |0  |0.0   |W |90  |30 |0.0   |LICENSEE   |  55 km | 34 mi |0 deg |300.  m|300.0  m|-  |-  |-  |  m|1 |a |b |
|WDDD        |101.1 MHz |FM |266 |ND  |   |B  |-  |LIC    |NORTHTOWN                |IL |US |BLH-3 |50.    kW |50.    kW |100.0 |100.0 |3 |N |40 |30 |0.0   |W |88  |0  |0.0   |LICENSEE   |  55 km | 34 mi |0 deg |200.  m|200.0  m|-  |-  |-  |  m|1 |a |b |
|WXYZ        |92.5  MHz |FA |223 |ND  |   |A  |-  |USE    |ALLOCTOWN                |IL |US |-     |-      kW |-      kW |-     |-     |4 |N |39 |10 |0.0   |W |88  |10 |0.0   |LICENSEE   |  55 km | 34 mi |0 deg |-      m|-      m|-  |-  |-  |  m|0 |a |b |
"""


def fcc_list():
    return sdb.parse_fmq(FCC_SAMPLE)


class EnvCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_LOCATION": str(base / "loc.json"),
            "RADIO_BROWSER_MAP_CACHE": str(base / "map_cache"),
            "RADIO_BROWSER_HISTORY": str(base / "history"),
            "RADIO_BROWSER_SCANS": str(base / "scans"),
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
            "RADIO_BROWSER_SOURCE": "sim",
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()


class LocationTests(EnvCase):
    def test_no_default_initially_and_save_load_clear(self):
        self.assertIsNone(loc.load_default_location())
        self.assertTrue(loc.save_default_location(40.0, -89.0, "Somewhere"))
        d = loc.load_default_location()
        self.assertEqual((d["lat"], d["lon"], d["label"]), (40.0, -89.0, "Somewhere"))
        self.assertTrue(loc.clear_default_location())
        self.assertIsNone(loc.load_default_location())

    def test_latlon_parsing(self):
        self.assertEqual(loc.parse_latlon("39.8, -89.6"), (39.8, -89.6))
        self.assertEqual(loc.parse_latlon(" 39.8 -89.6 "), (39.8, -89.6))
        self.assertIsNone(loc.parse_latlon("Springfield, IL"))
        self.assertIsNone(loc.parse_latlon("120, 10"))

    def test_geocode_zip_city_and_coords(self):
        calls = []

        def getter(url, timeout=15):
            calls.append(url)
            if "zippopotam" in url:
                return json.dumps({"places": [{"place name": "Springfield", "state abbreviation": "IL",
                                               "latitude": "39.8", "longitude": "-89.6495"}]})
            return json.dumps([{"lat": "41.88", "lon": "-87.63", "display_name": "Chicago, Cook County, Illinois, US"}])

        self.assertAlmostEqual(loc.geocode("62701", getter)["lat"], 39.8)
        self.assertIn("zippopotam", calls[-1])
        city = loc.geocode("Chicago, IL", getter)
        self.assertAlmostEqual(city["lon"], -87.63)
        self.assertIn("nominatim", calls[-1])
        self.assertEqual(loc.geocode("10, 20", getter)["lat"], 10.0)
        with self.assertRaises(loc.GeocodeError):
            loc.geocode("", getter)

    def test_geocode_offline_error(self):
        def getter(url, timeout=15):
            raise OSError("no network")
        with self.assertRaises(loc.GeocodeError) as cm:
            loc.geocode("62701", getter)
        self.assertIn("offline", str(cm.exception))

    def test_auto_detect_parse(self):
        text = json.dumps({"status": "success", "city": "Ashburn", "region": "VA", "lat": 39.04, "lon": -77.49})
        d = loc.auto_detect(lambda url, timeout=12: text)
        self.assertEqual(d["label"], "Ashburn, VA (approx.)")
        with self.assertRaises(loc.GeocodeError):
            loc.auto_detect(lambda url, timeout=12: json.dumps({"status": "fail"}))

    def test_no_personal_location_hardcoded(self):
        root = Path(__file__).resolve().parent.parent
        for p in list((root / "modules").glob("*.py")) + [root / "browser.py", root / "modules" / "map_page.html"]:
            self.assertNotIn("effingham", p.read_text(encoding="utf-8").lower(), p.name)


class FccTests(EnvCase):
    def test_parse_fmq(self):
        st = fcc_list()
        self.assertEqual(len(st), 4)
        a = st[0]
        self.assertEqual(a["callsign"], "WAAA")
        self.assertEqual(a["freq_mhz"], 97.9)
        self.assertAlmostEqual(a["lat"], 39.5, places=4)
        self.assertAlmostEqual(a["lon"], -88.0, places=4)
        self.assertEqual(a["erp_kw"], 6.0)
        self.assertEqual(a["haat_m"], 150.0)
        self.assertEqual((a["city"], a["state"]), ("Sampletown", "IL"))
        self.assertEqual(a["pi"], sdb.callsign_to_pi("WAAA"))
        self.assertIsNone(st[3]["erp_kw"])

    def test_query_url(self):
        url = sdb.fcc_query_url(39.5, -88.25, 160)
        self.assertIn("list=4", url)
        self.assertIn("dlat2=39", url)
        self.assertIn("mlat2=30", url)
        self.assertIn("dlon2=-88", url)
        self.assertIn("mlon2=15", url)

    def test_fetch_cache_refresh_and_offline(self):
        calls = []

        def getter(url, timeout=40):
            calls.append(url)
            return FCC_SAMPLE

        d = sdb.fetch_fcc(39.0, -88.0, getter=getter)
        self.assertEqual(len(d["stations"]), 4)
        self.assertFalse(d["from_cache"])
        d = sdb.fetch_fcc(39.0, -88.0, getter=getter)
        self.assertTrue(d["from_cache"])
        self.assertEqual(len(calls), 1)
        sdb.fetch_fcc(39.0, -88.0, refresh=True, getter=getter)
        self.assertEqual(len(calls), 2)

        def fail(url, timeout=40):
            raise OSError("offline")
        d = sdb.fetch_fcc(39.0, -88.0, refresh=True, getter=fail)
        self.assertTrue(d["stale"])
        self.assertEqual(len(d["stations"]), 4)
        with self.assertRaises(sdb.FccError):
            sdb.fetch_fcc(10.0, 10.0, getter=fail)

    def test_pi_codes(self):
        self.assertEqual(sdb.callsign_to_pi("KBBB"), "12BF")
        self.assertEqual(sdb.callsign_to_pi("WAAA"), "54A8")
        self.assertEqual(sdb.callsign_to_pi("waaa-fm"), "54A8")
        self.assertIsNone(sdb.callsign_to_pi("W201BO"))
        self.assertIsNone(sdb.callsign_to_pi("CBLA"))
        pi = sdb.callsign_to_pi("KOA")
        self.assertEqual(pi, f"{4096 + 26 * 14:04X}")


class MatchPropagationTests(EnvCase):
    def scan(self):
        return {"threshold_db": 12.0, "timestamp_iso": "2026-12-24T12:00:00-06:00",
                "stations": [
                    {"freq_mhz": 97.9, "snr_db": 30.0, "signal_db": -40.0, "rds_pi": "54A8",
                     "rds_ps": "WAAA", "rds_rt": "Hi"},
                    {"freq_mhz": 101.1, "snr_db": 14.0, "signal_db": -60.0},
                    {"freq_mhz": 88.5, "snr_db": 13.0, "signal_db": -62.0}],
                "channels": [{"freq_mhz": 88.1, "snr_db": 1.0}]}

    def test_pi_match_beats_distance(self):
        sts = prop.match_scan(self.scan(), fcc_list(), QTH)
        by = {(s["callsign"], s["freq_mhz"]): s for s in sts}
        # PI 54A8 = WAAA, even though the matcher could pick by strength
        self.assertTrue(by[("WAAA", 97.9)]["heard"])
        self.assertEqual(by[("WAAA", 97.9)]["match"], "rds_pi")
        self.assertEqual(by[("WAAA", 97.9)]["match_confidence"], "high")
        self.assertFalse(by[("KBBB", 97.9)]["heard"])
        self.assertTrue(by[("WDDD", 101.1)]["heard"])
        self.assertEqual(by[("WDDD", 101.1)]["quality"], "Weak")
        unmatched = [s for s in sts if s["match"] == "unmatched"]
        self.assertEqual([s["freq_mhz"] for s in unmatched], [88.5])
        self.assertAlmostEqual(by[("WAAA", 97.9)]["distance_km"], 55.6, delta=1.0)
        self.assertEqual(by[("WAAA", 97.9)]["bearing_compass"], "N")
        # allocation records are not transmitters
        self.assertNotIn("WXYZ", [s["callsign"] for s in sts])

    def test_no_scan_all_unheard(self):
        sts = prop.match_scan(None, fcc_list(), QTH)
        self.assertTrue(sts)
        self.assertFalse(any(s["heard"] for s in sts))

    def test_geometry(self):
        self.assertAlmostEqual(sdb.haversine_km(0, 0, 0, 1), 111.19, delta=0.1)
        self.assertAlmostEqual(sdb.bearing_deg(0, 0, 1, 0), 0.0, delta=0.01)
        self.assertAlmostEqual(sdb.bearing_deg(0, 0, 0, 1), 90.0, delta=0.01)
        self.assertEqual(sdb.compass(359), "N")
        self.assertEqual(sdb.compass(226), "SW")

    def test_propagation_and_dx(self):
        scan = self.scan()
        scan["stations"][1]["snr_db"] = 20.0
        fcc = fcc_list()
        # move WDDD far north to make it DX
        for s in fcc:
            if s["callsign"] == "WDDD":
                s["lat"] = 41.1
        sts = prop.match_scan(scan, fcc, QTH)
        a = prop.analyze_propagation(sts, scan)
        self.assertEqual(a["heard_count"], 3)
        self.assertEqual(len(a["sectors"]), 8)
        self.assertEqual(a["best_direction"], "N")
        self.assertIn("WDDD", [d["callsign"] for d in a["dx"]])
        self.assertGreater(a["max_distance_km"], 200)
        self.assertIsNotNone(a["avg_snr_db"])
        self.assertGreater(prop.radio_horizon_km(300), prop.radio_horizon_km(30))
        self.assertGreater(prop.expected_score_db(50, 200, 20), prop.expected_score_db(50, 200, 100))

    def test_no_heard_no_directions(self):
        sts = prop.match_scan(None, fcc_list(), QTH)
        a = prop.analyze_propagation(sts, None)
        self.assertIsNone(a["best_direction"])
        self.assertIsNone(a["weakest_direction"])


class HistoryTests(EnvCase):
    def test_history_persistence(self):
        h = hist.load_history()
        self.assertEqual(h["stations"], {})
        matches = [{"heard": True, "freq_mhz": 97.9, "callsign": "WAAA", "city": "Sampletown",
                    "state": "IL", "snr_db": 30.0, "rds_ps": "WAAA", "rds_pi": "54A8"},
                   {"heard": False, "freq_mhz": 92.1, "callsign": "WEEE"}]
        self.assertTrue(hist.ingest_scan(h, "a.json", {"timestamp_iso": "2026-12-24T10:00:00"}, matches, QTH))
        self.assertFalse(hist.ingest_scan(h, "a.json", {}, matches, QTH))
        matches[0]["snr_db"] = 25.0
        hist.ingest_scan(h, "b.json", {"timestamp_iso": "2026-12-25T10:00:00"}, matches, QTH)
        self.assertTrue(hist.save_history(h))
        h2 = hist.load_history()
        st = hist.find_history(h2, 97.9, "WAAA")
        self.assertEqual(st["times_heard"], 2)
        self.assertEqual(st["best_snr_db"], 30.0)
        self.assertEqual(st["first_heard"], "2026-12-24T10:00:00")
        self.assertEqual(st["last_heard"], "2026-12-25T10:00:00")
        self.assertEqual(st["last_qth"]["lat"], 39.0)
        self.assertIsNone(hist.find_history(h2, 92.1, "WEEE"))
        hist.clear_history()
        self.assertEqual(hist.load_history()["stations"], {})


def pump(app, sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class MapUiTests(EnvCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        self.prompts = []
        self.patches = [
            mock.patch.object(map_view.LocationDialog, "exec", lambda dlg: self.prompts.append(1) or 0),
            mock.patch.object(map_view.MapView, "_ask_save_default",
                              lambda mv, location: mv.set_location(location, session_only=True)),
        ]
        for p in self.patches:
            p.start()
        self.win = RadioBrowserWindow()
        self.win.resize(1280, 800)
        self.win.show()
        self.win.map.network_enabled = False
        pump(self.app, 0.2)

    def tearDown(self):
        self.win.map.shutdown()
        self.win.close()
        pump(self.app, 0.1)
        for p in self.patches:
            p.stop()
        super().tearDown()

    def seed(self):
        cache = sdb.cache_path(39.0, -88.0)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"stations": fcc_list(), "fetched_iso": "x"}))

    def test_buttons_and_shortcut(self):
        self.assertEqual(self.win.map_action.shortcut().toString(), "Ctrl+Shift+M")
        self.assertEqual(self.win.tabs.plus_bar.map_button.text(), "Map")
        self.assertGreater(self.win.tabs.plus_bar.map_button.x(), self.win.tabs.plus_bar.scan_button.x())

    def test_location_neutral_startup_prompts(self):
        self.assertIsNone(self.win.map.qth)
        self.win.set_map_mode(True)
        pump(self.app, 0.1)
        self.assertTrue(self.win.is_map_mode())
        self.assertEqual(len(self.prompts), 1)
        self.assertIsNone(self.win.map.qth)
        self.assertIsNone(loc.load_default_location())

    def test_saved_default_used_without_prompt(self):
        loc.save_default_location(39.0, -88.0, "Saved place")
        self.win.set_map_mode(True)
        pump(self.app, 0.1)
        self.assertEqual(len(self.prompts), 0)
        self.assertEqual(self.win.map.qth["label"], "Saved place")

    def test_session_location_not_saved_and_change(self):
        self.win.map.set_location(QTH, session_only=True)
        self.assertIsNone(loc.load_default_location())
        self.win.map.set_location({"lat": 40.0, "lon": -89.0, "label": "New"}, session_only=False)
        self.assertEqual(loc.load_default_location()["label"], "New")
        self.win.map.handle_map_message("setloc:41.00000,-87.00000")
        self.assertAlmostEqual(self.win.map.qth["lat"], 41.0)

    def test_map_shows_fcc_and_scan_matches(self):
        self.seed()
        scans = Path(os.environ["RADIO_BROWSER_SCANS"])
        scans.mkdir(parents=True)
        rec = {"schema_version": 1, "timestamp_iso": "2026-12-24T12:00:00-06:00", "band": "fm",
               "scan_mode": "deep", "source": "sim", "threshold_db": 12.0,
               "stations": [{"freq_mhz": 97.9, "snr_db": 30.0, "rds_pi": "54A8", "rds_ps": "WAAA"}],
               "channels": []}
        (scans / "2026-12-24_120000_fm_deep.json").write_text(json.dumps(rec))
        self.win.set_map_mode(True)
        self.win.map.set_location(QTH, session_only=True)
        self.win.map.refresh_scans()
        self.win.map.scan_combo.setCurrentIndex(1)     # v3.7.2: startup is "No scan selected"
        self.win.map._scan_chosen(1)
        self.win.map.rebuild()
        pump(self.app, 0.5)
        m = self.win.map
        self.assertEqual(len(m.fcc), 4)
        self.assertEqual(m.scan_combo.count(), 2)
        heard = [s for s in m.stations if s["heard"]]
        self.assertEqual([s["callsign"] for s in heard], ["WAAA"])
        self.assertEqual(heard[0]["status"], "Strong")
        self.assertGreater(m.table.rowCount(), 0)
        self.assertIn("Heard: 1", m.summary_label.text())
        # history recorded once
        h = hist.load_history()
        self.assertEqual(hist.find_history(h, 97.9, "WAAA")["times_heard"], 1)
        m.rebuild()
        self.assertEqual(hist.find_history(hist.load_history(), 97.9, "WAAA")["times_heard"], 1)
        # filters
        m.filter_combo.setCurrentText("Heard in Scan")
        self.assertEqual(m.table.rowCount(), 1)
        m.filter_combo.setCurrentText("Unheard Nearby")
        self.assertGreaterEqual(m.table.rowCount(), 2)
        m.filter_combo.setCurrentText("All")
        # details + tune + preset
        m.select_station(heard[0]["id"])
        text = m.detail.text()
        for needle in ("WAAA", "97.9", "Distance", "Bearing", "ERP", "HAAT", "RDS"):
            self.assertIn(needle, text)
        m.handle_map_message("pin:" + heard[0]["id"])
        self.assertEqual(m.selected_id, heard[0]["id"])
        m.preset_button.click()
        self.assertIsNotNone(m.preset_store.get(97.9))
        m.tune_button.click()
        pump(self.app, 0.3)
        self.assertFalse(self.win.is_map_mode())
        self.assertEqual(self.win.current_tab().address, "rf.fm.97.9")

    def test_layer_toggles_and_offline_fallback_html(self):
        m = self.win.map
        m.layer_rays.setChecked(False)
        d = m.map_data()
        self.assertFalse(d["layers"]["rays"])
        self.assertTrue(d["layers"]["overlay"])
        html = m.map_html()
        self.assertNotIn("__DATA__", html)
        self.assertIn("offlineGrid", html)
        self.assertIn("/tiles/", html)
        self.assertNotIn("img.crossOrigin", html)
        m.tiles_check.setChecked(False)
        self.assertFalse(m.map_data()["online"])
        m.set_on_map_button.setChecked(True)
        self.assertTrue(m.map_data()["set_location_mode"])

    def test_views_exclusive(self):
        self.win.set_map_mode(True)
        self.win.set_scan_mode(True)
        self.assertTrue(self.win.is_scan_mode())
        self.assertFalse(self.win.map_action.isChecked())
        self.win.set_map_mode(True)
        self.assertTrue(self.win.is_map_mode())
        self.assertFalse(self.win.scan_action.isChecked())


if __name__ == "__main__":
    unittest.main()
