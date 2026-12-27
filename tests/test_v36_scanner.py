"""v3.6: FM auto-scan engine, saved scans, Scan view, FM tab scroll fix, Home link fix."""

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

import numpy as np

from modules import scanner as sc

try:
    from PySide6.QtCore import QPoint, Qt, QUrl
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea
    from browser import RadioBrowserWindow, WELCOME_HTML, rf_address_from_link
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False

SIM_STATIONS = [93.9, 95.7, 97.9, 98.9, 100.5, 102.3]   # default threshold 12 dB (v3.6.1)


def pump(app, sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


class TempScans(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "scans"
        self.env = mock.patch.dict(os.environ, {"RADIO_BROWSER_SCANS": str(self.dir)})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()


class EngineTests(TempScans):
    def test_band_has_100_channels_and_hops_cover_it(self):
        ch = sc.FM_BAND.channels()
        self.assertEqual(len(ch), 100)
        self.assertEqual((ch[0], ch[-1], ch[1]), (88.1, 107.9, 88.3))
        centers = sc.hop_centers()
        self.assertTrue(12 <= len(centers) <= 16)
        for c in ch:
            self.assertTrue(any(abs(c - h) <= sc.USABLE_HALF_HZ / 1e6 + 1e-9 for h in centers), c)

    def test_am_band_can_be_parameterized(self):
        am = sc.Band("am", 540, 1700, 10)
        self.assertEqual(len(am.channels()), 117)

    def test_quick_scan_sim_finds_the_simulated_stations(self):
        src = sc.SimScanSource()
        src.open()
        res = sc.quick_scan(src)
        found = [s["freq_mhz"] for s in res["stations"]]
        self.assertEqual(found, SIM_STATIONS)
        self.assertEqual(len(res["channels"]), 100)
        self.assertAlmostEqual(res["band_noise_floor_db"], -95.0, delta=2.0)
        snr = {s["freq_mhz"]: s["snr_db"] for s in res["stations"]}
        self.assertEqual(max(snr, key=snr.get), 97.9)
        self.assertGreater(snr[97.9], snr[98.9])
        self.assertGreater(snr[98.9], snr[93.9])
        for c in res["channels"]:
            for key in ("freq_mhz", "signal_db", "noise_floor_db", "snr_db",
                        "channel_bw_khz", "adjacent_max_db"):
                self.assertIn(key, c)
            self.assertAlmostEqual(c["snr_db"], c["signal_db"] - c["noise_floor_db"], places=1)

    def test_threshold_changes_detection(self):
        src = sc.SimScanSource()
        src.open()
        low = sc.quick_scan(src, threshold_db=8.0)["stations"]
        high = sc.quick_scan(src, threshold_db=30.0)["stations"]
        self.assertLess(len(high), len(low))
        self.assertTrue(all(s["snr_db"] >= 30.0 for s in high))

    def test_deep_scan_sim_reads_stereo_and_rds(self):
        src = sc.SimScanSource()
        src.open()
        res = sc.quick_scan(src)
        sc.deep_scan(src, res)
        by = {s["freq_mhz"]: s for s in res["stations"]}
        self.assertEqual(by[97.9]["rds_ps"], "979 XFM")
        self.assertEqual(by[97.9]["rds_pi"], "54A8")
        self.assertIn("Rock", by[97.9]["rds_rt"])
        self.assertTrue(by[97.9]["stereo_pilot"])
        self.assertFalse(by[93.9]["stereo_pilot"])
        self.assertEqual(by[95.7]["rds_ps"], "")

    def test_cancel_stops_quick_scan_promptly(self):
        src = sc.SimScanSource()
        src.open()
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(sc.ScanCancelled):
            sc.quick_scan(src, cancel=cancel)

    def test_cancel_during_deep_scan(self):
        src = sc.SimScanSource()
        src.open()
        res = sc.quick_scan(src)
        cancel = threading.Event()
        threading.Timer(0.05, cancel.set).start()
        t = time.monotonic()
        with self.assertRaises(sc.ScanCancelled):
            sc.deep_scan(src, res, cancel=cancel)
        self.assertLess(time.monotonic() - t, 1.0)

    def test_welch_psd_places_tone_correctly(self):
        n = sc.FFT_N * 8
        t = np.arange(n)
        iq = np.exp(2j * np.pi * 300_000 / sc.SCAN_FS * t).astype(np.complex64)
        psd = sc.welch_psd_db(iq)
        f = (np.argmax(psd) - sc.FFT_N / 2) * sc.SCAN_FS / sc.FFT_N
        self.assertAlmostEqual(f, 300_000, delta=2000)


class LiveEngineTests(TempScans):
    """RTL-SDR path with a fake dongle that puts one station at 97.9 MHz."""

    def make_lib(self):
        from modules.wbfm import OFFSET_HZ, WbfmTestSignal
        from modules.rds import SimRdsFeeder
        from tests.fakes import FakeDevice, FakeLibrary

        class BandDevice(FakeDevice):
            def __init__(self):
                super().__init__(None)
                self.center = 0
                feeder = SimRdsFeeder(0x54A8, "979 XFM", "Hello RadioText")
                self.sig = WbfmTestSignal(offset_hz=OFFSET_HZ, noise=0.01,
                                          rds_bits=feeder.bits * 60, rds_level=0.06)
                self.rng = np.random.default_rng(1)

            def set_center_freq(self, hz):
                self.center = hz
                self.freqs.append(hz)

            def read_iq(self, n):
                x = self.sig.block(n)
                shift = 97.9e6 - (self.center + OFFSET_HZ)
                if abs(shift) > sc.SCAN_FS / 2:
                    x = np.zeros(n, np.complex64)
                else:
                    x = x * np.exp(2j * np.pi * shift / sc.SCAN_FS * np.arange(n))
                x = x + 0.02 * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
                return x.astype(np.complex64)

        lib = FakeLibrary()
        lib.device = BandDevice()
        return lib

    def test_live_quick_and_deep_scan_with_fake_dongle(self):
        lib = self.make_lib()
        src = sc.RtlScanSource(lambda: lib)
        src.open(("auto", 0.0))
        res = sc.quick_scan(src)
        self.assertEqual([s["freq_mhz"] for s in res["stations"]], [97.9])
        self.assertEqual(len(lib.device.gains), 1)
        sc.deep_scan(src, res, dwell_s=3.0)
        st = res["stations"][0]
        self.assertTrue(st["stereo_pilot"])
        self.assertEqual(st["rds_pi"], "54A8")
        self.assertEqual(st["rds_ps"], "979 XFM")
        self.assertIn("Hello", st["rds_rt"])
        src.close()
        self.assertTrue(lib.device.closed)

    def test_live_source_reports_missing_dongle(self):
        from tests.fakes import FakeLibrary
        src = sc.RtlScanSource(lambda: FakeLibrary(devices=0))
        with self.assertRaises(RuntimeError):
            src.open()


class StorageTests(TempScans):
    def record(self, mode="quick"):
        src = sc.SimScanSource()
        src.open()
        return sc.make_record(sc.quick_scan(src), mode, "sim", ("auto", 0.0), 8.0)

    def test_save_list_load_delete(self):
        self.assertEqual(sc.list_scans(), [])
        rec = self.record()
        p1 = sc.save_scan(rec)
        self.assertTrue(p1.name.endswith("_fm_quick.json"))
        self.assertEqual(p1.parent, self.dir)
        time.sleep(1.05)
        p2 = sc.save_scan(self.record("deep"))
        listed = sc.list_scans()
        self.assertEqual([e["path"] for e in listed], [p2, p1])
        loaded = sc.load_scan(p1)
        self.assertEqual(loaded["schema_version"], 1)
        self.assertEqual(loaded["band"], "fm")
        self.assertEqual(loaded["gain_db"], "auto")
        self.assertEqual(len(loaded["channels"]), 100)
        self.assertIn("timestamp_iso", loaded)
        csv_path = sc.export_csv(loaded, Path(self.tmp.name) / "x.csv")
        self.assertEqual(len(csv_path.read_text().splitlines()), 101)
        self.assertTrue(sc.delete_scan(p1))
        self.assertFalse(sc.delete_scan(p1))
        self.assertEqual(len(sc.list_scans()), 1)

    def test_manual_gain_saved_as_number(self):
        rec = sc.make_record(sc.quick_scan(_opened()), "quick", "rtlsdr", (28.0, 28.0), 8.0)
        self.assertEqual(rec["gain_db"], 28.0)

    def test_corrupt_files_skipped(self):
        self.dir.mkdir(parents=True)
        (self.dir / "bad.json").write_text("{nope")
        sc.save_scan(self.record())
        self.assertEqual(len(sc.list_scans()), 1)


def _opened():
    s = sc.SimScanSource()
    s.open()
    return s


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class QtBase(TempScans):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        self.ptmp = tempfile.TemporaryDirectory()
        self.penv = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_PRESETS": str(Path(self.ptmp.name) / "presets.json"),
            "RADIO_BROWSER_SOURCE": "sim"})
        self.penv.start()
        self.win = RadioBrowserWindow()
        self.win.resize(1280, 800)
        self.win.show()
        pump(self.app, 0.2)

    def tearDown(self):
        self.win.scan.shutdown()
        self.win.close()
        pump(self.app, 0.1)
        self.penv.stop()
        self.ptmp.cleanup()
        super().tearDown()

    def wait_scan(self, timeout=30):
        t = time.monotonic()
        while self.win.scan.is_scanning() and time.monotonic() - t < timeout:
            pump(self.app, 0.02)
        pump(self.app, 0.2)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class ScanViewTests(QtBase):
    def test_scan_button_and_shortcut_exist(self):
        self.assertEqual(self.win.scan_action.shortcut().toString(), "Ctrl+Shift+S")
        self.assertEqual(self.win.tabs.plus_bar.scan_button.text(), "Scan")
        m = self.win.tabs.plus_bar.monitor_button
        self.assertGreater(self.win.tabs.plus_bar.scan_button.x(), m.x())

    def test_quick_scan_ui_saves_and_shows_results(self):
        self.win.set_scan_mode(True)
        self.assertTrue(self.win.is_scan_mode())
        self.win.scan.start_scan("quick")
        self.assertFalse(self.win.scan.quick_button.isEnabled())
        self.wait_scan()
        self.assertTrue(self.win.scan.quick_button.isEnabled())
        self.assertEqual(self.win.scan.table.rowCount(), 6)
        self.assertEqual(len(list(self.dir.glob("*_fm_quick.json"))), 1)
        self.assertIn("6 stations", self.win.scan.status_label.text())
        self.assertEqual(self.win.scan.progress_bar.value(), 1000)

    def test_deep_scan_ui_shows_rds_names(self):
        self.win.set_scan_mode(True)
        self.win.scan.start_scan("deep")
        self.wait_scan()
        names = [self.win.scan.table.item(r, 1).text() for r in range(self.win.scan.table.rowCount())]
        self.assertTrue(any("979 XFM" in n for n in names))
        stereo = [self.win.scan.table.item(r, 5).text() for r in range(self.win.scan.table.rowCount())]
        self.assertIn("Mono", stereo)

    def test_cancel_button(self):
        self.win.set_scan_mode(True)
        self.win.scan.start_scan("deep")
        pump(self.app, 0.05)
        self.assertTrue(self.win.scan.cancel_button.isEnabled())
        self.win.scan.cancel_scan()
        self.wait_scan()
        self.assertEqual(self.win.scan.status_label.text(), "Scan cancelled")
        self.assertEqual(list(self.dir.glob("*.json")) if self.dir.exists() else [], [])

    def test_latest_scan_shown_on_open_history_and_delete(self):
        src = sc.SimScanSource()
        src.open()
        p1 = sc.save_scan(sc.make_record(sc.quick_scan(src), "quick", "sim", "auto", 8.0))
        time.sleep(1.05)
        rec = sc.make_record(sc.quick_scan(src), "quick", "sim", "auto", 20.0)
        rec["stations"] = rec["stations"][:3]
        p2 = sc.save_scan(rec)
        self.win.set_scan_mode(True)
        self.assertEqual(self.win.scan.record_path, p2)
        self.assertEqual(self.win.scan.table.rowCount(), 3)
        self.assertEqual(self.win.scan.history_combo.count(), 2)
        self.win.scan.history_combo.setCurrentIndex(1)
        self.win.scan._history_chosen(1)
        self.assertEqual(self.win.scan.record_path, p1)
        self.assertEqual(self.win.scan.table.rowCount(), 6)
        self.win.scan.delete_current()
        self.assertFalse(p1.exists())
        self.assertEqual(self.win.scan.record_path, p2)

    def test_sorting_by_snr(self):
        self.win.set_scan_mode(True)
        self.win.scan.start_scan("quick")
        self.wait_scan()
        t = self.win.scan.table
        t.sortItems(2, Qt.SortOrder.DescendingOrder)
        vals = [float(t.item(r, 2).text()) for r in range(t.rowCount())]
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertEqual(t.item(0, 0).text(), "97.9")
        t.sortItems(0, Qt.SortOrder.AscendingOrder)
        freqs = [float(t.item(r, 0).text()) for r in range(t.rowCount())]
        self.assertEqual(freqs, sorted(freqs))

    def _row(self, freq):
        return self.win.scan._row_for_freq(freq)

    def test_tune_button_opens_fm_tab(self):
        self.win.set_scan_mode(True)
        self.win.scan.start_scan("quick")
        self.wait_scan()
        row = self._row(97.9)
        btns = self.win.scan.table.cellWidget(row, 6).findChildren(QPushButton)
        [b for b in btns if b.text() == "Tune"][0].click()
        pump(self.app, 0.3)
        self.assertFalse(self.win.is_scan_mode())
        self.assertEqual(self.win.current_tab().address, "rf.fm.97.9")
        self.assertTrue(self.win.current_tab().radio.is_running())

    def test_double_click_tunes_and_reuses_existing_tab(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "rf.fm.98.9")
        self.win.set_scan_mode(True)
        self.win.scan.start_scan("quick")
        self.wait_scan()
        count = self.win.tabs.count()
        row = self._row(98.9)
        self.win.scan._double_clicked(row, 0)
        pump(self.app, 0.3)
        self.assertEqual(self.win.tabs.count(), count)
        self.assertIs(self.win.current_tab(), tab)
        self.assertAlmostEqual(tab.radio.current_mhz(), 98.9, places=1)

    def test_add_preset(self):
        self.win.set_scan_mode(True)
        self.win.scan.start_scan("deep")
        self.wait_scan()
        row = self._row(97.9)
        btn = [b for b in self.win.scan.table.cellWidget(row, 6).findChildren(QPushButton)
               if "Preset" in b.text() or b.text() == "Saved"][0]
        btn.click()
        self.assertEqual(btn.text(), "Saved")
        p = self.win.scan.preset_store.get(97.9)
        self.assertIsNotNone(p)
        self.assertEqual(p.label, "979 XFM")

    def test_dongle_handoff_pauses_active_fm_tab(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "rf.fm.97.9")
        radio = tab.radio
        if not radio.is_running():
            radio.start_stream()
        pump(self.app, 0.3)
        self.win.set_scan_mode(True)
        paused = []
        orig = radio.pause_for_monitor

        def spy():
            r = orig()
            paused.append(r)
            return r
        radio.pause_for_monitor = spy
        self.win._scan_started("rtlsdr")
        self.assertEqual(paused, [True])
        self.assertTrue(radio.is_suspended())
        self.win.set_scan_mode(False)
        pump(self.app, 0.2)
        self.assertFalse(radio.is_suspended())

    def test_monitor_and_scan_are_exclusive(self):
        self.win.set_scan_mode(True)
        self.win.set_monitor_mode(True)
        self.assertTrue(self.win.is_monitor_mode())
        self.assertFalse(self.win.scan_action.isChecked())
        self.win.set_monitor_mode(False)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class FmTabScrollTests(QtBase):
    def test_scroll_area_and_fits_at_760(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "rf.fm.97.9")
        radio = tab.radio
        self.win.resize(1280, 760)
        pump(self.app, 0.4)
        self.assertIsInstance(radio.scroll_area, QScrollArea)
        self.assertTrue(radio.scroll_area.widgetResizable())
        self.assertIs(radio.scroll_area.widget(), radio.body)
        self.assertEqual(radio.scroll_area.horizontalScrollBarPolicy(),
                         Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.assertEqual(radio.scroll_area.verticalScrollBar().maximum(), 0,
                         "FM tab should fit without scrolling at 760 px window height")
        rds = radio.rds_stack.parentWidget()
        bottom = rds.mapTo(radio.body, rds.rect().bottomLeft()).y()
        self.assertLessEqual(bottom, radio.scroll_area.viewport().height())

    def test_short_window_scrolls_instead_of_clipping(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "rf.fm.97.9")
        radio = tab.radio
        self.win.resize(1280, 600)
        pump(self.app, 0.4)
        self.assertGreater(radio.scroll_area.verticalScrollBar().maximum(), 0)
        self.win.resize(1280, 900)
        pump(self.app, 0.4)
        self.assertEqual(radio.scroll_area.verticalScrollBar().maximum(), 0)
        self.assertGreaterEqual(radio.waterfall.height(), 180)

    def test_arrow_keys_still_tune_after_waterfall_click(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "rf.fm.97.9")
        radio = tab.radio
        pump(self.app, 0.5)
        wf = radio.waterfall
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(wf.width() // 2, wf.height() // 2))
        pump(self.app, 0.3)
        before = radio.current_mhz()
        QTest.keyClick(wf, Qt.Key.Key_Right)
        pump(self.app, 0.3)
        self.assertAlmostEqual(radio.current_mhz(), before + 0.2, places=1)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class HomeLinkTests(QtBase):
    def test_home_link_uses_intercepted_https_href(self):
        self.assertIn('href="https://rf.invalid/rf.fm.97.9"', WELCOME_HTML)
        self.assertNotIn('href="rf.', WELCOME_HTML)
        self.assertEqual(rf_address_from_link(QUrl("https://rf.invalid/rf.fm.97.9")), "rf.fm.97.9")
        self.assertEqual(rf_address_from_link(QUrl("https://rf.invalid/rf.rpt.146.880?offset=-0.6")),
                         "rf.rpt.146.880?offset=-0.6")
        self.assertIsNone(rf_address_from_link(QUrl("https://example.com/rf.fm.97.9")))

    def test_clicking_home_link_opens_fm_without_blocked_page(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "home")
        pump(self.app, 1.0)
        view = tab.view
        result = {}
        view.page().runJavaScript(
            "var a=document.querySelector('a'); var r=a.getBoundingClientRect();"
            "JSON.stringify([r.left+r.width/2, r.top+r.height/2, a.href])",
            lambda v: result.setdefault("v", v))
        t = time.monotonic()
        while "v" not in result and time.monotonic() - t < 10:
            pump(self.app, 0.05)
        self.assertIn("v", result)
        x, y, href = json.loads(result["v"])
        self.assertEqual(href, "https://rf.invalid/rf.fm.97.9")
        target = view.focusProxy() or view
        pos = QPoint(int(x), int(y))
        QTest.mouseClick(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
        t = time.monotonic()
        while tab.radio is None and time.monotonic() - t < 5:
            pump(self.app, 0.05)
        pump(self.app, 0.3)
        self.assertIsNotNone(tab.radio, "clicking the Home link should open the FM tab")
        self.assertEqual(tab.address, "rf.fm.97.9")
        self.assertIsNone(tab.view, "the web view (and any blocked page) is replaced by the FM tab")
        self.assertEqual(tab.kind, "radio")

    def test_navigation_request_to_link_is_intercepted(self):
        tab = self.win.current_tab()
        self.win.navigate_tab(tab, "home")
        pump(self.app, 0.5)
        tab.view.load(QUrl("https://rf.invalid/rf.fm.97.9"))
        t = time.monotonic()
        while tab.radio is None and time.monotonic() - t < 5:
            pump(self.app, 0.05)
        self.assertIsNotNone(tab.radio)
        self.assertEqual(tab.address, "rf.fm.97.9")


if __name__ == "__main__":
    unittest.main()
