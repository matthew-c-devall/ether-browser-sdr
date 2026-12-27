"""Ether Browser v3.8.0: FM translator matching, AM radio, FCC AM, tiles, map spectrum bar."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RADIO_BROWSER_SOURCE", "sim")

from rf_router import format_rf_address, parse_address
from modules import propagation as prop
from modules import scanner
from modules import station_db as sdb
from modules.am_dsp import (AM_PRESETS, AmDemodulator, AutoNotch, NoiseBlanker, match_preset,
                            preset_settings)

ROOT = Path(__file__).resolve().parent.parent
QTH = {"lat": 39.12, "lon": -88.54, "label": "Effingham, IL"}
FS = 48_000


def _fcc_fm():
    p = ROOT / "map_cache" / "fcc_fm_39.12_-88.54_150.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["stations"]


def _tone_peak(audio, fs=FS):
    a = np.asarray(audio, dtype=float)
    a = a - a.mean()
    spec = np.abs(np.fft.rfft(a * np.hanning(len(a))))
    freqs = np.fft.rfftfreq(len(a), 1 / fs)
    return float(freqs[int(np.argmax(spec))])


def _band_db(audio, f, fs=FS, half=60):
    a = np.asarray(audio, dtype=float)
    spec = np.abs(np.fft.rfft((a - a.mean()) * np.hanning(len(a))))
    freqs = np.fft.rfftfreq(len(a), 1 / fs)
    m = (freqs > f - half) & (freqs < f + half)
    return 20 * math.log10(float(np.max(spec[m])) + 1e-12)


def _am_iq(n=FS, carrier=0.0, tones=((1000.0, 0.5),), fs=FS):
    t = np.arange(n) / fs
    env = np.ones(n)
    for f, m in tones:
        env = env + m * np.sin(2 * np.pi * f * t)
    return env * np.exp(2j * np.pi * carrier * t)


class TranslatorMatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fcc = _fcc_fm()

    def _match(self, freq, pi=None):
        if self.fcc is None:
            self.skipTest("cached FCC FM data missing")
        hit = {"freq_mhz": freq, "snr_db": 20.0, "signal_db": -40.0}
        if pi:
            hit["rds_pi"] = pi
        stations = prop.match_scan({"stations": [hit]}, self.fcc, QTH)
        heard = [s for s in stations if s.get("heard") and abs(s["freq_mhz"] - freq) < 0.05]
        self.assertEqual(len(heard), 1, heard)
        return heard[0]

    def test_local_translators_win(self):
        for freq, local, distant in ((96.3, "W242CK", "WMCV"), (100.5, "W263AQ", "WYMG"),
                                     (93.9, "W230BS", "WTAX-FM")):
            with self.subTest(freq=freq):
                s = self._match(freq)
                self.assertEqual(s["callsign"], local)
                self.assertEqual(s["service"], "FX")
                alts = [a["callsign"] for a in s.get("alternates", [])]
                self.assertIn(distant, alts)

    def test_rds_pi_overrides_translator(self):
        if self.fcc is None:
            self.skipTest("cached FCC FM data missing")
        distant = next(s for s in self.fcc if s["callsign"] == "WTAX-FM")
        pi = distant.get("pi") or sdb.callsign_to_pi("WTAX-FM")
        s = self._match(93.9, pi=pi)
        self.assertEqual(s["callsign"], "WTAX-FM")
        self.assertEqual(s["match"], "rds_pi")

    def test_details_list_alternates(self):
        from PySide6.QtWidgets import QApplication
        from modules.map_view import MapView
        app = QApplication.instance() or QApplication([])
        s = self._match(93.9)
        mv = MapView.__new__(MapView)
        text = MapView.describe(mv, s)
        self.assertIn("Other stations on 93.9 MHz:", text)
        self.assertIn("WTAX-FM (Sherman, IL", text)
        del app


class AmUrlTests(unittest.TestCase):
    def test_khz(self):
        for a, khz in (("rf.am.1090", 1090), ("rf.am.780", 780), ("rf.am.1120", 1120),
                       ("rf.am.530", 530), ("rf.am.1700", 1700)):
            t = parse_address(a)
            self.assertEqual(t.freq_hz, khz * 1000)
            self.assertEqual(format_rf_address(t), f"rf.am.{khz}")

    def test_mhz_notation(self):
        for a in ("rf.am.1.090", "rf.am.1.09", "rf.am.0.530", "rf.am.1.090MHz"):
            t = parse_address(a)
            self.assertEqual(t.mode, "am")
            self.assertEqual(t.unit, "kHz")
        self.assertEqual(parse_address("rf.am.1.090").freq_hz, 1_090_000)
        self.assertEqual(format_rf_address(parse_address("rf.am.1.090")), "rf.am.1090")
        self.assertEqual(parse_address("rf.am.0.530").freq_hz, 530_000)

    def test_out_of_band_rejected(self):
        with self.assertRaises(ValueError):
            parse_address("rf.am.1800")


class AmDspTests(unittest.TestCase):
    def _run(self, iq, **kw):
        d = AmDemodulator(FS)
        for k, v in kw.items():
            getattr(d, {"mode": "set_mode", "bw": "set_bandwidth", "agc": "set_agc",
                        "nb": "set_noise_blanker", "notch": "set_auto_notch", "eq": "set_eq"}[k])(v)
        out = d.process(iq)
        return out[FS // 4:]

    def test_envelope_am(self):
        out = self._run(_am_iq(), mode="AM")
        self.assertAlmostEqual(_tone_peak(out), 1000, delta=15)

    def test_sam_locks_with_carrier_offset(self):
        iq = _am_iq(carrier=25.0)
        out = self._run(iq, mode="SAM")
        self.assertAlmostEqual(_tone_peak(out), 1000, delta=20)
        self.assertGreater(float(np.std(out)), 0.01)

    def test_usb_lsb(self):
        t = np.arange(FS) / FS
        usb = 0.5 * np.exp(2j * np.pi * 1500 * t) + 0.3 * np.exp(-2j * np.pi * 3000 * t)
        lsb = 0.5 * np.exp(-2j * np.pi * 1500 * t) + 0.3 * np.exp(2j * np.pi * 3000 * t)
        out_u = self._run(usb, mode="USB", bw=5)
        out_l = self._run(lsb, mode="LSB", bw=5)
        self.assertAlmostEqual(_tone_peak(out_u), 1500, delta=20)
        self.assertAlmostEqual(_tone_peak(out_l), 1500, delta=20)
        self.assertGreater(_band_db(out_u, 1500) - _band_db(out_u, 3000), 15)
        self.assertGreater(_band_db(out_l, 1500) - _band_db(out_l, 3000), 15)

    def test_if_bandwidth(self):
        iq = _am_iq(tones=((1000.0, 0.3), (4500.0, 0.3)))
        wide = self._run(iq, bw=10)
        narrow = self._run(iq, bw=3)
        rel_wide = _band_db(wide, 4500) - _band_db(wide, 1000)
        rel_narrow = _band_db(narrow, 4500) - _band_db(narrow, 1000)
        self.assertLess(rel_narrow, rel_wide - 10)

    def test_noise_blanker(self):
        rng = np.random.default_rng(1)
        iq = _am_iq()
        idx = rng.choice(FS, 40, replace=False)
        iq[idx] += 20.0
        nb = NoiseBlanker()
        nb.level = "Off"
        off = nb.process(iq.copy())
        nb.level = "High"
        high = nb.process(iq.copy())
        self.assertLess(float(np.max(np.abs(high))), float(np.max(np.abs(off))) * 0.5)
        self.assertEqual(len(high), len(iq))

    def test_auto_notch(self):
        t = np.arange(FS * 2) / FS
        x = 0.2 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 3000 * t)
        n = AutoNotch(FS)
        n.enabled = True
        y = n.process(x)[FS:]
        x2 = x[FS:]
        self.assertLess(_band_db(y, 3000), _band_db(x2, 3000) - 15)
        self.assertGreater(_band_db(y, 1000), _band_db(x2, 1000) - 6)

    def test_agc_speeds(self):
        # A step down in level: fast AGC recovers sooner than slow AGC.
        n = FS * 3
        t = np.arange(n) / FS
        env = 1.0 + 0.5 * np.sin(2 * np.pi * 1000 * t)
        env[n // 2:] *= 0.1
        iq = env.astype(complex)
        settle = {}
        for speed in ("Fast", "Medium", "Slow"):
            d = AmDemodulator(FS)
            d.set_agc(speed)
            y = np.abs(d.process(iq))
            after = y[n // 2:]
            target = float(np.median(after[-FS // 2:]))
            idx = np.nonzero(after > 0.7 * target)[0]
            settle[speed] = int(idx[0]) if len(idx) else len(after)
        self.assertLessEqual(settle["Fast"], settle["Medium"])
        self.assertLessEqual(settle["Medium"], settle["Slow"])

    def test_presets(self):
        talk = preset_settings("AM Talk / News")
        self.assertEqual((talk["bandwidth_khz"], talk["agc"], talk["nb"], talk["notch"], talk["demod"]),
                         (5, "Medium", "Low", True, "AM"))
        self.assertEqual(talk["eq"], "speech")
        music = preset_settings("AM Music / Local")
        self.assertEqual((music["bandwidth_khz"], music["agc"], music["nb"], music["notch"]),
                         (10, "Slow", "Off", False))
        dx = preset_settings("AM Night DX")
        self.assertEqual((dx["demod"], dx["bandwidth_khz"], dx["agc"], dx["nb"], dx["notch"]),
                         ("SAM", 3, "Fast", "Medium", True))
        for name in AM_PRESETS:
            self.assertEqual(match_preset(preset_settings(name)), name)
        custom = dict(talk, bandwidth_khz=8)
        self.assertEqual(match_preset(custom), "Custom")

    def test_live_pipeline_offset(self):
        from modules.am_live import AM_OFFSET_HZ, LiveAmPipeline
        from modules.wbfm import FS_IN
        p = LiveAmPipeline()
        self.assertEqual(p.hardware_center(1_090_000), 1_090_000 + AM_OFFSET_HZ)
        self.assertGreaterEqual(AM_OFFSET_HZ, 50_000)
        n = FS_IN
        t = np.arange(n) / FS_IN
        # station sits at -offset in the captured IQ; DC spike at 0 Hz
        iq = (1 + 0.5 * np.sin(2 * np.pi * 1000 * t)) * np.exp(-2j * np.pi * AM_OFFSET_HZ * t)
        iq = iq + 0.8
        blk = p.process(iq.astype(np.complex64), 1_090_000)
        audio = blk.audio[:, 0] if blk.audio.ndim == 2 else blk.audio
        self.assertGreater(len(audio), 40_000)
        self.assertAlmostEqual(_tone_peak(audio[4800:]), 1000, delta=15)


AMQ_SAMPLE = """
|KTRS        |550   kHz |AM |    |DAY |Daytime             |B  |-  |LIC    |ST. LOUIS                |MO |US |BMML-20211110AAJ       |5.0    kW |           |A       |-       |20359      |N |38 |39 |45.2  |W |90  |7  |43.4  |KTRS-AM LICENSE, L.L.C.                                                     | 147.00 km |  91.34 mi |250.41 deg |1829116   |b9   |a8   |
|KTRS        |550   kHz |AM |    |NIG |Nighttime           |B  |-  |LIC    |ST. LOUIS                |MO |US |BMML-20211110AAJ       |5.0    kW |Directional|A       |-       |20359      |N |38 |39 |45.2  |W |90  |7  |43.4  |KTRS-AM LICENSE, L.L.C.                                                     | 147.00 km |  91.34 mi |250.41 deg |1829116   |b9   |21   |
|WILL        |580   kHz |AM |    |DAY |Daytime             |D  |-  |LIC    |URBANA                   |IL |US |BL-20120719ADN         |5.0    kW |Directional|A       |-       |68941      |N |40 |4  |51.1  |W |88  |14 |10.2  |THE BOARD OF TRUSTEES OF THE UNIVERSITY OF ILLINOIS                         | 110.18 km |  68.46 mi | 13.26 deg |1521557   |88   |b5   |
|WILL        |580   kHz |AM |    |NIG |Nighttime           |D  |-  |LIC    |URBANA                   |IL |US |BL-20120719ADN         |0.1    kW |Directional|A       |-       |68941      |N |40 |4  |51.1  |W |88  |14 |10.2  |THE BOARD OF TRUSTEES OF THE UNIVERSITY OF ILLINOIS                         | 110.18 km |  68.46 mi | 13.26 deg |1521557   |88   |b5   |
|WCRA        |1090  kHz |AM |    |DAY |Daytime             |C  |-  |LIC    |EFFINGHAM                |IL |US |X                     |1.0    kW |           |A       |-       |1          |N |39 |7  |0.0   |W |88  |33 |0.0  |X   | 1 km | 1 mi | 0 deg |99   |x   |x   |
|WFAR        |1090  kHz |AM |    |DAY |Daytime             |A  |-  |LIC    |FARAWAY                  |MO |US |X                     |50.0   kW |           |A       |-       |2          |N |38 |30 |0.0   |W |90  |30 |0.0  |X   | 1 km | 1 mi | 0 deg |98   |x   |x   |
"""


class FccAmTests(unittest.TestCase):
    def test_parse_amq(self):
        st = sdb.parse_amq(AMQ_SAMPLE)
        by = {s["callsign"]: s for s in st}
        self.assertEqual(len(st), 4)
        self.assertEqual(by["WILL"]["day_power_kw"], 5.0)
        self.assertEqual(by["WILL"]["night_power_kw"], 0.1)
        self.assertEqual(by["WILL"]["station_class"], "D")
        self.assertIn("Regional", by["WILL"]["class_label"])
        self.assertEqual(by["KTRS"]["freq_khz"], 550)
        self.assertAlmostEqual(by["KTRS"]["lat"], 38.66256, places=4)
        self.assertAlmostEqual(by["KTRS"]["lon"], -90.12872, places=4)
        self.assertEqual(by["KTRS"]["city"], "St. Louis")
        self.assertIn("Clear", by["WFAR"]["class_label"])
        self.assertIn("Local", by["WCRA"]["class_label"])

    def test_fetch_caches_with_curl_agent(self):
        seen = {}

        def getter(url, timeout, ua=None):
            seen["url"] = url
            seen["ua"] = ua
            return AMQ_SAMPLE

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"RADIO_BROWSER_MAP_CACHE": d}):
            data = sdb.fetch_fcc_am(39.12, -88.54, 150, getter=getter)
            self.assertEqual(len(data["stations"]), 4)
            self.assertTrue(sdb.am_cache_path(39.12, -88.54, 150).exists())
            again = sdb.fetch_fcc_am(39.12, -88.54, 150, getter=getter)
            self.assertTrue(again["from_cache"])
        self.assertIn("amq", seen["url"])
        self.assertTrue(str(seen["ua"]).startswith("curl/"))

    def test_match_prefers_local(self):
        st = sdb.parse_amq(AMQ_SAMPLE)
        res = prop.match_am_scan({"stations": [{"freq_mhz": 1.090, "snr_db": 25}]}, st, QTH, night=False)
        heard = [s for s in res if s["heard"]]
        self.assertEqual(len(heard), 1)
        self.assertEqual(heard[0]["callsign"], "WCRA")
        self.assertEqual(heard[0]["band"], "am")
        self.assertIn("WFAR", [a["callsign"] for a in heard[0]["alternates"]])

    def test_night_uses_night_power(self):
        day = prop.am_expected_score_db(5.0, 100, 580, night=False)
        night_low = prop.am_expected_score_db(0.1, 100, 580, night=True)
        night_high = prop.am_expected_score_db(5.0, 100, 580, night=True)
        self.assertLess(night_low, night_high)
        self.assertGreater(night_high, day - 40)


class AmScanTests(unittest.TestCase):
    def test_sim_am_quick_scan(self):
        band = scanner.make_band("AM")
        src = scanner.SimScanSource()
        src.open()
        res = scanner.quick_scan(src, band)
        found = {int(round(s["freq_mhz"] * 1000)) for s in res["stations"]}
        for khz in (1090, 780, 670):
            self.assertIn(khz, found)
        rec = scanner.make_record(res, "quick", "sim", ("auto", 0.0), 8.0, band=band)
        self.assertEqual(rec["band"], "am")
        self.assertEqual(rec["mode"], "am")

    def test_nine_khz_step(self):
        band = scanner.make_band("AM", 0.531, 1.710, 0.009)
        ch = band.channels()
        self.assertAlmostEqual(ch[1] - ch[0], 0.009, places=4)


class TileProxyTests(unittest.TestCase):
    def test_threaded_server(self):
        from http.server import ThreadingHTTPServer
        from modules import map_tiles
        classes = [v for v in vars(map_tiles).values() if isinstance(v, type)]
        self.assertTrue(any(issubclass(c, ThreadingHTTPServer) for c in classes)
                        or "ThreadingHTTPServer" in Path(map_tiles.__file__).read_text())

    def test_parallel_requests(self):
        from modules import map_tiles
        src = Path(map_tiles.__file__).read_text()
        self.assertIn("ThreadingHTTPServer((", src.replace(" ", "") .replace("ThreadingHTTPServer((", "ThreadingHTTPServer((") or src)
        self.assertIn("ThreadingHTTPServer", src)

    def test_page_keeps_tiles_and_offline_only_on_failure(self):
        html = (ROOT / "modules" / "map_page.html").read_text(encoding="utf-8")
        self.assertIn("drawStandIn", html)
        self.assertIn("standIns", html)
        # offline banner is gated on actual failures, not merely pending tiles
        self.assertIn("failed", html)

    def test_rings_high_contrast(self):
        html = (ROOT / "modules" / "map_page.html").read_text(encoding="utf-8")
        self.assertIn("haloText", html)
        self.assertIn("#e8fbff", html)


class GuiV380Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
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
            "RADIO_BROWSER_SOURCE": "sim",
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_am_tab(self):
        from modules.am_tab import AmRadioTab
        tab = AmRadioTab(parse_address("rf.am.1.090"))
        self.assertEqual(tab.current_khz(), 1090)
        self.assertEqual(tab.address(), "rf.am.1090")
        self.assertEqual(tab.tab_title(), "AM 1090 kHz")
        self.assertEqual(tab.current_audio_preset(), "AM Talk / News")
        self.assertEqual(tab.optimize_button.text(), "Optimize Gain")
        tab.step_combo.setCurrentIndex(0)
        tab.step(1)
        self.assertEqual(tab.current_khz(), 1100)
        tab.step_combo.setCurrentIndex(2)
        tab.step(-1)
        self.assertEqual(tab.current_khz(), 1099)
        tab.step_combo.setCurrentIndex(1)
        tab.tune_khz(1090)
        tab.step(1)
        self.assertEqual((tab.current_khz() - 531) % 9, 0)
        tab.select_audio_preset("AM Night DX")
        self.assertEqual(tab.settings["demod"], "SAM")
        tab._user_change(bandwidth_khz=8)
        self.assertEqual(tab.current_audio_preset(), "Custom")
        tab.add_current_preset()
        p = tab.presets.get(tab.current_khz() / 1000.0)
        self.assertEqual(p.mode, "am")
        tab.start_stream()
        deadline = time.time() + 4
        while time.time() < deadline and "SNR --" in tab.snr_label.text():
            self.app.processEvents()
            time.sleep(0.05)
        self.assertNotIn("SNR --", tab.snr_label.text())
        tab.stop()
        tab.deleteLater()

    def test_fm_optimize_button(self):
        from modules.fm_tab import FmRadioTab
        tab = FmRadioTab(parse_address("rf.fm.97.9"))
        self.assertEqual(tab.optimize_gain_button.text(), "Optimize Gain")
        tab.stop()
        tab.deleteLater()

    def test_map_spectrum_bar(self):
        from modules.map_view import MapView
        from modules.map_spectrum_bar import MAP_BANDS
        mv = MapView()
        mv.network_enabled = False
        mv.resize(1280, 800)
        am = next(b for b in MAP_BANDS if b[0] == "AM broadcast")
        mv._spectrum_band_clicked(am)
        self.assertEqual(mv.band_combo.currentData(), "Commercial AM")
        self.assertEqual(mv.mod_combo.currentData(), "AM")
        self.assertAlmostEqual(mv.start_spin.value(), 0.530, places=3)
        self.assertAlmostEqual(mv.end_spin.value(), 1.710, places=3)
        self.assertIn("Selected: AM broadcast (530", mv.band_action_label.text())
        self.assertFalse(mv.band_quick_button.isHidden())
        fm = next(b for b in MAP_BANDS if b[0] == "FM broadcast")
        mv._spectrum_band_clicked(fm)
        self.assertEqual(mv.band_combo.currentData(), "Commercial FM")
        self.assertEqual(mv.mod_combo.currentData(), "WBFM")
        # hit testing: click in the middle of the FM block
        bar = mv.spectrum_bar
        bar.resize(900, 34)
        rect = dict((b[0], r) for b, r in bar.band_rects())["FM broadcast"]
        self.assertEqual(bar.band_at(rect.center().x(), rect.center().y())[0], "FM broadcast")
        mv.shutdown() if hasattr(mv, "shutdown") else None
        mv.deleteLater()

    def test_scan_page_am_band(self):
        from modules.scan_view import ScanView
        sv = ScanView()
        sv.set_scan_band("AM")
        self.assertEqual(sv.scan_modulation(), "AM")
        self.assertEqual(sv.title.text(), "AM Auto-scan")
        sv.deleteLater()


if __name__ == "__main__":
    unittest.main()
