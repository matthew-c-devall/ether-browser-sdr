"""v3.8.6: gain slider + clip badge, AM presets, Anti-Fade, SNR logging, long-distance lookup,
Station Hunt Mode, Delta dB, Station History + saved settings, replay and UI polish."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QPointF, Qt                                   # noqa: E402
from PySide6.QtGui import QMouseEvent                                    # noqa: E402
from PySide6.QtWidgets import QApplication                               # noqa: E402

from modules import dx, scan_compare as cmp, station_db as sdb, station_history as hist   # noqa: E402
from modules.am_dsp import (AM_PRESETS, IF_BANDWIDTHS_KHZ, AmDemodulator, match_preset,   # noqa: E402
                            preset_settings)
from modules.am_live import LiveAmPipeline                               # noqa: E402
from modules.antifade import AntiFade                                    # noqa: E402
from modules.recording_log import RecordingLog                           # noqa: E402
from modules.replay import ReplayBuffer                                  # noqa: E402
from rf_router import parse_address                                      # noqa: E402

FS = 48_000
QTH = {"lat": 39.12, "lon": -88.54, "label": "Home"}


def app():
    return QApplication.instance() or QApplication([])


def fcc(call, khz, lat, lon, night=50.0, cls="A", city="X", state="ZZ"):
    return {"callsign": call, "freq_khz": khz, "freq_mhz": khz / 1000, "lat": lat, "lon": lon,
            "city": city, "state": state, "status": "LIC", "country": "US", "band": "am",
            "service": "AM", "station_class": cls, "class_label": "", "day_power_kw": 50.0,
            "night_power_kw": night, "erp_kw": 50.0}


KSL = fcc("KSL", 1160, 40.78, -112.10, city="Salt Lake City", state="UT")
WYLL = fcc("WYLL", 1160, 41.65, -87.98, city="Chicago", state="IL", cls="B")
KOA = fcc("KOA", 850, 39.55, -104.79, city="Denver", state="CO")
DAYTIMER = fcc("WDAY", 1160, 35.0, -90.0, night=None, cls="D")


class Env(unittest.TestCase):
    def setUp(self):
        app()
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_LOCATION": str(self.base / "loc.json"),
            "RADIO_BROWSER_MAP_CACHE": str(self.base / "map_cache"),
            "RADIO_BROWSER_HISTORY": str(self.base / "history"),
            "RADIO_BROWSER_SCANS": str(self.base / "scans"),
            "RADIO_BROWSER_PRESETS": str(self.base / "presets.json"),
            "RADIO_BROWSER_RECORDINGS": str(self.base / "recordings"),
            "RADIO_BROWSER_SOURCE": "sim",
        })
        env.start()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(env.stop)

    def am_tab(self, khz=1470):
        from modules.am_tab import AmRadioTab
        tab = AmRadioTab(parse_address(f"rf.am.{khz}"), auto_start=False)
        self.addCleanup(tab.stop)
        return tab


# ---------------------------------------------------------------- Anti-Fade
def voice(n, seed=3):
    """Analytic 'program': positive-frequency tones across the voice range."""
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    a = sum(np.exp(2j * np.pi * (f * t + rng.random())) for f in (320, 510, 760, 1130, 1600, 2300))
    return 0.07 * a


def am_signal(n, g_usb=1.0, g_lsb=1.0, splash=None, noise=0.002, seed=5):
    a = voice(n)
    rng = np.random.default_rng(seed)
    x = 1.0 + 0.5 * (g_usb * a + g_lsb * np.conj(a))
    x = x + noise * (rng.normal(size=n) + 1j * rng.normal(size=n))
    if splash:
        spec = np.fft.fft(rng.normal(size=n) + 1j * rng.normal(size=n))
        f = np.fft.fftfreq(n, 1 / FS)
        lo, hi = (2700, 4800) if splash == "usb" else (-4800, -2700)
        spec[(f < lo) | (f > hi)] = 0
        burst = np.fft.ifft(spec)
        x = x + 0.25 * burst / np.std(burst)
    return x


def run(demod, x, block=2400):
    return np.concatenate([demod.process(x[i:i + block]) for i in range(0, len(x), block)])


def demodulator(antifade=True, mode="SAM"):
    d = AmDemodulator()
    d.set_mode(mode)
    d.set_bandwidth(10)
    d.set_antifade(antifade)
    return d


class AntiFadeTests(unittest.TestCase):
    N = FS * 3

    def test_clean_sidebands_are_combined_equally(self):
        d = demodulator()
        audio = run(d, am_signal(self.N))
        self.assertEqual(d.antifade.lean, "DSB")
        self.assertAlmostEqual(d.antifade.w_usb, 0.5, delta=0.05)
        self.assertTrue(np.all(np.isfinite(audio)))

    def test_splash_is_avoided_and_noise_drops(self):
        x = am_signal(self.N, splash="usb")
        d = demodulator()
        adaptive = run(d, x)
        self.assertEqual(d.antifade.lean, "LSB")
        plain = run(demodulator(antifade=False), x)

        def splash_power(a):
            seg = a[-FS:]
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
            return float(spec[2900:4700].sum())
        self.assertLess(splash_power(adaptive), 0.3 * splash_power(plain))
        other = demodulator()
        run(other, am_signal(self.N, splash="lsb"))
        self.assertEqual(other.antifade.lean, "USB")

    def test_faded_sideband_is_turned_down_and_recovers(self):
        d = demodulator()
        run(d, am_signal(self.N, g_usb=0.15, noise=0.01))
        self.assertEqual(d.antifade.lean, "LSB")
        run(d, am_signal(self.N * 2, noise=0.01))
        self.assertEqual(d.antifade.lean, "DSB")

    def test_weights_move_without_steps(self):
        fade = AntiFade(FS)
        fade.target = 1.0
        ramps = [fade.blend(np.zeros(1000, complex), 5000.0) for _ in range(20)]
        w = np.concatenate(ramps)
        self.assertLess(float(np.max(np.abs(np.diff(w)))), 1e-3)

    def test_deep_fade_smoothing_has_hysteresis_and_releases(self):
        fade = AntiFade(FS)
        tone = np.sin(2 * np.pi * 3500 * np.arange(2400) / FS)
        for _ in range(20):
            clear = fade.smooth(tone, 1.0)
        self.assertEqual(fade.amount, 0.0)
        for _ in range(40):
            faded = fade.smooth(tone, 0.15)          # -16 dB
        self.assertTrue(fade.engaged)
        self.assertGreater(fade.amount, 0.9)
        self.assertLess(np.std(faded), 0.3 * np.std(clear))
        fade.smooth(tone, 0.45)                       # -7 dB: between the thresholds
        self.assertTrue(fade.engaged)
        for _ in range(100):
            fade.smooth(tone, 1.0)
        self.assertFalse(fade.engaged)
        self.assertLess(fade.amount, 0.05)

    def test_ssb_modes_and_off_are_untouched(self):
        x = am_signal(FS)
        for mode in ("USB", "LSB"):
            np.testing.assert_allclose(run(demodulator(True, mode), x), run(demodulator(False, mode), x))
        d = demodulator(mode="AM")
        run(d, x)
        d.set_antifade(False)
        self.assertTrue(np.all(np.isfinite(run(d, x))))
        self.assertEqual(d.dnr.boost, 0.0)


# ---------------------------------------------------------------- AM tab
class PresetTests(Env):
    def test_two_new_presets(self):
        hifi, voice_ = AM_PRESETS["Local Hi-Fi"], AM_PRESETS["AM DX Voice"]
        self.assertEqual((hifi["demod"], hifi["bandwidth_khz"], hifi["agc"], hifi["dnr"], hifi["nb"],
                          hifi["notch"], hifi["low_cut"], hifi["high_cut"], hifi["bass"], hifi["mid"],
                          hifi["treble"]), ("AM", 10, "Medium", "Off", "Off", False, None, None, 0, 0, 0))
        self.assertEqual((voice_["demod"], voice_["bandwidth_khz"], voice_["agc"], voice_["dnr"],
                          voice_["nb"], voice_["notch"], voice_["low_cut"], voice_["high_cut"],
                          voice_["bass"], voice_["mid"], voice_["treble"]),
                         ("SAM", 4.5, "Slow", "High", "Off", False, 300, 2400, -6, 8, -4))
        self.assertIn(4.5, IF_BANDWIDTHS_KHZ)
        self.assertEqual(match_preset(preset_settings("AM DX Voice")), "AM DX Voice")

    def test_quick_buttons_apply_everywhere(self):
        tab = self.am_tab()
        tab.quick_preset_buttons["AM DX Voice"].click()
        self.assertEqual(tab.current_audio_preset(), "AM DX Voice")
        self.assertTrue(tab.bw_buttons[4.5].isChecked())
        self.assertEqual(tab.bw_label.text(), "4.5 kHz")
        self.assertEqual(tab.waterfall.bandwidth_hz, 4500)
        self.assertEqual(tab.audio_waterfall.low_cut_hz, 300)
        self.assertEqual(tab.audio_waterfall.high_cut_hz, 2400)
        self.assertEqual(tab.log_settings()["IF BW"], "4.5 kHz")
        tab.quick_preset_buttons["Local Hi-Fi"].click()
        self.assertEqual(tab.current_audio_preset(), "Local Hi-Fi")
        self.assertIsNone(tab.audio_waterfall.low_cut_hz)


class GainAndClipTests(Env):
    def test_slider_and_typed_values_snap_to_hardware_steps(self):
        tab = self.am_tab()
        g = tab.gain_control
        self.assertTrue(g.auto_check.isChecked())
        g.spin.setValue(20.0)
        self.assertFalse(tab.gain_auto())
        self.assertEqual(tab.gain_db(), 19.7)
        self.assertEqual(tab.gain_combo.currentText(), "19.7 dB")
        g.slider.setValue(g.slider.value() + 1)
        self.assertEqual(tab.gain_db(), 20.7)
        self.assertEqual(g.spin.value(), 20.7)
        g.auto_check.setChecked(True)
        self.assertTrue(tab.gain_auto())
        self.assertEqual(tab.log_settings()["RF gain"], "Auto")
        g.auto_check.setChecked(False)
        self.assertEqual(tab.gain_db(), 20.7)
        tab._fill_gains([0.0, 10.0, 30.0])
        g.spin.setValue(26.0)
        self.assertEqual(tab.gain_db(), 30.0)

    def test_pipeline_measures_rail_samples(self):
        pipe = LiveAmPipeline()
        iq = np.full(32768, 0.1 + 0.1j, np.complex64)
        iq[::10] = (254 - 127.5) / 127.5 + 0.1j
        self.assertAlmostEqual(pipe.display(iq, 1_470_000).adc_clip, 0.05, delta=0.001)

    def test_badge_levels(self):
        from modules.ui_widgets import ClipBadge
        app()
        b = ClipBadge()
        b.feed(0.0)
        self.assertEqual(b.text(), "")
        for _ in range(5):
            b.feed(0.03)
        self.assertEqual(b.level, "warn")
        self.assertIn("CLIP", b.text())
        b.feed(0.36)
        self.assertEqual(b.level, "bad")
        self.assertIn("Optimize Gain", b.toolTip())
        for _ in range(60):
            b.feed(0.0)
        self.assertEqual(b.level, "")


class AmTabMiscTests(Env):
    def test_antifade_toggle_reaches_the_live_demodulator(self):
        tab = self.am_tab()
        tab.start_stream()
        tab.antifade_check.setChecked(True)
        self.assertTrue(tab._worker.pipeline.demod.antifade_on)
        self.assertEqual(tab.log_settings()["Anti-Fade"], "On")
        tab.select_audio_preset("Local Hi-Fi")          # presets leave the toggle alone
        self.assertTrue(tab.antifade_check.isChecked())

        class Block:
            generation, spectrum_db, snr_db, adc_clip = tab._generation, np.zeros(2048), 12.0, 0.2
        tab._on_block(Block())
        self.assertEqual(tab.antifade_label.text(), "DSB")
        self.assertEqual(tab.clip_badge.level, "bad")

    def test_saved_recording_text_is_short_and_elided(self):
        tab = self.am_tab()
        tab.start_stream()
        self.assertTrue(tab.start_recording(audio=True, iq=True))
        summary = tab.stop_recording("stopped")
        self.assertIn(".cu8", summary)
        shown = tab.status_label.text()
        self.assertTrue(shown.startswith("Saved "))
        self.assertIn("(+IQ, log)", shown)
        self.assertNotIn(".cu8", shown)
        self.assertIn(".cu8", tab.status_label.toolTip())
        self.assertIn(".cu8", tab.rec_info.toolTip())
        tab.status_label.setText("x" * 400)
        tab.status_label.resize(120, 20)
        self.assertLess(len(tab.status_label.shown_text()), 60)
        self.assertEqual(tab.status_label.minimumWidth(), 40)

    def test_replay_buffer_loops_and_returns_to_live(self):
        r = ReplayBuffer(fs=1000, keep_s=8)
        for k in range(10):
            r.push(np.full((1000, 2), k / 10, np.float32))
        self.assertEqual(r.seconds(), 8.0)
        self.assertTrue(r.start(5.0))
        out = r.push(np.zeros((1000, 2), np.float32))
        self.assertAlmostEqual(float(out[500, 0]), 0.5)
        for _ in range(4):
            r.push(np.zeros((1000, 2), np.float32))
        self.assertFalse(r.playing)
        r.loop = True
        r.push(np.full((2000, 2), 0.3, np.float32))
        r.start(2.0)
        for _ in range(7):
            out = r.push(np.zeros((900, 2), np.float32))
        self.assertTrue(r.playing)
        self.assertGreater(float(np.abs(out).max()), 0)
        r.stop()
        live = np.ones((10, 2), np.float32)
        np.testing.assert_array_equal(r.push(live), live)

    def test_replay_button_mutes_live_until_stopped(self):
        tab = self.am_tab()
        heard = []
        tab.audio.write = heard.append
        tab._write_audio(np.full((FS, 2), 0.5, np.float32))
        tab.replay_button.click()
        self.assertIn("Stop", tab.replay_button.text())
        tab._write_audio(np.zeros((2400, 2), np.float32))
        self.assertGreater(float(heard[-1][1000, 0]), 0.4)
        tab.replay_button.click()
        tab._write_audio(np.zeros((2400, 2), np.float32))
        self.assertEqual(float(np.abs(heard[-1]).max()), 0.0)
        tab.tune_khz(1160)
        self.assertEqual(tab.replay.seconds(), 0.0)

    def test_low_and_high_cut_can_be_dragged(self):
        tab = self.am_tab()
        wf = tab.audio_waterfall
        wf.resize(500, 200)

        def mouse(kind, x):
            ev = QMouseEvent(kind, QPointF(x, 100), QPointF(x, 100), Qt.MouseButton.LeftButton,
                             Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            {QMouseEvent.Type.MouseButtonPress: wf.mousePressEvent,
             QMouseEvent.Type.MouseMove: wf.mouseMoveEvent,
             QMouseEvent.Type.MouseButtonRelease: wf.mouseReleaseEvent}[kind](ev)

        def drag(a, b):
            mouse(QMouseEvent.Type.MouseButtonPress, a)
            mouse(QMouseEvent.Type.MouseMove, b)
            mouse(QMouseEvent.Type.MouseButtonRelease, b)

        tab.set_low_cut(None)
        drag(4, 30)
        self.assertEqual(tab.settings["low_cut"], 300.0)
        self.assertIsNone(tab.settings.get("manual_notch"))
        drag(30, 1)
        self.assertIsNone(tab.settings["low_cut"])
        tab.set_high_cut(None)
        drag(495, 240)
        self.assertEqual(tab.settings["high_cut"], 2400.0)
        wf.grab()


# ---------------------------------------------------------------- SNR logging
class SnrLogTests(Env):
    def test_changes_trace_and_summary_carry_snr(self):
        now = [0.0]
        snr = [19.4]
        settings = {"IF BW": "5 kHz"}
        log = RecordingLog(self.base / "a_settings.txt", lambda: dict(settings), lambda: snr[0],
                           clock=lambda: now[0])
        log._timer.stop()
        now[0] = 3.2
        settings["IF BW"] = "4.5 kHz"
        log.check()
        for t, v in ((4.0, 21.0), (6.5, 25.0), (8.6, 17.0)):
            now[0], snr[0] = t, v
            log.check()
        log.stop("stopped")
        text = log.path.read_text(encoding="utf-8")
        self.assertIn("IF BW: 5 kHz -> 4.5 kHz  (SNR 19.4 dB)", text)
        self.assertIn("SNR 3 s after IF BW change: 25.0 dB", text)
        self.assertIn("[Signal]", text)
        self.assertEqual(len(log.samples), 4)
        self.assertIn("SNR min / max / avg: 17.0 / 25.0 / 20.2 dB (4 samples)", text)


# ---------------------------------------------------------------- long distance
class DxTests(Env):
    def scan_stations(self, khz=1160, fcc_local=()):
        from modules import propagation as prop
        rec = {"band": "am", "stations": [{"freq_mhz": khz / 1000, "snr_db": 14.0}]}
        return prop.match_am_scan(rec, list(fcc_local), QTH, night=True)

    def test_candidates_are_distance_and_bearing_tagged(self):
        rows = dx.candidates([KSL, WYLL, KOA, DAYTIMER], QTH, 1.16, night=True)
        self.assertEqual({r["callsign"] for r in rows}, {"KSL", "WYLL", "WDAY"})
        self.assertEqual(rows[-1]["callsign"], "WDAY")           # daytimer ranks last at night
        ksl = next(r for r in rows if r["callsign"] == "KSL")
        self.assertTrue(1150 < ksl["distance_mi"] < 1350)
        self.assertEqual(ksl["bearing_compass"], "WNW")

    def test_loop_orientation_changes_the_ranking(self):
        north = fcc("WNOR", 700, 49.0, -88.54)
        west = fcc("KWES", 700, 39.12, -101.4)
        for angle, first in ((0, "WNOR"), (90, "KWES")):
            rows = dx.candidates([north, west], QTH, 0.7, loop={"enabled": True, "angle": angle}, night=True)
            self.assertEqual(rows[0]["callsign"], first)

    def test_far_hit_is_named_but_marked_unconfirmed(self):
        st = self.scan_stations(850)
        self.assertEqual(st[0]["callsign"], "")
        dx.apply_dx(st, [KOA], QTH, hist.load_history(), night=True)
        self.assertEqual((st[0]["callsign"], st[0]["distant"], st[0]["snr_db"]), ("KOA", True, 14.0))
        record = {"timestamp_iso": "2026-12-25T19:00:00", "stations": []}
        h = hist.load_history()
        hist.ingest_scan(h, "s1", record, st, QTH)
        self.assertEqual([e["callsign"] for e in h["stations"].values()], [""])

    def test_local_priority_then_confirm_and_rule_out(self):
        st = self.scan_stations(1160, [WYLL])
        dx.apply_dx(st, [KSL, WYLL], QTH, hist.load_history(), night=True)
        self.assertEqual([s["callsign"] for s in st if s["heard"]], ["WYLL"])
        hist.confirm_station("am", dx.candidates([KSL], QTH, 1.16)[0], 14.0, QTH)
        st = self.scan_stations(1160, [WYLL])
        dx.apply_dx(st, [KSL, WYLL], QTH, hist.load_history(), night=True)
        heard = [s for s in st if s["heard"]]
        self.assertEqual((heard[0]["callsign"], heard[0]["confirmed"]), ("KSL", True))
        hist.set_ruled_out("am", 1.16, "KSL", True)
        hist.set_ruled_out("am", 1.16, "WYLL", True)
        st = self.scan_stations(1160, [WYLL])
        dx.apply_dx(st, [KSL, WYLL], QTH, hist.load_history(), night=True)
        self.assertEqual([s["callsign"] for s in st if s["heard"]], [""])

    def test_wide_list_is_downloaded_once_into_map_cache(self):
        line = ("|KSL          |1160 kHz |AM |-  |NIG |-  |A |-  |LIC |SALT LAKE CITY |UT |US |-  |"
                "50.   kW |-  |-  |-  |-  |N |40 |46 |46.00 |W |112 |6 |0.00 |LICENSEE |")
        calls = []

        def getter(url, timeout):
            calls.append(url)
            return line
        sdb.fetch_fcc_am(39.12, -88.54, dx.DX_RADIUS_KM, getter=getter)
        data = sdb.fetch_fcc_am(39.12, -88.54, dx.DX_RADIUS_KM, getter=getter)
        self.assertEqual(len(calls), 1)
        self.assertIn("dist=4500", calls[0])
        self.assertEqual(data["stations"][0]["callsign"], "KSL")
        self.assertTrue(list((self.base / "map_cache").glob("fcc_am_*_4500.json")))


# ---------------------------------------------------------------- Delta dB
def scan_record(ts, rows, am=True):
    return {"schema_version": 1, "timestamp_iso": ts, "scan_mode": "quick", "source": "sim",
            "band": "am" if am else "fm", "mode": "am" if am else "fm", "start_mhz": 0.53, "end_mhz": 1.71,
            "threshold_db": 8.0, "channels": [],
            "stations": [{"freq_mhz": f, "snr_db": s, "signal_db": -30.0} for f, s in rows]}


class CompareTests(Env):
    def write_scans(self):
        d = self.base / "scans"
        d.mkdir(exist_ok=True)
        old = scan_record("2026-12-25T18:00:00", [(1.16, 10.0), (0.85, 20.0)])
        new = scan_record("2026-12-25T19:00:00", [(1.16, 14.2), (0.85, 13.2), (1.47, 22.0)])
        (d / "scan_20261225_180000.json").write_text(json.dumps(old))
        (d / "scan_20261225_190000.json").write_text(json.dumps(new))
        return old, new

    def test_delta_values(self):
        old, new = self.write_scans()
        self.assertEqual(cmp.delta(new, old, 1.16, 14.2), 4.2)
        self.assertEqual(cmp.delta(new, old, 0.85, 13.2), -6.8)
        self.assertEqual(cmp.delta(new, old, 1.47, 22.0), "NEW")
        self.assertEqual(cmp.delta(new, None, 1.16, 14.2), "--")
        self.assertEqual(cmp.delta(new, dict(old, start_mhz=0.53, end_mhz=1.2), 1.47, 22.0), "--")
        self.assertEqual(cmp.delta_text(4.2), "+4.2")
        self.assertIs(cmp.previous_scan(new, "b", [{"path": "a", "record": old},
                                                   {"path": "b", "record": new}]), old)

    def test_scan_view_column_sorts_by_improvement(self):
        self.write_scans()
        from modules.scan_view import ScanView
        view = ScanView()
        view.refresh_history(select_latest=True)
        t = view.table
        t.sortItems(view.COL_DELTA, Qt.SortOrder.DescendingOrder)
        col = [t.item(r, view.COL_DELTA).text() for r in range(t.rowCount())]
        self.assertEqual(col, ["NEW", "+4.2", "-6.8"])
        self.assertEqual(t.horizontalHeader().visualIndex(view.COL_DELTA), 3)
        view.compare_combo.setCurrentIndex(1)                       # None
        view.show_record(view.record, view.record_path)
        self.assertEqual({t.item(r, view.COL_DELTA).text() for r in range(3)}, {"--"})


# ---------------------------------------------------------------- Station Map
class MapTests(Env):
    def map_view(self, scans=False):
        from modules.map_view import MapView
        if scans:
            CompareTests.write_scans(self)
        m = MapView()
        self.addCleanup(m.shutdown)
        m.network_enabled = False
        cache = sdb.am_cache_path(QTH["lat"], QTH["lon"], dx.DX_RADIUS_KM)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"lat": QTH["lat"], "lon": QTH["lon"], "stations": [KSL, WYLL, KOA]}))
        m.set_location(dict(QTH), session_only=True)
        return m

    def test_hunt_rule_out_confirm_exit(self):
        m = self.map_view()
        self.assertTrue(m.start_hunt(1.16))
        self.assertEqual({s["callsign"] for s in m.hunt_rows}, {"KSL", "WYLL"})
        self.assertEqual(m.table.rowCount(), 2)
        self.assertEqual(m.map_data()["view"], "hunt")
        self.assertEqual(m.hunt_button.text(), "Exit Hunt Mode")
        self.assertFalse(m.rule_button.isHidden())
        wyll = next(s["id"] for s in m.hunt_rows if s["callsign"] == "WYLL")
        m.select_station(wyll)
        m.rule_button.click()
        self.assertEqual(m._station(wyll)["status"], "Ruled out")
        self.assertEqual(m.rule_button.text(), "Restore")
        m.handle_map_message("menu:" + wyll)                 # right-click restores
        self.assertEqual(m._station(wyll)["status"], "Candidate")
        ksl = next(s["id"] for s in m.hunt_rows if s["callsign"] == "KSL")
        m.handle_map_message("pin:" + ksl)
        m.confirm_button.click()
        self.assertIsNone(m.hunt)
        self.assertEqual(hist.confirmed(hist.load_history(), "am", 1.16)["callsign"], "KSL")
        self.assertIn("Confirmed KSL", m.status_label.text())
        self.assertEqual(m.hunt_button.text(), "Hunt Mode")
        m.start_hunt(1.16)
        m.hunt_button.click()
        self.assertEqual(m.view_mode(), "scan")

    def test_history_view_plots_and_tunes_with_saved_settings(self):
        hist.confirm_station("am", dx.candidates([KSL], QTH, 1.16)[0], 14.0, QTH)
        hist.save_station_settings("am", 1.16, {"demod": "SAM", "bandwidth_khz": 4.5, "agc": "Slow",
                                                "dnr": "High", "gain_auto": False, "gain_db": 19.7})
        m = self.map_view()
        m.filter_combo.setCurrentText("Station History")
        self.assertEqual(m.view_mode(), "history")
        self.assertEqual(m.table.rowCount(), 1)
        row = m.history_rows[0]
        self.assertEqual((row["callsign"], row["status"]), ("KSL", "Confirmed"))
        self.assertGreater(row["distance_mi"], 1100)
        got, plain = [], []
        m.restore_requested.connect(lambda *a: got.append(a))
        m.tune_requested.connect(lambda *a: plain.append(a))
        m.select_station(row["id"])
        self.assertIn("BW 4.5 kHz", m.detail.text())
        m.tune_button.click()
        self.assertEqual((got[0][0], got[0][1], got[0][2]["gain_db"], plain), (1.16, "KSL", 19.7, []))
        m.filter_combo.setCurrentText("Heard in Scan")
        self.assertEqual(m.view_mode(), "scan")

    def test_compare_column_and_far_candidate_on_the_map(self):
        m = self.map_view(scans=True)
        m.refresh_scans()
        m.scan_combo.setCurrentIndex(1)                       # newest
        m._load_selected_scan()
        m.rebuild()
        calls = {m.table.item(r, 0).text(): (m.table.item(r, 1).text(), m.table.item(r, 7).text())
                 for r in range(m.table.rowCount())}
        self.assertEqual(calls["850"], ("KOA?", "-6.8"))
        self.assertEqual(calls["1470"][1], "NEW")
        self.assertEqual(m.analysis.get("dx"), [])
        m.compare_combo.setCurrentIndex(1)
        m._compare_changed()
        self.assertEqual({m.table.item(r, 7).text() for r in range(m.table.rowCount())}, {"--"})

    def test_threshold_box_is_wide_enough(self):
        m = self.map_view()
        self.assertGreaterEqual(m.threshold_spin.minimumWidth(), 96)


class SettingsTests(Env):
    def test_tracker_saves_changes_but_not_a_passing_retune(self):
        from modules.station_settings import SettingsTracker
        app()
        now, key, snap = [0.0], [("am", 1.16)], [{"agc": "Slow"}]
        t = SettingsTracker(lambda: key[0], lambda: dict(snap[0]), clock=lambda: now[0])
        t.timer.stop()
        t.poll()
        self.assertIsNone(hist.station_settings(hist.load_history(), "am", 1.16))
        now[0] = 9.0
        t.poll()                                           # first visit: remembered
        self.assertEqual(hist.station_settings(hist.load_history(), "am", 1.16), {"agc": "Slow"})
        key[0] = ("am", 0.85)
        t.poll()
        key[0], snap[0] = ("am", 1.16), {"agc": "Fast"}    # back with other settings
        t.poll()
        now[0] = 30.0
        t.poll()
        self.assertEqual(hist.station_settings(hist.load_history(), "am", 1.16), {"agc": "Slow"})
        snap[0] = {"agc": "Medium"}                         # the user changes something
        t.poll()
        self.assertEqual(hist.station_settings(hist.load_history(), "am", 1.16), {"agc": "Medium"})

    def test_am_tab_snapshot_round_trip(self):
        tab = self.am_tab()
        tab.select_audio_preset("AM DX Voice")
        tab.gain_control.spin.setValue(28.0)
        saved = tab.station_snapshot()
        tab.select_audio_preset("Local Hi-Fi")
        tab.gain_control.auto_check.setChecked(True)
        tab.restore_station_settings(saved)
        self.assertEqual(tab.station_snapshot(), saved)
        self.assertEqual(tab.current_audio_preset(), "AM DX Voice")

    def test_window_tunes_from_history_and_hunts_from_scan(self):
        from browser import RadioBrowserWindow
        app()
        win = RadioBrowserWindow()
        self.addCleanup(win.close)
        win.tune_from_history(1.16, "KSL", {"demod": "SAM", "bandwidth_khz": 4.5, "gain_auto": False,
                                            "gain_db": 19.7})
        radio = win.current_tab().radio
        self.assertEqual((radio.current_khz(), radio.settings["bandwidth_khz"], radio.gain_db()),
                         (1160, 4.5, 19.7))
        win.tune_from_history(97.9, "FM", {"gain_auto": False, "gain_db": 28.0, "bandwidth_hz": 120000})
        fm = win.current_tab().radio
        self.assertEqual((fm.gain_auto(), fm.bandwidth_hz()), (False, 120000))
        snap = fm.station_snapshot()
        fm.restore_station_settings(snap)
        self.assertEqual(fm.station_snapshot(), snap)
        win.map.network_enabled = False
        win.map.set_location(dict(QTH), session_only=True)
        win.hunt_from_scan(1.16)
        self.assertEqual(win.map.hunt, {"freq": 1.16, "mode": "am"})


if __name__ == "__main__":
    unittest.main()
