"""v3.8.4: recording settings log, RF zoom, audio waterfall, manual notch / high-cut,
FCC cache reuse."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from modules import station_db as sdb  # noqa: E402
from modules.am_dsp import AmDemodulator  # noqa: E402
from modules.audio_fx import AudioChain  # noqa: E402
from modules.audio_tone import ToneShaper  # noqa: E402
from modules.audio_waterfall import AudioWaterfallWidget  # noqa: E402
from modules.waterfall import WaterfallWidget  # noqa: E402
from rf_router import parse_address  # noqa: E402

app = QApplication.instance() or QApplication([])
FS = 48_000


def mouse(widget, kind, x, y, button=Qt.MouseButton.LeftButton, mods=Qt.KeyboardModifier.NoModifier):
    held = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
    ev = QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, held, mods)
    {QEvent.Type.MouseButtonPress: widget.mousePressEvent,
     QEvent.Type.MouseMove: widget.mouseMoveEvent,
     QEvent.Type.MouseButtonRelease: widget.mouseReleaseEvent}[kind](ev)


PRESS, MOVE, RELEASE = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
                        QEvent.Type.MouseButtonRelease)


def tone(hz, seconds=1.0, amp=0.3):
    t = np.arange(int(FS * seconds)) / FS
    return amp * np.sin(2 * np.pi * hz * t)


def power_at(x, hz):
    x = x[len(x) // 4:]
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    k = int(round(hz * len(x) / FS))
    return 20 * np.log10(spec[k - 2:k + 3].max() + 1e-12)


class ToneTests(unittest.TestCase):
    def run_blocks(self, shaper, x, size=3277):
        return np.concatenate([shaper.process(x[i:i + size]) for i in range(0, len(x), size)])

    def test_notch_removes_target_and_keeps_others(self):
        x = tone(1840) + tone(700) + tone(2600)
        s = ToneShaper()
        s.set_manual_notch(1840)
        y = self.run_blocks(s, x)
        self.assertGreater(power_at(x, 1840) - power_at(y, 1840), 20)
        for hz in (700, 2600):
            self.assertLess(abs(power_at(x, hz) - power_at(y, hz)), 1.0)

    def test_high_cut_rolls_off_hiss(self):
        x = np.random.default_rng(1).normal(0, 0.1, FS) + tone(1000)
        s = ToneShaper()
        s.set_high_cut(2500)
        y = self.run_blocks(s, x)
        spec = lambda a: np.sum(np.abs(np.fft.rfft(a[FS // 4:]))[int(4500 * .75):int(20000 * .75)] ** 2)
        self.assertLess(10 * np.log10(spec(y) / spec(x)), -30)
        self.assertLess(abs(power_at(x, 1000) - power_at(y, 1000)), 1.0)

    def test_stereo_shape_and_off_is_passthrough(self):
        x = np.column_stack((tone(900), tone(1200))).astype(np.float32)
        s = ToneShaper()
        self.assertIs(s.process(x), x)
        s.set_manual_notch(900)
        y = s.process(x)
        self.assertEqual((y.shape, y.dtype), (x.shape, x.dtype))
        self.assertGreater(power_at(x[:, 0], 900) - power_at(y[:, 0], 900), 20)
        self.assertLess(abs(power_at(x[:, 1], 1200) - power_at(y[:, 1], 1200)), 1.0)

    def test_am_demodulator_and_fm_chain_apply_the_filters(self):
        iq = (0.5 * (1 + tone(1500, 2.0, 0.6))).astype(np.complex128)
        plain, cut = AmDemodulator(), AmDemodulator()
        cut.set_manual_notch(1500)
        a, b = plain.process(iq), cut.process(iq)
        self.assertGreater(power_at(a[FS:], 1500) - power_at(b[FS:], 1500), 20)
        chain = AudioChain()
        chain.set_high_cut(2000)
        x = np.column_stack((tone(8000), tone(8000))).astype(np.float32)
        y = chain.process(x)
        self.assertGreater(power_at(x[:, 0], 8000) - power_at(y[:, 0], 8000), 30)


class ZoomTests(unittest.TestCase):
    def make(self):
        wf = WaterfallWidget(bins=2048)
        wf.am_mode = True
        wf.set_span(0.24)
        wf.resize(1000, 400)
        wf.set_center(1.05)
        return wf

    def test_round_trip_every_zoom_and_history_rows_kept(self):
        wf = self.make()
        frame = np.full(2048, -95.0)
        frame[1024] = -40
        wf.push_frame(frame)
        before = wf._buf.copy()
        for z in wf.ZOOMS:
            wf.set_zoom(z)
            self.assertAlmostEqual(wf.freq_from_x(500), 1.05)
            self.assertAlmostEqual(wf.freq_from_x(1000) - wf.freq_from_x(0), 0.24 / z)
            for x in (0, 123, 500, 999):
                self.assertAlmostEqual(wf._x_of(wf.freq_from_x(x)), x, places=6)
            self.assertTrue(all(wf.freq_from_x(0) - 1e-6 <= f <= wf.freq_from_x(1000) + 1e-6
                                for f in wf._tick_freqs()))
            self.assertGreaterEqual(len(wf._tick_freqs()), 3)
            wf.grab()
        self.assertEqual(wf.rows, 220)
        np.testing.assert_array_equal(before, wf._buf)

    def test_ctrl_wheel_zooms_and_plain_wheel_passes_through(self):
        wf = self.make()

        def wheel(dy, mods):
            ev = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, dy),
                             Qt.MouseButton.NoButton, mods, Qt.ScrollPhase.NoScrollPhase, False)
            wf.wheelEvent(ev)
            return ev

        wheel(120, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(wf.zoom, 2)
        self.assertFalse(wheel(120, Qt.KeyboardModifier.NoModifier).isAccepted())
        self.assertEqual(wf.zoom, 2)
        wheel(-120, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(wf.zoom, 1)

    def test_am_label_and_width_are_the_real_if_bandwidth(self):
        wf = self.make()
        for khz in (3, 5, 8, 10):
            wf.set_bandwidth_hz(khz * 1000)
            self.assertEqual(wf.passband_label(), f"{khz} kHz AM")
            for z in (1, 16):
                wf.set_zoom(z)
                x0, x1 = wf._edge_xs()
                self.assertAlmostEqual(x1 - x0, khz / (240 / z) * 1000, places=6)
        wf.set_bandwidth_hz(26_000)
        self.assertEqual(wf.passband_label(), "12 kHz AM")          # v3.8.5: free-form, max 12

    def test_drag_edge_snaps_and_sideband_clicks(self):
        wf = self.make()
        wf.set_zoom(8)
        wf.set_bandwidth_hz(10_000)
        dragged, modes = [], []
        wf.am_bandwidth_dragged.connect(dragged.append)
        wf.sideband_requested.connect(modes.append)
        mouse(wf, PRESS, wf._edge_xs()[1], 200)
        mouse(wf, MOVE, wf._x_of(1.05 + 0.0016), 200)
        mouse(wf, RELEASE, wf._x_of(1.05 + 0.0016), 200)
        self.assertEqual(dragged, [3.2])              # v3.8.5: exact width, no snapping
        mouse(wf, PRESS, 800, 200, Qt.MouseButton.RightButton)
        mouse(wf, PRESS, 200, 200, mods=Qt.KeyboardModifier.ShiftModifier)
        wf.set_demod_mode("SAM-USB")
        mouse(wf, PRESS, 800, 200, Qt.MouseButton.RightButton)
        badge = wf.sideband_badge_rect().center()
        mouse(wf, PRESS, badge.x(), badge.y())
        self.assertEqual(modes, ["SAM-USB", "SAM-LSB", "SAM", "SAM-LSB"])


class AudioWaterfallTests(unittest.TestCase):
    def make(self):
        w = AudioWaterfallWidget(fmax=5000, high_cut_min=800)
        w.resize(500, 300)
        self.notch, self.cut = [], []
        w.notch_changed.connect(self.notch.append)
        w.high_cut_changed.connect(self.cut.append)
        return w

    def test_spectrum_and_rows(self):
        w = self.make()
        w.feed(np.column_stack((tone(1840, 0.2), tone(1840, 0.2))))
        w.advance()
        self.assertEqual(w.rows_added, 1)
        self.assertLessEqual(abs(int(np.argmax(w.trace)) - w.column_of(1840)), 1)
        w.advance()
        self.assertEqual(w.rows_added, 2)
        w.grab()

    def test_click_right_click_and_drag(self):
        w = self.make()
        mouse(w, PRESS, 184, 200)
        mouse(w, RELEASE, 184, 200)
        self.assertEqual(self.notch, [1840.0])
        mouse(w, PRESS, 184, 200, Qt.MouseButton.RightButton)
        self.assertEqual(self.notch[-1], None)
        mouse(w, PRESS, w.handle_x(), 200)
        mouse(w, MOVE, 250, 200)
        self.assertEqual((self.cut[-1], w.high_cut_hz), (2500.0, 2500.0))
        mouse(w, MOVE, 10, 200)
        self.assertEqual(self.cut[-1], 800.0)
        mouse(w, MOVE, 499, 200)
        mouse(w, RELEASE, 499, 200)
        self.assertIsNone(self.cut[-1])
        self.assertEqual(len(self.notch), 2)      # dragging the handle never notches


class LogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        loc = d / "map_location.json"
        loc.write_text(json.dumps({"lat": 39.1, "lon": -88.5, "loop_angle": 0, "loop_overlay": True}))
        env = mock.patch.dict(os.environ, {"RADIO_BROWSER_RECORDINGS": str(d),
                                           "RADIO_BROWSER_LOCATION": str(loc),
                                           "RADIO_BROWSER_SOURCE": "sim",
                                           "RADIO_BROWSER_SETTINGS": str(d / "settings.json")})
        env.start()
        self.addCleanup(env.stop)
        self.dir = d

    def read_log(self):
        logs = list(self.dir.glob("*_settings.txt"))
        self.assertEqual(len(logs), 1)
        return logs[0].read_text(encoding="utf-8")

    def test_am_log_start_changes_and_end(self):
        from modules.am_tab import AmRadioTab
        from modules.presets import PresetStore
        tab = AmRadioTab(parse_address("rf.am.1050"), preset_store=PresetStore(self.dir / "p.json"))
        self.addCleanup(tab.stop)
        self.assertTrue(tab.start_recording(audio=True, iq=True))
        tab._user_change(bandwidth_khz=3)
        live = self.read_log()                      # flushed while still recording
        self.assertIn("IF BW: 5 kHz -> 3 kHz", live)
        self.assertNotIn("[End]", live)
        tab._user_change(dnr="High")
        tab.set_manual_notch(1840)
        tab.set_high_cut(2500)
        tab.volume_slider.setValue(33)
        tab.mute_check.setChecked(True)
        tab._user_change(demod="SAM-USB")
        self.assertEqual(tab.waterfall.demod_mode, "SAM-USB")
        summary = tab.stop_recording("stopped")
        self.assertIn("_settings.txt", summary)
        text = self.read_log()
        for want in ("Started: 20", "App version: " + __import__("version").__version__, "Station: AM 1050 kHz", "Frequency: 1050 kHz",
                     "RF gain: ", "Preset: AM Talk / News", "Audio sample rate: 48000 Hz",
                     "Loop orientation: N/S, 0 deg", ".wav", ".cu8", "Manual notch: Off -> 1840 Hz",
                     "Audio high-cut: Off -> 2500 Hz", "Mute: Off -> On", "-> 33%",
                     "Demod: AM -> SAM-USB", "[End]", "Total duration:", "Final SNR:",
                     "Stop reason: stopped"):
            self.assertIn(want, text)
        self.assertNotIn("39.1", text)              # never the home location
        self.assertRegex(text, r"\[\d\d:\d\d:\d\d \| \+00:\d\d\.\d\] Audio DNR: Medium -> High")
        stem = next(self.dir.glob("*.wav")).stem
        self.assertTrue((self.dir / f"{stem}_settings.txt").exists())

    def test_am_retune_is_logged_before_the_stop(self):
        from modules.am_tab import AmRadioTab
        from modules.presets import PresetStore
        tab = AmRadioTab(parse_address("rf.am.1050"), preset_store=PresetStore(self.dir / "p.json"))
        self.addCleanup(tab.stop)
        self.assertTrue(tab.start_recording())
        tab.tune_khz(1090)
        text = self.read_log()
        self.assertIn("Frequency: 1050 kHz -> 1090 kHz", text)
        self.assertIn("Stop reason: retuned", text)

    def test_fm_log(self):
        from modules.fm_tab import FmRadioTab
        from modules.presets import PresetStore
        from modules.settings import Settings
        tab = FmRadioTab(parse_address("rf.fm.97.9"), preset_store=PresetStore(self.dir / "p.json"),
                         settings=Settings(self.dir / "settings.json"), auto_start=False)
        self.addCleanup(tab.stop)
        # no dongle here: bypass the simulated-source blocker and record the audio path
        with mock.patch.object(tab, "_record_blocker", return_value=""):
            self.assertTrue(tab.start_recording(audio=True, iq=False))
        tab.set_bandwidth_hz(150_000)
        tab.set_manual_notch(3000)
        tab.set_high_cut(9000)
        tab.set_volume(20)
        tab._write_audio(np.zeros((4096, 2), np.float32))
        tab.stop_recording("stopped")
        text = self.read_log()
        for want in ("Station: FM 97.9 MHz", "Mode: FM", "Demod: WBFM", "Smart EQ: ",
                     "-> 150 kHz", "Manual notch: Off -> 3000 Hz", "Audio high-cut: Off -> 9000 Hz",
                     "-> 20%", "Stop reason: stopped"):
            self.assertIn(want, text)

    def test_monitor_log(self):
        from modules.monitor import MonitorEngine
        engine = MonitorEngine()
        engine.set_channels({1: (97_900_000, "fm"), 2: (98_500_000, "fm")}, {1: False, 2: True}, 1)
        engine.source, engine.worker = "rtl", mock.Mock()
        self.assertEqual(engine.start_recording(), "")
        engine.set_muted(2, False)
        engine.worker = None
        engine.stop_recording()
        text = self.read_log()
        self.assertIn("Mode: Monitor mix", text)
        self.assertIn("98.5MHz FM [muted]", text)
        self.assertIn("-> 97.9MHz FM, 98.5MHz FM", text)
        self.assertIn("[End]", text)

    def test_side_by_side_toggle(self):
        from modules.am_tab import AmRadioTab
        from modules.presets import PresetStore
        tab = AmRadioTab(parse_address("rf.am.1050"), preset_store=PresetStore(self.dir / "p.json"))
        self.addCleanup(tab.stop)
        tab.show()
        self.assertFalse(tab.audio_waterfall.isVisible())
        tab.panel.side_button.click()
        self.assertTrue(tab.audio_waterfall.isVisible())
        end = time.monotonic() + 5
        while tab.audio_waterfall.rows_added < 3 and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)
        self.assertGreaterEqual(tab.audio_waterfall.rows_added, 3)
        tab.audio_waterfall.notch_changed.emit(1200.0)
        self.assertEqual(tab._worker.pipeline.demod.tone.notch_hz, 1200.0)


HOME = (39.1200, -88.5400)


class FccCacheReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {"RADIO_BROWSER_MAP_CACHE": str(d),
                                           "RADIO_BROWSER_SCANS": str(d / "scans"),
                                           "RADIO_BROWSER_LOCATION": str(d / "loc.json"),
                                           "RADIO_BROWSER_HISTORY": str(d / "history.json")})
        env.start()
        self.addCleanup(env.stop)
        station = {"callsign": "WXYZ", "freq_mhz": 97.9, "service": "FM", "station_class": "B",
                   "status": "LIC", "city": "Town", "state": "IL", "country": "US", "erp_kw": 50,
                   "haat_m": 100, "lat": 39.5, "lon": -88.54, "licensee": "", "facility_id": "1",
                   "pi": None}
        r = sdb.DEFAULT_RADIUS_KM
        sdb.cache_path(*HOME, r).write_text(json.dumps(
            {"lat": HOME[0], "lon": HOME[1], "radius_km": r, "stations": [station]}))

    def no_network(self, *_a):
        raise AssertionError("network used")

    def test_nearby_cache_is_used_and_far_is_not(self):
        data = sdb.fetch_fcc(39.17, -88.58, getter=self.no_network)
        self.assertEqual(len(data["stations"]), 1)
        self.assertIsNone(sdb.load_cached_near(39.5, -88.54))

    def test_map_keeps_list_and_recomputes_distance(self):
        from modules.map_view import MapView
        import inspect
        kwargs = {"network_enabled": False} if "network_enabled" in inspect.signature(
            MapView).parameters else {}
        view = MapView(**kwargs)
        self.addCleanup(view.shutdown)
        view.network_enabled = False
        view.set_location({"lat": HOME[0], "lon": HOME[1], "label": "city"})
        self.assertEqual(len(view.fcc), 1)
        before = view.stations[0]
        d0, fcc = before["distance_km"], view.fcc
        view.set_location({"lat": 39.17, "lon": -88.58, "label": "street"})
        self.assertIs(view.fcc, fcc)
        self.assertEqual(view.stations[0]["callsign"], "WXYZ")
        self.assertLess(view.stations[0]["distance_km"], d0 - 3)
        self.assertAlmostEqual(view.stations[0]["bearing_deg"],
                               sdb.bearing_deg(39.17, -88.58, 39.5, -88.54), delta=0.2)
        view.set_location({"lat": 41.9, "lon": -87.6, "label": "far"})
        self.assertEqual(view.fcc, [])


if __name__ == "__main__":
    unittest.main()
