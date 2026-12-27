"""v3.8.5: free-form passband, map Scan Threshold, AM in Monitor view, AM RF gain, AM audio controls."""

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

from modules.am_dsp import AmDemodulator, ManualTone, match_preset, preset_settings   # noqa: E402
from modules.iq_replay import GAIN_STEPS_DB                              # noqa: E402
from modules.multichannel import AM_FADE, Channelizer, ParkState, in_window          # noqa: E402
from modules.wbfm import FS_IN                                           # noqa: E402

AUDIO_FS = 48_000
PRESS, MOVE, RELEASE = (QMouseEvent.Type.MouseButtonPress, QMouseEvent.Type.MouseMove,
                        QMouseEvent.Type.MouseButtonRelease)


def app():
    return QApplication.instance() or QApplication([])


def mouse(w, kind, x, y=200, mods=Qt.KeyboardModifier.NoModifier):
    button = Qt.MouseButton.LeftButton
    ev = QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, button, mods)
    {PRESS: w.mousePressEvent, MOVE: w.mouseMoveEvent, RELEASE: w.mouseReleaseEvent}[kind](ev)


def am_iq(stations, center_hz, n=131072, start=0, noise=0.002, seed=1):
    """stations: [(freq_hz, audio tone Hz, strength)]"""
    t = (np.arange(n) + start) / FS_IN
    rng = np.random.default_rng(seed)
    iq = rng.normal(0, noise, n) + 1j * rng.normal(0, noise, n)
    for f, tone, amp in stations:
        iq += amp * (1 + 0.6 * np.sin(2 * np.pi * tone * t)) * np.exp(2j * np.pi * (f - center_hz) * t)
    return iq.astype(np.complex64)


def tone_level(audio, hz):
    x = np.asarray(audio, dtype=np.float64)
    x = x[:, 0] if x.ndim == 2 else x
    w = np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x * w)) * 2 / np.sum(w)
    k = int(round(hz * len(x) / AUDIO_FS))
    return float(mag[max(0, k - 2):k + 3].max())


class PassbandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app()

    def test_am_filter_uses_the_exact_width(self):
        d = AmDemodulator()
        d.set_bandwidth(4.2)
        self.assertEqual(d.bandwidth_khz, 4.2)
        taps = d._chan.taps.copy()
        d.set_bandwidth(4)
        self.assertFalse(np.allclose(taps, d._chan.taps))
        response = np.abs(np.fft.fft(taps, 48_000))
        self.assertAlmostEqual(float(response[2100]), 0.5, delta=0.03)      # -6 dB at width / 2
        d.set_bandwidth(40)
        self.assertEqual(d.bandwidth_khz, 12)
        d.set_bandwidth(0.2)
        self.assertEqual(d.bandwidth_khz, 1)

    def test_same_width_keeps_filter_history(self):
        d = AmDemodulator()
        d.process(am_iq([(0, 1000, 0.5)], 0, n=4800))
        history = d._chan.zi.copy()
        d.set_bandwidth(d.bandwidth_khz)
        np.testing.assert_array_equal(history, d._chan.zi)

    def test_shift_drag_on_an_am_edge_stays_symmetric_and_narrow(self):
        from modules.waterfall import WaterfallWidget
        wf = WaterfallWidget()
        wf.am_mode = True
        wf.resize(1000, 400)
        wf.set_span(0.24)
        wf.set_center(1.05)
        wf.set_zoom(8)
        wf.set_bandwidth_hz(10_000)
        shift = Qt.KeyboardModifier.ShiftModifier
        mouse(wf, PRESS, wf._edge_xs()[1], mods=shift)
        mouse(wf, MOVE, wf._x_of(1.05 + 0.0037), mods=shift)
        mouse(wf, RELEASE, wf._x_of(1.05 + 0.0037), mods=shift)
        self.assertFalse(wf.is_asymmetric())
        self.assertAlmostEqual(wf.bandwidth_hz, 7400, delta=100)


class ToneTests(unittest.TestCase):
    def response(self, tone, hz):
        x = 0.1 * np.sin(2 * np.pi * hz * np.arange(48_000) / AUDIO_FS)
        tone.reset()
        y = tone.process(x)
        return 20 * np.log10(np.std(y[9600:]) / np.std(x[9600:]))

    def test_eq_bands_and_low_cut(self):
        t = ManualTone(AUDIO_FS)
        t.set_eq(12, 0, 0)
        self.assertGreater(self.response(t, 60), 10)
        self.assertLess(abs(self.response(t, 4000)), 1)
        t.set_eq(0, 12, 0)
        self.assertGreater(self.response(t, 1200), 11)
        t.set_eq(0, 0, -12)
        self.assertLess(self.response(t, 8000), -10)
        self.assertLess(abs(self.response(t, 200)), 1)
        t.set_eq(0, 0, 0)
        t.set_low_cut(400)
        self.assertLess(self.response(t, 100), -20)
        self.assertLess(abs(self.response(t, 2000)), 0.5)
        t.set_low_cut(None)
        self.assertAlmostEqual(self.response(t, 100), 0.0, places=6)

    def test_block_processing_is_seamless(self):
        x = np.random.default_rng(2).normal(0, 0.1, 9600)
        a, b = ManualTone(AUDIO_FS), ManualTone(AUDIO_FS)
        for t in (a, b):
            t.set_eq(6, -3, 4)
            t.set_low_cut(200)
        np.testing.assert_allclose(a.process(x), np.concatenate([b.process(p) for p in np.split(x, 8)]))


class MonitorDspTests(unittest.TestCase):
    CHANNELS = {"a": (1_090_000, "am"), "b": (1_050_000, "am")}

    PLAIN = dict(preset_settings("AM Talk / News"), dnr="Off", notch=False)   # steady test tones

    def setUp(self):
        self.park = ParkState(self.CHANNELS, {"a": False, "b": True}, focus="a")
        self.pos = 0

    def chunk(self):
        iq = am_iq([(1_090_000, 700, 0.3), (1_050_000, 1900, 0.3)], self.park.center_hz, start=self.pos)
        self.pos += len(iq)
        return iq

    def test_park_window_is_valid_for_the_am_band(self):
        for khz in (530, 1050, 1700):
            park = ParkState({"a": (khz * 1000, "am")}, {"a": False}, focus="a")
            self.assertGreaterEqual(park.center_hz, 500_000)
            self.assertTrue(in_window(khz * 1000, park.center_hz))

    def test_playing_am_channel_gives_its_own_audio_and_both_get_snr(self):
        c = Channelizer(self.park.center_hz, self.CHANNELS, muted={"a": False, "b": True},
                        am_settings={"a": self.PLAIN, "b": self.PLAIN})
        out = [c.process(self.chunk()) for _ in range(6)][-1]
        audio = out["a"]["audio"]
        self.assertEqual(audio.shape[1], 2)
        self.assertLess(abs(len(audio) - 131072 / 40), 2)
        self.assertGreater(tone_level(audio, 700), 0.1)
        self.assertLess(tone_level(audio, 1900), 0.01)
        self.assertIsNone(out["b"]["audio"])
        self.assertGreater(out["a"]["snr"], 30)
        self.assertGreater(out["b"]["snr"], 30)

    def test_switching_fades_out_the_old_tile_and_in_the_new(self):
        c = Channelizer(self.park.center_hz, self.CHANNELS, muted={"a": False, "b": True},
                        am_settings={"a": self.PLAIN, "b": self.PLAIN})
        for _ in range(5):
            c.process(self.chunk())
        kept = c.am["a"]
        c = Channelizer(self.park.center_hz, self.CHANNELS, muted={"a": True, "b": False}, previous=c,
                        am_settings={"a": self.PLAIN, "b": self.PLAIN})
        self.assertIs(c.am["a"], kept)                       # fades out with its own filter state
        out = c.process(self.chunk())
        self.assertAlmostEqual(float(out["a"]["audio"][-1, 0]), 0.0, places=6)
        self.assertEqual(float(out["b"]["audio"][0, 0]), 0.0)
        self.assertLess(float(np.abs(out["b"]["audio"][:AM_FADE // 10]).max()), 0.2)
        out = c.process(self.chunk())
        self.assertIsNone(out["a"]["audio"])
        self.assertGreater(tone_level(out["b"]["audio"], 1900), 0.1)

    def test_am_tab_settings_reach_the_monitor_demodulator(self):
        settings = dict(preset_settings("AM Night DX"), bandwidth_khz=4.2, bass=5)
        c = Channelizer(self.park.center_hz, self.CHANNELS, am_settings={"a": settings})
        d = c.am["a"].demod
        self.assertEqual((d.mode, d.bandwidth_khz, d.manual.gains["bass"]), ("SAM", 4.2, 5.0))

    def test_fm_channels_still_use_wbfm(self):
        c = Channelizer(98_000_000, {"f": (97_900_000, "fm"), "a": (1_090_000, "am")})
        self.assertEqual((list(c.demods), list(c.am)), (["f"], ["a"]))


class Base(unittest.TestCase):
    """Real window / tab, simulated radio, private settings folder."""

    def setUp(self):
        self.app = app()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        env = mock.patch.dict(os.environ, {"RADIO_BROWSER_SOURCE": "sim", "RADIO_BROWSER_DATA": self.dir.name,
                                           "RADIO_BROWSER_RECORDINGS": self.dir.name,
                                           **{f"RADIO_BROWSER_{n}": str(Path(self.dir.name) / n.lower())
                                              for n in ("LOCATION", "MAP_CACHE", "HISTORY", "SCANS",
                                                        "PRESETS", "SETTINGS")}})
        env.start()
        self.addCleanup(env.stop)

    def make_tab(self):
        from modules.am_tab import AmRadioTab
        from modules.presets import PresetStore
        from rf_router import parse_address
        tab = AmRadioTab(parse_address("rf.am.1090"), auto_start=False,
                         preset_store=PresetStore(Path(self.dir.name) / "p.json"))
        self.addCleanup(tab.deleteLater)
        self.addCleanup(tab.stop)
        return tab


class GainTests(Base):
    def test_list_fallback_hardware_steps_and_worker_calls(self):
        tab = self.make_tab()
        self.assertEqual(tab.gain_combo.count(), 1 + len(GAIN_STEPS_DB))
        self.assertEqual((tab.gain_combo.itemText(0), tab.gain_combo.itemText(tab.gain_combo.count() - 1)),
                         ("Auto", "49.6 dB"))
        worker = mock.Mock()
        tab._worker = worker
        tab.gain_combo.setCurrentIndex(tab.gain_combo.findText("28.0 dB"))
        worker.set_gain.assert_called_once_with(False, 28.0)
        self.assertEqual((tab.gain_auto(), tab.gain_db()), (False, 28.0))
        self.assertEqual(tab.log_settings()["RF gain"], "28.0 dB")
        tab.gain_combo.setCurrentIndex(0)
        worker.set_gain.assert_called_with(True, 28.0)
        tab._on_opened(tab._generation, "dongle", [0.0, 14.4, 49.6])
        self.assertEqual(tab.gain_combo.count(), 4)
        tab._worker = None

    def test_optimizer_result_updates_dropdown_without_a_second_call(self):
        tab = self.make_tab()
        worker = mock.Mock()
        tab._worker = worker
        tab._sweeping = True
        tab._on_sweep_done({"best": mock.Mock(gain_db=28.0), "cancelled": False})
        worker.set_gain.assert_called_once_with(False, 28.0)
        self.assertEqual(tab.gain_combo.currentText(), "28.0 dB")
        self.assertTrue(tab.gain_combo.isEnabled())
        tab._worker = None


class AudioControlTests(Base):
    def test_presets_drive_sliders_and_edits_become_custom(self):
        tab = self.make_tab()
        tab.open_audio_settings()
        dlg = tab._audio_dialog
        self.assertFalse(dlg.isModal())
        self.assertEqual((dlg.sliders["mid"].value(), dlg.readouts["low_cut"].text()), (2, "200 Hz"))
        tab.select_audio_preset("AM Music / Local")
        self.assertEqual((dlg.sliders["treble"].value(), dlg.readouts["low_cut"].text()), (-2, "Off"))
        dlg.sliders["bass"].setValue(6)
        self.assertEqual(tab.settings["bass"], 6)
        self.assertEqual(tab.current_audio_preset(), "Custom")
        dlg.flat_button.click()
        self.assertEqual([tab.settings[k] for k in ("bass", "mid", "treble")], [0, 0, 0])
        dlg.sliders["low_cut"].setValue(30)
        self.assertEqual(tab.settings["low_cut"], 300)
        tab.select_audio_preset("AM Talk / News")
        self.assertEqual(match_preset(tab.settings), "AM Talk / News")
        dlg.close()

    def test_high_cut_slider_and_waterfall_line_stay_in_step(self):
        tab = self.make_tab()
        tab.open_audio_settings()
        dlg = tab._audio_dialog
        dlg.sliders["high_cut"].setValue(50)
        self.assertEqual((tab.settings["high_cut"], tab.audio_waterfall.high_cut_hz), (2500.0, 2500.0))
        tab.audio_waterfall.set_high_cut(3000.0)
        tab.audio_waterfall.high_cut_changed.emit(3000.0)
        self.assertEqual((dlg.sliders["high_cut"].value(), dlg.readouts["high_cut"].text()), (60, "3000 Hz"))
        dlg.sliders["high_cut"].setValue(dlg.sliders["high_cut"].maximum())
        self.assertIsNone(tab.audio_waterfall.high_cut_hz)
        dlg.close()

    def test_custom_width_is_shown_logged_and_reaches_the_live_filter(self):
        tab = self.make_tab()
        tab.start_stream()
        self.assertTrue(tab.start_recording(audio=True, iq=False))
        tab._user_change(bandwidth_khz=4.2)
        self.assertEqual(tab.bw_label.text(), "Custom (4.2 kHz)")
        self.assertFalse(any(b.isChecked() for b in tab.bw_buttons.values()))
        self.assertEqual(tab._worker.pipeline.demod.bandwidth_khz, 4.2)
        tab.open_audio_settings()
        self.assertEqual(tab._audio_dialog.bw.currentText(), "Custom (4.2 kHz)")
        tab._audio_dialog.sliders["bass"].setValue(3)
        tab.stop_recording("stopped")
        text = next(Path(self.dir.name).rglob("*_settings.txt")).read_text(encoding="utf-8")
        self.assertIn("IF BW: 5 kHz -> 4.2 kHz", text)
        self.assertIn("Bass +3", text)
        tab.bw_buttons[8].click()
        self.assertEqual((tab.bw_label.text(), tab._audio_dialog.bw.currentText()), ("8 kHz", "8 kHz"))
        tab._audio_dialog.close()


class WindowTests(Base):
    def setUp(self):
        super().setUp()
        from browser import RadioBrowserWindow
        self.win = RadioBrowserWindow()
        self.addCleanup(self.win.close)

    def test_threshold_syncs_both_ways_and_is_used_by_map_scans(self):
        m, s = self.win.map, self.win.scan
        self.assertEqual(m.threshold_spin.value(), s.threshold_spin.value())
        self.assertEqual((m.threshold_spin.minimum(), m.threshold_spin.maximum(), m.threshold_spin.singleStep()),
                         (0.0, 60.0, 1.0))
        m.threshold_spin.setValue(21.0)
        self.assertEqual(s.threshold_spin.value(), 21.0)
        self.assertEqual(m.scan_settings()[2], 21.0)
        s.threshold_spin.setValue(7.5)
        self.assertEqual((m.threshold_spin.value(), m.scan_settings()[2]), (7.5, 7.5))

    def test_monitor_view_receives_am_tab_settings(self):
        self.win.navigate_tab(self.win.current_tab(), "rf.am.1090")
        tab = self.win.current_tab().radio
        tab._user_change(bandwidth_khz=4.2)
        self.win.set_monitor_mode(True)
        engine = self.win.monitor.engine
        self.assertEqual([s["bandwidth_khz"] for s in engine.am_settings.values()], [4.2])
        self.assertIn("am", [mode for _f, mode in engine.channels.values()])
        self.win.set_monitor_mode(False)


class MonitorRecordingTests(Base):
    def test_live_worker_plays_records_and_switches_am_tiles(self):
        import time
        from modules.monitor import MonitorEngine
        from tests.fakes import FakeLibrary
        engine = MonitorEngine()
        engine.library_factory = lambda: FakeLibrary()
        engine.set_channels({"a": (1_090_000, "am"), "b": (1_050_000, "am")}, {"a": False, "b": True},
                            focus_key="a", am_settings={"a": preset_settings("AM Talk / News")})
        engine.start("rtlsdr")
        self.addCleanup(engine.stop)
        failures = []
        engine.message.connect(failures.append)

        def pump(sec):
            end = time.monotonic() + sec
            while time.monotonic() < end:
                self.app.processEvents()
                time.sleep(0.01)

        pump(0.5)
        self.assertEqual(engine.start_recording(), "")
        pump(0.8)
        engine.set_muted("a", True)
        engine.set_muted("b", False)
        pump(0.8)
        self.assertTrue(engine.worker.isRunning())
        summary = engine.stop_recording()
        self.assertIn(".wav", summary)
        wav = next(Path(self.dir.name).rglob("*.wav"))
        self.assertGreater(wav.stat().st_size, 20_000)
        text = next(Path(self.dir.name).rglob("*_settings.txt")).read_text(encoding="utf-8")
        self.assertIn("1090kHz AM", text)
        self.assertIn("1050kHz AM", text)
        self.assertFalse([m for m in failures if "stopped" in m.lower()])


if __name__ == "__main__":
    unittest.main()
