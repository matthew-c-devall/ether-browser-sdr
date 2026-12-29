"""v3.10.0 shortwave SSB (receive-only, test version)."""

import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RADIO_BROWSER_SOURCE"] = "sim"

import numpy as np

from modules.ssb_dsp import (HAM_BANDS, SsbDemodulator, band_for, default_sideband, format_mhz,
                             ssb_address)
from modules.ssb_live import LiveSsbPipeline
from modules.wbfm import FS_IN
from rf_router import parse_address

AUDIO_FS = 48_000
CHUNK = 131_072          # the worker's USB block (about 68 ms at 1.92 Msps)


def peak_hz(a, fs=AUDIO_FS):
    a = np.asarray(a, dtype=np.float64)
    a = a * np.hanning(len(a))
    sp = np.abs(np.fft.rfft(a))
    k = int(np.argmax(sp))
    d = 0.0
    if 0 < k < len(sp) - 1:
        d = 0.5 * (sp[k - 1] - sp[k + 1]) / (sp[k - 1] - 2 * sp[k] + sp[k + 1])
    return (k + d) * fs / len(a)


def amp_at(a, f, fs=AUDIO_FS):
    a = np.asarray(a, dtype=np.float64) * np.hanning(len(a))
    sp = np.abs(np.fft.rfft(a))
    k = int(round(f * len(a) / fs))
    return float(sp[max(0, k - 3):k + 4].max())


def run_pipe(sb, dial, signals, blocks=24, chunk=CHUNK, retune=None, retune_at=12):
    """signals: list of (absolute Hz, amplitude). Returns list of audio blocks."""
    p = LiveSsbPipeline()
    hw = p.hardware_center(dial)
    p.demod.set_mode(sb)
    out, pos = [], 0
    for b in range(blocks):
        if retune is not None and b == retune_at:
            new_hw = p.hardware_center(dial + retune)
            assert new_hw == hw, "small move should not move the dongle centre"
        t = (np.arange(chunk) + pos) / FS_IN
        pos += chunk
        iq = sum(a * np.exp(2j * np.pi * (f - hw) * t) for f, a in signals)
        out.append(p.demodulate(iq).audio[:, 0].astype(np.float64))
    return out


class AddressTests(unittest.TestCase):
    def test_10hz_survives_parsing(self):
        self.assertEqual(parse_address("rf.ssb.14.25001").freq_hz, 14_250_010)
        self.assertEqual(parse_address("rf.ssb.7.12345").freq_hz, 7_123_450)
        self.assertEqual(ssb_address(14_250_010), "rf.ssb.14.25001")
        self.assertEqual(format_mhz(14_250_010), "14.25001 MHz")


class DemodAccuracyTests(unittest.TestCase):
    def test_usb_1000hz_tone(self):
        a = np.concatenate(run_pipe("USB", 14_250_000, [(14_251_000, 0.2)]))
        self.assertAlmostEqual(peak_hz(a[AUDIO_FS:]), 1000.0, delta=10.0)

    def test_lsb_is_mirrored(self):
        a = np.concatenate(run_pipe("LSB", 7_200_000, [(7_199_000, 0.2)]))
        self.assertAlmostEqual(peak_hz(a[AUDIO_FS:]), 1000.0, delta=10.0)
        # a tone above the LSB dial is on the wrong side and is rejected
        b = np.concatenate(run_pipe("LSB", 7_200_000, [(7_199_000, 0.2), (7_201_500, 0.2)]))
        b = b[AUDIO_FS:]
        self.assertGreater(20 * np.log10(amp_at(b, 1000) / amp_at(b, 1500)), 40.0)

    def test_opposite_sideband_suppressed_40db(self):
        a = np.concatenate(run_pipe("USB", 14_250_000, [(14_251_000, 0.2), (14_248_500, 0.2)]))[AUDIO_FS:]
        self.assertGreater(20 * np.log10(amp_at(a, 1000) / amp_at(a, 1500)), 40.0)

    def test_tune_up_100hz_shifts_tone_correctly(self):
        usb = run_pipe("USB", 14_250_000, [(14_251_000, 0.2)], retune=100)
        self.assertAlmostEqual(peak_hz(np.concatenate(usb[-6:])), 900.0, delta=10.0)
        lsb = run_pipe("LSB", 7_200_000, [(7_199_000, 0.2)], retune=100)
        self.assertAlmostEqual(peak_hz(np.concatenate(lsb[-6:])), 1100.0, delta=10.0)

    def test_block_boundaries_have_no_clicks(self):
        for chunk in (CHUNK, 65_536, 49_159):
            blocks = run_pipe("USB", 14_250_000, [(14_251_000, 0.2)], blocks=20, chunk=chunk,
                              retune=100, retune_at=10)
            a = np.concatenate(blocks)
            start = AUDIO_FS // 2
            d = np.abs(np.diff(a[start:]))
            limit = 1.6 * np.max(np.abs(np.diff(0.75 * np.sin(2 * np.pi * 1000 * np.arange(4800) / AUDIO_FS))))
            self.assertLess(float(d.max()), limit, f"click with chunk {chunk}")
            edges = np.cumsum([len(b) for b in blocks])[:-1]
            for e in edges:
                if e > start:
                    self.assertLess(float(np.abs(a[e] - a[e - 1])), limit)

    def test_speech_agc_does_not_pump_noise_between_words(self):
        fs = AUDIO_FS
        t = np.arange(fs * 4) / fs
        env = np.zeros_like(t)
        for s in range(4):
            env[(t >= s) & (t < s + 0.4)] = 1.0
        rng = np.random.default_rng(3)
        x = 0.05 * env * np.exp(2j * np.pi * 1000 * t) + 0.0005 * (rng.normal(size=len(t)) + 1j * rng.normal(size=len(t)))
        d = SsbDemodulator()
        d.set_mode("USB")
        y = d.process(x)
        voice = np.sqrt(np.mean(y[int(2.1 * fs):int(2.35 * fs)] ** 2))
        gap = np.sqrt(np.mean(y[int(2.7 * fs):int(2.95 * fs)] ** 2))
        self.assertLess(gap, voice / 20)


class BandTests(unittest.TestCase):
    def test_band_buttons(self):
        expect = {
            "160 m": (1_900_000, "LSB"), "80 m": (3_900_000, "LSB"), "60 m": (5_357_500, "USB"),
            "40 m": (7_200_000, "LSB"), "20 m": (14_250_000, "USB"), "17 m": (18_130_000, "USB"),
            "15 m": (21_300_000, "USB"), "12 m": (24_950_000, "USB"), "10 m": (28_400_000, "USB"),
        }
        self.assertEqual({b[0] for b in HAM_BANDS}, set(expect))
        for name, _lo, _hi, hz, sb in HAM_BANDS:
            self.assertEqual((hz, sb), expect[name])
            self.assertEqual(default_sideband(hz), sb)

    def test_near_bands(self):
        self.assertEqual(default_sideband(3_750_000), "LSB")
        self.assertEqual(default_sideband(5_000_000), "USB")
        self.assertEqual(default_sideband(14_180_000), "USB")
        self.assertEqual(default_sideband(10_120_000), "LSB")   # nearest voice band is 40 m
        self.assertEqual(band_for(7_150_000)[0], "40 m")


class TabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["RADIO_BROWSER_SETTINGS"] = os.path.join(self.tmp.name, "settings.json")

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, addr):
        import modules  # noqa: F401
        from modules.base import create_radio_tab
        tab = create_radio_tab(parse_address(addr))
        self.app.processEvents()
        return tab

    def test_tab_registered_and_fine_tune(self):
        from modules.ssb_tab import SsbRadioTab
        tab = self.make("rf.ssb.14.25001")
        try:
            self.assertIsInstance(tab, SsbRadioTab)
            self.assertEqual(tab.current_hz(), 14_250_010)
            self.assertEqual(tab._sideband, "USB")
            tab.step_combo.setCurrentIndex(0)
            tab.step(1)
            self.assertEqual(tab.current_hz(), 14_250_020)
            self.assertEqual(tab.address(), "rf.ssb.14.25002")
            tab.step_combo.setCurrentIndex(3)
            tab.step(-1)
            self.assertEqual(tab.current_hz(), 14_245_020)
            tab.waterfall.frequency_clicked.emit(14.260005)
            self.assertEqual(tab.current_hz(), 14_260_000)
        finally:
            tab.stop()

    def test_band_button_and_override(self):
        tab = self.make("rf.ssb.14.250")
        try:
            tab.band_buttons["40 m"].click()
            self.assertEqual((tab.current_hz(), tab._sideband), (7_200_000, "LSB"))
            tab.set_sideband("USB", override=True)
            tab.step(1)
            self.assertEqual(tab._sideband, "USB")
            tab.band_buttons["80 m"].click()
            self.assertEqual((tab.current_hz(), tab._sideband), (3_900_000, "LSB"))
            self.assertTrue(tab.antifade_check.isHidden())
            self.assertEqual(tab.settings["bandwidth_khz"], 2.7)
        finally:
            tab.stop()

    def test_out_of_range_message(self):
        tab = self.make("rf.ssb.50")
        try:
            self.assertFalse(tab.range_label.isHidden())
            self.assertIn("1.8 to 30 MHz", tab.range_label.text())
            self.assertIsNone(tab._worker)
        finally:
            tab.stop()

    def test_airspy_below_24(self):
        from modules.ssb_tab import device_limit_message
        self.assertIn("24 MHz", device_limit_message(14_250_000, "airspy"))
        self.assertEqual(device_limit_message(28_400_000, "airspy"), "")
        self.assertEqual(device_limit_message(14_250_000, "rtlsdr"), "")

    def test_recording_log_states_frequency_and_sideband(self):
        tab = self.make("rf.ssb.7.20001")
        try:
            log = tab.log_settings()
            self.assertIn("7.20001 MHz", log["Frequency"])
            self.assertEqual(log["Sideband"], "LSB")
        finally:
            tab.stop()

    def test_paused_when_suspended(self):
        tab = self.make("rf.ssb.14.250")
        try:
            self.assertTrue(tab.suspend_for_handoff())
            self.assertIn("Paused", tab.status_label.text())
            self.assertIsNone(tab._worker)
            tab.resume_from_handoff()
        finally:
            tab.stop()

    def test_am_tab_unchanged(self):
        from modules.am_tab import AmRadioTab
        tab = self.make("rf.am.1090")
        try:
            self.assertIsInstance(tab, AmRadioTab)
            self.assertEqual(tab.current_khz(), 1090)
            tab.step(1)
            self.assertEqual(tab.current_khz(), 1100)
            self.assertEqual(tab.address(), "rf.am.1100")
            self.assertFalse(tab.antifade_check.isHidden())
            self.assertEqual(tab.demod_combo.count(), 6)
        finally:
            tab.stop()
