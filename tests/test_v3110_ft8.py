"""v3.11.0 test: FT8 receive. Synthetic signals only."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RADIO_BROWSER_SOURCE"] = "sim"

import numpy as np

from modules.ft8_decode import (decode_slot, explain, grid_center, is_grid, parse_message,
                                synth_message)
from modules.ft8_audio import Ft8Tap, LiveFt8Pipeline, SlotAssembler
from rf_router import parse_address

FS = 12000
N = 15 * FS


def noise(level=0.02, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(0, level, N).astype(np.float32)


def texts(dec):
    return sorted(d["text"] for d in dec)


class DecoderTests(unittest.TestCase):
    def test_one_signal(self):
        x = synth_message("CQ K1ABC FN42", 1200, 0.5, 0.1) + noise()
        d = decode_slot(x)
        self.assertIn("CQ K1ABC FN42", texts(d))
        m = [m for m in d if m["text"] == "CQ K1ABC FN42"][0]
        self.assertAlmostEqual(m["freq_hz"], 1200, delta=3)
        self.assertAlmostEqual(m["dt"], 0.0, delta=0.3)

    def test_overlapping_signals(self):
        x = (synth_message("CQ K1ABC FN42", 1000, 0.5, 0.10)
             + synth_message("K1ABC W9XYZ -10", 1006, 0.5, 0.08)
             + synth_message("W9XYZ K1ABC R-12", 1500, 1.0, 0.05)
             + synth_message("CQ TEST K2AAA EM12", 2200, 0.2, 0.06)
             + noise(0.01))
        got = texts(decode_slot(x, passes=3))
        for msg in ("CQ K1ABC FN42", "K1ABC W9XYZ -10", "W9XYZ K1ABC R-12", "CQ TEST K2AAA EM12"):
            self.assertIn(msg, got)

    def test_offsets_and_frequencies(self):
        for f, start in ((300, 0.5), (800, 2.0), (1800, -1.0), (2700, 0.5)):
            x = synth_message("CQ K1ABC FN42", f, start, 0.1) + noise(0.01, seed=int(f))
            d = [m for m in decode_slot(x) if m["text"] == "CQ K1ABC FN42"]
            self.assertTrue(d, f"missed at {f} Hz start {start}")
            self.assertAlmostEqual(d[0]["dt"], start - 0.5, delta=0.3)

    def test_noise_only_no_false_decodes(self):
        for seed in range(4):
            self.assertEqual(decode_slot(noise(0.05, seed), passes=3), [])


class SlotTests(unittest.TestCase):
    def feed(self, asm, t_start, seconds, chunk=0.05):
        out = []
        t = t_start
        n = int(round(seconds / chunk))
        for _ in range(n):
            t += chunk
            out += asm.add(np.zeros(int(chunk * FS), np.float32), arrival=t)
        return out

    def test_slot_boundaries(self):
        asm = SlotAssembler()
        res = self.feed(asm, 100.0, 32.0)
        slots = [r for r in res if r["audio"] is not None]
        self.assertTrue(slots)
        for r in slots:
            self.assertEqual(len(r["audio"]), N)
            self.assertEqual((r["slot"] * 15) % 15, 0)
        self.assertEqual([r["slot"] for r in slots], sorted(r["slot"] for r in slots))

    def test_retune_mid_slot_skips(self):
        asm = SlotAssembler()
        self.feed(asm, 100.0, 20.0)
        asm.mark_discontinuity()
        res = self.feed(asm, 120.0, 16.0)
        skipped = [r for r in res if r["audio"] is None]
        self.assertTrue(any("retuned" in r["skip"] or "dropped" in r["skip"] for r in skipped))


class MessageTests(unittest.TestCase):
    def test_grid_conversion(self):
        lat, lon = grid_center("FN42")
        self.assertAlmostEqual(lat, 42.5, places=3)
        self.assertAlmostEqual(lon, -71.0, places=3)
        lat, lon = grid_center("IO91")
        self.assertAlmostEqual(lat, 51.5, places=3)
        self.assertAlmostEqual(lon, -1.0, places=3)

    def test_rr73_not_grid(self):
        self.assertFalse(is_grid("RR73"))
        self.assertTrue(is_grid("FN42"))
        self.assertEqual(parse_message("K1ABC W9XYZ RR73")["grid"], "")
        self.assertEqual(parse_message("CQ K1ABC FN42")["grid"], "FN42")
        self.assertEqual(parse_message("CQ K1ABC FN42")["sender"], "K1ABC")

    def test_hashed_call(self):
        info = parse_message("<...> K1ABC FN42")
        self.assertTrue(info["to"].startswith("<"))

    def test_explain(self):
        self.assertIn("calling CQ", explain("CQ K1ABC FN42"))
        self.assertIn("RR73", explain("K1ABC W9XYZ RR73"))


class TapTests(unittest.TestCase):
    def test_settings_do_not_affect_decoder_input(self):
        rng = np.random.default_rng(2)
        iq = (rng.normal(size=48000 * 2) + 1j * rng.normal(size=48000 * 2)).astype(np.complex64) * 0.05
        outs = []
        for bw, dnr, nb in ((2.7, "Off", "Off"), (1.8, "High", "High")):
            p = LiveFt8Pipeline()
            p.hardware_center(14_074_000)
            p.demod.set_bandwidth(bw)
            p.demod.set_dnr(dnr)
            p.demod.set_noise_blanker(nb)
            p.demod.set_tone(-6, 4, -3, 400)
            got = []
            p.ft8_sink = got.append
            for i in range(0, len(iq), 96000):
                p.demodulate(iq[i:i + 96000])
            outs.append(np.concatenate(got))
        np.testing.assert_array_equal(outs[0], outs[1])

    def test_usb_only(self):
        tap = Ft8Tap()
        fs = 48000
        def level(f):
            tap = Ft8Tap()
            outs = []
            n = 0
            for _ in range(10):
                t = (np.arange(4800) + n) / fs
                n += 4800
                outs.append(tap.process(np.exp(2j * np.pi * f * t)))
            y = np.concatenate(outs)[3000:]
            return float(np.sqrt(np.mean(y ** 2)))
        self.assertGreater(level(1000), 10 * level(-1000))


class TabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def make(self, addr):
        import modules  # noqa: F401
        from modules.base import create_radio_tab
        tab = create_radio_tab(parse_address(addr))
        self.app.processEvents()
        return tab

    def test_address_and_bands(self):
        from modules.ft8_tab import FT8_BANDS, Ft8RadioTab
        expect = [("160 m", 1_840_000), ("80 m", 3_573_000), ("60 m", 5_357_000), ("40 m", 7_074_000),
                  ("30 m", 10_136_000), ("20 m", 14_074_000), ("17 m", 18_100_000), ("15 m", 21_074_000),
                  ("12 m", 24_915_000), ("10 m", 28_074_000), ("6 m", 50_313_000)]
        self.assertEqual(list(FT8_BANDS), expect)
        tab = self.make("rf.ft8.14.074")
        try:
            self.assertIsInstance(tab, Ft8RadioTab)
            self.assertEqual(tab.current_hz(), 14_074_000)
            tab.ft8_band_buttons["6 m"].click()
            self.assertEqual(tab.current_hz(), 50_313_000)
            self.assertEqual(tab.address(), "rf.ft8.50.313")
            self.assertEqual(tab._sideband, "USB")
        finally:
            tab.stop()

    def test_ssb_has_ft8_button(self):
        tab = self.make("rf.ssb.14.250")
        try:
            self.assertTrue(hasattr(tab, "ft8_button"))
        finally:
            tab.stop()

    def test_list_and_map_from_decodes(self):
        tab = self.make("rf.ft8.14.074")
        try:
            tab.add_test_decodes(100, [
                {"text": "CQ K1ABC FN42", "freq_hz": 620.0, "dt": 0.1, "score": 30.0, "pass": 0},
                {"text": "K1ABC W9XYZ RR73", "freq_hz": 900.0, "dt": 0.0, "score": 20.0, "pass": 0},
            ])
            self.assertEqual(tab.table.rowCount(), 2)
            self.assertIn("K1ABC", tab.stations)
            self.assertNotIn("W9XYZ", tab.stations)   # RR73 is not a grid
            tab.cq_only.setChecked(True)
            self.assertEqual(tab.table.rowCount(), 1)
            self.assertFalse(tab.log_check.isChecked())
        finally:
            tab.stop()

    def test_end_to_end_simulated_iq(self):
        import time
        tab = self.make("rf.ft8.14.074")
        try:
            deadline = time.time() + 40
            while time.time() < deadline and tab.table.rowCount() == 0:
                self.app.processEvents()
                time.sleep(0.05)
            self.assertGreater(tab.table.rowCount(), 0)
            msgs = [tab.table.item(r, 4).text() for r in range(tab.table.rowCount())]
            self.assertTrue(any(m.startswith("CQ") or "K1ABC" in m or "W9XYZ" in m for m in msgs))
        finally:
            tab.stop()
