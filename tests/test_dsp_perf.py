"""DSP correctness after the speed-ups, channel bandwidth, and a lenient throughput check."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from modules.dsp import DecimatingFir, Mixer, lowpass_taps
from modules.live_fm import LiveFmPipeline
from modules.rtlsdr_source import iq_from_u8
from modules.settings import Settings
from modules.wbfm import (
    DEFAULT_BANDWIDTH_HZ,
    FS_IN,
    WbfmDemodulator,
    WbfmTestSignal,
    clamp_bandwidth,
    if_cutoff_hz,
)


def direct_decimate(x, taps, d):
    full = np.convolve(x, taps)[: len(x)]
    return full[::d]


class DspEquivalenceTests(unittest.TestCase):
    def test_decimating_fir_matches_direct_convolution_across_blocks(self):
        rng = np.random.default_rng(1)
        taps = lowpass_taps(129, 120_000, FS_IN)
        x = (rng.standard_normal(40_000) + 1j * rng.standard_normal(40_000)).astype(np.complex64)
        fir = DecimatingFir(taps, 8, np.complex64)
        out = np.concatenate([fir.process(x[a:b]) for a, b in
                              [(0, 7), (7, 5000), (5000, 5001), (5001, 23_333), (23_333, 40_000)]])
        ref = direct_decimate(x, taps, 8)
        n = min(len(out), len(ref))
        self.assertGreater(n, 4900)
        np.testing.assert_allclose(out[:n], ref[:n], atol=2e-4)

    def test_real_fir_odd_tap_and_decimation(self):
        rng = np.random.default_rng(2)
        taps = lowpass_taps(201, 17_000, 240_000)
        x = rng.standard_normal(30_000).astype(np.float32)
        fir = DecimatingFir(taps, 5, np.float32)
        out = np.concatenate([fir.process(x[:12_345]), fir.process(x[12_345:])])
        ref = direct_decimate(x, taps, 5)
        n = min(len(out), len(ref))
        np.testing.assert_allclose(out[:n], ref[:n], atol=2e-4)

    def test_set_taps_with_same_taps_is_seamless(self):
        taps = lowpass_taps(129, 120_000, FS_IN)
        x = WbfmTestSignal().block(30_000)
        a = DecimatingFir(taps, 8, np.complex64)
        b = DecimatingFir(taps, 8, np.complex64)
        ref = np.concatenate([a.process(x[:15_000]), a.process(x[15_000:])])
        out1 = b.process(x[:15_000])
        b.set_taps(taps.copy())
        out = np.concatenate([out1, b.process(x[15_000:])])
        np.testing.assert_allclose(out, ref, atol=1e-6)

    def test_mixer_table_matches_exponential(self):
        m = Mixer(-250_000, FS_IN)
        self.assertIsNotNone(m._table)
        x = (np.arange(1000) / 1000 + 1j).astype(np.complex64)
        got = np.concatenate([m.process(x[:333]), m.process(x[333:])])
        n = np.arange(1000)
        ref = x * np.exp(-2j * np.pi * 250_000 / FS_IN * n)
        np.testing.assert_allclose(got, ref, atol=1e-5)

    def test_mixer_irrational_shift_falls_back_to_exp(self):
        m = Mixer(1234.5678, 48_000.123)
        out = m.process(np.ones(100, np.complex64))
        self.assertEqual(len(out), 100)

    def test_iq_from_u8_matches_formula(self):
        raw = np.random.default_rng(3).integers(0, 256, 4096, dtype=np.uint8).tobytes()
        data = np.frombuffer(raw, np.uint8).astype(np.float32)
        ref = ((data[0::2] - 127.5) / 127.5) + 1j * ((data[1::2] - 127.5) / 127.5)
        np.testing.assert_allclose(iq_from_u8(raw), ref, atol=1e-6)
        self.assertEqual(iq_from_u8(raw).dtype, np.complex64)
        self.assertEqual(len(iq_from_u8(raw[:101])), 50)  # odd byte dropped


class BandwidthDspTests(unittest.TestCase):
    def test_clamp_and_snap(self):
        self.assertEqual(clamp_bandwidth(200_000), 200_000)
        self.assertEqual(clamp_bandwidth(152_400), 152_400)   # v3.8.5: free-form, 0.1 kHz
        self.assertEqual(clamp_bandwidth(152_649), 152_600)
        self.assertEqual(clamp_bandwidth(10_000), 50_000)
        self.assertEqual(clamp_bandwidth(900_000), 300_000)   # v3.5: up to 300 kHz

    def test_default_cutoff_is_unchanged(self):
        # v3.5: same 60 % rule; the default is now 250 kHz and the wide 480 kHz IF lifts the cap.
        self.assertEqual(if_cutoff_hz(200_000), 120_000)
        self.assertEqual(if_cutoff_hz(DEFAULT_BANDWIDTH_HZ), 150_000)
        self.assertEqual(if_cutoff_hz(300_000), 180_000)
        self.assertEqual(if_cutoff_hz(300_000, wide=False), 120_000)   # monitor's 240 kHz IF
        self.assertEqual(if_cutoff_hz(100_000), 60_000)

    def _gain_db(self, taps, hz):
        h = np.fft.fft(taps, 1 << 14)
        k = int(round(hz / FS_IN * (1 << 14)))
        return 20 * np.log10(abs(h[k]) + 1e-12)

    def test_channel_filter_follows_bandwidth(self):
        demod = WbfmDemodulator()
        wide = self._gain_db(demod._if_taps, 80_000)
        demod.set_bandwidth(100_000)
        self.assertEqual(demod.bandwidth_hz, 100_000)
        narrow = self._gain_db(demod._if_taps, 80_000)
        self.assertGreater(wide, -1.0)
        self.assertLess(narrow, -20.0)
        demod.set_bandwidth(200_000)
        self.assertGreater(self._gain_db(demod._if_taps, 80_000), -1.0)

    def test_stereo_is_lost_below_120_khz_and_returns(self):
        sig = WbfmTestSignal(left=(1000, 0.8), right=None)
        demod = WbfmDemodulator()
        for _ in range(4):
            demod.process(sig.block(131_072))
        self.assertTrue(demod.process(sig.block(131_072)).stereo)
        demod.set_bandwidth(115_000)
        for _ in range(3):
            res = demod.process(sig.block(131_072))
        self.assertFalse(res.stereo)
        self.assertTrue(np.allclose(res.audio[:, 0], res.audio[:, 1]))
        demod.set_bandwidth(120_000)
        for _ in range(3):
            res = demod.process(sig.block(131_072))
        self.assertTrue(res.stereo)

    def test_changing_bandwidth_midstream_has_no_big_glitch(self):
        sig = WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8))
        demod = WbfmDemodulator()
        out = []
        for i in range(8):
            if i == 4:
                demod.set_bandwidth(150_000)
            if i == 6:
                demod.set_bandwidth(200_000)
            out.append(demod.process(sig.block(131_072)).audio[:, 0])
        audio = np.concatenate(out)[20_000:]            # skip start-up
        steps = np.abs(np.diff(audio))
        # A 1 kHz tone at 0.8 amplitude moves at most ~0.11 per sample at 48 kHz.
        self.assertLess(steps.max(), 0.2)

    def test_pipeline_bandwidth_reaches_snr_estimate(self):
        p = LiveFmPipeline()
        p.set_bandwidth(100_000)
        block = p.process(WbfmTestSignal(noise=0.03).block(131_072), 97_900_000)
        self.assertEqual(p.bandwidth_hz, 100_000)
        self.assertGreater(block.snr_db, 10)


class SettingsTests(unittest.TestCase):
    def test_roundtrip_and_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "settings.json"
            s = Settings(path)
            self.assertEqual(s.get("fm_bandwidth_hz", 200_000), 200_000)
            self.assertTrue(s.set("fm_bandwidth_hz", 150_000))
            self.assertEqual(Settings(path).get("fm_bandwidth_hz"), 150_000)
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(Settings(path).get("fm_bandwidth_hz", 200_000), 200_000)

    def test_settings_sit_beside_the_presets_file(self):
        old = {k: os.environ.pop(k, None) for k in ("RADIO_BROWSER_SETTINGS", "RADIO_BROWSER_PRESETS")}
        try:
            os.environ["RADIO_BROWSER_PRESETS"] = str(Path("/tmp/xx/presets.json"))
            from modules.settings import default_settings_path
            self.assertEqual(default_settings_path(), Path("/tmp/xx/settings.json"))
        finally:
            for k, v in old.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v


class ThroughputTests(unittest.TestCase):
    """Lenient benchmark: the whole receiver must beat real time by a wide margin.

    On the dev box it runs about 20x real time. 4x leaves room for a slow CPU.
    Set RADIO_BROWSER_SKIP_BENCH=1 to skip on very noisy machines.
    """

    @unittest.skipIf(os.environ.get("RADIO_BROWSER_SKIP_BENCH") == "1", "benchmark skipped")
    def test_demod_runs_at_least_4x_real_time(self):
        pipeline = LiveFmPipeline()
        blocks = [WbfmTestSignal(noise=0.03).block(131_072) for _ in range(1)] * 8
        pipeline.demodulate(blocks[0])  # warm up BLAS / caches
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            for b in blocks:
                pipeline.demodulate(b)
            best = min(best, time.perf_counter() - t0)
        audio_seconds = len(blocks) * 131_072 / FS_IN
        speed = audio_seconds / best
        print(f"[bench] demod {speed:.1f}x real time ({best / len(blocks) * 1000:.2f} ms/block)")
        self.assertGreater(speed, 4.0)

    @unittest.skipIf(os.environ.get("RADIO_BROWSER_SKIP_BENCH") == "1", "benchmark skipped")
    def test_demod_plus_display_stays_under_a_quarter_of_budget_per_block(self):
        pipeline = LiveFmPipeline()
        iq = WbfmTestSignal(noise=0.03).block(131_072)
        pipeline.process(iq, 97_900_000)
        t0 = time.perf_counter()
        for _ in range(5):
            pipeline.process(iq, 97_900_000)
        per_block_ms = (time.perf_counter() - t0) / 5 * 1000
        budget_ms = 131_072 / FS_IN * 1000
        self.assertLess(per_block_ms, budget_ms / 4)


if __name__ == "__main__":
    unittest.main()
