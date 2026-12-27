"""Tests for the numpy DSP blocks and the WBFM demodulator (no Qt needed)."""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.dsp import (  # noqa: E402
    DecimatingFir,
    Mixer,
    MovingAverage,
    OnePoleLowpass,
    QuadratureDemod,
    lowpass_taps,
)
from modules.live_fm import LIVE_SPAN_HZ, LiveFmPipeline  # noqa: E402
from modules.wbfm import FS_AUDIO, FS_IN, WbfmDemodulator, WbfmTestSignal  # noqa: E402

BLOCK = 131_072


def demod(signal, seconds=0.6, block=BLOCK, **kwargs):
    d = WbfmDemodulator(**kwargs)
    out = [d.process(signal.block(block)).audio
           for _ in range(int(FS_IN * seconds / block) + 1)]
    audio = np.concatenate(out)[int(0.15 * FS_AUDIO):]  # skip filter warm-up
    return audio, d


def peak_hz(x):
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / FS_AUDIO)[int(np.argmax(spectrum))]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def analog_deemph(f_hz, tau=75e-6):
    return 1 / math.sqrt(1 + (2 * math.pi * f_hz * tau) ** 2)


class DspBlockTests(unittest.TestCase):
    def test_lowpass_taps(self):
        h = lowpass_taps(101, 15_000, 240_000)
        self.assertAlmostEqual(float(h.sum()), 1.0, places=5)
        self.assertTrue(np.allclose(h, h[::-1]))  # linear phase

    def test_decimating_fir_matches_full_convolution_across_blocks(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(10_007).astype(np.float32)
        taps = lowpass_taps(31, 1_000, 10_000)
        ref = np.convolve(x, taps)[: len(x)][::4]
        fir = DecimatingFir(taps, 4)
        parts = [fir.process(x[i:i + 997]) for i in range(0, len(x), 997)]
        got = np.concatenate(parts)
        self.assertEqual(len(got), len(ref))
        self.assertTrue(np.allclose(got, ref, atol=1e-5))

    def test_one_pole_matches_reference_loop_across_blocks(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal(1_000)
        a = 0.8
        ref, y = [], 0.0
        for v in x:
            y = a * y + (1 - a) * v
            ref.append(y)
        f = OnePoleLowpass(a)
        got = np.concatenate([f.process(x[:333]), f.process(x[333:401]), f.process(x[401:])])
        self.assertTrue(np.allclose(got, ref))

    def test_mixer_is_phase_continuous(self):
        m = Mixer(1_000, 48_000)
        x = np.ones(480, np.complex64)
        y = np.concatenate([m.process(x[:100]), m.process(x[100:])])
        expected = np.exp(1j * 2 * np.pi * 1_000 * np.arange(480) / 48_000)
        self.assertTrue(np.allclose(y, expected, atol=1e-4))

    def test_moving_average_across_blocks(self):
        x = np.arange(20, dtype=float)
        ma = MovingAverage(4, dtype=float)
        got = np.concatenate([ma.process(x[:7]), ma.process(x[7:])])
        ref = np.convolve(x, np.ones(4) / 4)[:20]
        self.assertTrue(np.allclose(got, ref))

    def test_discriminator_keeps_last_sample(self):
        w = 0.1
        x = np.exp(1j * w * np.arange(100)).astype(np.complex64)
        q = QuadratureDemod()
        got = np.concatenate([q.process(x[:50]), q.process(x[50:])])
        self.assertTrue(np.allclose(got[1:], w, atol=1e-4))


class WbfmDemodTests(unittest.TestCase):
    def test_mono_tone_comes_out_at_right_frequency(self):
        audio, d = demod(WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8), pilot=False))
        self.assertAlmostEqual(peak_hz(audio[:, 0]), 1000, delta=5)
        self.assertFalse(d.stereo_detected)
        self.assertTrue(np.allclose(audio[:, 0], audio[:, 1]))
        # Full-scale-ish level: 0.8 amplitude tone, minus 0.9 dB of de-emphasis at 1 kHz.
        self.assertAlmostEqual(rms(audio[:, 0]), 0.8 / math.sqrt(2) * analog_deemph(1000),
                               delta=0.05)

    def test_other_tone_frequency(self):
        audio, _ = demod(WbfmTestSignal(left=(3300, 0.5), right=(3300, 0.5), pilot=False))
        self.assertAlmostEqual(peak_hz(audio[:, 0]), 3300, delta=5)

    def test_deemphasis_applied(self):
        low, _ = demod(WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8), pilot=False))
        high, _ = demod(WbfmTestSignal(left=(8000, 0.8), right=(8000, 0.8), pilot=False))
        ratio_db = 20 * math.log10(rms(high[:, 0]) / rms(low[:, 0]))
        expected = 20 * math.log10(analog_deemph(8000) / analog_deemph(1000))  # -10.95 dB
        self.assertAlmostEqual(ratio_db, expected, delta=1.0)

    def test_without_deemphasis_response_is_flat(self):
        low, _ = demod(WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8), pilot=False),
                       deemphasis_us=None)
        high, _ = demod(WbfmTestSignal(left=(8000, 0.8), right=(8000, 0.8), pilot=False),
                        deemphasis_us=None)
        self.assertAlmostEqual(20 * math.log10(rms(high[:, 0]) / rms(low[:, 0])), 0, delta=0.5)

    def test_stereo_pilot_and_separation(self):
        audio, d = demod(WbfmTestSignal(left=(1000, 0.8), right=None, pilot=True))
        self.assertTrue(d.stereo_detected)
        self.assertAlmostEqual(d.pilot_level, 0.1, delta=0.02)
        separation = 20 * math.log10(rms(audio[:, 0]) / rms(audio[:, 1]))
        self.assertGreater(separation, 20)
        right_only, _ = demod(WbfmTestSignal(left=None, right=(1500, 0.8), pilot=True))
        self.assertGreater(rms(right_only[:, 1]), 10 * rms(right_only[:, 0]))
        self.assertAlmostEqual(peak_hz(right_only[:, 1]), 1500, delta=5)

    def test_stereo_can_be_disabled(self):
        audio, d = demod(WbfmTestSignal(left=(1000, 0.8), right=None), stereo=False)
        self.assertTrue(d.stereo_detected)  # pilot still detected for the badge
        self.assertTrue(np.allclose(audio[:, 0], audio[:, 1]))

    def test_odd_block_sizes_are_continuous(self):
        audio, _ = demod(WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8), pilot=False),
                         block=50_003)
        self.assertAlmostEqual(peak_hz(audio[:, 0]), 1000, delta=5)
        # No clicks at block edges: the 1 kHz tone has a smooth envelope.
        self.assertLess(float(np.max(np.abs(np.diff(audio[:, 0])))), 0.2)

    def test_noisy_signal_still_decodes(self):
        audio, d = demod(WbfmTestSignal(left=(1000, 0.8), right=None, noise=0.3))
        self.assertAlmostEqual(peak_hz(audio[:, 0]), 1000, delta=5)
        self.assertTrue(d.stereo_detected)

    def test_rejects_unsupported_rate(self):
        with self.assertRaises(ValueError):
            WbfmDemodulator(fs_in=2_400_000)

    def test_u8_quantized_input(self):
        from modules.rtlsdr_source import iq_from_u8
        sig = WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8), pilot=False)
        d = WbfmDemodulator()
        out = [d.process(iq_from_u8(sig.block_u8(BLOCK))).audio for _ in range(5)]
        audio = np.concatenate(out)[int(0.15 * FS_AUDIO):]
        self.assertAlmostEqual(peak_hz(audio[:, 0]), 1000, delta=5)


class LivePipelineTests(unittest.TestCase):
    def test_spectrum_shows_station_at_center_and_snr(self):
        p = LiveFmPipeline()
        sig = WbfmTestSignal(noise=0.02, seed=3)
        tuned = 97_900_000
        block = None
        for _ in range(4):
            block = p.process(sig.block(BLOCK), tuned)
        frame = block.spectrum_db
        self.assertEqual(frame.shape, (512,))
        center = frame[240:272].mean()
        edge = np.r_[frame[:60], frame[-60:]].mean()
        self.assertGreater(center - edge, 20)
        self.assertGreater(block.snr_db, 20)
        self.assertTrue(block.stereo)
        self.assertEqual(block.audio.shape[1], 2)
        self.assertEqual(block.tuned_hz, tuned)

    def test_hardware_center_is_offset_below_station(self):
        p = LiveFmPipeline()
        self.assertEqual(p.hardware_center(97_900_000), 97_650_000)
        self.assertEqual(LIVE_SPAN_HZ, 1_400_000)

    def test_noise_only_has_low_snr_and_mono(self):
        p = LiveFmPipeline()
        rng = np.random.default_rng(4)
        block = None
        for _ in range(4):
            iq = (0.05 * (rng.standard_normal(BLOCK) + 1j * rng.standard_normal(BLOCK))
                  ).astype(np.complex64)
            block = p.process(iq, 99_500_000)
        self.assertLess(block.snr_db, 4)
        self.assertFalse(block.stereo)


if __name__ == "__main__":
    unittest.main()
