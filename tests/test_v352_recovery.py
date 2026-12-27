"""v3.5.2: the equalizer / DSP chain must recover from divergence, huge samples and NaN."""

import unittest
import warnings

try:
    import numpy as np
    HAVE_NP = True
except ImportError:  # pragma: no cover
    HAVE_NP = False

if HAVE_NP:
    from modules.audio_ring import AudioRing
    from modules.dsp import QuadratureDemod
    from modules.fm_reception import CmaEqualizer
    from modules.wbfm import WbfmDemodulator, WbfmTestSignal


def blk(seed, noise=0.3, amp=0.15):
    return WbfmTestSignal(noise=noise, amplitude=amp, seed=seed,
                          left=(1000, 0.8), right=(700, 0.6)).block(131072)


def rms(a):
    return float(np.sqrt(np.mean(np.square(np.abs(np.asarray(a)).astype(np.float64)))))


@unittest.skipUnless(HAVE_NP, "numpy missing")
class RecoveryTests(unittest.TestCase):
    def warm(self, mode="auto"):
        d = WbfmDemodulator()
        d.set_equalizer(mode)
        for i in range(20):
            d.process(blk(i))
        return d

    def assert_recovers(self, d, blocks=4):
        outs = [d.process(blk(60 + i)) for i in range(blocks)]
        last = outs[-1]
        self.assertTrue(np.all(np.isfinite(last.audio)))
        self.assertGreater(rms(last.audio), 0.05, "audio stayed silent")
        return outs

    def run_case(self, mode, corrupt):
        d = self.warm(mode)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            r = d.process(corrupt(blk(50)))
            self.assertTrue(np.all(np.isfinite(r.audio)), "bad block produced non-finite audio")
            outs = self.assert_recovers(d)
        return d, r, outs

    def test_huge_block_auto(self):
        d, r, outs = self.run_case("auto", lambda b: (b * np.float32(1e20)).astype(np.complex64))
        self.assertTrue(all(np.all(np.isfinite(o.audio)) for o in outs))

    def test_huge_block_on_does_not_go_silent(self):
        # v3.5.1: a huge block drove the smoothed EQ power to inf, gain became 0 forever.
        self.run_case("on", lambda b: (b * np.float32(1e20)).astype(np.complex64))

    def test_nan_block_reports_unstable_and_recovers(self):
        def nan(b):
            b = b.copy()
            b[100] = np.nan
            return b
        d, r, outs = self.run_case("auto", nan)
        self.assertEqual(r.eq_state, "unstable")
        self.assertTrue(r.recovered)

    def test_inf_block(self):
        def inf(b):
            b = b.copy()
            b[7] = np.inf
            return b
        d, r, outs = self.run_case("auto", inf)
        self.assertEqual(r.eq_state, "unstable")

    def test_nan_weights_report_unstable(self):
        d = self.warm("auto")
        d.smart_eq.eq.w[:] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            r = d.process(blk(50))
            self.assertEqual(r.eq_state, "unstable")
            self.assertTrue(r.eq_reset)
            self.assert_recovers(d)
        self.assertTrue(np.all(np.isfinite(d.smart_eq.eq.w)))

    def test_poisoned_downstream_state_recovers(self):
        d = self.warm("auto")
        d._de_l.state = float("nan")
        d._de_r.state = float("nan")
        d._disc._last = np.complex64(np.nan)
        self.assert_recovers(d, blocks=2)

    def test_switching_stations_after_nan_plays(self):
        d = self.warm("auto")
        b = blk(50).copy()
        b[10] = np.nan
        d.process(b)
        d.reset()                               # what the worker does on retune
        d.set_equalizer("auto")
        outs = [d.process(blk(80 + i, noise=0.02, amp=0.7)) for i in range(3)]
        self.assertTrue(np.all(np.isfinite(outs[-1].audio)))
        self.assertGreater(rms(outs[-1].audio), 0.05)

    def test_eq_off_nan_block(self):
        d = WbfmDemodulator()
        for i in range(5):
            d.process(blk(i))
        b = blk(50).copy()
        b[3] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            d.process(b)
            self.assert_recovers(d)

    def test_cma_power_never_sticks_at_inf(self):
        eq = CmaEqualizer(taps=31, mu=0.002)
        eq.process((blk(1)[:32768] * np.float32(1e20)).astype(np.complex64))
        self.assertTrue(np.isfinite(eq._power))
        y = eq.process(blk(2)[:32768])
        self.assertGreater(rms(y), 0.1)

    def test_discriminator_and_ring_sanitize(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            q = QuadratureDemod()
            x = np.ones(16, np.complex64)
            x[3] = np.nan
            self.assertTrue(np.all(np.isfinite(q.process(x))))
            self.assertTrue(np.all(np.isfinite(q.process(np.ones(16, np.complex64)))))
            a = np.array([[np.nan, 0.5], [np.inf, -np.inf]], np.float32)
            out = AudioRing.to_int16(a)
            self.assertEqual(out[0, 0], 0)
            self.assertEqual(int(out[0, 1]), 16383)


if __name__ == "__main__":
    unittest.main()
