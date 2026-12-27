"""AudioRing: prebuffer, underrun recovery, wraparound, overrun and drift handling (pure numpy)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from modules.audio_ring import AudioRing

RATE = 48_000


def ramp(n, start=0):
    """Float audio whose int16 values encode a running index (for order checks)."""
    idx = (np.arange(n) + start) % 20000
    return (np.stack([idx, -idx], axis=1) + 0.25).astype(np.float32) / 32767.0


class AudioRingTests(unittest.TestCase):
    def test_rejects_bad_sizes(self):
        with self.assertRaises(ValueError):
            AudioRing(capacity_ms=200, prebuffer_ms=250, target_ms=300)

    def test_no_playback_until_prebuffer_is_queued(self):
        r = AudioRing()
        r.write(ramp(int(0.20 * RATE)))
        self.assertEqual(len(r.read(480)), 0)
        self.assertTrue(r.prebuffering)
        self.assertEqual(r.underruns, 0)       # waiting is not an underrun
        r.write(ramp(int(0.06 * RATE)))        # 260 ms queued
        self.assertEqual(len(r.read(480)), 480)
        self.assertFalse(r.prebuffering)

    def test_underrun_counts_once_and_reprebuffers(self):
        r = AudioRing()
        r.write(ramp(int(0.30 * RATE)))
        drained = 0
        while drained < int(0.30 * RATE):
            drained += len(r.read(960))
        self.assertEqual(len(r.read(960)), 0)  # dry
        self.assertEqual(r.underruns, 1)
        for _ in range(5):                      # still waiting: no more underruns
            self.assertEqual(len(r.read(960)), 0)
        self.assertEqual(r.underruns, 1)
        r.write(ramp(int(0.10 * RATE)))
        self.assertEqual(len(r.read(960)), 0)   # 100 ms is not enough to restart
        r.write(ramp(int(0.20 * RATE)))
        self.assertEqual(len(r.read(960)), 960)

    def test_order_survives_wraparound(self):
        r = AudioRing(capacity_ms=500, prebuffer_ms=100, target_ms=300)
        r.MAX_TRIM = 0.0                        # exact data: no drift correction here
        pos = out_pos = 0
        r.write(ramp(14400, 0))                 # sit at the 300 ms target
        pos = 14400
        r.read(14400)
        out_pos = 14400
        r.write(ramp(14400, pos))
        pos += 14400
        for _ in range(40):                     # many times around a 24000-frame ring
            r.write(ramp(6000, pos))
            pos += 6000
            got = r.read(6000)
            if len(got):
                expected = (np.arange(len(got)) + out_pos) % 20000
                np.testing.assert_array_equal(got[:, 0], expected)
                out_pos += len(got)
        self.assertEqual(r.overrun_frames, 0)

    def test_overflow_drops_oldest_not_newest(self):
        r = AudioRing()
        for i in range(30):                     # 30 x 100 ms into a 500 ms ring, nobody reading
            r.write(ramp(4800, i * 4800))
        self.assertLessEqual(r.frames, r.capacity)
        self.assertGreater(r.overrun_frames, 0)
        newest_end = 30 * 4800
        got = r.read(r.capacity)
        self.assertEqual(int(got[-1, 0]), (newest_end - 1) % 20000)

    def test_gain_does_not_change_ring_contents(self):
        r = AudioRing()
        r.gain = 0.0
        r.write(ramp(14400))
        self.assertTrue(np.any(r.read(480)[:, 0] != 0))  # gain is the device's job

    def _simulate(self, producer_ratio, seconds=120):
        r = AudioRing()
        block = int(0.0683 * RATE)
        next_write = 0.0
        fills = []
        steps = int(seconds / 0.02)
        for step in range(steps):
            t = step * 0.02
            while next_write <= t:
                n = int(round(block * producer_ratio))
                r.write(ramp(n))
                next_write += block / RATE
            r.read(960)
            if t > 5:
                fills.append(r.fill_ms)
        return r, fills

    def test_drift_fast_producer_stays_bounded(self):
        r, fills = self._simulate(1.002)        # dongle clock 0.2 % fast (far worse than real)
        self.assertEqual(r.overrun_frames, 0)
        self.assertEqual(r.underruns, 0)
        self.assertLess(max(fills), 480)
        self.assertGreater(r.trim_ppm, 0)       # it removed frames to compensate

    def test_drift_slow_producer_stays_bounded(self):
        r, fills = self._simulate(0.998)
        self.assertLessEqual(r.underruns, 1)
        self.assertGreater(min(fills), 20)
        self.assertLess(r.trim_ppm, 0)          # it added frames to compensate

    def test_matched_clocks_leave_audio_untouched(self):
        r, fills = self._simulate(1.0, seconds=30)
        self.assertEqual(r.underruns, 0)
        self.assertEqual(r.overrun_frames, 0)
        self.assertEqual(r.written_frames, r.read_frames_total + r.frames)


if __name__ == "__main__":
    unittest.main()
