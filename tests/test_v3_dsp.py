"""v3 DSP: RDS decoder, multichannel receiver and the audio FX chain (numpy only)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from modules import rds
from modules.audio_fx import (EQ_BANDS, EQ_PRESETS, FS, PROFILES, AudioChain, bandpass,
                              make_params, peaking, profile_params, static_response)
from modules.multichannel import (ActivityDetector, AudioMixer, Channelizer, DongleSpec,
                                  ScanScheduler, plan_groups)
from modules.settings import Settings


def tone(f, seconds=1.0, amp=0.3, fs=FS):
    t = np.arange(int(seconds * fs)) / fs
    x = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def run_chain(chain, x, block=3277):
    out = [chain.process(x[i:i + block]) for i in range(0, len(x), block)]
    return np.concatenate([o for o in out if len(o)])


def band_energy(x, f, fs=FS, width=30):
    spec = np.abs(np.fft.rfft(x[:, 0] * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    return float(np.sum(spec[np.abs(freqs - f) <= width]))


class RdsTests(unittest.TestCase):
    PS, RT = "979 XFM", "97.9 XFM - Rock that rules"

    def bits(self, seconds):
        feeder = rds.SimRdsFeeder(0x54A8, self.PS, self.RT, 5)
        return feeder.take(seconds)

    def test_crc_and_offsets(self):
        for name, off in rds.OFFSETS.items():
            blk = rds.encode_block(0x1234, name)
            self.assertEqual(rds.syndrome(blk), off)

    def test_burst_correction(self):
        dec = rds.RdsBitDecoder()
        bits = np.array(self.bits(4.0), dtype=np.uint8)
        bits[300] ^= 1
        bits[301] ^= 1
        bits[900] ^= 1
        dec.push_bits(bits)
        self.assertEqual(dec.state.ps, self.PS)
        self.assertGreater(dec.blocks_corrected, 0)

    def test_bit_errors_and_pty(self):
        rng = np.random.default_rng(3)
        bits = np.array(self.bits(10.0), dtype=np.uint8)
        flips = rng.choice(len(bits), size=len(bits) // 400, replace=False)
        bits[flips] ^= 1
        dec = rds.RdsBitDecoder()
        dec.push_bits(bits)
        self.assertEqual(dec.state.pi, 0x54A8)
        self.assertEqual(dec.state.ps, self.PS)
        self.assertEqual(dec.state.pty, 5)
        self.assertEqual(dec.state.pty_name, rds.PTY_NAMES_RBDS[5])

    def test_mpx_with_noise_decodes_ps_and_rt(self):
        mpx = rds.synth_mpx(self.bits(8.0), 8.0, 240_000, noise=0.03, seed=5)
        dec = rds.RdsDecoder(240_000)
        st = None
        for i in range(0, len(mpx), 16384):
            st = dec.process(mpx[i:i + 16384])
        self.assertTrue(st.synced)
        self.assertEqual(st.ps, self.PS)
        self.assertIn("Rock", st.radiotext)

    def test_resync_after_dropout(self):
        mpx = rds.synth_mpx(self.bits(10.0), 10.0, 240_000, noise=0.02, seed=6)
        a, b = int(3.0 * 240_000), int(4.5 * 240_000)
        mpx[a:b] = np.random.default_rng(1).normal(0, 0.05, b - a)
        dec = rds.RdsDecoder(240_000)
        lost = False
        st = None
        for i in range(0, len(mpx), 16384):
            st = dec.process(mpx[i:i + 16384])
            if a + 240_000 < i < b and not st.synced:
                lost = True
        self.assertTrue(lost, "sync should drop during the dropout")
        self.assertTrue(st.synced, "decoder should resync after the dropout")
        self.assertEqual(st.ps, self.PS)

    def test_radiotext_ab_reset(self):
        dec = rds.RdsBitDecoder()
        dec.push_bits(rds.station_bitstream(0x1111, "ONE", "First text", 1))
        self.assertTrue(dec.state.radiotext.startswith("First"))
        bits = []
        for _ in range(3):
            for g in rds.rt_groups(0x1111, "Second", ab=1, pty=1):
                bits.extend(rds.group_bits(*g) if isinstance(g, tuple) else g)
        dec.push_bits(np.array(bits, dtype=np.uint8))
        self.assertTrue(dec.state.radiotext.startswith("Second"), dec.state.radiotext)
        self.assertNotIn("text", dec.state.radiotext)


class MultichannelTests(unittest.TestCase):
    def test_plan_fits_in_one_group(self):
        groups = plan_groups([97_900_000, 98_300_000, 98_900_000])
        self.assertEqual(len(groups), 1)
        c = groups[0].center_hz
        for f in (97_900_000, 98_300_000, 98_900_000):
            self.assertLessEqual(abs(f - c), DongleSpec().max_offset)
            self.assertGreaterEqual(abs(f - c), DongleSpec().dc_guard_hz)

    def test_plan_needs_scanning(self):
        groups = plan_groups([89_500_000, 97_900_000, 146_880_000, 162_550_000])
        self.assertGreaterEqual(len(groups), 3)
        sched = ScanScheduler(groups, dongles=1, dwell_s=2.0)
        self.assertTrue(sched.scanning)
        s0 = sched.channel_states(0.0)
        s1 = sched.channel_states(2.1)
        self.assertIn("scan-on", s0.values())
        self.assertIn("scanning", s0.values())
        self.assertNotEqual(s0, s1)

    def test_scheduler_two_dongles_live(self):
        groups = plan_groups([97_900_000, 146_880_000])
        sched = ScanScheduler(groups, dongles=2)
        self.assertFalse(sched.scanning)
        self.assertEqual(set(sched.channel_states(0.0).values()), {"live"})

    def test_activity_hysteresis_and_hold(self):
        det = ActivityDetector(12.0, 3.0, 1.0)
        self.assertFalse(det.update(8, 0.0))
        self.assertTrue(det.update(13, 0.1))
        self.assertTrue(det.update(10, 0.5))      # inside hysteresis band
        self.assertTrue(det.update(5, 1.0))       # below, but hold not expired
        self.assertFalse(det.update(5, 1.6))

    def test_mixer_sums_and_never_clips(self):
        m = AudioMixer()
        a = np.full((1000, 2), 0.7, np.float32)
        out = m.mix([a, a])
        self.assertLessEqual(float(np.max(np.abs(out))), 0.95 + 1e-6)
        out2 = m.mix([np.full((1000, 2), 0.2, np.float32)])
        self.assertAlmostEqual(float(out2[-1, 0]), 0.2 * m.gain, places=3)
        self.assertEqual(m.mix([]).shape, (0, 2))

    def test_channelizer_recovers_each_tone(self):
        from modules.wbfm import WbfmTestSignal, FS_IN
        center = 98_400_000
        chans = {"a": (97_900_000, "fm"), "b": (98_900_000, "fm")}
        sigs = {"a": 700.0, "b": 1900.0}
        n = FS_IN // 4
        iq = np.zeros(n * 4, np.complex64)
        for key, (f, _m) in chans.items():
            sig = WbfmTestSignal(offset_hz=f - center, left=(sigs[key], 0.8),
                                 right=(sigs[key], 0.8))
            iq += np.concatenate([sig.block(n) for _ in range(4)]).astype(np.complex64)
        ch = Channelizer(center, chans)
        audio = {k: [] for k in chans}
        for i in range(0, len(iq), 131072):
            res = ch.process(iq[i:i + 131072])
            for k in chans:
                if res[k]["audio"] is not None:
                    audio[k].append(res[k]["audio"])
        for k, f in sigs.items():
            a = np.concatenate(audio[k])[len(audio[k][0]):]
            other = sigs["b" if k == "a" else "a"]
            self.assertGreater(band_energy(a, f, 48_000), 10 * band_energy(a, other, 48_000))


class AudioFxTests(unittest.TestCase):
    def test_eq_response_matches_slider(self):
        freqs = np.array([float(f) for f in EQ_BANDS[:-1]])
        p = make_params(eq_enabled=True, eq_gains=[6, -6, 6, -6, 6, -6, 6, -6, 6, -6])
        h = 20 * np.log10(static_response(p, 0.7, freqs))
        for i, g in enumerate(p["eq_gains"][:-1]):
            self.assertAlmostEqual(h[i], g, delta=2.5)
        flat = static_response(make_params(eq_enabled=True), 0.7, freqs)
        np.testing.assert_allclose(flat, 1.0, atol=1e-6)
        self.assertAlmostEqual(20 * np.log10(peaking(1000, 12, 1.41, np.array([1000.0]))[0]), 12, 2)
        for name, gains in EQ_PRESETS.items():
            self.assertEqual(len(gains), 10, name)

    def test_eq_applied_through_chain(self):
        p = make_params(eq_enabled=True, eq_gains=[0, 0, 0, 0, 0, 12, 0, 0, 0, 0])
        ch = AudioChain(p)
        x = tone(1000, 1.5, 0.05)
        y = run_chain(ch, x)
        gain = np.std(y[24000:48000, 0]) / np.std(x[24000:48000, 0])
        self.assertAlmostEqual(20 * np.log10(gain), 12, delta=1.5)

    def test_voice_bandpass_response(self):
        p = make_params(voice_bp=True)
        f = np.array([100.0, 1000.0, 6000.0])
        h = 20 * np.log10(static_response(p, 0.7, f))
        self.assertLess(h[0], -15)
        self.assertGreater(h[1], -1)
        self.assertLess(h[2], -20)

    def test_cw_filter_response(self):
        p = make_params(cw=True, cw_center=700, cw_width=100)
        f = np.array([700.0, 500.0, 1200.0])
        h = 20 * np.log10(static_response(p, 0.7, f))
        self.assertGreater(h[0], -0.5)
        self.assertLess(h[1], -12)
        self.assertLess(h[2], -15)
        self.assertGreater(bandpass(700, 100, np.array([700.0]))[0], 0.99)

    def test_shelves_balance_width(self):
        f = np.array([30.0, 15000.0, 1000.0])
        h = 20 * np.log10(static_response(make_params(bass_db=10, treble_db=-10), 0.7, f))
        self.assertGreater(h[0], 8)
        self.assertLess(h[1], -8)
        self.assertAlmostEqual(h[2], 0, delta=1.0)
        x = tone(500, 0.5)
        x[:, 1] *= -1                              # pure side signal
        mono = run_chain(AudioChain(make_params(width=0.0)), x)
        self.assertLess(float(np.max(np.abs(mono))), 1e-4)
        right = run_chain(AudioChain(make_params(balance=1.0)), tone(500, 0.5))
        self.assertLess(float(np.max(np.abs(right[:, 0]))), 1e-6)
        self.assertGreater(float(np.max(np.abs(right[:, 1]))), 0.2)

    def test_loudness_tracks_volume(self):
        f = np.array([60.0])
        p = make_params(loudness=True)
        quiet = static_response(p, 0.1, f)[0]
        loud = static_response(p, 1.0, f)[0]
        self.assertGreater(20 * np.log10(quiet), 6)
        self.assertAlmostEqual(loud, 1.0, places=3)

    def test_limiter_keeps_peaks_down(self):
        ch = AudioChain(make_params(limiter=True, limiter_threshold_db=-6))
        y = run_chain(ch, tone(440, 1.0, 1.5))
        self.assertLessEqual(float(np.max(np.abs(y))), 1.0)
        self.assertLess(float(np.max(np.abs(y[24000:]))), 0.85)

    def test_noise_reduction_keeps_tone(self):
        rng = np.random.default_rng(0)
        n = FS * 4
        noise = (0.05 * rng.standard_normal(n)).astype(np.float32)
        t = np.arange(n) / FS
        key = ((t % 0.5) < 0.3).astype(np.float32)     # keyed like CW / speech
        x = tone(800, 4.0, 0.2) * key[:, None]
        x[:, 0] += noise
        x[:, 1] += noise
        y = run_chain(AudioChain(make_params(nr=True, nr_strength=0.8)), x)
        lag = 2048 - 512
        seg_x, seg_y = x[FS * 2:FS * 3], y[FS * 2 + lag:FS * 3 + lag] if False else y[FS * 2:FS * 3]
        tone_in, tone_out = band_energy(seg_x, 800), band_energy(seg_y, 800)
        noise_in = band_energy(seg_x, 5000, width=2000)
        noise_out = band_energy(seg_y, 5000, width=2000)
        self.assertLess(noise_out, noise_in * 0.3)          # > 5 dB less noise
        self.assertGreater(tone_out, tone_in * 0.7)         # tone kept (> -1.5 dB)

    def test_blanker_removes_impulses(self):
        x = tone(600, 0.5, 0.1)
        for i in range(1000, 24000, 2500):
            x[i, :] = 0.95
        y = AudioChain.blank_impulses(x, 6.0)
        self.assertLess(float(np.max(np.abs(y))), 0.12)
        clean = tone(600, 0.5, 0.1)
        np.testing.assert_allclose(AudioChain.blank_impulses(clean, 6.0), clean)

    def test_auto_notch_removes_steady_tone(self):
        rng = np.random.default_rng(2)
        n = FS * 3
        voice = (0.05 * rng.standard_normal(n)).astype(np.float32)
        x = tone(1500, 3.0, 0.2)
        x[:, 0] += voice
        x[:, 1] += voice
        y = run_chain(AudioChain(make_params(notch=True)), x)
        seg_x, seg_y = x[FS * 2:], y[FS * 2 - 2000:FS * 3 - 2000]
        self.assertLess(band_energy(seg_y, 1500, width=10), 0.05 * band_energy(seg_x, 1500, width=10))
        self.assertGreater(band_energy(seg_y, 4000, width=1000), 0.5 * band_energy(seg_x, 4000, width=1000))

    def test_agc_levels_fading_signal(self):
        t = np.arange(FS * 4) / FS
        env = np.where(t < 2, 0.5, 0.02)
        s = (env * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
        x = np.stack([s, s], axis=1)
        y = run_chain(AudioChain(make_params(agc="fast")), x)
        loud = np.max(np.abs(y[FS:FS * 2]))
        quiet = np.max(np.abs(y[int(FS * 3.2):int(FS * 3.9)]))
        self.assertLess(abs(20 * np.log10(loud / quiet)), 4)      # 28 dB fade -> < 4 dB
        for preset in ("medium", "slow"):
            y2 = run_chain(AudioChain(make_params(agc=preset)), x)
            self.assertTrue(np.all(np.isfinite(y2)))

    def test_squelch_gates_on_snr(self):
        ch = AudioChain(make_params(squelch=True, squelch_db=12))
        x = tone(500, 0.07)
        ch.snr_db = 20
        self.assertGreater(float(np.max(np.abs(ch.process(x)))), 0.2)
        ch.snr_db = 10.5                                  # inside hysteresis: stays open
        self.assertGreater(float(np.max(np.abs(ch.process(x)))), 0.2)
        ch.snr_db = 3
        for _ in range(8):
            out = ch.process(x)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)
        ch.snr_db = 20
        ch.process(x)
        self.assertGreater(float(np.max(np.abs(ch.process(x)))), 0.2)

    def test_stereo_blend_follows_snr(self):
        x = tone(500, 0.07)
        x[:, 1] *= -1
        def side_level(snr):
            ch = AudioChain(make_params(stereo_blend=True))
            ch.snr_db = snr
            for _ in range(20):
                y = ch.process(x)
            return float(np.max(np.abs(y[:, 0] - y[:, 1])))
        strong, mid, weak = side_level(35), side_level(22.5), side_level(8)
        self.assertGreater(strong, 0.5)
        self.assertLess(weak, 1e-3)
        self.assertTrue(weak < mid < strong)

    def test_bypass_and_profiles(self):
        x = tone(500, 0.07)
        ch = AudioChain(make_params(bypass=True, eq_enabled=True, eq_gains=[12] * 10))
        np.testing.assert_array_equal(ch.process(x), x)
        for name in PROFILES:
            ch = AudioChain(profile_params(name))
            ch.snr_db = 25
            y = run_chain(ch, tone(700, 0.5))
            self.assertTrue(np.all(np.isfinite(y)), name)
        self.assertEqual(set(PROFILES), {"Music", "Weak-signal voice", "CW", "Flat/Off"})

    def test_params_swap_is_picked_up(self):
        ch = AudioChain()
        ch.set_params({"bypass": True})
        ch.process(tone(500, 0.01))
        self.assertTrue(ch.params["bypass"])

    def test_all_on_cost(self):
        import time
        p = make_params(eq_enabled=True, eq_gains=EQ_PRESETS["Rock"], bass_db=3, loudness=True,
                        limiter=True, nr=True, blanker=True, voice_bp=True, notch=True,
                        agc="medium", squelch=True, stereo_blend=True, width=1.4)
        ch = AudioChain(p)
        ch.snr_db = 25
        x = tone(700, 0.0683)
        for _ in range(3):
            ch.process(x)
        t0 = time.perf_counter()
        for _ in range(10):
            ch.process(x)
        ms = (time.perf_counter() - t0) / 10 * 1000
        self.assertLess(ms, 40)      # far under the 68 ms block period

    def test_settings_persistence(self):
        from modules.audio_presets import AudioPresetStore
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "settings.json"
            store = AudioPresetStore(Settings(path))
            store.save_profile("Night", make_params(nr=True, nr_strength=0.9))
            store.save_eq("Mine", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            store.save_last(make_params(agc="slow"))
            again = AudioPresetStore(Settings(path))
            self.assertTrue(again.profiles()["Night"]["nr"])
            self.assertEqual(again.profiles()["Night"]["nr_strength"], 0.9)
            self.assertIn("Music", again.profiles())
            self.assertEqual(again.eq_presets()["Mine"][9], 10)
            self.assertEqual(again.last_params()["agc"], "slow")


if __name__ == "__main__":
    unittest.main()
