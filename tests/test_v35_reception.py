"""v3.5: FM reception upgrades.

Asymmetric channel filter (draggable edges), stereo blend, multipath (CMA) equalizer,
gain optimizer, ppm correction, bias-tee, static detection + Fit edges, Radio settings.
"""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

try:
    import numpy as np
    HAVE_NP = True
except ImportError:  # pragma: no cover
    HAVE_NP = False

try:
    from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    HAVE_QT = HAVE_NP
except ImportError:  # pragma: no cover
    HAVE_QT = False

if HAVE_NP:
    from modules import fm_reception as fr
    from modules.dsp import DecimatingFir
    from modules.static_detect import PROTECT_HZ, StaticDetector, fit_edges
    from modules.wbfm import FS_IN, OFFSET_HZ, WbfmDemodulator, WbfmTestSignal, channel_taps
    from modules.live_fm import LiveFmPipeline
    from tests.fakes import R820T_GAINS, FakeCDLL, FakeLibrary

if HAVE_QT:
    from modules.fm_tab import SOURCE_FILE, SOURCE_RTL, SOURCE_SIM, FmRadioTab
    from modules.presets import PresetStore
    from modules.radio_settings import BIAS_WARNING, RadioSettingsDialog
    from modules.rtlsdr_source import RtlSdrLibrary
    from modules.rtlsdr_worker import RtlSdrWorker
    from modules.settings import Settings
    from modules.waterfall import WaterfallWidget
    from rf_router import parse_address


def sinad_db(audio, tone_hz=1000.0, fs=48_000):
    """Tone power over everything else (simple SINAD) for a mono audio channel."""
    a = np.asarray(audio, np.float64)
    a = a - a.mean()
    t = np.arange(len(a)) / fs
    basis = np.stack([np.sin(2 * np.pi * tone_hz * t), np.cos(2 * np.pi * tone_hz * t)], 1)
    coef, *_ = np.linalg.lstsq(basis, a, rcond=None)
    fit = basis @ coef
    resid = a - fit
    return 10 * np.log10(np.sum(fit ** 2) / max(1e-12, np.sum(resid ** 2)))


def multipath(iq, a=0.5, delay=30, phase=2.0):
    out = iq.copy()
    out[delay:] += a * np.exp(1j * phase) * iq[:-delay]
    return out.astype(np.complex64)


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class ChannelFilterTests(unittest.TestCase):
    def test_symmetric_edges_match_the_old_lowpass(self):
        sym = channel_taps(100_000, 100_000)
        self.assertTrue(np.allclose(np.imag(sym), 0))
        a = channel_taps(60_000, 60_000)
        self.assertTrue(np.allclose(np.imag(a), 0))

    def _response(self, taps, f):
        n = np.arange(len(taps))
        return abs(np.sum(taps * np.exp(-2j * np.pi * f / FS_IN * n)))

    def test_asymmetric_edges_shift_the_passband(self):
        taps = channel_taps(40_000, 110_000)
        self.assertTrue(np.iscomplexobj(taps))
        dc = self._response(taps, 0)
        self.assertGreater(self._response(taps, 90_000), 0.5 * dc)       # kept above
        self.assertLess(self._response(taps, -90_000), 0.1 * dc)         # cut below

    def test_decimating_fir_accepts_complex_taps(self):
        taps = channel_taps(40_000, 110_000)
        fir = DecimatingFir(taps, 8, np.complex64)
        n = 8192
        x = np.exp(2j * np.pi * 80_000 / FS_IN * np.arange(n)).astype(np.complex64)
        y = fir.process(x)
        z = fir.process(np.exp(2j * np.pi * -80_000 / FS_IN * np.arange(n)).astype(np.complex64))
        self.assertGreater(np.mean(np.abs(y[100:])), 5 * np.mean(np.abs(z[100:])))

    def test_edge_helpers(self):
        self.assertEqual(fr.clamp_edge(10_000), fr.EDGE_MIN_HZ)
        self.assertEqual(fr.clamp_edge(500_000), fr.EDGE_MAX_HZ)
        self.assertEqual(fr.clamp_edge(80_340), 80_300)
        self.assertEqual(fr.edges_from_bandwidth(150_000), (75_000, 75_000))

    def test_demod_edges_still_demodulate(self):
        demod = WbfmDemodulator()
        demod.set_edges(70_000, 110_000)
        self.assertEqual(demod.edges_hz, (70_000, 110_000))
        sig = WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8))
        for _ in range(3):
            res = demod.process(sig.block(131_072))
        self.assertGreater(sinad_db(res.audio[2000:, 0]), 20)

    def test_pipeline_set_edges(self):
        p = LiveFmPipeline()
        p.set_edges(60_000, 100_000)
        self.assertEqual(p.bandwidth_hz, 160_000)


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class StereoBlendTests(unittest.TestCase):
    def test_hysteresis_and_smoothing(self):
        b = fr.StereoBlend()
        rise = [b.update(40, True) for _ in range(150)]
        self.assertLess(rise[0], 0.2, "stereo fades in, it doesn't jump")
        self.assertEqual(b.amount, 1.0)
        # small dip inside the hysteresis band holds
        hold = b.update(fr.BLEND_HI_DB - 1, True)
        self.assertGreater(hold, 0.9)
        # strong drop falls smoothly, not in one step
        first = b.update(fr.BLEND_LO_DB, True)
        self.assertLess(first, 1.0)
        self.assertGreater(first, 0.0)
        for _ in range(40):
            b.update(fr.BLEND_LO_DB, True)
        self.assertEqual(b.amount, 0.0)

    def test_no_pilot_is_mono_at_once(self):
        b = fr.StereoBlend()
        for _ in range(150):
            b.update(40, True)
        self.assertEqual(b.update(40, False), 0.0)

    def test_blend_follows_noise(self):
        amounts = []
        for noise in (0.0, 0.1, 0.3):
            sig = WbfmTestSignal(left=(1000, 0.8), right=None, noise=noise, seed=3)
            demod = WbfmDemodulator()
            for _ in range(8):
                res = demod.process(sig.block(65_536))
            amounts.append(res.blend)
        self.assertGreater(amounts[0], 0.9)
        self.assertLess(amounts[2], 0.2)
        self.assertGreaterEqual(amounts[0], amounts[1])
        self.assertGreaterEqual(amounts[1], amounts[2])

    def test_blend_off_is_hard_switch(self):
        sig = WbfmTestSignal(left=(1000, 0.8), right=None, noise=0.3, seed=3)
        demod = WbfmDemodulator()
        demod.blend_enabled = False
        for _ in range(5):
            res = demod.process(sig.block(65_536))
        self.assertIn(res.blend, (0.0, 1.0))


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class EqualizerTests(unittest.TestCase):
    def _run(self, eq, blocks=10):
        sig = WbfmTestSignal(left=(1000, 0.8), right=(1000, 0.8), noise=0.0, seed=1)
        demod = WbfmDemodulator()
        demod.set_equalizer(eq)
        res = None
        for _ in range(blocks):
            res = demod.process(multipath(sig.block(131_072), a=0.5, delay=30))
        return demod, res

    def test_cma_improves_multipath(self):
        _, plain = self._run(False)
        demod, eq = self._run(True)
        s0, s1 = sinad_db(plain.audio[:, 0]), sinad_db(eq.audio[:, 0])
        self.assertGreater(s1, s0 + 2.0, f"SINAD {s0:.1f} -> {s1:.1f} dB")
        self.assertIsNotNone(eq.eq_quality)
        self.assertGreater(eq.eq_improvement_db, 6)

    def test_equalizer_cpu_cost(self):
        demod, _ = self._run(True, blocks=6)
        ms = demod.eq_ms
        budget = 131_072 / FS_IN * 1000
        print(f"\n[bench] equalizer {ms:.2f} ms per {budget:.0f} ms block "
              f"({100 * ms / budget:.1f}% of one core)")
        self.assertLess(ms, budget * 0.25)

    def test_equalizer_recovers_from_garbage(self):
        cma = fr.CmaEqualizer()
        cma.process((np.random.default_rng(0).normal(size=4096) * 1e6).astype(np.complex64))
        out = cma.process(np.exp(1j * np.linspace(0, 200, 4096)).astype(np.complex64))
        self.assertTrue(np.all(np.isfinite(out)))


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class GainOptimizerUnitTests(unittest.TestCase):
    def test_clip_fraction(self):
        self.assertEqual(fr.clip_fraction(bytes([128] * 100)), 0.0)
        self.assertAlmostEqual(fr.clip_fraction(bytes([0, 255, 128, 128])), 0.5)
        iq = np.array([0.999 + 0j, 0.1 + 0.1j], np.complex64)
        self.assertAlmostEqual(fr.clip_fraction(iq), 0.25)

    def test_choose_best_gain(self):
        P = fr.GainPoint
        pts = [P(10, 20, 0), P(30, 30, 0), P(35, 30.5, 0), P(45, 40, 0.05)]
        self.assertEqual(fr.choose_best_gain(pts).gain_db, 30)     # 45 clips; 30 within 1 dB
        self.assertEqual(fr.choose_best_gain([P(40, 30, 0.1), P(20, 10, 0.02)]).gain_db, 20)
        self.assertIsNone(fr.choose_best_gain([]))

    def test_sweep_steps_cover_the_v4_table(self):
        gains = [g / 10 for g in R820T_GAINS]       # the R828D (V4) table is the same 29 steps
        steps = fr.sweep_steps(gains, 15)
        self.assertLessEqual(len(steps), 15)
        self.assertEqual(steps[0], 0.0)
        self.assertEqual(steps[-1], 49.6)
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(fr.sweep_steps([0, 10, 20]), [0.0, 10.0, 20.0])

    def test_gain_sweep_state_machine(self):
        sw = fr.GainSweep([10.0, 20.0], settle=1, measure=3)
        changes = [sw.feed(15 + i, 0.0) for i in range(4)]
        self.assertEqual(changes, [False, False, False, True])
        self.assertEqual(sw.current_gain, 20.0)
        for _ in range(4):
            sw.feed(25, 0.01)
        self.assertTrue(sw.done)
        self.assertEqual([p.gain_db for p in sw.points], [10.0, 20.0])
        self.assertEqual(sw.best().gain_db, 10.0)       # 20 dB overloaded

    def test_simulated_model_has_a_sweet_spot(self):
        pts = [fr.simulated_gain_point(g / 10, 35) for g in R820T_GAINS]
        best = fr.choose_best_gain(pts)
        self.assertGreater(best.gain_db, 10)
        self.assertLess(best.gain_db, 49.6)
        self.assertFalse(best.overloaded)


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class PpmTests(unittest.TestCase):
    def test_sign_and_clamp(self):
        # station shows up 2 kHz high at 100 MHz -> crystal slow -> -20 ppm
        self.assertEqual(fr.ppm_from_offset(2_000, 100e6, 0), -20)
        self.assertEqual(fr.ppm_from_offset(-1_000, 100e6, 5), 15)
        self.assertEqual(fr.ppm_from_offset(1e6, 100e6, 0), -fr.PPM_LIMIT)

    def test_estimator_on_offset_signal(self):
        sig = WbfmTestSignal(offset_hz=OFFSET_HZ + 2_000, noise=0.01)
        demod = WbfmDemodulator()
        est = fr.PpmEstimator(97_900_000, 0, seconds=0.4)
        while not est.done:
            res = demod.process(sig.block(131_072))
            est.feed(res.freq_offset_hz, 131_072 / FS_IN)
        self.assertAlmostEqual(est.offset_hz(), 2_000, delta=150)
        self.assertIn(est.result(), (-22, -21, -20, -19))


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class BiasTeeLibraryTests(unittest.TestCase):
    def test_detects_bias_tee_export(self):
        cdll = FakeCDLL()
        cdll.rtlsdr_set_bias_tee = __import__("tests.fakes", fromlist=["_Fn"])._Fn(
            lambda dev, on: cdll._log("bias", on) or 0)
        lib = RtlSdrLibrary(cdll) if HAVE_QT else None
        if lib is None:
            self.skipTest("needs the wrapper")
        self.assertTrue(lib.has_bias_tee)
        dev = lib.open(0)
        self.assertTrue(dev.supports_bias_tee)
        dev.set_bias_tee(True)
        dev.close()
        bias = [c for c in cdll.calls if c[0] == "bias"]
        self.assertEqual(bias, [("bias", 1), ("bias", 0)], "close always turns 5 V off")

    def test_missing_export_is_graceful(self):
        if not HAVE_QT:
            self.skipTest("needs the wrapper")
        lib = RtlSdrLibrary(FakeCDLL())
        self.assertFalse(lib.has_bias_tee)
        dev = lib.open(0)
        self.assertFalse(dev.supports_bias_tee)
        from modules.rtlsdr_source import RtlSdrError
        with self.assertRaises(RtlSdrError):
            dev.set_bias_tee(True)
        dev.set_freq_correction(1)       # always available
        dev.close()


def _synth_crowded(frames=20, neighbor=True, spur=True, impulses=True, noise=0.01, seed=5):
    """Station at the tuning offset plus a strong neighbour 200 kHz up, a birdie 160 kHz down
    and occasional broadband bursts. Yields (iq, is_impulse_block)."""
    main = WbfmTestSignal(noise=noise, amplitude=0.5, seed=seed)
    nb = WbfmTestSignal(offset_hz=OFFSET_HZ + 200_000, amplitude=0.35, seed=seed + 1,
                        left=(400, 0.8), right=(700, 0.8))
    rng = np.random.default_rng(seed)
    n = 65_536
    t0 = 0
    for i in range(frames):
        x = main.block(n)
        if neighbor:
            x = x + nb.block(n)
        t = (t0 + np.arange(n)) / FS_IN
        t0 += n
        if spur:
            x = x + 0.02 * np.exp(2j * np.pi * (OFFSET_HZ - 160_000) * t)
        hit = impulses and i % 4 == 3
        if hit:
            x = x + 0.4 * (rng.normal(size=n) + 1j * rng.normal(size=n))
        yield x.astype(np.complex64), hit


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class StaticDetectionTests(unittest.TestCase):
    def _report(self, **kw):
        p = LiveFmPipeline()
        det = None
        for iq, _hit in _synth_crowded(**kw):
            frame = p.spectrum(iq)
            if det is None:
                det = StaticDetector(p.span_hz, len(frame))
            det.feed(frame)
        return det.analyze()

    def test_flags_neighbor_spur_and_impulses(self):
        rep = self._report()
        kinds = rep.kinds()
        self.assertIn("neighbor", kinds)
        self.assertIn("spur", kinds)
        self.assertIn("impulse", kinds)
        nb = [f for f in rep.flags if f.kind == "neighbor"]
        self.assertTrue(all(f.side == "right" for f in nb))
        spur = [f for f in rep.flags if f.kind == "spur"]
        self.assertTrue(any(abs((f.lo_hz + f.hi_hz) / 2 + 160_000) < 8_000 for f in spur))
        self.assertIn("neighbo", rep.summary().lower())

    def test_fit_edges_moves_the_right_edge_only(self):
        rep = self._report()
        lo, hi, text = fit_edges(rep, (100_000, 100_000))
        self.assertEqual(lo, 100_000, "nothing flagged inside the left edge")
        self.assertLess(hi, 100_000)
        self.assertGreaterEqual(hi, min(rep.occupied_hz[1], PROTECT_HZ) - 1)
        self.assertIn("Edges set", text)

    def test_clean_station_is_left_alone(self):
        rep = self._report(neighbor=False, spur=False, impulses=False)
        self.assertEqual(rep.flags, [])
        self.assertEqual(fit_edges(rep, (100_000, 100_000))[:2], (100_000, 100_000))

    def test_weak_station_says_in_band(self):
        rep = self._report(neighbor=False, spur=False, impulses=False, noise=0.6)
        self.assertTrue(rep.in_band)
        self.assertIn("gain", rep.in_band.lower())
        self.assertIn("antenna", rep.in_band.lower())


class _ResizeCounter(QObject if HAVE_QT else object):
    def __init__(self, widget):
        super().__init__(widget)
        self.count = 0
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() in (QEvent.Type.StyleChange,):
            self.count += 1
        return False


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class WaterfallEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _wf(self):
        wf = WaterfallWidget()
        wf.resize(900, 300)
        wf.set_center(97.9)
        wf.show()
        self.app.processEvents()
        return wf

    def test_set_edges_emits_and_is_asymmetric(self):
        wf = self._wf()
        got, done = [], []
        wf.edges_changed.connect(lambda a, b: got.append((a, b)))
        wf.edges_committed.connect(lambda a, b: done.append((a, b)))
        wf.set_edges_hz(60_000, 110_000, commit=True)
        self.assertEqual(wf.edges_hz, (60_000, 110_000))
        self.assertTrue(wf.is_asymmetric)
        self.assertEqual(got[-1], (60_000, 110_000))
        self.assertEqual(done[-1], (60_000, 110_000))
        self.assertIn("-60", wf.passband_label())
        wf.close()

    def _x_of(self, wf, rel_hz):
        return wf._x_of(97.9 + rel_hz / 1e6)

    def test_shift_drag_moves_one_edge(self):
        wf = self._wf()
        wf.set_edges_hz(100_000, 100_000)
        x_hi = self._x_of(wf, 100_000)
        if x_hi is None:
            self.skipTest("no pixel helper")
        y = wf.height() // 2
        mods = Qt.KeyboardModifier.ShiftModifier

        def ev(kind, x, buttons):
            return QMouseEvent(kind, QPointF(x, y), QPointF(wf.mapToGlobal(QPoint(int(x), y))),
                               Qt.MouseButton.LeftButton, buttons, mods)
        wf.mousePressEvent(ev(QEvent.Type.MouseButtonPress, x_hi, Qt.MouseButton.LeftButton))
        wf.mouseMoveEvent(ev(QEvent.Type.MouseMove, x_hi - 60, Qt.MouseButton.LeftButton))
        wf.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, x_hi - 60, Qt.MouseButton.NoButton))
        lo, hi = wf.edges_hz
        self.assertEqual(lo, 100_000)
        self.assertLess(hi, 100_000)
        wf.close()

    def test_static_overlay_paints(self):
        wf = self._wf()
        p = LiveFmPipeline()
        det = None
        for iq, hit in _synth_crowded(frames=12):
            frame = p.spectrum(iq)
            det = det or StaticDetector(p.span_hz, len(frame))
            det.feed(frame)
            wf.push_frame(frame, impulse=hit)
        wf.set_static_report(det.analyze())
        img = wf.grab()
        self.assertFalse(img.isNull())
        wf.set_static_report(None)
        wf.grab()
        wf.close()


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class TabReceptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(Path(self.tmp.name) / "s.json")
        self._env = os.environ.pop("RADIO_BROWSER_SOURCE", None)
        os.environ["RADIO_BROWSER_SOURCE"] = "sim"
        FmRadioTab.bias_tee_on = False
        self.tab = FmRadioTab(parse_address("rf.fm.97.9"), settings=self.settings)
        self.tab.resize(1200, 800)
        self.tab.show()
        self.pump(0.2)

    def tearDown(self):
        self.tab.stop()
        self.tab.close()
        self.pump(0.1)
        os.environ.pop("RADIO_BROWSER_SOURCE", None)
        if self._env is not None:
            os.environ["RADIO_BROWSER_SOURCE"] = self._env
        FmRadioTab.bias_tee_on = False
        self.tmp.cleanup()

    def pump(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def wait_for(self, cond, timeout=8.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return False

    def test_controls_exist_and_tab_is_no_taller(self):
        t = self.tab
        for name in ("static_button", "fit_button", "edge_reset_button", "eq_check",
                     "blend_check", "eq_label", "blend_label", "radio_button"):
            self.assertTrue(hasattr(t, name), name)
        self.assertLessEqual(t.minimumSizeHint().height(), 850)
        self.assertLessEqual(t.minimumSizeHint().width(), 960)

    def test_waterfall_height_fixed_and_no_restyle_on_resize(self):
        t = self.tab
        for _ in range(10):
            t.tick()
        self.pump(0.1)
        h = t.waterfall.height()
        counters = [_ResizeCounter(w) for w in (t.eq_label, t.blend_label, t.fit_button,
                                                t.static_button)]
        for w in (1100, 1300, 1150, 1250):
            t.resize(w, 800)
            self.pump(0.05)
        for _ in range(20):
            t.tick()
        self.pump(0.1)
        self.assertEqual(t.waterfall.height(), h)
        self.assertEqual(sum(c.count for c in counters), 0)

    def test_labels_do_not_change_every_frame(self):
        t = self.tab
        calls = []
        orig = t.blend_label.setText
        t.blend_label.setText = lambda s: (calls.append(s), orig(s))
        for _ in range(30):
            t.tick()
        self.assertLess(len(calls), 10)

    def test_eq_and_blend_labels(self):
        t = self.tab
        t.set_equalizer(True)
        self.assertEqual(t.eq_label.text(), "EQ: On")          # v3.5.1 badge texts
        t.set_equalizer(False)
        self.assertEqual(t.eq_label.text(), "EQ: Off")
        t.set_stereo_blend(False)
        self.assertEqual(t.blend_label.text(), "hard")
        t.set_stereo_blend(True)
        for _ in range(10):
            t.tick()
        self.assertTrue(t.blend_label.text().endswith("%") or t.blend_label.text() == "--")
        self.assertTrue(self.settings.get("fm_stereo_blend", None) in (True, None))

    def test_edges_persist_and_sync_with_dialog(self):
        t = self.tab
        d = t.open_radio_settings()
        self.assertIsInstance(d, RadioSettingsDialog)
        d.edge_lo_spin.setValue(70.0)
        self.assertEqual(t.edges_hz(), (70_000, 125_000))
        self.assertEqual(self.settings.get("fm_edges"), [70_000, 125_000])
        t.waterfall.set_edges_hz(90_000, 110_000, commit=True)
        self.assertEqual((d.edge_lo_spin.value(), d.edge_hi_spin.value()), (90.0, 110.0))
        t.reset_edges()
        self.assertEqual(t.edges_hz(), (125_000, 125_000))
        d.close()

    def test_static_detection_and_fit(self):
        t = self.tab
        t.static_button.setChecked(True)
        self.assertTrue(t.static_detection_on())
        for _ in range(40):
            t.tick()
        self.assertIsNotNone(t.static_report())
        self.assertTrue(t.fit_button.isEnabled())
        text = t.fit_edges_now()
        self.assertIn("Edges", text)
        t.static_button.setChecked(False)
        self.assertFalse(t.fit_button.isEnabled())

    def test_simulated_gain_optimizer(self):
        t = self.tab
        done = []
        t.gain_sweep_finished.connect(done.append)
        t.start_gain_optimizer()
        self.assertTrue(t.is_gain_sweeping())
        self.assertTrue(self.wait_for(lambda: done, 10))
        self.assertFalse(done[0].get("cancelled"))
        self.assertFalse(t.is_gain_sweeping())
        self.assertFalse(t.gain_auto())
        self.assertIn(t.gain_db(), [g / 10 for g in R820T_GAINS])

    def test_cancel_restores_gain(self):
        t = self.tab
        before = (t.gain_auto(), t.gain_db())
        done = []
        t.gain_sweep_finished.connect(done.append)
        t.start_gain_optimizer()
        self.pump(0.3)
        t.cancel_gain_optimizer()
        self.assertTrue(done and done[-1].get("cancelled"))
        self.assertEqual((t.gain_auto(), t.gain_db()), before)

    def test_replay_refuses_gain_sweep(self):
        t = self.tab
        t._source_key = SOURCE_FILE
        try:
            msg = t.start_gain_optimizer()
        finally:
            t._source_key = SOURCE_SIM
        self.assertIn("IQ recording", msg)
        self.assertFalse(t.is_gain_sweeping())

    def test_ppm_and_bias_in_sim(self):
        t = self.tab
        self.assertIn("needs real signal", t.start_ppm_estimate())
        t.set_ppm(3)
        self.assertEqual(self.settings.get("rtl_ppm"), 3)
        self.assertFalse(t.set_bias_tee(True), "the simulator has no bias-tee")
        self.assertFalse(t.bias_tee())
        d = t.open_radio_settings()
        self.assertFalse(d.bias_check.isEnabled())
        self.assertEqual(d.ppm_spin.value(), 3)
        self.assertEqual(d.bias_check.toolTip(), BIAS_WARNING)
        d.close()

    def test_replay_ppm_estimate_and_gain_refusal(self):
        from modules import recorder as rec
        t = self.tab
        path = Path(self.tmp.name) / "offset.cu8"
        sig = WbfmTestSignal(offset_hz=OFFSET_HZ + 2_000, noise=0.01)
        path.write_bytes(rec.IqRecorder.to_u8(sig.block(FS_IN * 2)))
        path.with_suffix(".json").write_text(json.dumps(
            {"center_freq_hz": 97_650_000, "sample_rate_hz": FS_IN, "station_freq_hz": 97_900_000}))
        self.assertIsNone(t.open_iq_file(path))
        self.assertEqual(t.source_key(), SOURCE_FILE)
        self.assertTrue(self.wait_for(lambda: t._live_active, 8))
        got = []
        t.ppm_estimate_done.connect(got.append)
        self.assertEqual(t.start_ppm_estimate(), "")
        self.assertTrue(self.wait_for(lambda: any(g.get("ppm") is not None for g in got), 12))
        res = [g for g in got if g.get("ppm") is not None][0]
        self.assertIn(res["ppm"], (-22, -21, -20, -19))
        self.assertFalse(res["can_apply"], "a recording can't change the dongle")
        self.assertIn("IQ recording", t.start_gain_optimizer())

    def test_preset_edges_round_trip(self):
        path = Path(self.tmp.name) / "p.json"
        store = PresetStore(path)
        store.add(101.1, "Test", edges=(80_000, 100_000))
        store.add(99.5, "Plain")
        again = PresetStore(path)
        by = {p.label: p for p in again.presets()}
        self.assertEqual(tuple(by["Test"].edges), (80_000, 100_000))
        self.assertIsNone(by["Plain"].edges)
        self.assertNotIn('"edges": null', path.read_text())


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class WorkerReceptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def pump_until(self, cond, timeout=15.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return False

    def _library(self, bias=True):
        lib = FakeLibrary()
        dev = lib.device
        dev.bias = []
        dev.ppm = []
        if bias:
            dev.supports_bias_tee = True
            dev.set_bias_tee = lambda on: dev.bias.append(bool(on))
        dev.set_freq_correction = lambda p: dev.ppm.append(int(p))
        base = dev.signal

        class GainSignal:
            """Clean at moderate gain, clipped above 40 dB."""
            def block(self_inner, n):
                g = dev.gains[-1][1] if dev.gains and not dev.gains[-1][0] else 30.0
                iq = base.block(n) * (10 ** ((g - 30) / 20))
                if g > 40:
                    iq = np.clip(iq.real, -1, 1) + 1j * np.clip(iq.imag, -1, 1)
                elif g < 10:
                    iq = iq + 0.05 * (np.random.default_rng(int(g)).normal(size=n)
                                      + 1j * np.random.default_rng(int(g) + 1).normal(size=n))
                return iq.astype(np.complex64)
        dev.signal = GainSignal()
        return lib

    def test_sweep_picks_a_non_clipping_gain_and_bias_turns_off(self):
        lib = self._library()
        worker = RtlSdrWorker(97_900_000, auto_gain=False, gain_db=30.0, library_factory=lambda: lib,
                              display_fps=1000, ack_required=False, read_mode="sync",
                              ppm=2, bias_tee=True, equalizer=True, edges_hz=(80_000, 100_000))
        done, prog = [], []
        worker.sweep_done.connect(done.append)
        worker.sweep_progress.connect(prog.append)
        worker.start()
        try:
            self.assertTrue(self.pump_until(lambda: worker.chunks >= 2))
            self.assertTrue(worker.caps["bias_tee"])
            self.assertEqual(lib.device.bias[:1], [True])
            self.assertIn(2, lib.device.ppm)
            worker.start_gain_sweep([5.0, 20.0, 30.0, 44.5, 49.6])
            self.assertTrue(self.pump_until(lambda: done, 30))
            best = done[0]["best"]
            self.assertIsNotNone(best)
            self.assertLessEqual(best.gain_db, 40)
            self.assertFalse(best.overloaded)
            self.assertEqual(len(prog), 5)
            self.assertEqual(worker.gain_setting, (False, best.gain_db))
        finally:
            worker.stop_and_wait()
        self.assertEqual(lib.device.bias[-1], False, "bias-tee is off when the radio closes")

    def test_cancel_puts_gain_back(self):
        lib = self._library(bias=False)
        worker = RtlSdrWorker(97_900_000, auto_gain=False, gain_db=30.0, library_factory=lambda: lib,
                              display_fps=1000, ack_required=False, read_mode="sync")
        done = []
        worker.sweep_done.connect(done.append)
        worker.start()
        try:
            self.assertTrue(self.pump_until(lambda: worker.chunks >= 2))
            self.assertFalse(worker.caps["bias_tee"])
            worker.start_gain_sweep(fr.sweep_steps([g / 10 for g in R820T_GAINS]))
            self.assertTrue(self.pump_until(lambda: worker.sweep is not None))
            worker.cancel_gain_sweep()
            self.assertTrue(self.pump_until(lambda: done))
            self.assertTrue(done[0]["cancelled"])
            self.assertEqual(lib.device.gains[-1], (False, 30.0))
        finally:
            worker.stop_and_wait()


FIXTURE = Path(__file__).parent / "fixtures" / "rec_105_5.cu8"   # Matthew's 105.5 MHz capture


def _fixture_iq(seconds=None):
    raw = np.fromfile(FIXTURE, np.uint8)
    if seconds:
        raw = raw[: int(seconds * FS_IN) * 2]
    return raw, ((raw[0::2].astype(np.float32) - 127.5) / 127.5
                 + 1j * (raw[1::2].astype(np.float32) - 127.5) / 127.5).astype(np.complex64)


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class WideFilterAndHeadroomTests(unittest.TestCase):
    def test_default_is_wide_and_tab_path_uses_480k_if(self):
        from modules.wbfm import DEFAULT_BANDWIDTH_HZ, FS_IF_WIDE
        self.assertEqual(DEFAULT_BANDWIDTH_HZ, 250_000)
        d = WbfmDemodulator()
        self.assertEqual(d.fs_if, FS_IF_WIDE)
        self.assertEqual(WbfmDemodulator(wide_if=False).fs_if, 240_000)
        self.assertEqual(fr.DEFAULT_EDGE_HZ * 2, DEFAULT_BANDWIDTH_HZ)

    def test_soft_limit(self):
        from modules.wbfm import soft_limit
        x = np.array([0.5, -0.85, 0.95, 1.27, -3.0], np.float32)
        y = soft_limit(x)
        self.assertTrue(np.allclose(y[:2], x[:2]))
        self.assertTrue(np.all(np.abs(y) <= 1.0))
        self.assertTrue(y[3] > y[2] > 0.9)

    def test_overdeviated_audio_never_clips(self):
        sig = WbfmTestSignal(left=(1000, 1.3), right=(1000, 1.3))
        d = WbfmDemodulator()
        for _ in range(3):
            res = d.process(sig.block(131_072))
        self.assertLessEqual(float(np.max(np.abs(res.audio))), 1.0)

    def test_monitor_channels_keep_the_narrow_if(self):
        from modules.multichannel import Channelizer
        ch = Channelizer(97_650_000, {"a": (97_900_000, "fm")})
        self.assertFalse(ch.demods["a"].wide_if)

    def test_rms_tiebreak_and_clip_is_hard(self):
        P = fr.GainPoint
        pts = [P(20, 30.0, 0.0, 40), P(30, 30.5, 0.0, 78), P(40, 31.0, 0.004, 120)]
        self.assertEqual(fr.choose_best_gain(pts).gain_db, 30)
        self.assertAlmostEqual(fr.rms_counts(bytes([0, 255] * 50)), 127.5)


@unittest.skipUnless(HAVE_NP and FIXTURE.exists(), "105.5 MHz capture not present")
class RealCaptureTests(unittest.TestCase):
    """Matthew's real capture: 105.5 MHz, centre 105.25 MHz, 1.92 Msps, strong and clipped."""

    @classmethod
    def setUpClass(cls):
        cls.raw, cls.iq = _fixture_iq()

    def test_clipping_is_measured(self):
        self.assertAlmostEqual(fr.clip_fraction(self.raw.tobytes()), 0.374, delta=0.01)
        self.assertGreater(fr.rms_counts(self.raw.tobytes()), 95)

    def _demod(self, **kw):
        d = WbfmDemodulator(**kw)
        out = []
        for i in range(0, len(self.iq) - 131_072, 131_072):
            out.append(d.process(self.iq[i:i + 131_072]))
        return d, out

    def test_strong_station_gets_full_stereo_and_no_clipped_audio(self):
        d, out = self._demod()
        self.assertTrue(out[-1].stereo)
        self.assertGreater(np.median([r.stereo_quality_db for r in out[10:]]), 19)
        self.assertGreaterEqual(out[-1].blend, 0.95)
        peak = max(float(np.max(np.abs(r.audio))) for r in out)
        self.assertLessEqual(peak, 1.0)

    def test_wide_filter_beats_the_old_200k_path(self):
        _, old = self._demod(bandwidth_hz=200_000, wide_if=False)
        _, new = self._demod()
        q_old = np.median([r.stereo_quality_db for r in old[10:]])
        q_new = np.median([r.stereo_quality_db for r in new[10:]])
        self.assertGreater(q_new, q_old + 1.0, f"{q_old:.1f} -> {q_new:.1f} dB")

    def test_station_carrier_and_ppm(self):
        _, out = self._demod()
        off = np.median([r.freq_offset_hz for r in out[10:]])
        self.assertLess(abs(off), 150)
        self.assertLessEqual(abs(fr.ppm_from_offset(off, 105_500_000)), 1)

    def test_static_detection_sees_no_neighbours(self):
        p = LiveFmPipeline()
        det = None
        for i in range(0, min(len(self.iq), 20 * 65_536), 65_536):
            frame = p.spectrum(self.iq[i:i + 65_536])
            det = det or StaticDetector(p.span_hz, len(frame))
            det.feed(frame)
        rep = det.analyze()
        self.assertNotIn("neighbor", rep.kinds())
        self.assertGreater(rep.snr_db, 25)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class ManualGainPathTests(unittest.TestCase):
    """Matthew: lowering RF gain "didn't seem to do anything". Check every step to the V4."""

    def test_wrapper_sets_manual_mode_before_the_snapped_gain(self):
        cdll = FakeCDLL()
        dev = RtlSdrLibrary(cdll).open(0)
        cdll.calls.clear()
        self.assertEqual(dev.set_gain(False, 20.3), 20.7)     # nearest V4/R828D step (19.7 / 20.7)
        calls = [c for c in cdll.calls if c[0] in ("agc", "gain_mode", "gain")]
        self.assertEqual(calls, [("agc", 0), ("gain_mode", 1), ("gain", 207)])
        cdll.calls.clear()
        self.assertIsNone(dev.set_gain(True))
        self.assertIn(("gain_mode", 0), cdll.calls)
        self.assertEqual(dev.set_gain(False, 99), 49.6)
        self.assertEqual(dev.set_gain(False, -5), 0.0)
        dev.close()

    def test_worker_applies_changes_and_keeps_gain_across_retune_and_reopen(self):
        app = QApplication.instance() or QApplication([])
        lib = FakeLibrary()
        w = RtlSdrWorker(97_900_000, auto_gain=False, gain_db=40.0, library_factory=lambda: lib,
                         display_fps=1000, ack_required=False, read_mode="sync")
        w.start()

        def pump(cond, t=10):
            end = time.monotonic() + t
            while time.monotonic() < end:
                app.processEvents()
                if cond():
                    return True
                time.sleep(0.01)
            return False
        try:
            self.assertTrue(pump(lambda: w.chunks >= 2))
            self.assertEqual(lib.device.gains[0], (False, 40.0))
            w.set_gain(False, 10.0)
            self.assertTrue(pump(lambda: lib.device.gains[-1] == (False, 10.0)))
            self.assertEqual(w.applied_gain_db, 10.0)
            n = len(lib.device.gains)
            w.set_frequency(98_500_000)
            self.assertTrue(pump(lambda: lib.device.freqs[-1] == 98_250_000))
            pump(lambda: False, 0.2)
            self.assertEqual(lib.device.gains[-1], (False, 10.0), "a retune leaves the gain alone")
            self.assertEqual(len(lib.device.gains), n, "librtlsdr keeps the gain over a retune")
        finally:
            w.stop_and_wait()
        # Handoff / restart: a new worker opens with the tab's current gain.
        lib2 = FakeLibrary()
        w2 = RtlSdrWorker(98_500_000, auto_gain=False, gain_db=10.0, library_factory=lambda: lib2,
                          display_fps=1000, ack_required=False, read_mode="sync")
        w2.start()
        try:
            self.assertTrue(pump(lambda: w2.chunks >= 1))
            self.assertEqual(lib2.device.gains[0], (False, 10.0))
        finally:
            w2.stop_and_wait()


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class ClipIndicatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tab = FmRadioTab(parse_address("rf.fm.97.9"),
                              settings=Settings(Path(self.tmp.name) / "s.json"))
        self.tab.resize(1200, 800)
        self.tab.show()
        self.app.processEvents()

    def tearDown(self):
        self.tab.stop()
        self.tab.close()
        self.app.processEvents()
        self.tmp.cleanup()

    def test_live_clip_turns_red_and_back(self):
        t = self.tab
        t._update_clip(0.374)
        self.assertEqual(t.clip_label.text(), "CLIP 37%")
        self.assertEqual(t.clip_label.property("state"), "clip")
        t._update_clip(0.008)                     # inside the hysteresis band: still red
        self.assertEqual(t.clip_label.property("state"), "clip")
        t._update_clip(0.0)
        self.assertEqual(t.clip_label.property("state"), "ok")
        self.assertEqual(t.clip_label.text(), "ADC ok")
        t._update_clip(None)
        self.assertEqual(t.clip_label.text(), "")

    def test_sim_clip_follows_the_gain_slider(self):
        t = self.tab
        t.gain_auto_check.setChecked(False)
        t.gain_slider.setValue(496)
        t.tick()
        self.assertEqual(t.clip_label.property("state"), "clip")
        t.gain_slider.setValue(200)
        t.tick()
        self.assertEqual(t.clip_label.property("state"), "ok")

    def test_run_button_says_stop_radio(self):
        self.assertIn(self.tab.run_button.text(), ("Stop radio", "Start radio"))

    def test_old_200k_default_is_upgraded_once(self):
        s = Settings(Path(self.tmp.name) / "old.json")
        s.set("fm_bandwidth_hz", 200_000)
        t = FmRadioTab(parse_address("rf.fm.97.9"), settings=s)
        self.assertEqual(t.edges_hz(), (125_000, 125_000))
        t.close()
        s2 = Settings(Path(self.tmp.name) / "chosen.json")
        s2.set("fm_bandwidth_hz", 200_000)
        s2.set("fm_filter_v35", True)            # chosen on purpose in v3.5: kept
        t2 = FmRadioTab(parse_address("rf.fm.97.9"), settings=s2)
        self.assertEqual(t2.edges_hz(), (100_000, 100_000))
        t2.close()


if __name__ == "__main__":
    unittest.main()
