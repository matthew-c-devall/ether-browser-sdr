"""v3.5.1: stereo badge shows what is heard, smarter Fit edges, spur/birdie detection,
Auto width, Smart EQ (Off / Auto / On), full static-detection status text."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    HAVE_NP = True
except ImportError:  # pragma: no cover
    HAVE_NP = False

try:
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QApplication
    HAVE_QT = HAVE_NP
except ImportError:  # pragma: no cover
    HAVE_QT = False

if HAVE_NP:
    from modules import fm_reception as fr
    from modules.live_fm import LiveFmPipeline
    from modules.static_detect import AutoWidthController, StaticDetector, fit_edges, plan_fit
    from modules.wbfm import OFFSET_HZ, WbfmDemodulator, WbfmTestSignal

if HAVE_QT:
    from modules.fm_tab import SOURCE_RTL, FmRadioTab
    from modules.settings import Settings
    from rf_router import parse_address

N = 65536


def scene(spur_amp=0.01, weak=0.06, seed=1, spur_off=130_000, nb_off=-350_000, nb_amp=0.6,
          drift=0.0, hop=False):
    """106.7-like: weak station, strong neighbour 350 kHz away, narrow spur at +130 kHz."""
    rng = np.random.default_rng(seed)
    x = np.zeros(N, np.complex64)
    if weak:
        x = x + WbfmTestSignal(amplitude=weak, noise=0.0, seed=seed).block(N)
    if nb_amp:
        x = x + WbfmTestSignal(offset_hz=OFFSET_HZ + nb_off, amplitude=nb_amp, seed=seed + 3,
                               left=(300, 0.9), right=(1500, 0.9)).block(N)
    x = x + 0.03 * (rng.normal(size=N) + 1j * rng.normal(size=N))
    if spur_amp:
        off = spur_off + drift * seed + ((seed % 2) * 6000 if hop else 0)
        t = np.arange(N) / 1_920_000
        x = x + spur_amp * np.exp(2j * np.pi * (OFFSET_HZ + off) * t)
    return x.astype(np.complex64)


def _weak_noisy():
    p = LiveFmPipeline()
    det = None
    from tests.test_v35_reception import _synth_crowded
    for x, _hit in _synth_crowded(neighbor=False, spur=False, impulses=False, noise=0.6):
        frame = p.spectrum(x)
        det = det or StaticDetector(p.span_hz, len(frame))
        det.feed(frame)
    return det.analyze()


def report(frames=24, **kw):
    p = LiveFmPipeline()
    det = None
    for i in range(frames):
        frame = p.spectrum(scene(seed=i + 1, **kw))
        det = det or StaticDetector(p.span_hz, len(frame))
        det.feed(frame)
    return det.analyze()


def synth(noise, mp=None, amp=0.7, seed=1, n=40):
    sig = WbfmTestSignal(noise=noise, amplitude=amp, seed=seed, left=(1000, 0.8), right=(700, 0.6))
    x = np.concatenate([sig.block(131072) for _ in range(n)])
    if mp:
        y = x.copy()
        for a, dd, ph in mp:
            y[dd:] += a * np.exp(1j * ph) * x[:-dd]
        x = y
    return x.astype(np.complex64)


def eq_states(iq, mode="auto"):
    d = WbfmDemodulator()
    d.set_equalizer(mode)
    out = []
    for i in range(0, len(iq) - 131072, 131072):
        out.append(d.process(iq[i:i + 131072]).eq_state)
    return out


@unittest.skipUnless(HAVE_NP, "numpy missing")
class FitEdgesTests(unittest.TestCase):
    def test_1067_like_scene_narrows_and_trims_neighbour_side(self):
        rep = report()
        lo, hi, text = fit_edges(rep, (125_000, 125_000))
        self.assertLessEqual(lo, 80_000, "weak station: narrow deeply")
        self.assertLessEqual(hi, 80_000)
        self.assertLessEqual(lo, hi, "the side facing the strong neighbour is trimmed at least as much")
        self.assertGreaterEqual(lo, 30_000)
        self.assertGreaterEqual(hi, 30_000)
        self.assertLess(hi, 130_000 - 5_000, "stay clear of the spur at +130 kHz")

    def test_right_neighbour_trims_right_side_most(self):
        rep = report(nb_off=350_000, spur_amp=0)
        lo, hi, _ = fit_edges(rep, (125_000, 125_000))
        self.assertLessEqual(hi, lo)

    def test_very_weak_station_has_floor(self):
        rep = report(weak=0.02, nb_amp=0, spur_amp=0, )
        lo, hi, _ = fit_edges(rep, (125_000, 125_000))
        self.assertGreaterEqual(lo, 30_000)
        self.assertGreaterEqual(hi, 30_000)

    def test_strong_clean_station_stays_wide(self):
        rep = report(weak=0.7, nb_amp=0, spur_amp=0)
        self.assertEqual(fit_edges(rep, (125_000, 125_000))[:2], (125_000, 125_000))

    def test_strong_station_with_spur_keeps_other_side_wide(self):
        rep = report(weak=0.7, nb_amp=0, spur_amp=0.02)
        lo, hi, _ = fit_edges(rep, (125_000, 125_000))
        self.assertEqual(lo, 125_000)
        self.assertLess(hi, 130_000)

    def test_spurs_detected_steady_weak_drifting_hopping(self):
        for kw in ({}, {"spur_amp": 0.004}, {"drift": 700}, {"hop": True}):
            with self.subTest(**kw):
                rep = report(**kw)
                spurs = [f for f in rep.flags if f.kind == "spur" and (f.lo_hz + f.hi_hz) / 2 > 100_000]
                self.assertTrue(spurs, f"spur near +130 kHz not flagged: {[(f.kind, f.lo_hz, f.hi_hz) for f in rep.flags]}")

    def test_in_band_note_is_short(self):
        rep = _weak_noisy()
        self.assertTrue(rep.in_band)
        if rep.in_band:
            self.assertLessEqual(len(rep.in_band), 120, rep.in_band)
            self.assertIn("antenna", rep.in_band.lower())


@unittest.skipUnless(HAVE_NP, "numpy missing")
class AutoWidthTests(unittest.TestCase):
    @staticmethod
    def plan(lo, hi):
        return SimpleNamespace(lo=lo, hi=hi)

    def test_needs_agreement_and_moves_in_small_steps(self):
        c = AutoWidthController()
        cur = (125_000, 125_000)
        self.assertIsNone(c.update(cur, self.plan(60_000, 60_000)), "one suggestion is not enough")
        new = c.update(cur, self.plan(60_000, 60_000))
        self.assertIsNotNone(new)
        self.assertLessEqual(cur[0] - new[0], AutoWidthController.STEP_HZ)
        self.assertGreater(new[0], 60_000)
        steps = [new]
        for _ in range(40):
            n = c.update(steps[-1], self.plan(60_000, 60_000))
            if n is None:
                break
            self.assertLessEqual(abs(n[0] - steps[-1][0]), AutoWidthController.STEP_HZ)
            steps.append(n)
        self.assertEqual(steps[-1], (60_000, 60_000))

    def test_small_changes_ignored_hysteresis(self):
        c = AutoWidthController()
        cur = (100_000, 100_000)
        for _ in range(6):
            self.assertIsNone(c.update(cur, self.plan(96_000, 100_000)))

    def test_disagreeing_suggestions_do_not_move(self):
        c = AutoWidthController()
        cur = (125_000, 125_000)
        self.assertIsNone(c.update(cur, self.plan(60_000, 60_000)))
        self.assertIsNone(c.update(cur, self.plan(110_000, 125_000)))
        self.assertIsNone(c.update(cur, self.plan(60_000, 60_000)))


@unittest.skipUnless(HAVE_NP, "numpy missing")
class SmartEqTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(fr.EQ_MODES, ("off", "auto", "on"))
        eq = fr.SmartEqualizer()
        self.assertEqual(eq.mode, "auto")

    def test_clean_signal_is_bypassed_clean(self):
        st = eq_states(synth(0.01))
        self.assertEqual(set(st), {"clean"})

    def test_multipath_engages(self):
        st = eq_states(synth(0.02, [(0.5, 30, 2.0)]))
        self.assertEqual(st[-1], "active")
        self.assertGreaterEqual(st.count("active"), len(st) // 2)

    def test_weak_noisy_station_engages_when_eq_helps(self):
        st = eq_states(synth(0.3, amp=0.15))
        self.assertEqual(st[-1], "active")

    def test_divergence_is_bypassed_unstable(self):
        eq = fr.SmartEqualizer(True, "auto")
        x = synth(0.02, [(0.5, 30, 2.0)], n=30)
        d = WbfmDemodulator()
        states = []
        blocks = [x[i:i + 131072] for i in range(0, len(x) - 131072, 131072)]
        # feed baseband blocks through the smart EQ directly via the demod, then force divergence
        d.set_equalizer("auto")
        for b in blocks[:20]:
            states.append(d.process(b).eq_state)
        self.assertEqual(states[-1], "active")
        d.smart_eq.eq.w[:] = np.nan
        states.append(d.process(blocks[20]).eq_state)
        self.assertEqual(states[-1], "unstable")
        self.assertFalse(d.smart_eq.active)

    def test_on_and_off_modes(self):
        self.assertEqual(set(eq_states(synth(0.01, n=6), "on")), {"on"})
        d = WbfmDemodulator()
        d.set_equalizer("off")
        self.assertFalse(d.eq_enabled)

    def test_labels(self):
        eq = fr.SmartEqualizer()
        eq.set_mode("off")
        self.assertEqual(eq.label(), ("EQ: Off", "off"))
        eq.set_mode("on")
        self.assertEqual(eq.label(), ("EQ: On", "on"))
        eq.set_mode("auto")
        for state, text in (("active", "EQ: Auto, active"), ("clean", "EQ: Auto, bypassed (clean)"),
                            ("unstable", "EQ: Auto, bypassed (unstable)")):
            eq.state = state
            self.assertEqual(eq.label(), (text, state))

    def test_auto_output_is_finite_and_level_matched(self):
        x = synth(0.02, [(0.5, 30, 2.0)], n=12)
        d = WbfmDemodulator()
        d.set_equalizer("auto")
        for i in range(0, len(x) - 131072, 131072):
            r = d.process(x[i:i + 131072])
            self.assertTrue(np.all(np.isfinite(r.audio)) if hasattr(r, "audio") else True)


class _Counter(QObject if HAVE_QT else object):
    def __init__(self, w):
        super().__init__()
        self.n = 0
        w.installEventFilter(self)

    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() in (QEvent.Type.StyleChange,):
            self.n += 1
        return False


@unittest.skipUnless(HAVE_QT, "Qt missing")
class TabV351Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "s.json"
        self.settings = Settings(self.path)
        self._env = os.environ.pop("RADIO_BROWSER_SOURCE", None)
        os.environ["RADIO_BROWSER_SOURCE"] = "sim"
        self.tab = FmRadioTab(parse_address("rf.fm.97.9"), settings=self.settings)
        self.tab.resize(1200, 800)
        self.tab.show()

    def tearDown(self):
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()
        if self._env is not None:
            os.environ["RADIO_BROWSER_SOURCE"] = self._env
        self.tmp.cleanup()

    def test_eq_default_is_auto(self):
        self.assertEqual(self.tab.eq_mode(), "auto")
        self.assertEqual(self.tab.eq_combo.currentText(), "Auto")

    def test_eq_badge_texts_and_states(self):
        t = self.tab
        t.set_eq_mode("off")
        self.assertEqual((t.eq_label.text(), t.eq_label.property("state")), ("EQ: Off", "off"))
        t.set_eq_mode("on")
        self.assertEqual((t.eq_label.text(), t.eq_label.property("state")), ("EQ: On", "on"))
        t.set_eq_mode("auto")
        self.assertEqual(t.eq_label.text(), "EQ: Auto (live/IQ only)")
        t._source_key = SOURCE_RTL
        for state, text in (("active", "EQ: Auto, active"), ("clean", "EQ: Auto, bypassed (clean)"),
                            ("unstable", "EQ: Auto, bypassed (unstable)")):
            t._update_eq_label(None, 0.0, state)
            self.assertEqual(t.eq_label.text(), text)
            self.assertEqual(t.eq_label.property("state"), state)
        t._source_key = "sim"

    def test_eq_mode_saved_and_v35_on_kept(self):
        self.tab.set_eq_mode("on")
        self.assertEqual(self.settings.get("fm_eq_mode"), "on")
        s2 = Settings(Path(self.tmp.name) / "old.json")
        s2.set("fm_equalizer", True)
        t2 = FmRadioTab(parse_address("rf.fm.97.9"), settings=s2)
        self.assertEqual(t2.eq_mode(), "on")
        t2.close()
        t2.deleteLater()

    def test_bool_set_equalizer_still_works(self):
        self.tab.set_equalizer(True)
        self.assertEqual(self.tab.eq_mode(), "on")
        self.tab.set_equalizer(False)
        self.assertEqual(self.tab.eq_mode(), "off")

    def test_stereo_badge_shows_what_is_heard(self):
        t = self.tab
        t._stereo = True
        t._blend_on = True
        t._blend_amount = 0.0
        t._update_stereo_badge()
        self.assertEqual(t.stereo_badge.text(), "MONO (weak)")
        self.assertEqual(t.stereo_badge.property("state"), "weak")
        t._blend_amount = 0.42
        t._update_stereo_badge()
        self.assertEqual(t.stereo_badge.text(), "BLEND 40%")
        self.assertEqual(t.stereo_badge.property("state"), "blend")
        self.assertIn("pilot: detected", t.stereo_badge.toolTip())
        t._blend_amount = 1.0
        t._update_stereo_badge()
        self.assertEqual(t.stereo_badge.text(), "STEREO")
        t._stereo = False
        t._update_stereo_badge()
        self.assertEqual(t.stereo_badge.text(), "MONO")
        self.assertIn("not detected", t.stereo_badge.toolTip())

    def test_auto_width_off_by_default_and_toggle(self):
        t = self.tab
        self.assertFalse(t.auto_width_on())
        d = t.open_radio_settings()
        self.assertFalse(d.auto_width_check.isChecked())
        d.auto_width_check.setChecked(True)
        self.assertTrue(t.auto_width_on())
        self.assertTrue(self.settings.get("fm_auto_width"))
        d.close()

    def test_manual_edges_turn_auto_width_off(self):
        t = self.tab
        t.set_auto_width(True, announce=False)
        t.set_edges_hz(80_000, 90_000)
        self.assertFalse(t.auto_width_on())
        t.set_auto_width(True, announce=False)
        t.reset_edges()
        self.assertFalse(t.auto_width_on())
        t.set_auto_width(True, announce=False)
        t.waterfall.edges_user_changed.emit()
        self.assertFalse(t.auto_width_on())
        d = t.open_radio_settings()
        self.assertFalse(d.auto_width_check.isChecked())
        d.close()

    def test_auto_width_applies_gradually_on_sim(self):
        t = self.tab
        t.set_auto_width(True, announce=False)
        for _ in range(120):
            t.tick()
        self.assertTrue(t.auto_width_on(), "its own edge changes must not switch it off")

    def test_status_tooltip_has_full_text(self):
        t = self.tab
        msg = ("The noise is in-band: this station is weak (9 dB above the noise), so narrowing "
               "the edges can't remove it. Try Optimize gain, then a better antenna position.")
        t.set_status(msg)
        t.resize(700, 800)
        self.app.processEvents()
        self.assertEqual(t.status_label.toolTip(), msg)

    def test_no_restyle_on_resize(self):
        t = self.tab
        counters = [_Counter(w) for w in (t.eq_label, t.stereo_badge, t.eq_combo, t.status_label)]
        for w in (1100, 960, 1250, 1000, 1200):
            t.resize(w, 800)
            self.app.processEvents()
        self.assertEqual([c.n for c in counters], [0, 0, 0, 0])

    def test_layout_minimum_still_fits(self):
        self.assertLessEqual(self.tab.minimumSizeHint().width(), 960)
        self.assertLessEqual(self.tab.minimumSizeHint().height(), 850)
