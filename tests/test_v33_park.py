"""v3.3: the monitor parks the dongle on the unmuted station (no scan mode), plus the
RF spectrum bar."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

from modules.multichannel import DongleSpec, ParkState, in_window, park_center

try:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from browser import RadioBrowserWindow
    from modules.monitor import MonitorView, RfTile
    from modules.spectrum_bar import (F_MAX_HZ, F_MIN_HZ, MIN_SPAN_HZ, U_MAX, U_MIN,
                                      SpectrumBarPanel)
    from tests.fakes import FakeLibrary
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


class ParkPlanningTests(unittest.TestCase):
    def test_window_and_offset_preference(self):
        d = DongleSpec()
        c = park_center(97_900_000, [97_900_000])
        self.assertEqual(c, 97_900_000 - 250_000)          # 250 kHz offset trick
        self.assertTrue(in_window(97_900_000, c, d))
        self.assertFalse(in_window(c, c, d))                 # DC spike excluded
        self.assertFalse(in_window(c + 800_000, c, d))

    def test_window_takes_in_as_many_stations_as_possible(self):
        freqs = [97_900_000, 98_500_000, 98_900_000]
        c = park_center(97_900_000, freqs)
        self.assertTrue(all(in_window(f, c) for f in freqs))

    def test_unmute_out_of_range_reparks_and_mutes_previous(self):
        ch = {"a": (97_900_000, "fm"), "b": (102_300_000, "fm")}
        park = ParkState(ch, {"a": False, "b": True}, focus="a")
        self.assertTrue(park.in_range("a"))
        self.assertFalse(park.in_range("b"))
        before = park.center_hz
        self.assertTrue(park.set_muted("b", False))
        self.assertNotEqual(park.center_hz, before)
        self.assertTrue(park.in_range("b"))
        self.assertFalse(park.in_range("a"))
        self.assertTrue(park.muted["a"])
        self.assertFalse(park.muted["b"])

    def test_mute_all_keeps_the_window(self):
        ch = {"a": (97_900_000, "fm"), "b": (102_300_000, "fm")}
        park = ParkState(ch, {"a": False, "b": True}, focus="a")
        before = park.center_hz
        self.assertFalse(park.set_muted("a", True))
        self.assertEqual(park.center_hz, before)
        self.assertTrue(park.in_range("a"))

    def test_unmute_in_range_joins_without_moving(self):
        ch = {"a": (97_900_000, "fm"), "b": (98_500_000, "fm")}
        park = ParkState(ch, {"a": False, "b": True}, focus="a")
        before = park.center_hz
        self.assertFalse(park.set_muted("b", False))
        self.assertEqual(park.center_hz, before)
        self.assertFalse(park.muted["a"])
        self.assertFalse(park.muted["b"])


class MultiStationSignal:
    """Several FM carriers at absolute RF frequencies (follows the device's center)."""

    def __init__(self, device, freqs, noise=0.02):
        from modules.wbfm import WbfmTestSignal
        self.device = device
        self.parts = [(f, WbfmTestSignal(offset_hz=0.0, noise=0.0)) for f in freqs]
        self.noise = noise
        self.rng = np.random.default_rng(1)

    def block(self, n):
        center = self.device.freqs[-1] if self.device.freqs else 0
        out = np.zeros(n, np.complex64)
        t = np.arange(n) / 1_920_000
        for f, sig in self.parts:
            shift = f - center
            out += (sig.block(n) * np.exp(2j * np.pi * shift * t)).astype(np.complex64)
        out += self.noise * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
        return out


class RecordingLibrary(FakeLibrary if HAVE_QT else object):
    def __init__(self, stations=None):
        super().__init__(paced=True)
        if stations:
            self.device.signal = MultiStationSignal(self.device, stations)
        self.centers = []
        dev = self.device
        orig = dev.set_center_freq

        def set_center(hz):
            self.centers.append(hz)
            orig(hz)
        dev.set_center_freq = set_center


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class ParkedMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def pump(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def wait_for(self, cond, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return False

    def view(self, stations, focus, live=True, carriers=None):
        v = MonitorView()
        self.lib = RecordingLibrary(carriers)
        v.engine.library_factory = lambda: self.lib
        entries = [{"key": k, "kind": "rf", "info": {"freq_hz": f, "mode": "fm", "name": ""}}
                   for k, f in stations]
        v.set_tabs(entries, focus_key=focus)
        v.resize(1000, 700)
        v.show()
        v.engine.start("rtlsdr" if live else "sim")
        self.addCleanup(v.stop)
        self.addCleanup(v.close)
        self.frames = []
        return v

    def hook_audio(self, v):
        """Count audio blocks written to the monitor's sink. The worker captured the
        bound write() at start, so patch it on the worker."""
        from modules.audio_out import AudioOutput
        worker = v.engine.worker
        if getattr(worker, "_counting", False):
            return
        worker._counting = True
        orig = AudioOutput.write
        audio = v.engine.audio
        worker.audio_write = lambda a, _o=orig: (self.frames.append(len(a)), _o(audio, a))

    def continuous(self, v, seconds=5.0, gap=0.6):
        """Audio keeps arriving: returns (frames, longest gap in seconds)."""
        self.hook_audio(v)
        last = time.monotonic()
        end = last + seconds
        worst = 0.0
        count = len(self.frames)
        while time.monotonic() < end:
            self.app.processEvents()
            if len(self.frames) > count:
                count = len(self.frames)
                worst = max(worst, time.monotonic() - last)
                last = time.monotonic()
            time.sleep(0.005)
        worst = max(worst, time.monotonic() - last)
        return count, worst

    def test_far_apart_stations_park_and_play_continuously(self):
        v = self.view([("a", 97_900_000), ("b", 102_300_000)], focus="a")
        self.assertTrue(self.wait_for(lambda: v.engine.audio is not None and v.engine.worker))
        count, worst = self.continuous(v, 5.0)
        self.assertGreater(count, 20)
        self.assertLess(worst, 0.6, f"audio gap of {worst:.2f}s (scan-like drop)")
        self.assertEqual(self.lib.centers, [97_900_000 - 250_000])   # parked, never hops
        self.assertTrue(v.tiles["a"].in_range)
        self.assertFalse(v.tiles["b"].in_range)
        self.assertEqual(v.tiles["b"].status_text(), "Out of range")
        self.assertTrue(v.tiles["b"].muted)
        v.tiles["b"].active = True            # even if something set it, it cannot glow
        for _ in range(10):
            v.tiles["b"].step_glow(0.1, 0.0)
        self.assertEqual(v.tiles["b"].glow, 0.0)
        self.assertEqual(v.tiles["a"].status_text(), "Playing")

    def test_near_stations_both_in_range_glow_and_play(self):
        v = self.view([("a", 97_900_000), ("b", 98_500_000)], focus="a",
                      carriers=[97_900_000, 98_500_000])
        self.assertTrue(self.wait_for(lambda: v.tiles["a"].state == "live"
                                      and v.tiles["b"].state == "live"))
        self.assertTrue(v.tiles["a"].in_range and v.tiles["b"].in_range)
        self.assertTrue(self.wait_for(lambda: v.tiles["a"].active and v.tiles["b"].active),
                        "both strong stations should glow")
        v.tiles["b"].mute_button.click()
        self.assertFalse(v.engine.muted["b"])
        self.assertFalse(v.engine.muted["a"])
        count, worst = self.continuous(v, 2.0)
        self.assertGreater(count, 5)
        self.assertLess(worst, 0.6)
        self.assertEqual(len(set(self.lib.centers)), 1)

    def test_unmute_out_of_range_reparks_live(self):
        v = self.view([("a", 97_900_000), ("b", 102_300_000)], focus="a")
        self.assertTrue(self.wait_for(lambda: v.engine.worker is not None
                                      and len(self.lib.centers) == 1))
        v.tiles["b"].mute_button.click()
        self.assertTrue(self.wait_for(lambda: len(self.lib.centers) == 2))
        self.assertEqual(self.lib.centers[-1], 102_300_000 - 250_000)
        self.assertTrue(v.tiles["a"].muted)
        self.assertTrue(v.engine.muted["a"])
        self.assertTrue(self.wait_for(lambda: v.tiles["b"].in_range and not v.tiles["a"].in_range))
        count, worst = self.continuous(v, 3.0)
        self.assertGreater(count, 10)
        self.assertLess(worst, 0.6)

    def test_mute_all_does_not_retune(self):
        v = self.view([("a", 97_900_000), ("b", 102_300_000)], focus="a")
        self.assertTrue(self.wait_for(lambda: len(self.lib.centers) == 1))
        v.tiles["a"].mute_button.click()
        self.pump(1.0)
        self.assertEqual(self.lib.centers, [97_900_000 - 250_000])
        self.assertTrue(v.tiles["a"].in_range)
        self.hook_audio(v)
        self.pump(0.5)
        self.assertEqual(self.frames, [], "all muted: silence")

    def test_simulated_mode_follows_same_rules(self):
        v = self.view([("a", 97_900_000), ("b", 146_880_000)], focus="a", live=False)
        self.pump(0.6)
        self.assertEqual(v.tiles["b"].status_text(), "Out of range")
        self.assertFalse(v.tiles["b"].active)
        v.tiles["b"].mute_button.click()
        self.pump(0.3)
        self.assertTrue(v.tiles["b"].in_range)
        self.assertFalse(v.tiles["a"].in_range)
        self.assertTrue(v.tiles["a"].muted)
        for t in v.tiles.values():
            self.assertNotIn("SCAN", t.status_text().upper())

    def test_leaving_monitor_returns_dongle_to_selected_tab(self):
        w = RadioBrowserWindow()
        w.show()
        self.addCleanup(w.close)
        tab = w.current_tab()
        w.navigate_tab(tab, "rf.fm.97.9")
        w.monitor_action.trigger()
        self.assertTrue(w.is_monitor_mode())
        w.monitor.back_button.click()
        self.assertFalse(w.is_monitor_mode())
        self.assertFalse(tab.radio.is_suspended())


def wheel(widget, x, dy, mods=None):
    if mods is None:
        mods = Qt.KeyboardModifier.NoModifier
    ev = QWheelEvent(QPointF(x, 40), QPointF(x, 40), QPoint(0, 0), QPoint(0, dy),
                     Qt.MouseButton.NoButton, mods, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, ev)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class SpectrumBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def panel(self):
        p = SpectrumBarPanel()
        p.resize(1000, 170)
        p.show()
        self.addCleanup(p.close)
        return p

    def test_scale_mapping_log_and_roundtrip(self):
        p = self.panel()
        b = p.bar
        lo, hi = b.visible()
        self.assertAlmostEqual(lo, F_MIN_HZ, delta=1)
        self.assertAlmostEqual(hi, F_MAX_HZ, delta=10)
        self.assertAlmostEqual(b.x_of(F_MIN_HZ), b.LEFT, places=3)
        self.assertAlmostEqual(b.x_of(F_MAX_HZ), b.LEFT + b.plot_width(), places=3)
        # log scale: each decade takes the same width, so 5 MHz is well right of the edge
        d1 = b.x_of(5e6) - b.x_of(0.5e6)
        d2 = b.x_of(50e6) - b.x_of(5e6)
        self.assertAlmostEqual(d1, d2, delta=0.5)
        for f in (1e6, 14.2e6, 98.5e6, 446e6, 1.2e9):
            self.assertAlmostEqual(b.freq_at(b.x_of(f)) / f, 1.0, places=6)

    def test_zoom_around_cursor_and_limits(self):
        p = self.panel()
        b = p.bar
        x = b.x_of(98.5e6)
        under = b.freq_at(x)
        b.zoom(2.0, x)
        self.assertAlmostEqual(b.freq_at(x) / under, 1.0, places=6)
        self.assertLess(b.span, U_MAX - U_MIN)
        b.zoom(1e9, x)
        lo, hi = b.visible()
        self.assertAlmostEqual(hi - lo, MIN_SPAN_HZ, delta=MIN_SPAN_HZ * 0.05)
        self.assertAlmostEqual(b.freq_at(x) / under, 1.0, places=5)
        b.zoom(1e-9, x)
        self.assertAlmostEqual(b.span, U_MAX - U_MIN, places=9)
        self.assertEqual(b.u0, U_MIN)
        # buttons and Ctrl+wheel
        p.zoom_in_button.click()
        self.assertLess(b.span, U_MAX - U_MIN)
        wheel(b, x, 120, Qt.KeyboardModifier.ControlModifier)
        self.assertLess(b.span, (U_MAX - U_MIN) / 1.5 + 1e-9)
        p.zoom_out_button.click()
        p.full_button.click()
        self.assertAlmostEqual(b.span, U_MAX - U_MIN, places=9)

    def test_pan_bounds_wheel_drag_scrollbar(self):
        p = self.panel()
        b = p.bar
        b.pan_fraction(-5)
        self.assertEqual(b.u0, U_MIN)                  # cannot pan past the low end
        b.zoom(8.0)
        span = b.span
        wheel(b, 500, -120)                            # plain wheel pans right
        self.assertGreater(b.u0, U_MIN)
        u_before = b.u0
        QTest.mousePress(b, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(600, 60))
        QTest.mouseMove(b, QPoint(500, 60))
        QTest.mouseRelease(b, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(500, 60))
        self.assertGreater(b.u0, u_before)             # dragging left moves the view right
        b.pan_fraction(100)
        self.assertAlmostEqual(b.u0, U_MAX - span, places=9)   # stops at 1.8 GHz
        self.assertEqual(p.scrollbar.value(), p.scrollbar.maximum())
        p.scrollbar.setValue(0)
        self.assertAlmostEqual(b.u0, U_MIN, places=9)
        self.assertAlmostEqual(b.span, span, places=9)
        p.full_button.click()
        self.assertFalse(p.scrollbar.isEnabled())

    def make_view(self):
        v = MonitorView()
        self.addCleanup(v.stop)
        self.addCleanup(v.close)
        entries = [{"key": k, "kind": "rf", "info": {"freq_hz": f, "mode": "fm", "name": ""}}
                   for k, f in (("a", 97_900_000), ("b", 98_500_000), ("c", 146_880_000))]
        entries.append({"key": "w", "kind": "web", "title": "x", "url": "y"})
        v.set_tabs(entries, focus_key="a")
        v.resize(1100, 750)
        v.show()
        v.engine.start("sim")
        return v

    def test_markers_for_all_rf_tiles_and_window_follows_repark(self):
        v = self.make_view()
        bar = v.spectrum_panel.bar
        self.assertEqual(set(bar.markers), {"a", "b", "c"})
        self.assertEqual(bar.window, v.engine.park.window())
        self.assertTrue(bar.markers["a"]["playing"])
        self.assertFalse(bar.markers["c"]["in_range"])
        before = bar.window
        v.tiles["c"].mute_button.click()               # re-park on 146.88
        self.assertNotEqual(bar.window, before)
        self.assertEqual(bar.window, v.engine.park.window())
        self.assertTrue(bar.markers["c"]["in_range"])
        self.assertFalse(bar.markers["a"]["in_range"])
        self.assertTrue(bar.markers["c"]["playing"])

    def test_marker_click_selects_tile_without_retune(self):
        v = self.make_view()
        bar = v.spectrum_panel.bar
        center = v.engine.park.center_hz
        muted = dict(v.engine.muted)
        bar.show_window()
        QApplication.processEvents()
        bar.repaint()
        x = bar.x_of(98_500_000)
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(int(round(x)), 70))
        self.assertEqual(v.selected_key, "b")
        self.assertTrue(v.tiles["b"].selected)
        self.assertFalse(v.tiles["a"].selected)
        self.assertEqual(v.engine.park.center_hz, center)
        self.assertEqual(v.engine.muted, muted)
        # clicking the label also selects
        hits = [k for _r, k in bar._hits]
        self.assertIn("a", hits)
        rect = [r for r, k in bar._hits if k == "a"][0]
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         rect.center().toPoint())
        self.assertEqual(v.selected_key, "a")
        self.assertEqual(v.engine.park.center_hz, center)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class GenericTabMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_monitor_opens_when_a_generic_radio_tab_is_selected(self):
        # rf.rpt opens the generic tab, which has no gain controls
        w = RadioBrowserWindow()
        w.show()
        self.addCleanup(w.close)
        w.navigate_tab(w.current_tab(), "rf.fm.97.9")
        t = w.add_home_tab()
        w.navigate_tab(t, "rf.rpt.146.88")
        w.monitor_action.trigger()
        self.assertTrue(w.is_monitor_mode())
        self.assertEqual(len(w.monitor.tiles), 2)
        w.monitor.back_button.click()
        self.assertFalse(w.is_monitor_mode())


if __name__ == "__main__":
    unittest.main()
