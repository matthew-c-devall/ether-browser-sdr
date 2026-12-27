"""v3.2: one dongle, one live tuning (tab handoff), live monitor audio, Monitor button."""

import os
import sys
import threading
import time
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from browser import RadioBrowserWindow
    from modules.audio_out import AudioOutput
    from modules.fm_tab import PAUSED_TEXT, FmRadioTab
    from modules.monitor import RfTile
    from modules.rtlsdr_source import RtlSdrError
    from tests.fakes import FakeLibrary
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


class FakeSink:
    def __init__(self):
        self.device = None
        self.stopped = False

    def start(self, device):
        self.device = device

    def stop(self):
        self.stopped = True


class Bench:
    """A fake exclusive dongle + fake sound card that record everything."""

    def __init__(self):
        self.lock = threading.Lock()
        self.open_now = 0
        self.opens = 0
        self.errors = []
        self.freqs = []
        self.sinks = []
        self.frames = defaultdict(int)

    def library(self):
        bench = self
        lib = FakeLibrary(paced=True)
        dev = lib.device
        real_open = lib.open
        orig_set = dev.set_center_freq

        def open_(index=0):
            with bench.lock:
                if bench.open_now:
                    bench.errors.append("device busy")
                    raise RtlSdrError("usb_claim_interface error -6 (device busy)")
                bench.open_now += 1
                bench.opens += 1
            return real_open(index)

        def set_center(hz):
            bench.freqs.append(hz)
            orig_set(hz)

        def close():
            with bench.lock:
                bench.open_now -= 1
            dev.closed = True

        lib.open = open_
        dev.set_center_freq = set_center
        dev.close = close
        return lib

    def sink_factory(self):
        sink = FakeSink()
        self.sinks.append(sink)
        return sink

    def active_sinks(self):
        return [s for s in self.sinks if not s.stopped]


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.bench = Bench()
        b = self.bench
        orig_write = AudioOutput.write

        def counting_write(audio_out, audio):
            if audio_out._thread is not None:
                b.frames[audio_out] += len(audio)
            orig_write(audio_out, audio)

        env = {k: v for k, v in os.environ.items() if k != "RADIO_BROWSER_SOURCE"}
        self.patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(AudioOutput, "write", counting_write),
            mock.patch.object(AudioOutput, "default_sink_factory", staticmethod(b.sink_factory)),
            mock.patch.object(FmRadioTab, "default_live_library_factory",
                              staticmethod(b.library)),
            mock.patch.object(FmRadioTab, "detect_rtlsdr", staticmethod(lambda: (True, "ok"))),
        ]
        for p in self.patches:
            p.start()
        self.win = RadioBrowserWindow()
        self.win.resize(1200, 800)
        self.win.show()
        self.win.monitor.engine.library_factory = b.library
        self.base_threads = threading.active_count()

    def tearDown(self):
        self.win.close()
        self.pump(0.3)
        for p in reversed(self.patches):
            p.stop()

    # -- helpers ------------------------------------------------------------------
    def pump(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def wait_for(self, cond, timeout=12.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return False

    def grows(self, audio, sec=0.6):
        before = self.bench.frames[audio]
        self.pump(sec)
        return self.bench.frames[audio] > before

    def open_fm(self, mhz, new_tab=False):
        w = self.win
        tab = w.add_home_tab() if new_tab else w.current_tab()
        w.navigate_tab(tab, f"rf.fm.{mhz}")
        return tab

    # -- 2. second tab plays; the active tab owns the dongle ---------------------------
    def test_new_tab_goes_live_and_active_tab_owns_audio(self):
        w, b = self.win, self.bench
        t0 = self.open_fm("97.9")
        r0 = t0.radio
        r0.set_bandwidth_hz(150_000)
        self.assertEqual(r0.source_key(), "rtlsdr")
        self.assertTrue(self.wait_for(lambda: b.frames[r0.audio] > 0), "tab 1 should play")
        t1 = self.open_fm("102.3", new_tab=True)
        r1 = t1.radio
        self.assertEqual(w.tabs.currentWidget(), t1)
        self.assertTrue(r0.is_suspended())
        self.assertIn("another tab", r0.status_label.toolTip())
        self.assertEqual(r1.source_key(), "rtlsdr")
        self.assertTrue(self.wait_for(lambda: b.frames[r1.audio] > 0), "tab 2 should play")
        self.assertFalse(self.grows(r0.audio), "paused tab must be silent")
        self.assertTrue(self.grows(r1.audio))
        self.assertTrue(any(abs(f - 102.3e6) < 1e6 for f in b.freqs[-3:]), b.freqs[-3:])
        # back to tab 1: it resumes with its own frequency and bandwidth
        w.tabs.setCurrentIndex(w.tabs.indexOf(t0))
        self.assertTrue(r1.is_suspended())
        self.assertFalse(r0.is_suspended())
        self.assertTrue(self.wait_for(lambda: r0._live_active))
        self.assertTrue(self.grows(r0.audio))
        self.assertFalse(self.grows(r1.audio, 0.3))
        self.assertEqual(r0._worker._bandwidth, 150_000)
        self.assertTrue(abs(b.freqs[-1] - 97.9e6) < 1e6, b.freqs[-1])
        self.assertEqual(b.errors, [])
        self.assertLessEqual(len(b.active_sinks()), 1)

    def test_web_or_home_tab_does_not_steal_the_radio(self):
        t0 = self.open_fm("97.9")
        r0 = t0.radio
        self.assertTrue(self.wait_for(lambda: self.bench.frames[r0.audio] > 0))
        self.win.add_home_tab()
        self.assertFalse(r0.is_suspended())
        self.assertTrue(self.grows(r0.audio))

    def test_rapid_switching_is_clean(self):
        w, b = self.win, self.bench
        t0 = self.open_fm("97.9")
        t1 = self.open_fm("102.3", new_tab=True)
        self.wait_for(lambda: b.frames[t1.radio.audio] > 0)
        tabs = [t0, t1]
        start = time.monotonic()
        for i in range(24):
            w.tabs.setCurrentIndex(w.tabs.indexOf(tabs[i % 2]))
            self.pump(0.03)
        per_switch = (time.monotonic() - start) / 24
        last = tabs[23 % 2]
        other = tabs[(23 + 1) % 2]
        self.assertTrue(self.wait_for(lambda: last.radio._live_active))
        self.assertTrue(other.radio.is_suspended())
        self.assertTrue(self.grows(last.radio.audio))
        self.assertFalse(self.grows(other.radio.audio, 0.3))
        self.assertEqual(b.errors, [])
        self.assertLessEqual(b.open_now, 1)
        self.assertLessEqual(len(b.active_sinks()), 1)
        self.assertLess(per_switch, 1.0, f"handoff too slow: {per_switch:.2f}s")
        self.pump(0.5)
        self.assertLessEqual(threading.active_count(), self.base_threads + 8)

    def test_closing_the_active_tab_hands_over(self):
        w = self.win
        t0 = self.open_fm("97.9")
        t1 = self.open_fm("102.3", new_tab=True)
        self.assertTrue(t0.radio.is_suspended())
        w.close_tab(w.tabs.indexOf(t1))
        self.assertFalse(t0.radio.is_suspended())
        self.assertTrue(self.wait_for(lambda: self.bench.frames[t0.radio.audio] > 0))
        self.assertEqual(self.bench.errors, [])

    # -- 1. monitor view plays live audio -------------------------------------------------
    def test_single_tab_monitor_plays_then_tabs_resume(self):
        w, b = self.win, self.bench
        t0 = self.open_fm("97.9")
        r0 = t0.radio
        self.assertTrue(self.wait_for(lambda: b.frames[r0.audio] > 0))
        w.monitor_action.trigger()                                  # Ctrl+M
        self.assertTrue(w.is_monitor_mode())
        engine = w.monitor.engine
        self.assertEqual(w.monitor.source_combo.currentData(), "rtlsdr")   # live by default
        self.assertIsNotNone(engine.worker)
        tile = w.monitor.tiles[t0]
        self.assertIsInstance(tile, RfTile)
        self.assertFalse(tile.muted, "the active tab's tile is unmuted by default")
        self.assertTrue(self.wait_for(lambda: b.frames[engine.audio] > 0), "monitor must play")
        self.assertTrue(self.grows(engine.audio))
        self.assertFalse(self.grows(r0.audio, 0.3))
        self.assertTrue(self.wait_for(lambda: tile.state in ("live", "scan-on")))
        # muting silences it, unmuting brings it back
        tile.mute_button.click()
        self.pump(0.4)
        self.assertFalse(self.grows(engine.audio, 0.4))
        tile.mute_button.click()
        self.assertTrue(self.grows(engine.audio, 0.8))
        # Back to tabs: monitor releases the dongle, the tab plays again
        w.monitor.back_button.click()
        self.assertFalse(w.is_monitor_mode())
        self.assertIsNone(engine.worker)
        self.assertFalse(r0.is_suspended())
        self.assertTrue(self.wait_for(lambda: r0._live_active))
        self.assertTrue(self.grows(r0.audio))
        self.assertEqual(b.errors, [])
        self.assertEqual(b.open_now, 1)

    def test_two_tabs_in_span_play_together_in_monitor(self):
        w, b = self.win, self.bench
        t0 = self.open_fm("97.9")
        t1 = self.open_fm("98.5", new_tab=True)
        w.monitor_action.trigger()
        engine = w.monitor.engine
        self.assertIn("inside the capture window", engine.plan_text())
        self.assertFalse(w.monitor.tiles[t1].muted)
        self.assertTrue(w.monitor.tiles[t0].muted)
        w.monitor.tiles[t0].mute_button.click()               # unmute the other one too
        self.assertTrue(self.wait_for(lambda: b.frames[engine.audio] > 0))
        self.assertTrue(self.wait_for(
            lambda: w.monitor.tiles[t0].state == "live" and w.monitor.tiles[t1].state == "live"))
        w.monitor_action.setChecked(False)
        self.assertEqual(b.errors, [])

    def test_monitor_falls_back_to_simulated_without_a_dongle(self):
        with mock.patch("modules.rtlsdr_source.detect_rtlsdr", lambda: (False, "none")):
            self.win.monitor.engine.library_factory = None
            self.open_fm("97.9")
            self.win.monitor_action.trigger()
            self.assertEqual(self.win.monitor.source_combo.currentData(), "sim")
            self.win.monitor_action.setChecked(False)

    # -- 3. buttons ------------------------------------------------------------------------
    def test_monitor_button_next_to_plus_and_back_button(self):
        w = self.win
        bar = w.tabs.plus_bar
        self.pump(0.1)
        bar.reposition_plus()
        plus, mon = bar.plus_button, bar.monitor_button
        self.assertEqual(mon.text(), "Monitor")
        self.assertFalse(mon.icon().isNull())
        self.assertEqual(mon.toolTip(), "Monitor view (Ctrl+M)")
        self.assertGreaterEqual(mon.x(), plus.x() + plus.width())
        self.assertLess(mon.x() - (plus.x() + plus.width()), 12)
        w.add_home_tab()
        self.pump(0.1)
        self.assertGreaterEqual(mon.x(), plus.x() + plus.width())
        self.assertGreaterEqual(plus.x(), bar.tabRect(bar.count() - 1).right())
        mon.click()
        self.assertTrue(w.is_monitor_mode())
        self.assertTrue(w.monitor.back_button.isVisible())
        self.assertIn("Back to tabs", w.monitor.back_button.text())
        w.monitor.back_button.click()
        self.assertFalse(w.is_monitor_mode())
        self.assertEqual(w.monitor_action.shortcut().toString(), "Ctrl+M")


if __name__ == "__main__":
    unittest.main()
