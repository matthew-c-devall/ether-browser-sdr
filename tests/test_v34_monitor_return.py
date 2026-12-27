"""v3.4: leaving the monitor view lands on the tab whose tile was playing."""

import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication

    from browser import RadioBrowserWindow
    from modules.audio_out import AudioOutput
    from modules.fm_tab import FmRadioTab
    from tests.test_v32_handoff import Bench
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class MonitorReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.bench = b = Bench()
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
            mock.patch.object(FmRadioTab, "default_live_library_factory", staticmethod(b.library)),
            mock.patch.object(FmRadioTab, "detect_rtlsdr", staticmethod(lambda: (True, "ok"))),
        ]
        for p in self.patches:
            p.start()
        self.win = RadioBrowserWindow()
        self.win.resize(1200, 800)
        self.win.show()
        self.win.monitor.engine.library_factory = b.library
        w = self.win
        self.tabs = []
        for i, mhz in enumerate(("97.9", "98.1", "98.3")):
            tab = w.current_tab() if i == 0 else w.add_home_tab()
            w.navigate_tab(tab, f"rf.fm.{mhz}")
            self.tabs.append(tab)
        self.pump(0.3)

    def tearDown(self):
        self.win.close()
        self.pump(0.3)
        for p in reversed(self.patches):
            p.stop()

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

    def select(self, tab):
        self.win.tabs.setCurrentIndex(self.win.tabs.indexOf(tab))
        self.pump(0.2)

    def enter_monitor(self):
        self.win.monitor_action.trigger()
        self.assertTrue(self.win.is_monitor_mode())
        self.assertTrue(self.wait_for(lambda: self.win.monitor.engine.worker is not None))

    def tile(self, tab):
        return self.win.monitor.tiles[tab]

    def assert_playing_in_tab_view(self, tab):
        w = self.win
        self.assertFalse(w.is_monitor_mode())
        self.assertIs(w.current_tab(), tab, "must land on the tab that was playing")
        r = tab.radio
        self.assertFalse(r.is_suspended())
        for other in self.tabs:
            if other is not tab:
                self.assertTrue(other.radio.is_suspended())
        self.assertTrue(self.wait_for(lambda: r._live_active))
        self.assertTrue(self.grows(r.audio), "the station must be audible")
        self.assertEqual(self.bench.errors, [])
        self.assertLessEqual(len(self.bench.active_sinks()), 1)

    def test_unmute_another_tile_then_back_button(self):
        a, b_, c = self.tabs
        self.select(a)
        self.enter_monitor()
        self.assertFalse(self.tile(a).muted)
        self.tile(b_).mute_button.click()          # unmute B (A stays on)
        self.assertFalse(self.tile(b_).muted)
        self.win.monitor.back_button.click()
        self.assert_playing_in_tab_view(b_)

    def test_several_unmuted_picks_the_most_recent(self):
        a, b_, c = self.tabs
        self.select(a)
        self.enter_monitor()
        self.tile(c).mute_button.click()
        self.tile(b_).mute_button.click()          # order: A, C, B
        self.win.monitor.back_button.click()
        self.assert_playing_in_tab_view(b_)
        # re-entering: only the selected tab (B) is unmuted. Unmute C, then mute it again: B wins.
        self.enter_monitor()
        engine = self.win.monitor.engine
        self.assertEqual(engine.last_unmuted_key(), b_)
        self.tile(c).mute_button.click()
        self.assertEqual(engine.last_unmuted_key(), c)
        self.tile(c).mute_button.click()
        self.assertEqual(engine.last_unmuted_key(), b_)
        self.win.monitor_action.trigger()          # Ctrl+M / Monitor toggle out
        self.assert_playing_in_tab_view(b_)

    def test_nothing_unmuted_keeps_the_previously_selected_tab(self):
        a, b_, c = self.tabs
        self.select(b_)
        self.enter_monitor()
        for t in self.tabs:
            if not self.tile(t).muted:
                self.tile(t).mute_button.click()
        self.assertTrue(all(self.tile(t).muted for t in self.tabs))
        self.assertIsNone(self.win.monitor.engine.last_unmuted_key())
        self.win.monitor.back_button.click()
        self.assert_playing_in_tab_view(b_)

    def test_untouched_monitor_returns_to_the_selected_tab(self):
        a, b_, c = self.tabs
        self.select(c)
        self.enter_monitor()
        self.win.monitor_action.trigger()
        self.assert_playing_in_tab_view(c)

    def test_clicking_a_tile_to_open_it_still_wins(self):
        a, b_, c = self.tabs
        self.select(a)
        self.enter_monitor()
        self.tile(b_).mute_button.click()
        self.win.open_from_monitor(c)
        self.assert_playing_in_tab_view(c)

    def test_monitor_ordering_unit(self):
        from modules.monitor import MonitorEngine
        e = MonitorEngine()
        e.set_channels({"x": (97_900_000, "fm"), "y": (98_100_000, "fm"), "z": (98_300_000, "fm")},
                       {"x": False, "y": True, "z": True}, focus_key="x")
        self.assertEqual(e.last_unmuted_key(), "x")
        e.set_muted("z", False)
        e.set_muted("y", False)
        self.assertEqual(e.last_unmuted_key(), "y")
        e.set_muted("y", True)
        self.assertEqual(e.last_unmuted_key(), "z")
        e.set_muted("z", True)
        e.set_muted("x", True)
        self.assertIsNone(e.last_unmuted_key())


if __name__ == "__main__":
    unittest.main()
