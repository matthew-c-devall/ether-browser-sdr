"""v3 UI: "+" tab button, monitor view, keyboard / Shift+wheel tuning, RDS title, audio panel."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import numpy as np
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QWheelEvent
    from PySide6.QtCore import QEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit

    import modules.fm_tab as fm_tab_mod
    from browser import RadioBrowserWindow
    from modules.fm_tab import FmRadioTab
    from modules.monitor import MonitorView, RfTile, WebTile, TILE_W
    from modules.presets import PresetStore
    from modules.settings import Settings
    from rf_router import parse_address
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


class _Rec:
    def __init__(self):
        self.calls = []

    def set_frequency(self, hz):
        self.calls.append(hz)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class V3GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("RADIO_BROWSER_PRESETS")
        os.environ["RADIO_BROWSER_PRESETS"] = str(Path(self.tmp.name) / "presets.json")
        self.settings = Settings(Path(self.tmp.name) / "settings.json")
        self.cleanup = []

    def tearDown(self):
        for c in self.cleanup:
            c()
        if self.old is None:
            os.environ.pop("RADIO_BROWSER_PRESETS", None)
        else:
            os.environ["RADIO_BROWSER_PRESETS"] = self.old
        self.tmp.cleanup()

    def tab(self, mhz="97.9", auto_start=False):
        t = FmRadioTab(parse_address(f"rf.fm.{mhz}"),
                       preset_store=PresetStore(Path(self.tmp.name) / "presets.json"),
                       auto_start=auto_start, settings=self.settings)
        self.cleanup.append(t.stop)
        return t

    def window(self):
        w = RadioBrowserWindow()
        w.show()
        self.cleanup.append(w.close)
        return w

    # -- "+" button ------------------------------------------------------------
    def test_plus_button_follows_last_tab(self):
        w = self.window()
        bar = w.tabs.plus_bar
        QApplication.processEvents()
        bar.reposition_plus()
        x1 = bar.plus_button.x()
        self.assertGreaterEqual(x1, bar.tabRect(bar.count() - 1).right())
        w.add_home_tab()
        w.add_home_tab()
        QApplication.processEvents()
        x3 = bar.plus_button.x()
        self.assertGreater(x3, x1)
        self.assertGreaterEqual(x3, bar.tabRect(bar.count() - 1).right())
        w.close_tab(w.tabs.count() - 1) if hasattr(w, "close_tab") else w.tabs.removeTab(2)
        QApplication.processEvents()
        self.assertLess(bar.plus_button.x(), x3)
        n = w.tabs.count()
        bar.plus_button.click()
        self.assertEqual(w.tabs.count(), n + 1)
        n = w.tabs.count()
        w.new_tab_action.trigger()            # Ctrl+T still works
        self.assertEqual(w.tabs.count(), n + 1)
        self.assertEqual(w.new_tab_action.shortcut().toString(), "Ctrl+T")

    # -- monitor view ------------------------------------------------------------
    def test_monitor_toggle_tiles_and_open(self):
        w = self.window()
        tab0 = w.current_tab()
        w.navigate_tab(tab0, "rf.fm.97.9")
        tab1 = w.add_home_tab()
        w.navigate_tab(tab1, "example.com")
        self.assertEqual(w.monitor_action.shortcut().toString(), "Ctrl+M")
        w.monitor_action.trigger()
        self.assertTrue(w.is_monitor_mode())
        tiles = w.monitor.tiles
        self.assertIsInstance(tiles[tab0], RfTile)
        self.assertIsInstance(tiles[tab1], WebTile)
        self.assertTrue(tab0.radio.is_suspended())            # dongle handed to the monitor
        self.assertTrue(w.monitor.engine._timer.isActive())
        tiles[tab0].open_requested.emit(tab0)
        self.assertFalse(w.is_monitor_mode())
        self.assertIs(w.current_tab(), tab0)
        self.assertFalse(tab0.radio.is_suspended())           # resumed
        self.assertTrue(tab0.radio._running)
        self.assertFalse(w.monitor.engine._timer.isActive())
        w.monitor_action.trigger()
        w.monitor_action.trigger()
        self.assertFalse(w.is_monitor_mode())

    def test_monitor_columns_responsive(self):
        v = MonitorView()
        self.cleanup.append(v.stop)
        self.assertEqual(v.columns_for_width(TILE_W), 1)
        self.assertEqual(v.columns_for_width(3 * (TILE_W + 10)), 3)
        entries = [{"key": i, "kind": "web", "title": f"T{i}", "url": "x"} for i in range(5)]
        v.resize(3 * (TILE_W + 10) + 40, 600)
        v.set_tabs(entries)
        v.show()
        QApplication.processEvents()
        self.assertGreaterEqual(v._columns, 1)
        self.assertEqual(v.grid.count(), 5)

    def test_sim_repeater_glows_then_fades(self):
        v = MonitorView()
        self.cleanup.append(v.stop)
        info = {"freq_hz": 89_500_000, "mode": "fm", "label": "", "name": ""}
        v.set_tabs([{"key": "r", "kind": "rf", "info": info}], focus_key="r")
        tile = v.tiles["r"]
        self.assertFalse(tile.muted)
        clock = [0.0]
        v.engine.clock = lambda: clock[0]
        seen_on = seen_off_after = False
        with mock.patch("modules.monitor.time.monotonic", lambda: clock[0]):
            for i in range(80):                  # 20 s of status at 4 Hz
                clock[0] = i * 0.25
                v.engine._sim_step()
                if tile.active:
                    seen_on = True
                elif seen_on:
                    seen_off_after = True
        self.assertTrue(seen_on, "the intermittent repeater should light the tile")
        self.assertTrue(seen_off_after, "and it should go dark again after the hold time")
        tile.active = True
        self.assertTrue(tile.step_glow(0.1, 0.0))
        self.assertGreater(tile.glow, 0)
        tile.active = False
        for _ in range(60):
            tile.step_glow(0.1, 0.0)
        self.assertEqual(tile.glow, 0.0)
        self.assertFalse(tile.step_glow(0.1, 0.0))   # animation stops when idle

    def test_monitor_mute_and_parked_window(self):
        # v3.3: no scanning. The dongle parks on the unmuted tile; tiles outside the
        # ~1.6 MHz window are "Out of range"; unmuting one moves the window there.
        v = MonitorView()
        self.cleanup.append(v.stop)
        entries = [{"key": k, "kind": "rf", "info": {"freq_hz": f, "mode": m, "name": ""}}
                   for k, f, m in (("a", 97_900_000, "fm"), ("b", 146_880_000, "rpt"),
                                   ("c", 162_550_000, "wx"))]
        v.set_tabs(entries, focus_key="a")
        self.assertIn("Parked", v.engine.plan_text())
        self.assertNotIn("scanning", v.engine.plan_text().lower())
        self.assertTrue(v.tiles["a"].in_range)
        self.assertFalse(v.tiles["b"].in_range)
        self.assertEqual(v.tiles["b"].status_text(), "Out of range")
        center_a = v.engine.park.center_hz
        v.tiles["b"].mute_button.click()                  # unmute an out-of-range tile
        self.assertFalse(v.engine.muted["b"])
        self.assertTrue(v.engine.muted["a"], "the previous station is now out of range")
        self.assertTrue(v.tiles["a"].muted)
        self.assertNotEqual(v.engine.park.center_hz, center_a)
        self.assertTrue(v.tiles["b"].in_range)
        self.assertFalse(v.tiles["a"].in_range)
        v.engine._sim_step()
        self.assertEqual(v.tiles["a"].status_text(), "Out of range")
        self.assertFalse(v.tiles["a"].active)
        v.set_squelch(20)
        self.assertEqual(v.detectors["a"].threshold_db, 20.0)

    # -- tuning keys / wheel ---------------------------------------------------------
    def _key(self, t, key, mods=None):
        if mods is None:
            mods = Qt.KeyboardModifier.NoModifier
        t.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, mods))

    def _wheel(self, t, dx, dy, mods):
        ev = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(dx, dy),
                         Qt.MouseButton.NoButton, mods, Qt.ScrollPhase.NoScrollPhase, False)
        t.wheelEvent(ev)
        return ev

    def test_arrow_keys_step_and_clamp(self):
        t = self.tab("97.9")
        self._key(t, Qt.Key.Key_Right)
        self.assertEqual(t.target.freq_hz, 98_100_000)
        self._key(t, Qt.Key.Key_Left)
        self._key(t, Qt.Key.Key_Left)
        self.assertEqual(t.target.freq_hz, 97_700_000)
        t2 = self.tab("107.9")
        self._key(t2, Qt.Key.Key_Right)
        self.assertEqual(t2.target.freq_hz, 107_900_000)
        t3 = self.tab("88.1")
        self._key(t3, Qt.Key.Key_Left)
        self.assertEqual(t3.target.freq_hz, 88_100_000)

    def test_arrow_keys_ignored_in_text_fields(self):
        t = self.tab("97.9")
        edit = QLineEdit()
        with mock.patch.object(fm_tab_mod.QApplication, "focusWidget", return_value=edit):
            self._key(t, Qt.Key.Key_Right)
        self.assertEqual(t.target.freq_hz, 97_900_000)
        self._key(t, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(t.target.freq_hz, 97_900_000)

    def test_shift_wheel_vertical_and_horizontal(self):
        t = self.tab("97.9")
        shift = Qt.KeyboardModifier.ShiftModifier
        self._wheel(t, 0, 120, shift)
        self.assertEqual(t.target.freq_hz, 98_100_000)
        self._wheel(t, -120, 0, shift)                 # Windows: Shift turns it horizontal
        self.assertEqual(t.target.freq_hz, 97_900_000)
        self._wheel(t, 0, 60, shift)                   # high-res wheel: half a notch
        self.assertEqual(t.target.freq_hz, 97_900_000)
        self._wheel(t, 0, 60, shift)
        self.assertEqual(t.target.freq_hz, 98_100_000)
        ev = self._wheel(t, 0, 240, Qt.KeyboardModifier.NoModifier)
        self.assertEqual(t.target.freq_hz, 98_100_000)  # no Shift: nothing
        self.assertFalse(ev.isAccepted())

    def test_retune_debounce(self):
        t = self.tab("97.9")
        rec = _Rec()
        t._worker = rec
        try:
            for _ in range(6):
                t.step(0.2)
                t._queue_retune()
            self.assertEqual(len(rec.calls), 1)          # leading edge only
            for _ in range(60):                          # a busy event loop may run the timer late
                QTest.qWait(50)
                if len(rec.calls) >= 2:
                    break
            QTest.qWait(200)
            self.assertEqual(len(rec.calls), 2)          # one trailing update
            self.assertEqual(rec.calls[-1], t.target.freq_hz)
        finally:
            t._worker = None

    def test_waterfall_focusable(self):
        t = self.tab("97.9")
        self.assertEqual(t.waterfall.focusPolicy(), Qt.FocusPolicy.StrongFocus)

    # -- RDS in the tab ------------------------------------------------------------------
    def test_sim_rds_sets_title(self):
        t = self.tab("97.9", auto_start=True)
        titles = []
        t.title_changed.connect(lambda: titles.append(t.tab_title()))
        for _ in range(150):
            t.tick()
            if t.rds_ps():
                break
        self.assertEqual(t.rds_ps(), "979 XFM")
        self.assertEqual(t.tab_title(), "97.9 · 979 XFM")
        self.assertIn("97.9 · 979 XFM", titles)
        self.assertEqual(t.rds_ps_value.text(), "979 XFM")
        self.assertEqual(t.monitor_info()["name"], "979 XFM")

    # -- audio settings ----------------------------------------------------------------------
    def test_audio_dialog_updates_chain_and_persists(self):
        t = self.tab("97.9")
        t.open_audio_settings()
        dlg = t.audio_dialog
        self.cleanup.append(dlg.close)
        dlg._w["nr"].setChecked(True)
        self.assertTrue(t.audio_chain._pending["nr"])
        idx = dlg.profile_combo.findText("CW")
        dlg.profile_combo.setCurrentIndex(idx)
        dlg._apply_profile(idx)
        self.assertTrue(t.audio_chain._pending["cw"])
        self.assertEqual(dlg.agc_combo.currentText(), "fast")
        self.assertTrue(Settings(self.settings.path).get("audio_last_params")["cw"])
        dlg.eq_name.setText("Mine")
        dlg.eq_sliders[0].setValue(5)
        dlg._save_eq()
        self.assertEqual(Settings(self.settings.path).get("audio_user_eq_presets")["Mine"][0], 5)
        t.set_volume(30)
        self.assertAlmostEqual(t.audio_chain.volume, 0.3)
        out = []
        t.audio.write = out.append
        t._write_audio(np.zeros((4096, 2), np.float32))
        self.assertTrue(out)

    def test_toolbar_audio_action(self):
        w = self.window()
        w.audio_action.trigger()          # home tab: just a status message
        w.navigate_tab(w.current_tab(), "rf.fm.97.9")
        w.audio_action.trigger()
        self.assertIsNotNone(w.current_tab().radio.audio_dialog)
        w.current_tab().radio.audio_dialog.close()


if __name__ == "__main__":
    unittest.main()
