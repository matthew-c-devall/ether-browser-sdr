"""GUI tests for the FM tab (headless; skipped if PySide6 / numpy are missing)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import numpy as np
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from browser import RadioBrowserWindow
    from modules.fm_tab import RDS_WAITING_TEXT, SOURCE_RTL, SOURCE_SIM, FmRadioTab
    from modules.presets import PresetStore
    from modules.waterfall import (
        SimulatedFmSource,
        WaterfallWidget,
        build_colormap,
        estimate_snr,
        freq_from_x,
    )
    from rf_router import parse_address
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


def _make_tab(store, mhz="97.9", auto_start=True):
    return FmRadioTab(parse_address(f"rf.fm.{mhz}"), preset_store=store,
                      auto_start=auto_start)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class WaterfallMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_freq_from_x(self):
        self.assertAlmostEqual(freq_from_x(500, 1000, 97.9), 97.9)
        self.assertAlmostEqual(freq_from_x(0, 1000, 97.9), 96.9)
        self.assertAlmostEqual(freq_from_x(1000, 1000, 97.9), 98.9)
        self.assertAlmostEqual(freq_from_x(250, 1000, 97.9), 97.4)
        self.assertAlmostEqual(freq_from_x(-50, 1000, 97.9), 96.9)  # clamped
        self.assertAlmostEqual(freq_from_x(10, 0, 97.9), 97.9)  # zero width

    def test_colormap(self):
        lut = build_colormap()
        self.assertEqual(lut.shape, (256,))
        self.assertEqual(int(lut[0]) >> 24, 0xFF)
        dark, hot = int(lut[0]), int(lut[255])
        self.assertLess((dark >> 16) & 0xFF, 40)       # navy: little red
        self.assertGreater((hot >> 16) & 0xFF, 200)    # red end
        self.assertLess(hot & 0xFF, 60)

    def test_sim_source_stations_visible(self):
        src = SimulatedFmSource(seed=7)
        frame = src.read_frame(97.9)
        self.assertEqual(frame.shape, (512,))
        self.assertGreater(float(frame[256]) - float(np.median(frame)), 25)
        strong = np.mean([estimate_snr(src.read_frame(97.9), 97.9) for _ in range(10)])
        empty = np.mean([estimate_snr(src.read_frame(99.5), 99.5) for _ in range(10)])
        self.assertGreater(strong, 35)
        self.assertLess(empty, 6)

    def test_sim_source_has_all_local_stations(self):
        freqs = {s.freq_mhz for s in SimulatedFmSource().stations}
        for f in (97.9, 98.9, 102.3, 95.7, 100.5):
            self.assertIn(f, freqs)

    def test_widget_click_emits_snapped_frequency(self):
        wf = WaterfallWidget()
        wf.resize(1000, 400)
        wf.set_center(97.9)
        got = []
        wf.frequency_clicked.connect(got.append)
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(250, 50))   # spectrum
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(750, 300))  # waterfall
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(500, 200))  # center
        self.assertEqual(got, [97.4, 98.4, 97.9])
        self.assertAlmostEqual(wf.freq_from_x(260), 97.42)  # raw, unsnapped

    def test_widget_click_clamps_to_fm_band(self):
        wf = WaterfallWidget()
        wf.resize(1000, 400)
        wf.set_center(88.5)
        got = []
        wf.frequency_clicked.connect(got.append)
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(0, 50))
        self.assertEqual(got, [88.1])

    def test_widget_no_click_before_centered(self):
        wf = WaterfallWidget()
        wf.resize(1000, 400)
        got = []
        wf.frequency_clicked.connect(got.append)
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(500, 50))
        self.assertEqual(got, [])

    def test_retune_slides_history(self):
        wf = WaterfallWidget(bins=100, rows=10, span_mhz=2.0)
        wf.set_center(97.9)
        frame = np.full(100, -100.0, dtype=np.float32)
        frame[50] = -40.0  # a station at 97.9
        wf.push_frame(frame)
        hot_before = int(np.argmax(wf._buf[0]))
        wf.set_center(98.1)  # +0.2 MHz = +10 bins: station moves left 10 bins
        hot_after = int(np.argmax(wf._buf[0]))
        self.assertEqual(hot_before - hot_after, 10)

    def test_widget_paints(self):
        wf = WaterfallWidget()
        wf.resize(900, 450)
        wf.set_center(97.9)
        src = SimulatedFmSource(seed=3)
        for _ in range(20):
            wf.push_frame(src.read_frame(97.9))
        image = wf.grab().toImage()
        self.assertEqual((image.width(), image.height()), (900, 450))
        self.assertFalse(image.isNull())


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class FmTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "presets.json"
        self.store = PresetStore(self.path)
        self.old_env = os.environ.get("RADIO_BROWSER_PRESETS")
        os.environ["RADIO_BROWSER_PRESETS"] = str(self.path)
        self.tabs = []

    def tearDown(self):
        for tab in self.tabs:
            tab.stop()
        if self.old_env is None:
            os.environ.pop("RADIO_BROWSER_PRESETS", None)
        else:
            os.environ["RADIO_BROWSER_PRESETS"] = self.old_env
        self.tmp.cleanup()

    def tab(self, mhz="97.9", **kwargs):
        t = _make_tab(self.store, mhz, **kwargs)
        self.tabs.append(t)
        return t

    # -- header / stepping -----------------------------------------------
    def test_initial_readout(self):
        t = self.tab()
        self.assertEqual(t.freq_label.text(), "97.9 MHz")
        self.assertEqual(t.subtitle_label.text(), "Commercial FM \u00b7 WBFM")
        self.assertEqual(t.tab_title(), "FM 97.9")
        self.assertEqual(t.step_down_button.text(), "-0.2 MHz")
        self.assertEqual(t.step_up_button.text(), "+0.2 MHz")

    def test_step_buttons_tune_and_emit_address(self):
        t = self.tab()
        seen = []
        t.tuned.connect(seen.append)
        t.step_up_button.click()
        self.assertEqual(t.freq_label.text(), "98.1 MHz")
        t.step_down_button.click()
        t.step_down_button.click()
        self.assertEqual(t.freq_label.text(), "97.7 MHz")
        self.assertEqual(seen, ["rf.fm.98.1", "rf.fm.97.9", "rf.fm.97.7"])
        self.assertEqual(t.target.freq_hz, 97_700_000)
        self.assertEqual(t.tab_title(), "FM 97.7")

    def test_band_edge_clamping(self):
        t = self.tab("107.9")
        t.step_up_button.click()
        self.assertEqual(t.freq_label.text(), "107.9 MHz")
        self.assertFalse(t.step_up_button.isEnabled())
        self.assertTrue(t.step_down_button.isEnabled())
        t = self.tab("88.1")
        t.step_down_button.click()
        self.assertEqual(t.freq_label.text(), "88.1 MHz")
        self.assertFalse(t.step_down_button.isEnabled())
        t.step_up_button.click()
        self.assertEqual(t.freq_label.text(), "88.3 MHz")
        t = self.tab("107.8")
        t.step(0.2)
        self.assertEqual(t.freq_label.text(), "107.9 MHz")

    def test_step_syncs_browser_address_bar_and_title(self):
        win = RadioBrowserWindow()
        try:
            tab = win.current_tab()
            win.navigate_tab(tab, "rf.fm.97.9")
            tab.radio.step_up_button.click()
            self.assertEqual(win.address_bar.text(), "rf.fm.98.1")
            self.assertEqual(win.tabs.tabText(0), "FM 98.1")
            self.assertEqual(tab.address, "rf.fm.98.1")
            win.navigate_tab(tab, "rf.fm.107.9")
            tab.radio.step_up_button.click()
            self.assertEqual(win.address_bar.text(), "rf.fm.107.9")
            win.go_back()  # history records each address
            self.assertEqual(tab.address, "rf.fm.98.1")
        finally:
            win.close()

    def test_address_bar_retune_updates_tab(self):
        t = self.tab()
        t.tune(parse_address("rf.fm.102.3"))
        self.assertEqual(t.freq_label.text(), "102.3 MHz")
        self.assertEqual(t.waterfall.center_mhz, 102.3)

    # -- waterfall click-to-tune -----------------------------------------
    def test_waterfall_click_retunes_tab_and_address_bar(self):
        win = RadioBrowserWindow()
        try:
            tab = win.current_tab()
            win.navigate_tab(tab, "rf.fm.97.9")
            wf = tab.radio.waterfall
            wf.resize(1000, 500)
            QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(750, 420))
            self.assertEqual(win.address_bar.text(), "rf.fm.98.4")
            self.assertEqual(win.tabs.tabText(0), "FM 98.4")
            self.assertEqual(tab.radio.freq_label.text(), "98.4 MHz")
            QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(0, 20))
            self.assertEqual(win.address_bar.text(), "rf.fm.97.4")
        finally:
            win.close()

    # -- presets -----------------------------------------------------------
    def test_presets_loaded_as_buttons(self):
        t = self.tab()
        self.assertEqual(sorted(t.preset_buttons), [97.9, 98.9, 102.3])
        self.assertIn("979 XFM", t.preset_buttons[97.9].text())
        self.assertIn("98.9 The Game", t.preset_buttons[98.9].text())
        self.assertIn("KJ Country", t.preset_buttons[102.3].text())
        self.assertTrue(t.preset_buttons[97.9].isChecked())
        self.assertFalse(t.preset_buttons[98.9].isChecked())

    def test_preset_click_tunes_and_updates_address(self):
        win = RadioBrowserWindow()
        try:
            tab = win.current_tab()
            win.navigate_tab(tab, "rf.fm.97.9")
            radio = tab.radio
            radio.presets = PresetStore(self.path)
            radio._rebuild_presets()
            radio.preset_buttons[102.3].click()
            self.assertEqual(win.address_bar.text(), "rf.fm.102.3")
            self.assertEqual(radio.freq_label.text(), "102.3 MHz")
            self.assertTrue(radio.preset_buttons[102.3].isChecked())
            self.assertFalse(radio.preset_buttons[97.9].isChecked())
        finally:
            win.close()

    def test_save_preset_persists_and_reloads(self):
        t = self.tab("95.7")
        prompts = []
        t._prompt_label = lambda default: (prompts.append(default) or "Rock 95")
        t.save_button.click()
        self.assertEqual(prompts, ["FM 95.7"])
        self.assertIn(95.7, t.preset_buttons)
        self.assertTrue(self.path.exists())
        reloaded = self.tab("97.9")  # same store object path, fresh tab
        self.assertIn("Rock 95", reloaded.preset_buttons[95.7].text())
        fresh_store = PresetStore(self.path)
        self.assertEqual(fresh_store.get(95.7).label, "Rock 95")
        self.assertEqual(len(fresh_store), 4)

    def test_save_preset_default_label_and_cancel(self):
        t = self.tab("100.5")
        t._prompt_label = lambda default: ""
        t.save_button.click()
        self.assertEqual(PresetStore(self.path).get(100.5).label, "FM 100.5")
        t2 = self.tab("101.1")
        t2._prompt_label = lambda default: None  # user cancelled
        t2.save_button.click()
        self.assertIsNone(PresetStore(self.path).get(101.1))

    def test_remove_preset(self):
        t = self.tab()
        t.remove_preset(98.9)
        self.assertNotIn(98.9, t.preset_buttons)
        self.assertIsNone(PresetStore(self.path).get(98.9))
        t.remove_preset(123.4)  # unknown: no crash

    # -- start / stop / mute / gain / source / rds -------------------------
    def test_start_stop(self):
        t = self.tab()
        self.assertTrue(t.is_running())
        self.assertEqual(t.run_button.text(), "Stop radio")
        t.tick()
        t.tick()
        self.assertGreater(t.snr_db(), 30)
        t.run_button.click()
        self.assertFalse(t.is_running())
        self.assertEqual(t.run_button.text(), "Start radio")
        self.assertEqual(t.snr_bar.value(), 0)
        self.assertEqual(t.stereo_badge.text(), "MONO")
        before = t.waterfall._buf.copy()
        t.tick()  # stopped: no new rows
        self.assertTrue(np.array_equal(before, t.waterfall._buf))
        t.run_button.click()
        self.assertTrue(t.is_running())
        self.assertEqual(t.run_button.text(), "Stop radio")

    def test_waterfall_scrolls_when_ticking(self):
        t = self.tab()
        before = t.waterfall._buf.copy()
        for _ in range(5):
            t.tick()
        self.assertFalse(np.array_equal(before, t.waterfall._buf))
        # Older rows moved down by five lines.
        self.assertTrue(np.array_equal(before[:-5], t.waterfall._buf[5:]))

    def test_auto_start_false(self):
        t = self.tab(auto_start=False)
        self.assertFalse(t.is_running())
        self.assertEqual(t.run_button.text(), "Start radio")

    def test_mute_toggle_and_volume_sync(self):
        t = self.tab()
        self.assertFalse(t.is_muted())
        self.assertEqual(t.volume_label.text(), "70%")
        t.mute_button.click()
        self.assertTrue(t.is_muted())
        self.assertEqual(t.mute_button.text(), "Muted")
        self.assertEqual(t.volume_label.text(), "Muted")
        t.mute_button.click()
        self.assertFalse(t.is_muted())
        self.assertEqual(t.mute_button.text(), "Mute")
        t.set_muted(True)
        self.assertTrue(t.mute_button.isChecked())
        t.volume_slider.setValue(35)  # moving the slider unmutes
        self.assertFalse(t.is_muted())
        self.assertFalse(t.mute_button.isChecked())
        self.assertEqual(t.volume_label.text(), "35%")
        self.assertEqual((t.volume_slider.minimum(), t.volume_slider.maximum()), (0, 100))

    def test_rf_gain_auto_manual(self):
        t = self.tab()
        self.assertTrue(t.gain_auto())
        self.assertFalse(t.gain_slider.isEnabled())
        self.assertEqual(t.gain_label.text(), "AGC")
        self.assertEqual(t.gain_slider.maximum(), 496)
        t.gain_auto_check.setChecked(False)
        self.assertTrue(t.gain_slider.isEnabled())
        t.gain_slider.setValue(496)
        self.assertAlmostEqual(t.gain_db(), 49.6)
        self.assertEqual(t.gain_label.text(), "49.6 dB")
        t.gain_slider.setValue(0)
        self.assertEqual(t.gain_label.text(), "0.0 dB")
        t.gain_auto_check.setChecked(True)
        self.assertFalse(t.gain_slider.isEnabled())
        self.assertEqual(t.gain_label.text(), "AGC")

    def test_signal_meter_and_stereo_badge(self):
        t = self.tab("97.9")
        for _ in range(6):
            t.tick()
        self.assertTrue(t.is_stereo())
        # v3.5.1: the badge shows what is heard; the blend is still opening after 6 ticks
        self.assertRegex(t.stereo_badge.text(), r"^(STEREO|BLEND \d+%|MONO \(weak\))$")
        for _ in range(80):
            t.tick()
        self.assertEqual(t.stereo_badge.text(), "STEREO")
        self.assertGreater(t.snr_bar.value(), 35)
        self.assertIn("dB", t.snr_label.text())
        t.tune_to_mhz(99.5)  # nothing there
        for _ in range(6):
            t.tick()
        self.assertFalse(t.is_stereo())
        self.assertEqual(t.stereo_badge.text(), "MONO")
        self.assertLess(t.snr_bar.value(), 8)
        t.tune_to_mhz(95.7)  # weak station: mono
        for _ in range(6):
            t.tick()
        self.assertEqual(t.stereo_badge.text(), "MONO")
        self.assertGreater(t.snr_db(), 12)

    def test_rtlsdr_source_without_dongle_is_graceful(self):
        t = self.tab()
        t.detect_rtlsdr = lambda: (False, "No RTL-SDR dongle found.")
        t.set_source(SOURCE_RTL)
        self.assertEqual(t.source_key(), SOURCE_RTL)
        self.assertIn("No RTL-SDR dongle", t.status_label.text())
        before = t.waterfall._buf.copy()
        t.tick()  # must not crash or fake data
        self.assertTrue(np.array_equal(before, t.waterfall._buf))
        self.assertEqual(t.snr_bar.value(), 0)
        t.step_up_button.click()  # still tunable
        self.assertEqual(t.freq_label.text(), "98.1 MHz")
        t.set_source(SOURCE_SIM)
        t.tick()
        self.assertFalse(np.array_equal(before, t.waterfall._buf))

    def test_rtlsdr_real_detection_never_raises(self):
        t = self.tab()
        t.set_source(SOURCE_RTL)  # uses the real detector (no pyrtlsdr on CI)
        self.assertTrue(t.status_label.text())
        t.start_stream()
        t.tick()

    def test_rds_slot(self):
        t = self.tab()
        self.assertFalse(t.rds_has_data())
        self.assertEqual(t.rds_waiting_label.text(),
                         RDS_WAITING_TEXT)
        self.assertFalse(t.rds_waiting_label.isHidden())
        t.update_rds("979 XFM", "Effingham's hit music", "Artist - Song")
        self.assertTrue(t.rds_has_data())
        self.assertTrue(t.rds_waiting_label.isHidden())
        self.assertEqual(t.rds_ps_value.text(), "979 XFM")
        self.assertEqual(t.rds_text_value.text(), "Effingham's hit music")
        self.assertEqual(t.rds_song_value.text(), "Artist - Song")
        t.update_rds(ps="979 XFM")  # partial update
        self.assertEqual(t.rds_song_value.text(), "\u2014")
        t.update_rds("", "", "")
        self.assertFalse(t.rds_has_data())
        t.update_rds("979 XFM", "x", "y")
        t.tune_to_mhz(98.9)  # retune clears stale RDS
        self.assertFalse(t.rds_has_data())

    def test_stop_releases_timer(self):
        t = self.tab()
        t.stop()
        self.assertFalse(t._timer.isActive())
        self.assertFalse(t.is_running())

    def test_paints_whole_tab(self):
        t = self.tab()
        t.resize(1100, 760)
        for _ in range(5):
            t.tick()
        self.assertFalse(t.grab().isNull())


if __name__ == "__main__":
    unittest.main()
