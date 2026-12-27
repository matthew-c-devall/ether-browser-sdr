"""Live RTL-SDR path in the FM tab with a fake device (headless)."""

import os
import sys
import tempfile
import time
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
    from modules.audio_out import AudioOutput, to_int16_bytes, volume_gain
    from modules.fm_tab import SOURCE_RTL, SOURCE_SIM, FmRadioTab
    from modules.presets import PresetStore
    from modules.rtlsdr_worker import RtlSdrWorker
    from modules.wbfm import WbfmTestSignal
    from rf_router import parse_address
    from tests.fakes import FakeLibrary
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


def pump(app, until, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


class FakeSink:
    """Pull-mode sink double: the test plays the sound card with pull()."""

    def __init__(self):
        self.device = None
        self.stopped = False
        self.started_in = None

    def start(self, device):
        import threading
        self.started_in = threading.current_thread().name
        self.device = device

    def stop(self):
        self.stopped = True

    def pull(self, frames):
        """What the sound card would get for 'frames' frames, as int16."""
        return np.frombuffer(self.device.read(frames * 4), "<i2")


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class AudioOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_int16_conversion_and_clipping(self):
        data = to_int16_bytes(np.array([[2.0, -2.0], [0.5, 0.0]], np.float32), 1.0)
        values = np.frombuffer(data, "<i2")
        self.assertEqual(list(values), [32767, -32767, 16383, 0])

    def test_volume_curve_and_mute(self):
        self.assertEqual(volume_gain(100, False), 1.0)
        self.assertEqual(volume_gain(50, False), 0.25)
        self.assertEqual(volume_gain(80, True), 0.0)

    def test_pull_mode_primes_streams_and_respects_mute(self):
        sink = FakeSink()
        out = AudioOutput(sink_factory=lambda: sink)
        self.assertTrue(out.start())
        try:
            self.assertIsNotNone(sink.device)
            tone = np.full((4800, 2), 0.5, np.float32)  # 100 ms
            out.write(tone)
            out.write(tone)
            silence = sink.pull(480)  # only 200 ms queued: still prebuffering
            self.assertTrue(np.all(silence == 0))
            out.write(tone)  # 300 ms queued: playback starts
            audio = sink.pull(480)
            self.assertTrue(np.all(audio != 0))
            out.set_volume(100, True)
            self.assertTrue(np.all(sink.pull(480) == 0))
            out.set_volume(100, False)
            self.assertTrue(np.all(sink.pull(480) != 0))
        finally:
            out.stop()
        self.assertTrue(sink.stopped)
        before = out.ring.frames
        out.write(np.zeros((100, 2), np.float32))  # stopped: ignored
        self.assertEqual(out.ring.frames, before)

    def test_sink_lives_in_its_own_thread_not_the_gui_thread(self):
        import threading
        sink = FakeSink()
        out = AudioOutput(sink_factory=lambda: sink)
        self.assertTrue(out.start())
        try:
            self.assertNotEqual(sink.started_in, threading.current_thread().name)
        finally:
            out.stop()

    def test_write_from_another_thread(self):
        import threading
        sink = FakeSink()
        out = AudioOutput(sink_factory=lambda: sink)
        out.start()
        try:
            t = threading.Thread(target=lambda: [out.write(np.zeros((480, 2), np.float32))
                                                 for _ in range(100)])
            t.start()
            t.join()
            self.assertGreater(out.ring.written_frames, 47_000)  # minus any drift trim
        finally:
            out.stop()

    def test_underrun_is_counted_and_recovers_by_reprebuffering(self):
        sink = FakeSink()
        out = AudioOutput(sink_factory=lambda: sink)
        out.start()
        try:
            out.write(np.full((14400, 2), 0.5, np.float32))  # 300 ms
            self.assertTrue(np.all(sink.pull(14400) != 0))   # drain it all
            self.assertTrue(np.all(sink.pull(480) == 0))     # dry: silence, underrun
            self.assertEqual(out.underruns, 1)
            out.write(np.full((4800, 2), 0.5, np.float32))   # 100 ms: not enough yet
            self.assertTrue(np.all(sink.pull(480) == 0))
            self.assertEqual(out.underruns, 1)               # not counted again
            out.write(np.full((9600, 2), 0.5, np.float32))   # now past the prebuffer
            self.assertTrue(np.all(sink.pull(480) != 0))
        finally:
            out.stop()

    def test_no_device_is_graceful(self):
        def broken():
            raise RuntimeError("No audio output device found.")
        out = AudioOutput(sink_factory=broken)
        self.assertFalse(out.start())
        self.assertIn("No audio", out.error)
        out.write(np.zeros((10, 2), np.float32))
        out.stop()


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_worker_streams_blocks_and_retunes(self):
        lib = FakeLibrary()
        worker = RtlSdrWorker(97_900_000, auto_gain=False, gain_db=30.0,
                              generation=7, library_factory=lambda: lib,
                              display_fps=1000, ack_required=False)
        blocks, opened = [], []
        worker.block_ready.connect(blocks.append)
        worker.opened.connect(lambda g, d, gains: opened.append((g, d, gains)))
        worker.start()
        try:
            self.assertTrue(pump(self.app, lambda: len(blocks) >= 3))
            self.assertEqual(opened[0][0], 7)
            self.assertEqual(opened[0][2][-1], 49.6)
            self.assertEqual(lib.device.rate, 1_920_000)
            self.assertEqual(lib.device.freqs[0], 97_650_000)  # 250 kHz offset
            self.assertEqual(lib.device.gains[0], (False, 30.0))
            self.assertEqual(blocks[0].generation, 7)
            worker.set_frequency(102_300_000)
            self.assertTrue(pump(self.app, lambda: blocks[-1].tuned_hz == 102_300_000))
            self.assertEqual(lib.device.freqs[-1], 102_050_000)
        finally:
            worker.stop_and_wait()
        self.assertTrue(lib.device.closed)

    def test_worker_reports_failures(self):
        failures = []
        worker = RtlSdrWorker(97_900_000, generation=3,
                              library_factory=lambda: FakeLibrary(fail_open="busy"))
        worker.failed.connect(lambda g, m: failures.append((g, m)))
        worker.start()
        self.assertTrue(pump(self.app, lambda: failures))
        worker.wait(2000)
        self.assertEqual(failures[0], (3, "busy"))


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class LiveTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "presets.json"
        self.old_env = os.environ.get("RADIO_BROWSER_PRESETS")
        os.environ["RADIO_BROWSER_PRESETS"] = str(self.path)

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("RADIO_BROWSER_PRESETS", None)
        else:
            os.environ["RADIO_BROWSER_PRESETS"] = self.old_env
        self.tmp.cleanup()

    def make_live(self, tab, lib, sink=None):
        tab.detect_rtlsdr = lambda: (True, "Found Fake RTL-SDR (1 device).")
        tab.live_library_factory = lambda: lib
        sink = sink or FakeSink()
        tab.audio._sink_factory = lambda: sink
        tab.set_source(SOURCE_RTL)
        return sink

    def test_live_source_feeds_waterfall_meter_badge_and_audio(self):
        tab = FmRadioTab(parse_address("rf.fm.97.9"), preset_store=PresetStore(self.path))
        try:
            lib = FakeLibrary(signal=WbfmTestSignal(left=(1000, 0.8), right=None, noise=0.02))
            sink = self.make_live(tab, lib)
            self.assertTrue(pump(self.app, lambda: tab.is_live()
                                 and tab.audio.ring.frames >= tab.audio.ring.prebuffer))
            self.assertAlmostEqual(tab.waterfall.span_mhz, 1.4)
            self.assertTrue(pump(self.app, lambda: tab.stereo_badge.text() == "STEREO"))
            self.assertGreater(tab.snr_db(), 15)
            self.assertIn("Live:", tab.status_label.text())
            self.assertTrue(np.any(sink.pull(960) != 0))
        finally:
            tab.stop()

    def test_tuning_presets_click_and_gain_reach_the_device(self):
        win = RadioBrowserWindow()
        try:
            tab = win.current_tab()
            win.navigate_tab(tab, "rf.fm.97.9")
            radio = tab.radio
            lib = FakeLibrary()
            self.make_live(radio, lib)
            self.assertTrue(pump(self.app, radio.is_live))
            radio.step_up_button.click()
            self.assertEqual(win.address_bar.text(), "rf.fm.98.1")
            self.assertTrue(pump(self.app, lambda: lib.device.freqs[-1] == 97_850_000))
            radio.preset_buttons[102.3].click()
            self.assertEqual(win.address_bar.text(), "rf.fm.102.3")
            self.assertTrue(pump(self.app, lambda: lib.device.freqs[-1] == 102_050_000))
            wf = radio.waterfall
            wf.resize(1400, 400)
            QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(1000, 300))
            self.assertEqual(win.address_bar.text(), "rf.fm.102.6")  # +0.3 MHz
            self.assertTrue(pump(self.app, lambda: lib.device.freqs[-1] == 102_350_000))
            radio.gain_auto_check.setChecked(False)
            radio.gain_slider.setValue(300)
            self.assertTrue(pump(self.app, lambda: lib.device.gains[-1] == (False, 30.0)))
            self.assertEqual(radio.gain_label.text(), "29.7 dB")  # nearest real gain
        finally:
            win.close()

    def test_start_stop_with_live_source(self):
        tab = FmRadioTab(parse_address("rf.fm.97.9"), preset_store=PresetStore(self.path))
        try:
            lib = FakeLibrary()
            sink = self.make_live(tab, lib)
            self.assertTrue(pump(self.app, tab.is_live))
            tab.run_button.click()  # Stop
            self.assertFalse(tab.is_running())
            self.assertFalse(tab.is_live())
            self.assertTrue(lib.device.closed)
            self.assertTrue(sink.stopped)
            self.assertEqual(tab.snr_bar.value(), 0)
            lib2 = FakeLibrary()
            tab.live_library_factory = lambda: lib2
            tab.run_button.click()  # Start again, still on RTL-SDR
            self.assertTrue(pump(self.app, tab.is_live))
            tab.set_source(SOURCE_SIM)  # back to the simulated fallback
            self.assertFalse(tab.is_live())
            self.assertTrue(lib2.device.closed)
            self.assertAlmostEqual(tab.waterfall.span_mhz, 2.0)
            tab.tick()
            self.assertGreater(tab.snr_db(), 30)
        finally:
            tab.stop()

    def test_live_failure_shows_message(self):
        tab = FmRadioTab(parse_address("rf.fm.97.9"), preset_store=PresetStore(self.path))
        try:
            self.make_live(tab, FakeLibrary(fail_open="Couldn't open the RTL-SDR (error -3)."))
            self.assertTrue(pump(self.app, lambda: "error -3" in tab.status_label.text()))
            self.assertFalse(tab.is_live())
            self.assertEqual(tab.source_key(), SOURCE_RTL)
        finally:
            tab.stop()

    def test_missing_dll_message(self):
        tab = FmRadioTab(parse_address("rf.fm.97.9"), preset_store=PresetStore(self.path))
        try:
            tab.detect_rtlsdr = lambda: (False, "rtlsdr.dll not found. Put it in drivers.")
            tab.set_source(SOURCE_RTL)
            self.assertIn("rtlsdr.dll not found", tab.status_label.text())
            self.assertFalse(tab.is_live())
        finally:
            tab.stop()

    def test_volume_and_mute_reach_audio(self):
        tab = FmRadioTab(parse_address("rf.fm.97.9"), preset_store=PresetStore(self.path))
        try:
            tab.set_volume(100)
            self.assertEqual(tab.audio.gain, 1.0)
            tab.set_muted(True)
            self.assertEqual(tab.audio.gain, 0.0)
            tab.set_volume(50)  # unmutes
            self.assertEqual(tab.audio.gain, 0.25)
        finally:
            tab.stop()


if __name__ == "__main__":
    unittest.main()
