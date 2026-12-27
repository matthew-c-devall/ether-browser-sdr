"""Draggable passband, live engine (async/sync readers, throttling), diagnostics, persistence."""

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import numpy as np
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from modules.fm_tab import SOURCE_RTL, FmRadioTab
    from modules.presets import PresetStore
    from modules.rtlsdr_source import RtlSdrLibrary
    from modules.rtlsdr_worker import ChunkQueue, RtlSdrWorker, display_fps_from_env
    from modules.settings import Settings
    from modules.waterfall import WaterfallWidget
    from modules.wbfm import WbfmTestSignal
    from rf_router import parse_address
    from tests.fakes import FakeCDLL, FakeLibrary
    from tests.test_live_fm_tab import FakeSink, pump
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


def make_waterfall(span=2.0, center=97.9, width=1400):
    wf = WaterfallWidget(span_mhz=span)
    wf.resize(width, 400)
    wf.set_center(center)
    return wf


def x_of(wf, mhz):
    return int(round((mhz - (wf.center_mhz - wf.span_mhz / 2)) / wf.span_mhz * wf.width()))


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class PassbandDragTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_default_label_and_range(self):
        wf = make_waterfall()
        self.assertEqual(wf.bandwidth_hz, 250_000)                  # v3.5 default (was 200)
        self.assertEqual(wf.passband_label(), "250 kHz WBFM")

    def test_hover_over_an_edge_shows_resize_cursor(self):
        wf = make_waterfall()
        wf.show()
        edge = x_of(wf, 97.9 + 0.125)                               # v3.5: 250 kHz default
        QTest.mouseMove(wf, QPoint(edge + 2, 200))
        self.assertEqual(wf.cursor().shape(), Qt.CursorShape.SizeHorCursor)
        QTest.mouseMove(wf, QPoint(x_of(wf, 98.6), 200))
        self.assertEqual(wf.cursor().shape(), Qt.CursorShape.PointingHandCursor)

    def test_dragging_the_right_edge_resizes_symmetrically_and_snaps(self):
        wf = make_waterfall()
        live, committed, tuned = [], [], []
        wf.bandwidth_changed.connect(live.append)
        wf.bandwidth_committed.connect(committed.append)
        wf.frequency_clicked.connect(tuned.append)
        QTest.mousePress(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 98.025), 200))
        QTest.mouseMove(wf, QPoint(x_of(wf, 97.9 + 0.0753), 200))   # half width 75.3 kHz
        width = wf.bandwidth_hz                                     # v3.8.5: no 5 kHz snapping
        self.assertAlmostEqual(width, 150_600, delta=1500)          # pixel resolution
        self.assertEqual(width % 100, 0)
        self.assertEqual(wf.passband_label(), f"{width / 1000:g} kHz WBFM")
        QTest.mouseRelease(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 97.9753), 200))
        self.assertEqual(committed, [width])
        self.assertIn(width, live)
        self.assertEqual(tuned, [])                                  # an edge drag never tunes
        # the left edge is symmetric
        left = x_of(wf, 97.9 - 0.075)
        QTest.mousePress(wf, Qt.MouseButton.LeftButton, pos=QPoint(left, 200))
        QTest.mouseMove(wf, QPoint(x_of(wf, 97.9 - 0.05), 200))
        QTest.mouseRelease(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 97.85), 200))
        self.assertAlmostEqual(wf.bandwidth_hz, 100_000, delta=1500)

    def test_drag_is_clamped_to_50_and_250_khz(self):
        wf = make_waterfall()
        QTest.mousePress(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 98.025), 200))
        QTest.mouseMove(wf, QPoint(x_of(wf, 97.9), 200))
        self.assertEqual(wf.bandwidth_hz, 50_000)
        QTest.mouseMove(wf, QPoint(x_of(wf, 99.5), 200))
        self.assertEqual(wf.bandwidth_hz, 300_000)       # v3.5: limit raised from 250 kHz
        QTest.mouseRelease(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 99.5), 200))

    def test_clicking_away_from_the_edges_still_tunes(self):
        wf = make_waterfall()
        tuned = []
        wf.frequency_clicked.connect(tuned.append)
        QTest.mouseClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 98.5), 200))
        self.assertEqual(tuned, [98.5])
        self.assertEqual(wf.bandwidth_hz, 250_000)

    def test_double_click_inside_resets_to_200_and_keeps_the_station(self):
        wf = make_waterfall()
        tuned = []
        wf.frequency_clicked.connect(tuned.append)
        wf.set_bandwidth_hz(100_000)
        # Emulate the tab: a click inside the passband retunes, the double-click undoes it.
        wf.frequency_clicked.connect(lambda mhz: wf.set_center(mhz))
        QTest.mouseDClick(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 97.93), 200))
        self.assertEqual(wf.bandwidth_hz, 250_000)                  # resets to the v3.5 default
        self.assertAlmostEqual(wf.center_mhz, 97.9, places=3)

    def test_programmatic_set_snaps_and_labels_mono_below_120(self):
        wf = make_waterfall()
        wf.set_bandwidth_hz(97_040)                                 # v3.8.5: 0.1 kHz steps
        self.assertEqual(wf.bandwidth_hz, 97_000)
        self.assertEqual(wf.passband_label(), "97 kHz WBFM (mono)")
        wf.set_bandwidth_hz(120_000)
        self.assertEqual(wf.passband_label(), "120 kHz WBFM")

    def test_paint_does_not_crash_while_dragging(self):
        wf = make_waterfall()
        wf.show()
        wf.set_bandwidth_hz(60_000)
        wf.grab()
        self.assertGreaterEqual(wf.paint_ms, 0)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def run_worker(self, lib, seconds=1.0, **kwargs):
        got = []
        audio = []
        worker = RtlSdrWorker(97_900_000, library_factory=lambda: lib,
                              audio_write=audio.append, **kwargs)
        worker.block_ready.connect(got.append)
        worker.start()
        pump(self.app, lambda: False, timeout=seconds)
        return worker, got, audio

    def test_audio_goes_straight_to_the_writer_without_the_gui_thread(self):
        lib = FakeLibrary()
        threads = set()
        worker = RtlSdrWorker(97_900_000, library_factory=lambda: lib,
                              audio_write=lambda a: threads.add(threading.current_thread()),
                              display_fps=1000, ack_required=False)
        worker.start()
        try:
            # no event processing at all here: audio must still flow
            end = time.monotonic() + 5
            while time.monotonic() < end and worker.chunks < 3:
                time.sleep(0.01)
            self.assertGreaterEqual(worker.chunks, 3)
            self.assertNotIn(threading.main_thread(), threads)
        finally:
            worker.stop_and_wait()

    def test_display_frames_are_rate_limited_but_audio_is_not(self):
        lib = FakeLibrary()
        worker, frames, audio = self.run_worker(lib, seconds=1.5, display_fps=4,
                                                ack_required=False)
        try:
            self.assertGreater(len(audio), 6)
            self.assertLessEqual(len(frames), 8)         # 4 fps over 1.5 s (+ the first)
            self.assertGreaterEqual(len(frames), 2)
            self.assertEqual(len(frames[0].audio), 0)    # audio never rides the GUI signal
            self.assertGreater(len(audio) , len(frames))
        finally:
            worker.stop_and_wait()

    def test_unacknowledged_frames_are_skipped_and_audio_continues(self):
        lib = FakeLibrary()
        worker, frames, audio = self.run_worker(lib, seconds=1.0, display_fps=1000,
                                                ack_required=True)
        try:
            self.assertEqual(len(frames), 1)             # GUI never acks: only one in flight
            self.assertGreater(worker.frames_skipped, 0)
            self.assertGreater(len(audio), 3)
            worker.ack_display()
            pump(self.app, lambda: len(frames) >= 2, timeout=3)
            self.assertGreaterEqual(len(frames), 2)
        finally:
            worker.stop_and_wait()

    def test_async_reader_streams_through_a_mocked_dll(self):
        cdll = FakeCDLL(signal=WbfmTestSignal(noise=0.02))
        lib = RtlSdrLibrary(cdll)
        self.assertTrue(lib.has_async)
        worker, frames, audio = self.run_worker(lib, seconds=1.2, display_fps=1000,
                                                ack_required=False, read_mode="auto")
        worker.stop_and_wait()
        self.assertEqual(worker.active_read_mode, "async")
        self.assertGreater(len(audio), 3)
        names = [c[0] for c in cdll.calls]
        self.assertIn("read_async", names)
        self.assertIn("cancel_async", names)
        self.assertIn("close", names)
        self.assertLess(names.index("cancel_async"), names.index("close"))
        self.assertNotIn("read_sync", names)

    def test_sync_fallback_when_dll_has_no_async(self):
        cdll = FakeCDLL(missing=("rtlsdr_read_async", "rtlsdr_cancel_async"))
        lib = RtlSdrLibrary(cdll)
        self.assertFalse(lib.has_async)
        worker, frames, audio = self.run_worker(lib, seconds=1.0, display_fps=1000,
                                                ack_required=False)
        worker.stop_and_wait()
        self.assertEqual(worker.active_read_mode, "sync")
        self.assertGreater(len(audio), 2)

    def test_sync_mode_can_be_forced(self):
        cdll = FakeCDLL()
        worker, frames, audio = self.run_worker(RtlSdrLibrary(cdll), seconds=0.8,
                                                display_fps=1000, ack_required=False,
                                                read_mode="sync")
        worker.stop_and_wait()
        self.assertEqual(worker.active_read_mode, "sync")

    def test_retune_flushes_stale_chunks_and_follows_new_frequency(self):
        lib = FakeLibrary()
        worker, frames, audio = self.run_worker(lib, seconds=0.5, display_fps=1000,
                                                ack_required=False)
        try:
            worker.set_frequency(102_300_000)
            self.assertTrue(pump(self.app, lambda: frames[-1].tuned_hz == 102_300_000, timeout=5))
            self.assertEqual(lib.device.freqs[-1], 102_050_000)
        finally:
            worker.stop_and_wait()

    def test_bandwidth_change_reaches_the_dsp_thread(self):
        lib = FakeLibrary()
        worker, frames, audio = self.run_worker(lib, seconds=0.4, display_fps=1000,
                                                ack_required=False, bandwidth_hz=150_000)
        try:
            self.assertEqual(worker.pipeline.bandwidth_hz, 150_000)
            worker.set_bandwidth(100_000)
            end = time.monotonic() + 5
            while time.monotonic() < end and worker.pipeline.bandwidth_hz != 100_000:
                time.sleep(0.01)
            self.assertEqual(worker.pipeline.bandwidth_hz, 100_000)
        finally:
            worker.stop_and_wait()

    def test_stats_report_dsp_timing(self):
        lib = FakeLibrary()
        worker, frames, audio = self.run_worker(lib, seconds=0.8, display_fps=1000,
                                                ack_required=False)
        try:
            stats = worker.stats()
            self.assertGreater(stats["dsp_ms"], 0)
            self.assertGreater(stats["budget_ms"], 60)
            self.assertLess(stats["dsp_ms"], stats["budget_ms"])
            self.assertEqual(stats["late_chunks"], 0)
        finally:
            worker.stop_and_wait()

    def test_chunk_queue_drops_oldest_when_full(self):
        q = ChunkQueue(maxlen=3)
        for i in range(5):
            q.put(i)
        self.assertEqual(q.dropped, 2)
        self.assertEqual([q.get(0.01) for _ in range(3)], [2, 3, 4])
        self.assertIsNone(q.get(0.01))

    def test_display_fps_env(self):
        old = os.environ.get("RADIO_BROWSER_DISPLAY_FPS")
        try:
            os.environ["RADIO_BROWSER_DISPLAY_FPS"] = "5"
            self.assertEqual(display_fps_from_env(), 5.0)
            os.environ["RADIO_BROWSER_DISPLAY_FPS"] = "999"
            self.assertEqual(display_fps_from_env(), 60.0)
            os.environ["RADIO_BROWSER_DISPLAY_FPS"] = "junk"
            self.assertEqual(display_fps_from_env(), 12.0)
        finally:
            if old is None:
                os.environ.pop("RADIO_BROWSER_DISPLAY_FPS", None)
            else:
                os.environ["RADIO_BROWSER_DISPLAY_FPS"] = old


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class TabEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.old_env = os.environ.get("RADIO_BROWSER_PRESETS")
        os.environ["RADIO_BROWSER_PRESETS"] = str(self.dir / "presets.json")

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("RADIO_BROWSER_PRESETS", None)
        else:
            os.environ["RADIO_BROWSER_PRESETS"] = self.old_env
        self.tmp.cleanup()

    def tab(self, **kw):
        return FmRadioTab(parse_address("rf.fm.97.9"),
                          preset_store=PresetStore(self.dir / "presets.json"),
                          settings=Settings(self.dir / "settings.json"), **kw)

    def go_live(self, tab, lib):
        tab.detect_rtlsdr = lambda: (True, "Found Fake RTL-SDR (1 device).")
        tab.live_library_factory = lambda: lib
        sink = FakeSink()
        tab.audio._sink_factory = lambda: sink
        tab.set_source(SOURCE_RTL)
        return sink

    def test_bandwidth_is_saved_and_restored(self):
        a = self.tab()
        try:
            self.assertEqual(a.bandwidth_hz(), 250_000)             # v3.5 default
            a.set_bandwidth_hz(140_000)
            self.assertEqual(a.waterfall.passband_label(), "140 kHz WBFM")
            self.assertIn("140 kHz", a.status_label.text())
        finally:
            a.stop()
        self.assertEqual(Settings(self.dir / "settings.json").get("fm_bandwidth_hz"), 140_000)
        b = self.tab()
        try:
            self.assertEqual(b.bandwidth_hz(), 140_000)
            self.assertEqual(b.waterfall.bandwidth_hz, 140_000)
        finally:
            b.stop()

    def test_dragging_in_the_tab_persists_on_release_and_warns_below_120(self):
        t = self.tab()
        try:
            wf = t.waterfall
            wf.resize(1400, 400)
            wf.set_center(97.9)
            QTest.mousePress(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 98.025), 200))
            QTest.mouseMove(wf, QPoint(x_of(wf, 97.9 + 0.05), 200))
            QTest.mouseRelease(wf, Qt.MouseButton.LeftButton, pos=QPoint(x_of(wf, 97.95), 200))
            self.assertEqual(t.bandwidth_hz(), 100_000)
            self.assertIn("stereo is lost", t.status_label.text())
            self.assertEqual(Settings(self.dir / "settings.json").get("fm_bandwidth_hz"), 100_000)
        finally:
            t.stop()

    def test_simulated_mode_uses_the_bandwidth_for_the_display_snr(self):
        t = self.tab()
        try:
            t.start_stream()
            t.set_bandwidth_hz(50_000)
            t.tick()
            self.assertGreater(t.snr_db(), 10)
            self.assertEqual(t.waterfall.bandwidth_hz, 50_000)
        finally:
            t.stop()

    def test_live_tab_applies_bandwidth_to_the_demodulator_and_turns_stereo_off(self):
        t = self.tab()
        try:
            lib = FakeLibrary(signal=WbfmTestSignal(left=(1000, 0.8), right=None, noise=0.02))
            self.go_live(t, lib)
            self.assertTrue(pump(self.app, lambda: t.stereo_badge.text() == "STEREO"))
            t.set_bandwidth_hz(100_000)
            self.assertTrue(pump(self.app, lambda: t._worker.pipeline.bandwidth_hz == 100_000))
            self.assertTrue(pump(self.app, lambda: t.stereo_badge.text() == "MONO"))
            t.set_bandwidth_hz(200_000)
            self.assertTrue(pump(self.app, lambda: t.stereo_badge.text() == "STEREO"))
        finally:
            t.stop()

    def test_saved_bandwidth_is_used_when_the_stream_starts(self):
        Settings(self.dir / "settings.json").set("fm_bandwidth_hz", 130_000)
        t = self.tab()
        try:
            lib = FakeLibrary()
            self.go_live(t, lib)
            self.assertTrue(pump(self.app, t.is_live))
            self.assertEqual(t._worker.pipeline.bandwidth_hz, 130_000)
        finally:
            t.stop()

    def test_diagnostics_show_buffer_underruns_and_dsp_timing(self):
        t = self.tab()
        try:
            self.assertIn("waiting", t.diagnostics_text())
            lib = FakeLibrary()
            sink = self.go_live(t, lib)
            self.assertTrue(pump(self.app, lambda: t.audio.ring.frames > 0 and t.is_live()))
            t.diag_button.setChecked(True)
            self.assertFalse(t.diag_label.isHidden())
            pump(self.app, lambda: False, timeout=0.8)
            text = t.diag_label.text()
            for needle in ("Audio buffer", "underruns", "ms/chunk", "real time", "USB", "display"):
                self.assertIn(needle, text)
            t.diag_button.setChecked(False)
            self.assertTrue(t.diag_label.isHidden())
        finally:
            t.stop()

    def test_a_blocked_gui_thread_does_not_starve_the_audio(self):
        """The reported bug: GUI stalls (software-rendered painting) made audio cut out.

        The sound card is simulated by a thread pulling 10 ms at a time in real time;
        the GUI thread is then frozen for 2 x 0.6 s with no event processing at all.
        """
        t = self.tab()
        stop = threading.Event()
        try:
            lib = FakeLibrary(paced=True)
            sink = self.go_live(t, lib)
            ring = t.audio.ring

            def sound_card():
                nxt = time.monotonic()
                while not stop.is_set():
                    if sink.device is not None:
                        sink.pull(480)
                    nxt += 0.01
                    time.sleep(max(0.0, nxt - time.monotonic()))
            card = threading.Thread(target=sound_card, daemon=True)
            card.start()
            self.assertTrue(pump(self.app, lambda: t.is_live() and not ring.prebuffering,
                                 timeout=6))
            silence_before = ring.silence_frames
            underruns_before = ring.underruns
            for _ in range(2):
                time.sleep(0.6)                       # GUI thread frozen
                pump(self.app, lambda: False, timeout=0.3)
            self.assertEqual(ring.underruns, underruns_before)
            self.assertEqual(ring.silence_frames, silence_before)   # not one gap
            self.assertGreater(ring.fill_ms, 100)
        finally:
            stop.set()
            t.stop()

    def test_stopping_cleans_up_audio_and_worker(self):
        t = self.tab()
        lib = FakeLibrary()
        sink = self.go_live(t, lib)
        self.assertTrue(pump(self.app, t.is_live))
        t.stop()
        self.assertTrue(sink.stopped)
        self.assertTrue(lib.device.closed)
        self.assertFalse(t.audio.active)


if __name__ == "__main__":
    unittest.main()
