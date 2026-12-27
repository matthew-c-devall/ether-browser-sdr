"""v3.4: audio (WAV) recording, raw IQ (.cu8 + JSON) recording, IQ file replay."""

import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from modules import recorder as rec
from modules.iq_replay import FileIqDevice, FileIqLibrary, read_info
from modules.rtlsdr_source import RtlSdrError, iq_from_u8
from modules.wbfm import FS_IN, WbfmTestSignal

try:
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QApplication

    from browser import RadioBrowserWindow
    from modules.audio_out import AudioOutput
    from modules.fm_tab import SOURCE_FILE, SOURCE_RTL, SOURCE_SIM, FmRadioTab
    from tests.test_v32_handoff import Bench
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


def tone_peak_hz(samples: np.ndarray, rate: int = 48_000) -> float:
    x = samples.astype(np.float64)
    x = x[len(x) // 4:]                       # skip start-up
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spec) * rate / len(x))


def read_wav(path):
    with wave.open(str(path)) as w:
        raw = w.readframes(w.getnframes())
        return (np.frombuffer(raw, "<i2").reshape(-1, w.getnchannels()),
                w.getframerate(), w.getsampwidth(), w.getnchannels())


class TempRecordings(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "recordings"
        p = mock.patch.dict(os.environ, {rec.ENV_DIR: str(self.dir)})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)


class RecorderUnitTests(TempRecordings):
    def test_filename_pattern_and_folder_creation(self):
        self.assertFalse(self.dir.exists())
        when = rec._dt.datetime(2026, 12, 15, 16, 30, 5)
        p = rec.make_path("fm", 98.5e6, "wav", now=when)
        self.assertEqual(p.name, "2026-12-15_1630_fm_98.5MHz.wav")
        self.assertTrue(self.dir.is_dir(), "recordings folder is created on demand")
        self.assertEqual(rec.make_path("fm", 102.3e6, "cu8", now=when).name,
                         "2026-12-15_1630_fm_102.3MHz.cu8")
        self.assertEqual(rec.make_path("fm", 100.0e6, "wav", now=when).name,
                         "2026-12-15_1630_fm_100MHz.wav")
        self.assertEqual(rec.make_path("monitor", label="97.9MHz+98.5MHz", now=when).name,
                         "2026-12-15_1630_monitor_97.9MHz+98.5MHz.wav")

    def test_name_collision_gets_suffix(self):
        when = rec._dt.datetime(2026, 12, 15, 16, 30)
        a = rec.make_path("fm", 98.5e6, "wav", now=when)
        a.write_bytes(b"x")
        b = rec.make_path("fm", 98.5e6, "wav", now=when)
        self.assertEqual(b.name, "2026-12-15_1630_fm_98.5MHz_2.wav")

    def test_default_folder_is_recordings_in_project(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(rec.ENV_DIR)
            self.assertEqual(rec.recordings_dir(create=False),
                             Path(__file__).resolve().parent.parent / "recordings")

    def test_wav_is_valid_48k_16bit_stereo(self):
        p = rec.make_path("fm", 98.5e6)
        w = rec.WavRecorder(p).start()
        t = np.arange(48_000) / 48_000
        tone = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        for i in range(0, 48_000, 4800):
            w.write(np.stack([tone[i:i + 4800], tone[i:i + 4800] * 0.5], axis=1))
        w.stop()
        data, rate, width, ch = read_wav(p)
        self.assertEqual((rate, width, ch), (48_000, 2, 2))
        self.assertEqual(len(data), 48_000)
        self.assertAlmostEqual(tone_peak_hz(data[:, 0]), 1000, delta=5)
        self.assertGreater(np.abs(data[:, 0]).max(), 16000)
        self.assertEqual(w.frames_written, 48_000)

    def test_wav_clips_instead_of_wrapping(self):
        p = rec.make_path("fm", 1e6)
        w = rec.WavRecorder(p).start()
        w.write(np.full((100, 2), 3.0, np.float32))
        w.write(np.full((100, 2), -3.0, np.float32))
        w.stop()
        data = read_wav(p)[0]
        self.assertEqual(int(data[:100].min()), 32767)
        self.assertEqual(int(data[100:].max()), -32767)

    def test_wav_survives_a_crash(self):
        """The header is rewritten about once a second: a file that was never closed still opens."""
        p = rec.make_path("fm", 98.5e6)
        w = rec.WavRecorder(p).start()
        for _ in range(10):
            w.write(np.full((4800, 2), 0.25, np.float32))
        deadline = time.monotonic() + 4
        frames = 0
        while time.monotonic() < deadline and frames < 48_000:
            time.sleep(0.1)
            try:
                frames = wave.open(str(p)).getnframes()
            except Exception:
                frames = 0
        self.assertEqual(frames, 48_000, "header must be patched while still recording")
        w.stop()

    def test_write_never_blocks_the_caller_and_drops_when_the_disk_stalls(self):
        p = rec.make_path("fm", 98.5e6)
        w = rec.WavRecorder(p)
        w.max_pending = 1_000_000
        gate = threading.Event()
        real = w._consume

        def slow(item):
            gate.wait(5)
            real(item)

        w._consume = slow
        w.start()
        chunk = np.zeros((48_000, 2), np.float32)             # 192 kB
        t0 = time.perf_counter()
        for _ in range(20):                                    # 3.8 MB offered to a 1 MB queue
            w.write(chunk)
        took = time.perf_counter() - t0
        self.assertLess(took, 0.25, "write() must not wait for the disk")
        self.assertGreater(w.dropped_chunks, 5)
        gate.set()
        w.stop()
        self.assertTrue(p.exists())

    def test_iq_recorder_writes_bytes_and_sidecar(self):
        p = rec.make_path("fm", 98.5e6, "cu8")
        info = {"center_freq_hz": 98_250_000, "sample_rate_hz": FS_IN, "station_freq_hz": 98_500_000,
                "gain_auto": False, "gain_db": 28.0, "mode": "fm"}
        w = rec.IqRecorder(p, info).start()
        side = json.loads(p.with_suffix(".json").read_text())
        self.assertFalse(side["complete"], "sidecar exists from the first moment, marked incomplete")
        payload = bytes(range(256)) * 400
        w.write(payload)
        w.write(np.zeros(1000, np.complex64))                  # sync-path chunk: 2000 bytes of 127/128
        w.stop()
        raw = p.read_bytes()
        self.assertEqual(raw[:len(payload)], payload)
        self.assertEqual(len(raw), len(payload) + 2000)
        self.assertEqual(set(raw[len(payload):]), {128})
        side = json.loads(p.with_suffix(".json").read_text())
        for key, val in info.items():
            self.assertEqual(side[key], val)
        self.assertTrue(side["complete"])
        self.assertEqual(side["bytes"], len(raw))
        self.assertEqual(side["samples"], len(raw) // 2)
        self.assertEqual(side["app_version"], __import__("version").__version__)
        self.assertEqual(side["format"], "cu8")
        self.assertRegex(side["start_time"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")

    def test_iq_refuses_to_start_on_a_nearly_full_disk(self):
        p = rec.make_path("fm", 98.5e6, "cu8")
        fake = mock.Mock(free=200_000_000)
        with mock.patch.object(rec.shutil, "disk_usage", return_value=fake):
            with self.assertRaises(rec.RecorderError):
                rec.IqRecorder(p, {}).start()

    def test_finalize_all_closes_open_recorders(self):
        w = rec.WavRecorder(rec.make_path("fm", 98.5e6)).start()
        w.write(np.zeros((480, 2), np.float32))
        self.assertGreaterEqual(rec.finalize_all(), 1)
        self.assertFalse(w.active)
        self.assertEqual(read_wav(w.path)[0].shape, (480, 2))

    def test_size_and_time_text(self):
        self.assertEqual(rec.fmt_size(5_200_000), "5.2 MB")
        self.assertEqual(rec.fmt_size(14_000_000_000), "14.0 GB")
        self.assertEqual(rec.fmt_elapsed(75), "01:15")
        self.assertEqual(rec.fmt_elapsed(3725), "1:02:05")
        self.assertIn("14 GB", rec.IQ_WARNING)


class ReplayUnitTests(TempRecordings):
    def make_file(self, iq, side=None, name="t.cu8"):
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / name
        p.write_bytes(rec.IqRecorder.to_u8(iq))
        if side is not None:
            p.with_suffix(".json").write_text(json.dumps(side))
        return p

    def test_round_trip_matches_what_was_recorded(self):
        iq = WbfmTestSignal().block(65_536)
        p = self.make_file(iq, {"center_freq_hz": 97_650_000, "sample_rate_hz": FS_IN,
                                "station_freq_hz": 97_900_000})
        info = read_info(p)
        self.assertEqual(info.start_station_hz(), 97_900_000)
        self.assertEqual(info.samples, 65_536)
        dev = FileIqLibrary(p, realtime=False).open()
        self.addCleanup(dev.close)
        dev.set_center_freq(97_650_000)
        out = dev.read_iq(65_536)
        np.testing.assert_allclose(out, iq, atol=2 / 127.5)
        self.assertEqual(dev.loops, 0)

    def test_loops_at_end_of_file(self):
        iq = (0.5 * np.exp(2j * np.pi * 0.01 * np.arange(10_000))).astype(np.complex64)
        p = self.make_file(iq, {"sample_rate_hz": FS_IN})
        dev = FileIqLibrary(p, realtime=False).open()
        self.addCleanup(dev.close)
        a = dev.read_iq(7_000)
        b = dev.read_iq(7_000)
        self.assertEqual(len(a), 7000)
        self.assertEqual(len(b), 7000)
        self.assertEqual(dev.loops, 1)
        np.testing.assert_allclose(b[3000:], iq[:4000], atol=0.02)

    def test_tuning_inside_the_recorded_span_shifts_the_signal(self):
        n = 1 << 16
        bin_hz = FS_IN / n
        f0 = round(300_000 / bin_hz) * bin_hz                  # on an FFT bin
        iq = (0.5 * np.exp(2j * np.pi * f0 * np.arange(n) / FS_IN)).astype(np.complex64)
        p = self.make_file(iq, {"center_freq_hz": 100_000_000, "sample_rate_hz": FS_IN})
        dev = FileIqLibrary(p, realtime=False).open()
        self.addCleanup(dev.close)

        def peak():
            out = dev.read_iq(n)
            spec = np.abs(np.fft.fft(out))
            k = int(np.argmax(spec))
            return (k if k < n // 2 else k - n) * bin_hz

        dev.set_center_freq(100_000_000)
        self.assertAlmostEqual(peak(), f0, delta=2 * bin_hz)
        dev.set_center_freq(100_100_000)                       # retune 100 kHz up: tone moves 100 kHz down
        self.assertAlmostEqual(peak(), f0 - 100_000, delta=3 * bin_hz)

    def test_missing_sidecar_still_plays(self):
        p = self.make_file(WbfmTestSignal().block(20_000), None)
        info = read_info(p)
        self.assertFalse(info.has_sidecar)
        self.assertIsNone(info.start_station_hz())
        dev = FileIqLibrary(p, realtime=False).open()
        self.addCleanup(dev.close)
        dev.set_center_freq(97_650_000)
        self.assertEqual(len(dev.read_iq(4096)), 4096)

    def test_bad_files_give_plain_errors(self):
        with self.assertRaises(RtlSdrError):
            read_info(self.dir / "nope.cu8")
        p = self.make_file(WbfmTestSignal().block(20_000), {"sample_rate_hz": 2_400_000})
        with self.assertRaisesRegex(RtlSdrError, "2.4 Msps"):
            read_info(p)
        tiny = self.dir / "tiny.cu8"
        tiny.write_bytes(b"abc")
        with self.assertRaisesRegex(RtlSdrError, "too short"):
            read_info(tiny)

    def test_realtime_pacing(self):
        p = self.make_file(WbfmTestSignal().block(200_000), {"sample_rate_hz": FS_IN})
        dev = FileIqLibrary(p).open()
        self.addCleanup(dev.close)
        t0 = time.monotonic()
        for _ in range(4):
            dev.read_iq(48_000)                                # 4 x 25 ms
        self.assertGreater(time.monotonic() - t0, 0.08)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class ResizeCounter(QObject if HAVE_QT else object):
    def __init__(self, widget):
        super().__init__(widget)
        self.count = 0
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() == QEvent.Type.Resize:
            self.count += 1
        return False


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class RecordingUiTests(TempRecordings):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        self.bench = Bench()
        b = self.bench
        orig_write = AudioOutput.write
        self.played = []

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

    def tearDown(self):
        self.win.close()
        self.pump(0.3)
        for p in reversed(self.patches):
            p.stop()
        super().tearDown()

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

    def live_tab(self, mhz="97.9", new_tab=False):
        w = self.win
        tab = w.add_home_tab() if new_tab else w.current_tab()
        w.navigate_tab(tab, f"rf.fm.{mhz}")
        r = tab.radio
        self.assertTrue(self.wait_for(lambda: r._live_active and self.bench.frames[r.audio] > 0))
        return r

    def files(self, pattern):
        return sorted(self.dir.glob(pattern)) if self.dir.exists() else []

    # -- audio ---------------------------------------------------------------------------
    def test_record_button_makes_a_valid_wav_with_indicator_and_elapsed_time(self):
        r = self.live_tab("97.9")
        self.assertEqual(r.record_button.text(), "\u25cf Record")
        self.assertEqual(self.files("*"), [])
        r.record_button.click()
        self.assertTrue(r.is_recording())
        self.assertIn("Stop", r.record_button.text())
        self.assertIn("ff5252", r.record_button.styleSheet(), "red recording indicator")
        self.assertTrue(self.wait_for(lambda: "REC 00:01" in r.rec_info.text(), 6), r.rec_info.text())
        self.assertIn("WAV", r.rec_info.text())
        (wav,) = self.files("*.wav")
        self.assertRegex(wav.name, r"^\d{4}-\d\d-\d\d_\d{4}_fm_97\.9MHz\.wav$")
        r.record_button.click()
        self.assertFalse(r.is_recording())
        self.assertEqual(r.record_button.text(), "\u25cf Record")
        self.assertIn(wav.name, r.rec_info.text())
        data, rate, width, ch = read_wav(wav)
        self.assertEqual((rate, width, ch), (48_000, 2, 2))
        self.assertGreater(len(data) / 48_000, 0.9)
        self.assertAlmostEqual(tone_peak_hz(data[:, 0]), 1000, delta=30)
        self.assertEqual(self.files("*.cu8"), [], "IQ is off unless ticked")

    def test_muting_does_not_pause_the_recording(self):
        r = self.live_tab("97.9")
        r.record_button.click()
        r.mute_button.click()
        self.pump(1.0)
        r.record_button.click()
        data = read_wav(self.files("*.wav")[0])[0]
        self.assertGreater(np.abs(data).max(), 8000)

    def test_record_iq_saves_cu8_and_json_sidecar(self):
        r = self.live_tab("97.9")
        self.assertIn("14 GB", r.rec_iq_check.toolTip())
        r.rec_iq_check.setChecked(True)
        self.assertIn("14 GB", r.rec_info.text(), "size warning shown before recording")
        r.record_button.click()
        self.assertTrue(self.wait_for(lambda: "IQ " in r.rec_info.text() and "MB" in r.rec_info.text(), 8),
                        r.rec_info.text())
        self.assertFalse(r.rec_iq_check.isEnabled(), "options are locked while recording")
        r.record_button.click()
        (cu8,) = self.files("*.cu8")
        (wav,) = self.files("*.wav")
        self.assertEqual(cu8.stem, wav.stem)
        side = json.loads(cu8.with_suffix(".json").read_text())
        self.assertTrue(side["complete"])
        self.assertEqual(side["sample_rate_hz"], FS_IN)
        self.assertEqual(side["station_freq_hz"], 97_900_000)
        self.assertEqual(side["center_freq_hz"], 97_900_000 - 250_000)
        self.assertEqual(side["bytes"], cu8.stat().st_size)
        self.assertGreater(cu8.stat().st_size, 1_000_000)
        self.assertEqual(cu8.stat().st_size % 2, 0)
        for key in ("gain_auto", "gain_db", "start_time", "app_version", "mode", "device"):
            self.assertIn(key, side)
        self.assertEqual(side["app_version"], __import__("version").__version__)

    def test_iq_only(self):
        r = self.live_tab("97.9")
        r.rec_wav_check.setChecked(False)
        r.rec_iq_check.setChecked(True)
        r.record_button.click()
        self.pump(0.8)
        r.record_button.click()
        self.assertEqual(self.files("*.wav"), [])
        self.assertEqual(len(self.files("*.cu8")), 1)

    def test_nothing_ticked_does_not_record(self):
        r = self.live_tab("97.9")
        r.rec_wav_check.setChecked(False)
        r.record_button.click()
        self.assertFalse(r.is_recording())
        self.assertEqual(self.files("*"), [])

    def test_iq_matches_what_the_dongle_sent_and_replays_as_the_same_audio(self):
        r = self.live_tab("97.9")
        r.rec_iq_check.setChecked(True)
        r.record_button.click()
        self.pump(1.6)
        r.record_button.click()
        (cu8,) = self.files("*.cu8")
        (live_wav,) = self.files("*.wav")
        live_tone = tone_peak_hz(read_wav(live_wav)[0][:, 0])
        # Open the recording in a new tab: no dongle involved
        t2 = self.win.add_home_tab()
        self.win.navigate_tab(t2, "rf.fm.101.1")
        r2 = t2.radio
        self.assertIsNone(r2.open_iq_file(cu8))
        self.assertEqual(r2.source_key(), SOURCE_FILE)
        self.assertAlmostEqual(r2.current_mhz(), 97.9, places=3)
        self.assertTrue(self.wait_for(lambda: r2._live_active and self.bench.frames[r2.audio] > 0), "replay plays")
        self.assertIn("Replaying", r2.status_label.toolTip())
        self.assertIn(cu8.name, r2.status_label.toolTip())
        self.assertTrue(self.wait_for(lambda: r2.snr_bar.value() > 10, 6), r2.snr_label.text())
        r2.record_button.click()                               # audio of the replay can be recorded too
        self.assertTrue(r2.is_recording())
        self.pump(1.2)
        r2.record_button.click()
        replay_wav = [p for p in self.files("*.wav") if p != live_wav][0]
        self.assertAlmostEqual(tone_peak_hz(read_wav(replay_wav)[0][:, 0]), live_tone, delta=30)
        self.assertEqual(len(self.files("*.cu8")), 1, "replay audio recording made no new IQ file")

    def test_replay_cannot_record_iq_and_rejects_bad_files(self):
        r = self.live_tab("97.9")
        bad = self.dir / "bad.cu8"
        self.dir.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"\x80" * 100_000)
        bad.with_suffix(".json").write_text(json.dumps({"sample_rate_hz": 1_000_000}))
        err = r.open_iq_file(bad)
        self.assertIn("1 Msps", err)
        self.assertEqual(r.source_key(), SOURCE_RTL, "a bad file doesn't change the source")
        good = self.dir / "good.cu8"
        good.write_bytes(rec.IqRecorder.to_u8(WbfmTestSignal().block(200_000)))
        self.assertIsNone(r.open_iq_file(good))
        self.assertTrue(self.wait_for(lambda: r._live_active))
        r.rec_iq_check.setChecked(True)
        r.record_button.click()
        self.assertFalse(r.is_recording())
        self.assertIn("already an IQ recording", r.rec_info.text())

    # -- stop conditions --------------------------------------------------------------------------
    def assertSavedAndClosed(self, r, wav_count=1):
        self.assertFalse(r.is_recording())
        wavs = self.files("*.wav")
        self.assertEqual(len(wavs), wav_count)
        for w in wavs:
            self.assertGreater(read_wav(w)[0].shape[0], 0)

    def test_retune_stops_recording_cleanly(self):
        r = self.live_tab("97.9")
        r.rec_iq_check.setChecked(True)
        r.record_button.click()
        self.pump(0.8)
        r.step(0.2)
        self.assertSavedAndClosed(r)
        self.assertIn("retuned", r.status_label.toolTip())
        side = json.loads(self.files("*.json")[0].read_text())
        self.assertTrue(side["complete"])
        self.assertEqual(side["station_freq_hz"], 97_900_000)
        self.assertIsNone(r._worker.iq_tap)

    def test_same_frequency_retune_keeps_recording(self):
        r = self.live_tab("97.9")
        r.record_button.click()
        self.pump(0.3)
        self.win.navigate_tab(self.win.current_tab(), "rf.fm.97.9")
        self.assertTrue(r.is_recording())
        r.record_button.click()

    def test_tab_handoff_stops_recording(self):
        r = self.live_tab("97.9")
        r.record_button.click()
        self.pump(0.8)
        self.win.add_home_tab()
        self.win.navigate_tab(self.win.current_tab(), "rf.fm.102.3")
        self.assertTrue(r.is_suspended())
        self.assertSavedAndClosed(r)

    def test_closing_the_tab_stops_recording(self):
        t0 = self.win.current_tab()
        r = self.live_tab("97.9")
        r.record_button.click()
        self.pump(0.8)
        self.win.add_home_tab()                                 # keep a tab open
        self.win.close_tab(self.win.tabs.indexOf(t0))
        self.assertSavedAndClosed(r)

    def test_stopping_the_radio_stops_recording(self):
        r = self.live_tab("97.9")
        r.record_button.click()
        self.pump(0.6)
        r.run_button.click()                                    # Stop
        self.assertSavedAndClosed(r)

    def test_closing_the_app_stops_recording(self):
        r = self.live_tab("97.9")
        r.rec_iq_check.setChecked(True)
        r.record_button.click()
        self.pump(0.8)
        self.win.monitor_action.trigger()
        self.win.monitor.record_button.click()
        self.pump(0.5)
        self.win.close()
        self.assertFalse(r.is_recording())
        self.assertFalse(self.win.monitor.engine.is_recording())
        self.assertEqual(len(self.files("*.wav")), 2)
        for w in self.files("*.wav"):
            self.assertGreater(read_wav(w)[0].shape[0], 0)
        self.assertTrue(json.loads(self.files("*.json")[0].read_text())["complete"])
        self.assertEqual(rec.finalize_all(), 0)

    # -- sim source, layout ----------------------------------------------------------------------------
    def test_simulated_source_explains_there_is_nothing_to_record(self):
        r = self.live_tab("97.9")
        r.set_source(SOURCE_SIM)
        r.record_button.click()
        self.assertFalse(r.is_recording())
        self.assertIn("Simulated", r.rec_info.text())
        self.assertEqual(self.files("*"), [])

    def test_recording_never_resizes_the_waterfall(self):
        r = self.live_tab("97.9")
        self.pump(0.3)
        counter = ResizeCounter(r.waterfall)
        r.rec_iq_check.setChecked(True)
        r.record_button.click()
        self.pump(1.2)
        r.record_button.click()
        r.rec_iq_check.setChecked(False)
        self.pump(0.3)
        self.assertEqual(counter.count, 0, "record controls are fixed-size")

    def test_gain_change_is_noted_in_the_sidecar(self):
        r = self.live_tab("97.9")
        r.rec_iq_check.setChecked(True)
        r.record_button.click()
        self.pump(0.4)
        r.rec_iq_check.setEnabled(False)
        r._iq_rec.note_gain_change(False, 40.0)
        r.record_button.click()
        side = json.loads(self.files("*.json")[0].read_text())
        self.assertEqual(side["gain_changes"][0]["gain_db"], 40.0)

    # -- monitor ------------------------------------------------------------------------------------------
    def test_monitor_records_what_is_playing(self):
        r = self.live_tab("97.9")
        w = self.win
        w.monitor_action.trigger()
        mon = w.monitor
        engine = mon.engine
        self.assertTrue(self.wait_for(lambda: engine.worker is not None
                                      and self.bench.frames[engine.audio] > 0))
        mon.record_button.click()
        self.assertTrue(engine.is_recording())
        self.assertIn("ff5252", mon.record_button.styleSheet())
        self.assertTrue(self.wait_for(lambda: "REC 00:01" in mon.rec_label.text(), 6), mon.rec_label.text())
        mon.record_button.click()
        self.assertFalse(engine.is_recording())
        (wav,) = self.files("*.wav")
        self.assertRegex(wav.name, r"^\d{4}-\d\d-\d\d_\d{4}_monitor_97\.9MHz\.wav$")
        data = read_wav(wav)[0]
        self.assertGreater(len(data) / 48_000, 0.8)
        self.assertGreater(np.abs(data).max(), 4000)
        self.assertIn(wav.name, mon.status_label.text())

    def test_monitor_recording_stops_when_leaving_the_monitor(self):
        self.live_tab("97.9")
        self.win.monitor_action.trigger()
        mon = self.win.monitor
        self.assertTrue(self.wait_for(lambda: mon.engine.worker is not None))
        mon.record_button.click()
        self.pump(0.6)
        mon.back_button.click()
        self.assertFalse(mon.engine.is_recording())
        self.assertEqual(mon.record_button.text(), "\u25cf Record")
        self.assertEqual(len(self.files("*.wav")), 1)

    def test_monitor_sim_has_nothing_to_record(self):
        engine = self.win.monitor.engine
        engine.start("sim")
        self.assertIn("Simulated", engine.start_recording())
        self.assertFalse(engine.is_recording())
        engine.stop()
        self.assertEqual(self.files("*"), [])


if __name__ == "__main__":
    unittest.main()
