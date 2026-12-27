"""v3.8.2: AM Record (audio WAV + raw IQ .cu8 + JSON sidecar) and recording finalization."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from rf_router import parse_address
from modules import rtlsdr_source
from modules.rtlsdr_source import RtlSdrLibrary
from tests.fakes import FakeCDLL


class _Env(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.rec_dir = base / "recordings"
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
            "RADIO_BROWSER_SCANS": str(base / "scans"),
            "RADIO_BROWSER_LOCATION": str(base / "loc.json"),
            "RADIO_BROWSER_RECORDINGS": str(self.rec_dir),
            "RADIO_BROWSER_SOURCE": "sim",
        })
        self.env.start()
        self.tabs = []

    def tearDown(self):
        for tab in self.tabs:
            try:
                tab.stop()
                tab.deleteLater()
            except Exception:
                pass
        self.app.processEvents()
        self.env.stop()
        self.tmp.cleanup()

    def make_tab(self, addr="rf.am.1090"):
        from modules.am_tab import AmRadioTab
        tab = AmRadioTab(parse_address(addr), auto_start=True)
        self.tabs.append(tab)
        return tab

    def pump(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.app.processEvents()
            time.sleep(0.02)

    def files(self, ext):
        return sorted(self.rec_dir.glob(f"*.{ext}")) if self.rec_dir.exists() else []


def check_wav(tc, path):
    with wave.open(str(path), "rb") as w:
        tc.assertEqual(w.getframerate(), 48_000)
        tc.assertEqual(w.getnchannels(), 2)
        tc.assertEqual(w.getsampwidth(), 2)
        tc.assertGreater(w.getnframes(), 48_000 * 0.3)


class AmRecordUiTests(_Env):
    def test_record_button_present(self):
        tab = self.make_tab()
        self.assertEqual(tab.record_button.text(), "\u25cf Record")
        self.assertTrue(tab.rec_wav_check.isChecked())
        self.assertFalse(tab.is_recording())

    def test_nothing_ticked_does_not_record(self):
        tab = self.make_tab()
        tab.rec_wav_check.setChecked(False)
        self.assertFalse(tab.start_recording())
        self.assertFalse(tab.is_recording())


class AmSimRecordTests(_Env):
    def test_sim_wav_and_iq_record_and_stop(self):
        from modules.am_tab import SimAmWorker
        tab = self.make_tab()
        self.pump(0.3)
        self.assertIsInstance(tab._worker, SimAmWorker)
        tab.select_audio_preset("AM Night DX")
        self.assertTrue(tab.start_recording(audio=True, iq=True))
        self.assertTrue(tab.is_recording())
        self.assertEqual(tab.record_button.text(), "\u25a0 Stop rec")
        self.assertFalse(tab.rec_iq_check.isEnabled())
        self.pump(1.5)
        tab._update_rec_ui()
        self.assertIn("REC", tab.rec_info.text())
        summary = tab.stop_recording("stopped")
        self.assertIn("Saved", summary)
        self.assertFalse(tab.is_recording())
        self.assertEqual(tab.record_button.text(), "\u25cf Record")
        self.assertIsNone(tab._worker.iq_tap)

        wavs, iqs, metas = self.files("wav"), self.files("cu8"), self.files("json")
        self.assertEqual((len(wavs), len(iqs), len(metas)), (1, 1, 1))
        self.assertIn("_am_1090kHz", wavs[0].name)
        check_wav(self, wavs[0])
        meta = json.loads(metas[0].read_text())
        self.assertTrue(meta["complete"])
        self.assertEqual(meta["mode"], "am")
        self.assertEqual(meta["tuned_hz"], 1_090_000)
        self.assertEqual(meta["station_freq_hz"], 1_090_000)
        self.assertEqual(meta["center_freq_hz"], 1_190_000)
        self.assertEqual(meta["sample_rate_hz"], 1_920_000)
        self.assertEqual(meta["preset"], "AM Night DX")
        self.assertEqual(meta["demod"], tab.settings["demod"])
        self.assertEqual(meta["bandwidth_khz"], int(tab.settings["bandwidth_khz"]))
        self.assertEqual(meta["noise_blanker"], tab.settings["nb"])
        self.assertEqual(meta["auto_notch"], bool(tab.settings["notch"]))
        self.assertEqual(meta["agc"], tab.settings["agc"])
        self.assertEqual(meta["app_version"], __import__("version").__version__)
        self.assertGreater(iqs[0].stat().st_size, 1_920_000)   # > 0.5 s of IQ
        self.assertEqual(iqs[0].stat().st_size, meta["bytes"])
        self.assertEqual(meta["dropped_chunks"], 0)

    def test_stop_stream_finalizes(self):
        tab = self.make_tab()
        self.pump(0.2)
        self.assertTrue(tab.start_recording(audio=True, iq=True))
        self.pump(0.8)
        tab.stop_stream()
        self.assertFalse(tab.is_recording())
        check_wav(self, self.files("wav")[0])
        self.assertTrue(json.loads(self.files("json")[0].read_text())["complete"])

    def test_handoff_finalizes(self):
        tab = self.make_tab()
        self.pump(0.2)
        self.assertTrue(tab.start_recording(audio=True, iq=True))
        self.pump(0.8)
        self.assertTrue(tab.suspend_for_handoff())
        self.assertFalse(tab.is_recording())
        self.assertIn("Saved", tab.rec_info.text())
        check_wav(self, self.files("wav")[0])
        self.assertTrue(json.loads(self.files("json")[0].read_text())["complete"])
        self.assertFalse(tab.start_recording(audio=True, iq=False))   # paused tab refuses

    def test_tab_close_finalizes(self):
        tab = self.make_tab()
        self.pump(0.2)
        self.assertTrue(tab.start_recording(audio=True, iq=True))
        self.pump(0.8)
        tab.stop()                                   # browser close / tab close path
        self.assertFalse(tab.is_recording())
        check_wav(self, self.files("wav")[0])
        self.assertTrue(json.loads(self.files("json")[0].read_text())["complete"])

    def test_retune_finalizes(self):
        tab = self.make_tab()
        self.pump(0.2)
        self.assertTrue(tab.start_recording(audio=True, iq=False))
        self.pump(0.6)
        tab.tune_khz(1120)
        self.assertFalse(tab.is_recording())
        check_wav(self, self.files("wav")[0])

    def test_record_refused_when_stopped(self):
        tab = self.make_tab()
        tab.stop_stream()
        self.assertFalse(tab.start_recording(audio=True, iq=True))
        self.assertFalse(tab.is_recording())


class AmLiveRecordTests(_Env):
    def test_live_worker_records_iq_and_keeps_display_flowing(self):
        os.environ.pop("RADIO_BROWSER_SOURCE", None)
        base = Path(self.tmp.name)
        dll = base / "rtlsdr.dll"
        dll.write_bytes(b"")
        cdll = FakeCDLL()
        with mock.patch.object(RtlSdrLibrary.load.__func__, "__defaults__",
                               (None, None, lambda *a, **k: dll)), \
                mock.patch.object(rtlsdr_source.ctypes, "CDLL", lambda path: cdll):
            from modules.am_tab import AmRadioTab
            from modules.rtlsdr_worker import RtlSdrWorker
            tab = AmRadioTab(parse_address("rf.am.1090"), auto_start=False)
            self.tabs.append(tab)
            tab._sim = False
            tab.start_stream()
            self.assertIsInstance(tab._worker, RtlSdrWorker)
            frames = []
            tab._worker.block_ready.connect(lambda b: frames.append(b))
            self.assertTrue(tab.start_recording(audio=True, iq=True))
            deadline = time.time() + 8
            while time.time() < deadline and len(frames) <= 12:
                self.app.processEvents()
                time.sleep(0.02)
            self.assertGreater(len(frames), 10)
            tab.stop()
        self.assertFalse(tab.is_recording())
        iqs = self.files("cu8")
        self.assertEqual(len(iqs), 1)
        meta = json.loads(self.files("json")[0].read_text())
        self.assertTrue(meta["complete"])
        self.assertEqual(meta["mode"], "am")
        self.assertEqual(meta["source"], "RTL-SDR")
        self.assertEqual(meta["center_freq_hz"], 1_190_000)
        self.assertEqual(meta["tuned_hz"], 1_090_000)
        self.assertGreater(iqs[0].stat().st_size, 0)
        self.assertEqual(len(self.files("wav")), 1)


if __name__ == "__main__":
    unittest.main()
