"""v3.8.2: AM display frames keep flowing (ack_display) and AM hover labels are in kHz."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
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
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
            "RADIO_BROWSER_SCANS": str(base / "scans"),
            "RADIO_BROWSER_LOCATION": str(base / "loc.json"),
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()


class AmAckTests(_Env):
    def test_live_worker_keeps_emitting_frames(self):
        os.environ.pop("RADIO_BROWSER_SOURCE", None)
        base = Path(self.tmp.name)
        dll = base / "rtlsdr.dll"
        dll.write_bytes(b"")
        cdll = FakeCDLL()
        real_load = RtlSdrLibrary.load.__func__
        with mock.patch.object(RtlSdrLibrary.load.__func__, "__defaults__",
                               (None, None, lambda *a, **k: dll)), \
                mock.patch.object(rtlsdr_source.ctypes, "CDLL", lambda path: cdll):
            from modules.am_tab import AmRadioTab
            from modules.rtlsdr_worker import RtlSdrWorker
            tab = AmRadioTab(parse_address("rf.am.1090"), auto_start=False)
            tab._sim = False
            frames = []
            tab.start_stream()
            self.assertIsInstance(tab._worker, RtlSdrWorker)
            tab._worker.block_ready.connect(lambda b: frames.append(b))
            deadline = time.time() + 8
            while time.time() < deadline and len(frames) <= 12:
                self.app.processEvents()
                time.sleep(0.02)
            try:
                self.assertGreater(len(frames), 10)
                self.assertGreaterEqual(tab._worker._acked, len(frames) - 1)
            finally:
                tab.stop()
                tab.deleteLater()

    def test_stale_block_is_acked(self):
        from modules.am_tab import AmRadioTab, SimAmWorker

        class Counting(SimAmWorker):
            acks = 0

            def ack_display(self):
                self.acks += 1

        tab = AmRadioTab(parse_address("rf.am.1090"), auto_start=False)
        w = Counting(1_090_000, generation=tab._generation + 5)
        tab._worker = w
        stale = mock.Mock(generation=tab._generation + 5, spectrum_db=None, snr_db=0.0)
        tab._on_block(stale)
        self.assertEqual(w.acks, 1)
        tab._worker = None
        tab.deleteLater()

    def test_sim_worker_has_ack(self):
        from modules.am_tab import SimAmWorker
        SimAmWorker(1_090_000).ack_display()


class AmHoverTests(_Env):
    def test_am_hover_in_khz(self):
        from modules.waterfall import WaterfallWidget
        wf = WaterfallWidget()
        wf.resize(800, 400)
        wf.am_mode = True
        wf.set_span(0.24)
        wf.set_center(1.090)
        text = wf.hover_text(wf.width() / 2)
        self.assertTrue(text.endswith(" kHz"), text)
        self.assertNotIn("MHz", text)
        self.assertNotIn("88.1", text)
        self.assertAlmostEqual(int(text.split()[0]), 1090, delta=1)
        left = wf.hover_text(wf.width() * 0.33)
        self.assertTrue(left.endswith(" kHz"))
        self.assertGreater(int(left.split()[0]), 1000)
        self.assertLess(int(left.split()[0]), 1090)
        wf.deleteLater()

    def test_fm_hover_unchanged(self):
        from modules.waterfall import WaterfallWidget
        wf = WaterfallWidget()
        wf.resize(800, 400)
        wf.set_center(97.9)
        self.assertTrue(wf.hover_text(wf.width() / 2).endswith("MHz"))
        wf.deleteLater()


if __name__ == "__main__":
    unittest.main()
