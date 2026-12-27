"""v3.8.1: AM live reception and AM scanning use the real RTL-SDR loader; AM tabs auto-start."""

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
from modules import scanner
from modules.rtlsdr_source import RtlSdrLibrary
from tests.fakes import FakeCDLL


class _HardwareCase(unittest.TestCase):
    """Patches library discovery + ctypes.CDLL so RtlSdrLibrary.load() runs for real."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_LOCATION": str(base / "loc.json"),
            "RADIO_BROWSER_MAP_CACHE": str(base / "map_cache"),
            "RADIO_BROWSER_HISTORY": str(base / "history"),
            "RADIO_BROWSER_SCANS": str(base / "scans"),
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
        })
        self.env.start()
        os.environ.pop("RADIO_BROWSER_SOURCE", None)
        self.cdll = FakeCDLL()
        self.dll = base / "rtlsdr.dll"
        self.dll.write_bytes(b"")
        self.p1 = mock.patch.object(RtlSdrLibrary.load.__func__, "__defaults__",
                                    (None, None, lambda *a, **k: self.dll))
        self.p2 = mock.patch.object(rtlsdr_source.ctypes, "CDLL", lambda path: self.cdll)
        self.p1.start()
        self.p2.start()
        self.loads = 0
        real_load = RtlSdrLibrary.load.__func__

        def counting_load(cls, *a, **k):
            self.loads += 1
            return real_load(cls, *a, **k)

        self.p3 = mock.patch.object(RtlSdrLibrary, "load", classmethod(counting_load))
        self.p3.start()

    def tearDown(self):
        for p in (self.p3, self.p2, self.p1):
            p.stop()
        self.env.stop()
        self.tmp.cleanup()

    def freqs(self):
        return [c[1] for c in self.cdll.calls if c and c[0] == "freq"]


class AmLiveHardwareTests(_HardwareCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_am_live_uses_loader_and_if_offset(self):
        from modules.am_tab import AmRadioTab
        from modules.rtlsdr_worker import RtlSdrWorker
        tab = AmRadioTab(parse_address("rf.am.1090"), auto_start=False)
        tab._sim = False
        self.assertEqual(getattr(tab.live_library_factory, "__func__", None), RtlSdrLibrary.load.__func__)
        self.assertTrue(tab.detect()[0])
        tab.start_stream()
        deadline = time.time() + 6
        while time.time() < deadline and 1_190_000 not in self.freqs():
            self.app.processEvents()
            time.sleep(0.05)
        try:
            self.assertIsInstance(tab._worker, RtlSdrWorker)
            self.assertGreater(self.loads, 0)
            # 1090 kHz + 100 kHz IF offset, tuned through rtlsdr_set_center_freq
            self.assertIn(1_190_000, self.freqs())
            self.assertIn(("rate", 1_920_000), self.cdll.calls)
            self.assertNotIn("missing 1 required positional argument", tab.status_label.text())
            tab.tune_khz(780)
            deadline = time.time() + 4
            while time.time() < deadline and 880_000 not in self.freqs():
                self.app.processEvents()
                time.sleep(0.05)
            self.assertIn(880_000, self.freqs())
        finally:
            tab.stop()
            tab.deleteLater()

    def test_am_tab_auto_starts(self):
        from modules.am_tab import AmRadioTab
        tab = AmRadioTab(parse_address("rf.am.1090"))
        try:
            self.assertTrue(tab.is_running())
            self.assertIsNotNone(tab._worker)
        finally:
            tab.stop()
            tab.deleteLater()


class AmScanHardwareTests(_HardwareCase):
    def test_am_scan_live_source_uses_loader(self):
        src = scanner.RtlScanSource()
        self.assertEqual(src.library_factory, RtlSdrLibrary.load)
        src.open()
        try:
            self.assertGreater(self.loads, 0)
            band = scanner.make_band("AM")
            res = scanner.quick_scan(src, band)
            self.assertEqual(res["band"].name, "am")
            tuned = self.freqs()
            self.assertTrue(tuned)
            # AM scan hops sit inside the HF range the V4 upconverter covers
            self.assertTrue(all(400_000 <= f <= 1_900_000 for f in tuned), tuned)
        finally:
            src.close()


class BrowserAutoStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_opening_am_address_auto_starts(self):
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name)
        with mock.patch.dict(os.environ, {
            "RADIO_BROWSER_SOURCE": "sim",
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
            "RADIO_BROWSER_SCANS": str(base / "scans"),
            "RADIO_BROWSER_LOCATION": str(base / "loc.json"),
        }):
            from browser import RadioBrowserWindow
            w = RadioBrowserWindow()
            try:
                tab = w.current_tab()
                w.navigate_tab(tab, "rf.am.1090")
                self.app.processEvents()
                self.assertEqual(tab.radio.mode, "am")
                self.assertTrue(tab.radio.is_running())
                self.assertIsNotNone(tab.radio._worker)
            finally:
                w.close()
                w.deleteLater()
        tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
