"""v3.9.0: device-list statuses, experimental warning, and consistent version."""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog

from modules import driver_install as di
from modules import sdr_devices as sd
from modules.sdr_setup import SdrSetupDialog
from version import __version__

ROOT = Path(__file__).resolve().parent.parent


class _Settings:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value
        return True


class SetupListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.states = {b.id: (sd.DRIVER_MISSING if b.supported else sd.NOT_SUPPORTED)
                       for b in sd.backends()}
        self.states["rtlsdr"] = sd.READY
        self.d = SdrSetupDialog(settings=_Settings(), probe=self.probe)
        self.addCleanup(self.d.deleteLater)
        self.addCleanup(self.d.close)

    def probe(self):
        return [sd.ProbeResult(b.id, b.name, self.states[b.id], "test",
                               experimental=b.experimental)
                for b in sd.backends()]

    def text(self, bid):
        for i in range(self.d.device_list.count()):
            item = self.d.device_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == bid:
                return item.text()
        raise AssertionError(bid)

    def check_all(self):
        for b in sd.backends():
            text = self.text(b.id)
            self.assertTrue(text.startswith(b.name), text)
            if not b.supported:
                self.assertEqual(text, f"{b.name} (not supported yet)")
                continue
            self.assertTrue(text.endswith("  -  " + sd.STATE_TITLES[self.states[b.id]]), text)
            if b.experimental:
                self.assertIn("(experimental)", text)

    def test_initial_status_and_retry(self):
        self.check_all()
        self.assertEqual(self.text("hackrf"), "HackRF One (experimental)  -  Driver file missing")
        self.d._select_backend_row("hackrf")
        for state in (sd.READY, sd.DRIVER_LOAD_FAILED, sd.NO_DEVICE, sd.OPEN_FAILED,
                      sd.DRIVER_MISSING):
            self.states["hackrf"] = state
            self.d.retry_button.click()
            self.check_all()
            self.assertEqual(self.d._current_backend_id(), "hackrf")

    def test_download_and_manual_install_update_list(self):
        for bid, state in (("rtlsdr", sd.READY), ("airspy", sd.READY)):
            self.states[bid] = sd.DRIVER_MISSING
            self.d.refresh()
            self.d._select_backend_row(bid)
            self.states[bid] = state
            self.d._on_download_done(di.InstallResult(Path("/tmp/test.dll"), "0" * 64, "test"))
            self.check_all()
            self.assertEqual(self.d._current_backend_id(), bid)

        self.d._select_backend_row("hackrf")
        self.states["hackrf"] = sd.NO_DEVICE
        result = di.InstallResult(Path("/tmp/hackrf.dll"), "0" * 64, "test")
        with mock.patch.object(QFileDialog, "getOpenFileName", return_value=("/tmp/hackrf.dll", "")), \
                mock.patch.object(di, "install_existing_dll", return_value=result):
            self.d.choose_existing()
        self.check_all()

    def test_list_wraps_and_gives_every_item_enough_height(self):
        self.d.show()
        self.app.processEvents()
        lst = self.d.device_list
        self.assertTrue(lst.wordWrap())
        self.assertEqual(lst.horizontalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        width = lst.viewport().width()
        fm = lst.fontMetrics()
        bottom = 0
        for i in range(lst.count()):
            item = lst.item(i)
            rect = lst.visualItemRect(item)
            needed = fm.boundingRect(0, 0, width - 8, 1000,
                                     int(Qt.TextFlag.TextWordWrap), item.text()).height()
            self.assertGreaterEqual(rect.height(), needed, item.text())
            self.assertLessEqual(rect.width(), width)
            self.assertGreaterEqual(rect.top(), bottom)
            bottom = rect.bottom() + 1

    def test_warning_names_each_experimental_device(self):
        expected = {
            "airspy": "Airspy R2 / Mini",
            "airspyhf": "Airspy HF+",
            "hackrf": "HackRF One",
            "sdrplay": "SDRplay",
        }
        for bid, name in expected.items():
            self.d._select_backend_row(bid)
            self.assertFalse(self.d.experimental_label.isHidden())
            self.assertEqual(
                self.d.experimental_label.text(),
                f"Experimental: this hasn't been tried with a real {name} yet, "
                "so some things may not work.")
        for bid in ("rtlsdr", "plutosdr"):
            self.d._select_backend_row(bid)
            self.assertTrue(self.d.experimental_label.isHidden())

    def test_versions_match(self):
        self.assertEqual(__version__, "3.11.0")
        iss = (ROOT / "installer" / "ether-browser.iss").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(re.search(r'#define AppVersion "([^"]+)"', iss).group(1), __version__)
        self.assertIn(f"EtherBrowser-Setup-{__version__}.exe", readme)
        self.assertEqual(re.search(r"^## v(\d+\.\d+\.\d+)", readme, re.M).group(1), __version__)
