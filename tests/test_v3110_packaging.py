"""v3.11.0: the Windows build and installer include the FT8 decoder library."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Ft8PackagingTests(unittest.TestCase):
    def test_decoder_library_is_in_the_repo(self):
        self.assertTrue((ROOT / "modules" / "ft8" / "ebft8.dll").is_file())
        self.assertTrue((ROOT / "third_party" / "ft8_lib" / "LICENSE").is_file())

    def test_pyinstaller_spec_bundles_ft8_decoder(self):
        spec = (ROOT / "ether_browser.spec").read_text(encoding="utf-8")
        self.assertIn('("modules/ft8/ebft8.dll", "modules/ft8")', spec)
        self.assertIn('("third_party/ft8_lib/LICENSE", "third_party/ft8_lib")', spec)

    def test_installer_installs_ft8_decoder_where_the_app_loads_it(self):
        iss = (ROOT / "installer" / "ether-browser.iss").read_text(encoding="utf-8")
        self.assertIn(
            'Source: "..\\dist\\EtherBrowser\\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion',
            iss,
        )
        spec = (ROOT / "ether_browser.spec").read_text(encoding="utf-8")
        self.assertIn('("modules/ft8/ebft8.dll", "modules/ft8")', spec)
        self.assertIn('("third_party/ft8_lib/LICENSE", "third_party/ft8_lib")', spec)

    def test_frozen_loader_looks_in_meipass_modules_ft8(self):
        src = (ROOT / "modules" / "ft8_decode.py").read_text(encoding="utf-8")
        self.assertIn('Path(base) / "modules" / "ft8"', src)
