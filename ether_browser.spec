# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for Ether Browser (Windows, onedir build).
# Build from the repository root:  pyinstaller --noconfirm --clean ether_browser.spec
# rtlsdr.dll is GPL and is NOT bundled; users copy it next to EtherBrowser.exe themselves.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(SPECPATH).resolve()))
from version import __version__  # noqa: E402

datas = [
    ("modules/map_page.html", "modules"),
    ("modules/assets", "modules/assets"),
    ("README.md", "."),
    ("LICENSE", "."),
    # FT8 decoder (ft8_lib, MIT). The frozen app loads it from sys._MEIPASS/modules/ft8.
    ("modules/ft8/ebft8.dll", "modules/ft8"),
    ("third_party/ft8_lib/LICENSE", "third_party/ft8_lib"),
]

a = Analysis(
    ["main.py"],
    pathex=[str(Path(SPECPATH).resolve())],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest", "tests"],
    noarchive=False,
)

# Never ship the RTL-SDR driver library, even if a copy sits in the build folder.
a.binaries = [b for b in a.binaries if not Path(b[0]).name.lower().startswith(("rtlsdr", "librtlsdr"))]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="EtherBrowser",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="EtherBrowser",
)
