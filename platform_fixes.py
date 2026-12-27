"""Platform workarounds that must run before PySide6 / QtWebEngine is imported.

No Qt imports here, so this module is safe to import first and easy to test.
"""

from __future__ import annotations

import os
import sys
from collections.abc import MutableMapping

FLAGS_VAR = "QTWEBENGINE_CHROMIUM_FLAGS"
DISABLE_GPU_FLAG = "--disable-gpu"
DISABLE_GPU_COMPOSITING_FLAG = "--disable-gpu-compositing"
WINDOWS_GPU_FLAGS = (DISABLE_GPU_FLAG, DISABLE_GPU_COMPOSITING_FLAG)
OPT_OUT_VAR = "RADIO_BROWSER_ENABLE_GPU"  # set to 1 to skip the workaround


def apply_windows_gpu_workaround(environ: MutableMapping[str, str] | None = None,
                                 platform: str | None = None) -> bool:
    """On Windows, add --disable-gpu and --disable-gpu-compositing to QTWEBENGINE_CHROMIUM_FLAGS.

    Without them the QtWebEngine window stayed invisible on Matthew's Zenbook
    (on Dec 18 both flags together were needed). Existing flags are kept; only the
    missing ones are appended, never duplicated or clobbered.
    Returns True if the variable was changed.
    """
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if not platform.startswith("win"):
        return False
    if environ.get(OPT_OUT_VAR, "").strip() == "1":
        return False
    current = environ.get(FLAGS_VAR, "").strip()
    present = current.split()
    missing = [flag for flag in WINDOWS_GPU_FLAGS if flag not in present]
    if not missing:
        return False
    environ[FLAGS_VAR] = " ".join([current] + missing if current else missing)
    return True


def installed_data_dir(default):
    """Writable data folder for an installed (PyInstaller) build.

    Running from source returns ``default`` unchanged, so data stays in the
    project folder. A frozen build keeps recordings, scans, the station history
    and the map cache in %LOCALAPPDATA%\\Ether Browser (or
    ~/.local/share/Ether Browser outside Windows), because the install folder
    may not be writable and is replaced when the app is upgraded.
    """
    import sys
    from pathlib import Path

    if not getattr(sys, "frozen", False):
        return default
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "Ether Browser"
