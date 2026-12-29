"""Radio tab modules.

Importing this package registers every built-in module with the registry in
modules.base. To add a new module, create its file and import it below.

The pure-Python helpers (fm_utils, presets) stay importable without PySide6,
so their unit tests can run anywhere.
"""

try:
    from modules import fm_tab  # noqa: F401  (registers the FM module)
    from modules import am_tab  # noqa: F401  (registers the AM module, v3.8.0)
    from modules import ssb_tab  # noqa: F401  (registers the shortwave SSB module, v3.10.0)
    from modules import ft8_tab  # noqa: F401  (registers FT8 receive, v3.11.0 test)
    from modules.base import (
        RadioTabWidget,
        create_radio_tab,
        register_module,
        registered_modes,
    )

    __all__ = [
        "RadioTabWidget",
        "create_radio_tab",
        "register_module",
        "registered_modes",
    ]
except ModuleNotFoundError as exc:  # PySide6 not installed: GUI parts unavailable
    if not (exc.name or "").startswith("PySide6"):
        raise
    __all__ = []
