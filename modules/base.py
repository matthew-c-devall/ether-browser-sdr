"""Base class and registry for radio tab modules.

Every radio module (FM, AM, NOAA, APRS, ...) subclasses RadioTabWidget and
registers itself for one or more modes. The browser only talks to tabs
through this interface, so new modules plug in without changing browser.py.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from rf_router import RfTarget, format_rf_address


class RadioTabWidget(QWidget):
    """Common interface for every native rf. tab."""

    #: Emitted with a canonical rf address when the tab tunes itself
    #: (for example, a quick-tune preset button), so the browser can update
    #: the address bar and tab title.
    tuned = Signal(str)
    #: Emitted when tab_title() changes for another reason (e.g. RDS station name).
    title_changed = Signal()

    def __init__(self, target: RfTarget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.target = target

    @property
    def mode(self) -> str:
        return self.target.mode

    def tune(self, target: RfTarget) -> None:
        """Re-tune this tab to a new target. Subclasses override and refresh UI."""
        self.target = target

    def stop(self) -> None:
        """Release SDR / audio resources. Called when the tab is closed.

        Subclasses that open the RTL-SDR or start audio streams override this.
        """

    def suspend_for_handoff(self, reason: str | None = None) -> bool:
        """Release the shared radio because another tab (or the monitor) takes it."""
        return False

    def resume_from_handoff(self) -> bool:
        """Take the shared radio back. True if anything was resumed."""
        return False

    def pause_for_monitor(self) -> bool:
        """Free shared hardware while the monitor view runs. True if anything paused."""
        return False

    def resume_after_monitor(self) -> None:
        """Undo pause_for_monitor()."""

    def monitor_info(self) -> dict:
        """What a monitor-view tile shows for this tab (frequency, mode, name)."""
        return {"freq_hz": self.target.freq_hz, "mode": self.target.mode,
                "label": self.target.label, "name": ""}

    def tab_title(self) -> str:
        """Short title shown on the tab."""
        return format_rf_address(self.target)

    def address(self) -> str:
        """Canonical address shown in the address bar."""
        return format_rf_address(self.target)


_REGISTRY: dict[str, type[RadioTabWidget]] = {}


def register_module(mode: str, widget_cls: type[RadioTabWidget]) -> None:
    """Register a radio tab class for a mode such as "fm"."""
    _REGISTRY[mode.lower()] = widget_cls


def registered_modes() -> list[str]:
    return sorted(_REGISTRY)


def create_radio_tab(target: RfTarget, parent: QWidget | None = None) -> RadioTabWidget:
    """Create the radio tab for target; falls back to the generic tab."""
    from modules.generic_tab import GenericRadioTab

    cls = _REGISTRY.get(target.mode, GenericRadioTab)
    return cls(target, parent)
