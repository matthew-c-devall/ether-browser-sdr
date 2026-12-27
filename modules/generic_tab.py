"""Fallback tab for valid rf.<mode>.<freq> addresses without a dedicated module yet."""

from __future__ import annotations

from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget

from modules.base import RadioTabWidget
from rf_router import RfTarget, format_rf_address


class GenericRadioTab(RadioTabWidget):
    """Shows the parsed details of an rf. target whose module isn't built yet."""

    def __init__(self, target: RfTarget, parent: QWidget | None = None) -> None:
        super().__init__(target, parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        self.title = QLabel()
        self.title.setStyleSheet("font-size: 32px; font-weight: 600;")
        root.addWidget(self.title)

        self.note = QLabel(
            "This mode is recognized, but its dedicated radio module "
            "hasn't been built yet."
        )
        self.note.setStyleSheet("color: #8a8f98;")
        self.note.setWordWrap(True)
        root.addWidget(self.note)

        form = QFormLayout()
        self.address_value = QLabel()
        self.mode_value = QLabel()
        self.hz_value = QLabel()
        self.khz_value = QLabel()
        self.mhz_value = QLabel()
        self.params_value = QLabel()
        self.params_value.setWordWrap(True)
        form.addRow("Address:", self.address_value)
        form.addRow("Mode:", self.mode_value)
        form.addRow("Frequency (Hz):", self.hz_value)
        form.addRow("Frequency (kHz):", self.khz_value)
        form.addRow("Frequency (MHz):", self.mhz_value)
        form.addRow("Parameters:", self.params_value)
        root.addLayout(form)
        root.addStretch(1)

        self._refresh()

    def _refresh(self) -> None:
        t = self.target
        self.title.setText(f"{t.label}")
        self.address_value.setText(format_rf_address(t))
        self.mode_value.setText(t.mode)
        self.hz_value.setText(f"{t.freq_hz:,} Hz")
        self.khz_value.setText(f"{t.freq_hz / 1_000:,.3f} kHz")
        self.mhz_value.setText(f"{t.freq_hz / 1_000_000:,.6f} MHz")
        if t.params:
            self.params_value.setText(
                ", ".join(f"{k} = {v}" for k, v in t.params.items())
            )
        else:
            self.params_value.setText("(none)")

    def tune(self, target: RfTarget) -> None:
        super().tune(target)
        self._refresh()
