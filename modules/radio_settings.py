"""Radio settings dialog (v3.5): channel filter edges, gain optimizer, ppm correction, bias-tee.

Opened with the "Radio..." button on an FM tab. Everything here talks to the tab, which owns
the dongle (or the simulator / IQ replay).
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from modules.fm_reception import DEFAULT_EDGE_HZ, EDGE_MAX_HZ, EDGE_MIN_HZ, PPM_LIMIT, edges_text

BIAS_WARNING = ("Bias-tee puts 5 V DC on the antenna connector to power an LNA or an active "
                "antenna. Only turn it on with a powered LNA/antenna that expects it: it can "
                "damage passive gear, splitters or anything that shorts DC (many loop and "
                "dipole antennas do). It is always turned off when the radio stops or the app closes.")


class RadioSettingsDialog(QDialog):
    def __init__(self, tab, parent=None) -> None:
        super().__init__(parent or tab)
        self.tab = tab
        self.setWindowTitle("Radio settings")
        self.setMinimumWidth(460)
        root = QVBoxLayout(self)

        # -- channel filter edges ----------------------------------------------------
        box = QGroupBox("Channel filter (IF width)")
        f = QGridLayout(box)
        f.addWidget(QLabel("Below station"), 0, 0)
        f.addWidget(QLabel("Above station"), 0, 1)
        self.edge_lo_spin = self._edge_spin("-")
        self.edge_hi_spin = self._edge_spin("+")
        f.addWidget(self.edge_lo_spin, 1, 0)
        f.addWidget(self.edge_hi_spin, 1, 1)
        self.edge_reset_button = QPushButton(f"Reset ({2 * DEFAULT_EDGE_HZ // 1000} kHz)")
        self.edge_reset_button.clicked.connect(self.tab.reset_edges)
        f.addWidget(self.edge_reset_button, 1, 2)
        self.edge_label = QLabel("")
        self.edge_label.setWordWrap(True)
        f.addWidget(self.edge_label, 2, 0, 1, 3)
        self.auto_width_check = QCheckBox("Auto width (adaptive, like a car radio)")
        self.auto_width_check.setToolTip(
            "Narrows the channel filter when the station is weak or a neighbour/splatter/spur "
            "intrudes, and widens it again when the signal is clean and strong.\n"
            "Changes are gradual, with hysteresis, so the audio doesn't pump. Dragging an edge "
            "on the waterfall, or typing edges here, turns it off. Off by default.")
        self.auto_width_check.setChecked(bool(self.tab.auto_width_on()))
        self.auto_width_check.toggled.connect(self.tab.set_auto_width)
        f.addWidget(self.auto_width_check, 3, 0, 1, 3)
        root.addWidget(box)
        tab.waterfall.edges_changed.connect(lambda *_a: self.sync_edges())

        # -- gain optimizer ------------------------------------------------------
        box = QGroupBox("Gain optimizer")
        g = QVBoxLayout(box)
        g.addWidget(QLabel("Steps through the tuner's gain settings on this station, measures "
                           "SNR and watches the 8-bit samples for overload, then keeps the best "
                           "gain. Takes about 5 seconds; audio keeps playing."))
        row = QHBoxLayout()
        self.optimize_button = QPushButton("Optimize gain")
        self.optimize_button.clicked.connect(self.tab.start_gain_optimizer)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.tab.cancel_gain_optimizer)
        row.addWidget(self.optimize_button)
        row.addWidget(self.cancel_button)
        row.addStretch(1)
        g.addLayout(row)
        self.sweep_bar = QProgressBar()
        self.sweep_bar.setRange(0, 100)
        self.sweep_bar.setValue(0)
        g.addWidget(self.sweep_bar)
        self._gain_note = ""
        self.sweep_label = QLabel("")
        self.sweep_label.setWordWrap(True)
        self.sweep_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        g.addWidget(self.sweep_label)
        root.addWidget(box)

        # -- ppm -----------------------------------------------------------------------
        box = QGroupBox("Frequency correction (ppm)")
        grid = QGridLayout(box)
        grid.addWidget(QLabel("Correction"), 0, 0)
        self.ppm_spin = QSpinBox()
        self.ppm_spin.setRange(-PPM_LIMIT, PPM_LIMIT)
        self.ppm_spin.setSuffix(" ppm")
        self.ppm_spin.setValue(int(self.tab.ppm()))
        self.ppm_spin.valueChanged.connect(self.tab.set_ppm)
        grid.addWidget(self.ppm_spin, 0, 1)
        self.estimate_button = QPushButton("Estimate from this station")
        self.estimate_button.setToolTip("Tune a strong, clear FM station first. Takes about 4 s. "
                                        "Measures how far the station's carrier sits from where "
                                        "the dongle thinks it is.")
        self.estimate_button.clicked.connect(self.tab.start_ppm_estimate)
        grid.addWidget(self.estimate_button, 0, 2)
        self.ppm_label = QLabel("The RTL-SDR Blog V4 has a 1 ppm TCXO, so it usually needs 0 to 2 ppm.")
        self.ppm_label.setWordWrap(True)
        grid.addWidget(self.ppm_label, 1, 0, 1, 3)
        self.ppm_apply = QPushButton("Use estimate")
        self.ppm_apply.setEnabled(False)
        self.ppm_apply.clicked.connect(self._apply_estimate)
        grid.addWidget(self.ppm_apply, 2, 2)
        self._estimate = None
        root.addWidget(box)

        # -- bias tee --------------------------------------------------------------------
        box = QGroupBox("Bias-tee (antenna power)")
        b = QVBoxLayout(box)
        self.bias_check = QCheckBox("Bias-tee on (5 V to the antenna port)")
        self.bias_check.setToolTip(BIAS_WARNING)
        self.bias_check.setChecked(bool(self.tab.bias_tee()))
        self.bias_check.toggled.connect(self.tab.set_bias_tee)
        b.addWidget(self.bias_check)
        self.bias_label = QLabel("")
        self.bias_label.setWordWrap(True)
        b.addWidget(self.bias_label)
        root.addWidget(box)

        close = QPushButton("Close")
        close.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close)
        root.addLayout(row)

        tab.gain_sweep_progress.connect(self.on_sweep_progress)
        tab.gain_sweep_finished.connect(self.on_sweep_finished)
        tab.ppm_estimate_done.connect(self.on_ppm_estimate)
        tab.radio_caps_changed.connect(self.refresh)
        self.refresh()

    def _edge_spin(self, prefix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(EDGE_MIN_HZ / 1000, EDGE_MAX_HZ / 1000)
        spin.setDecimals(1)
        spin.setSingleStep(0.5)
        spin.setPrefix(prefix)
        spin.setSuffix(" kHz")
        spin.setKeyboardTracking(False)
        spin.setToolTip("Filter edge distance from the station. On the waterfall: drag an edge "
                        "to move both, Shift+drag to move just that one.")
        spin.valueChanged.connect(self._on_edge_spin)
        return spin

    def _on_edge_spin(self, _value: float) -> None:
        self.tab.set_edges_hz(self.edge_lo_spin.value() * 1000, self.edge_hi_spin.value() * 1000)

    def sync_auto_width(self) -> None:
        on = bool(self.tab.auto_width_on())
        if self.auto_width_check.isChecked() != on:
            self.auto_width_check.blockSignals(True)
            self.auto_width_check.setChecked(on)
            self.auto_width_check.blockSignals(False)

    def sync_edges(self) -> None:
        self.sync_auto_width()
        lo, hi = self.tab.edges_hz()
        for spin, value in ((self.edge_lo_spin, lo), (self.edge_hi_spin, hi)):
            v = round(value / 1000, 1)
            if abs(spin.value() - v) > 1e-6:
                spin.blockSignals(True)
                spin.setValue(v)
                spin.blockSignals(False)
        text = f"Now {edges_text(lo, hi)}"
        text += " (standard)." if lo == hi == DEFAULT_EDGE_HZ else "."
        if lo + hi < 120_000:
            text += " Below about 120 kHz total, stereo is lost."
        if self.edge_label.text() != text:
            self.edge_label.setText(text)

    # -- updates from the tab --------------------------------------------------------------
    def refresh(self, *_args) -> None:
        self.sync_edges()
        caps = self.tab.radio_caps()
        sweeping = self.tab.is_gain_sweeping()
        gain_note = caps.get("gain_note") or ""
        self.optimize_button.setEnabled(not sweeping and not gain_note)
        if gain_note or self._gain_note:
            self.sweep_label.setText(gain_note)
        self._gain_note = gain_note
        self.cancel_button.setEnabled(sweeping)
        self.bias_check.blockSignals(True)
        self.bias_check.setChecked(bool(self.tab.bias_tee()))
        self.bias_check.blockSignals(False)
        if caps.get("bias_tee"):
            self.bias_check.setEnabled(True)
            note = caps.get("bias_tee_note") or "Supported by this rtlsdr.dll."
            self.bias_label.setText(note + " " + BIAS_WARNING.split(".")[0] + ".")
        else:
            self.bias_check.setEnabled(False)
            self.bias_label.setText(caps.get("bias_tee_note", ""))
        ppm_ok = bool(caps.get("ppm", True)) or not caps.get("ppm_note")
        self.ppm_spin.setEnabled(ppm_ok)
        if not ppm_ok:
            self.ppm_apply.setEnabled(False)
            self.ppm_label.setText(caps.get("ppm_note", "Hardware ppm correction is not supported on this SDR."))
        if self.ppm_spin.value() != int(self.tab.ppm()):
            self.ppm_spin.blockSignals(True)
            self.ppm_spin.setValue(int(self.tab.ppm()))
            self.ppm_spin.blockSignals(False)

    def on_sweep_progress(self, info: dict) -> None:
        self.sweep_bar.setValue(int(100 * info["index"] / max(1, info["total"])))
        self.sweep_label.setText(
            f"{info['gain_db']:.1f} dB: SNR {info['snr_db']:.1f} dB"
            + (", overload!" if info["clip"] > 0.001 else ""))
        self.optimize_button.setEnabled(False)
        self.cancel_button.setEnabled(True)

    def on_sweep_finished(self, info: dict) -> None:
        self.optimize_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.sweep_bar.setValue(0 if info.get("cancelled") else 100)
        lines = [info.get("text", "")]
        pts = info.get("points") or []
        if pts:
            lines.append("  ".join(f"{p.gain_db:.0f}:{p.snr_db:.0f}{'!' if p.overloaded else ''}"
                                   for p in pts) + "   (gain dB : SNR dB, ! = overload)")
        self.sweep_label.setText("\n".join(t for t in lines if t))

    def on_ppm_estimate(self, info: dict) -> None:
        self.ppm_label.setText(info.get("text", ""))
        self._estimate = info.get("ppm")
        self.ppm_apply.setEnabled(self._estimate is not None and info.get("can_apply", False))

    def _apply_estimate(self) -> None:
        if self._estimate is not None:
            self.ppm_spin.setValue(int(self._estimate))
