"""Small shared widgets (v3.8.6): eliding label, AM RF gain control, ADC clip badge."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QSizePolicy, QSlider,
                               QStyle, QStyleOption, QWidget)

CLIP_WARN, CLIP_BAD = 0.01, 0.05


class ElidedLabel(QLabel):
    """Keeps the full text() but paints it shortened, so it never widens the window."""

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(40)

    def shown_text(self) -> str:
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle,
                                             max(0, self.contentsRect().width()))

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        opt = QStyleOption()
        opt.initFrom(self)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, opt, p, self)
        p.setPen(opt.palette.color(self.foregroundRole()))
        p.drawText(self.contentsRect(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self.shown_text())
        p.end()


class GainControl(QWidget):
    """Auto checkbox + slider over the hardware gain steps + type-in dB box.

    Typed values snap to the nearest real tuner step. chosen(None) means Auto.
    """

    chosen = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.steps: list[float] = [0.0]
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.auto_check = QCheckBox("Auto")
        self.auto_check.setObjectName("amGainAuto")
        self.auto_check.setToolTip("Tuner AGC. It can overload on strong signals: watch the CLIP badge.")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("amGainSlider")
        self.slider.setFixedWidth(120)
        self.spin = QDoubleSpinBox()
        self.spin.setObjectName("amGainSpin")
        self.spin.setDecimals(1)
        self.spin.setSuffix(" dB")
        self.spin.setMinimumWidth(84)
        self.spin.setKeyboardTracking(False)
        self.spin.setToolTip("Type a gain in dB; the nearest hardware step is used")
        for w in (self.auto_check, self.slider, self.spin):
            row.addWidget(w)
        self.auto_check.toggled.connect(self._auto_toggled)
        self.slider.valueChanged.connect(self._slider_moved)
        self.spin.valueChanged.connect(self._typed)
        self.spin.editingFinished.connect(self._typing_done)

    def nearest(self, db: float) -> int:
        return min(range(len(self.steps)), key=lambda i: abs(self.steps[i] - db))

    def set_steps(self, steps) -> None:
        self.steps = sorted(float(g) for g in steps) or [0.0]
        for w in (self.slider, self.spin):
            w.blockSignals(True)
        self.slider.setRange(0, len(self.steps) - 1)
        self.spin.setRange(self.steps[0], self.steps[-1])
        for w in (self.slider, self.spin):
            w.blockSignals(False)

    def show_gain(self, auto: bool, db: float) -> None:
        """Reflect the gain in use without emitting."""
        widgets = (self.auto_check, self.slider, self.spin)
        for w in widgets:
            w.blockSignals(True)
        i = self.nearest(db)
        self.auto_check.setChecked(bool(auto))
        self.slider.setValue(i)
        self.spin.setValue(self.steps[i])
        for w in widgets:
            w.blockSignals(False)

    def _auto_toggled(self, on: bool) -> None:
        self.chosen.emit(None if on else self.steps[self.slider.value()])

    def _slider_moved(self, i: int) -> None:
        self.chosen.emit(self.steps[i])

    def _typed(self, value: float) -> None:
        self.chosen.emit(self.steps[self.nearest(value)])

    def _typing_done(self) -> None:
        if not self.auto_check.isChecked():
            self.show_gain(False, self.spin.value())


class ClipBadge(QLabel):
    """Hidden while clean; amber above 1 % of ADC samples at the rails, red above 5 %."""

    def __init__(self, parent=None) -> None:
        super().__init__("", parent)
        self.setObjectName("amClipBadge")
        self.setFixedWidth(104)          # fixed: appearing must not reflow the row
        self.share = 0.0
        self.level = ""

    def reset(self) -> None:
        self.share = 0.0
        self._show("")

    def feed(self, clip: float) -> None:
        a = 0.6 if clip > self.share else 0.15        # quick to warn, slow to clear
        self.share += a * (float(clip) - self.share)
        level = "bad" if self.share > CLIP_BAD else ("warn" if self.share > CLIP_WARN else "")
        self._show(level)

    def _show(self, level: str) -> None:
        if level != self.level:
            self.level = level
            color = {"bad": "#d32f2f", "warn": "#f0b429"}.get(level)
            self.setStyleSheet(f"background: {color}; color: #111; font-weight: 700; "
                               "border-radius: 4px; padding: 1px 4px;" if color else "")
        if level:
            self.setText(f"{'OVERLOAD' if level == 'bad' else 'CLIP'} {self.share * 100:.0f}%")
            self.setToolTip("The radio is overloading: lower RF Gain or click Optimize Gain.")
        else:
            self.setText("")
            self.setToolTip("")
