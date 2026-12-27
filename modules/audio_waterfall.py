"""Audio spectrum + waterfall, and the RF | Audio side-by-side panel (v3.8.4).

The widget shows the audio after all processing. feed() may be called from the DSP
thread; advance() (GUI thread) adds one row, paced with the RF waterfall.
Click = manual notch, right-click = clear, drag the dashed handle = high-cut.
"""

from __future__ import annotations

import threading

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget

from modules.spectrum import build_colormap

FS = 48_000
N_FFT = 4096
COLUMNS = 512
ROWS = 220
AXIS_HEIGHT = 24
SPECTRUM_FRACTION = 0.35
GRAB_PX = 8
DB_LOW, DB_HIGH = -100.0, -10.0


class AudioWaterfallWidget(QWidget):
    notch_changed = Signal(object)       # Hz (float) or None, from the mouse only
    high_cut_changed = Signal(object)    # Hz (float) or None, from the mouse only
    low_cut_changed = Signal(object)     # Hz (float) or None, from the mouse only (v3.8.6)

    def __init__(self, fmax: float = 5000, high_cut_min: float = 800, parent=None,
                 low_cut_range: tuple | None = None) -> None:
        super().__init__(parent)
        self.fmax = float(fmax)
        self.high_cut_min = float(high_cut_min)
        self.notch_hz: float | None = None
        self.high_cut_hz: float | None = None
        self.low_cut_range = low_cut_range     # (min, max) Hz; None = no low-cut handle
        self.low_cut_hz: float | None = None
        self.message: str | None = None
        self._lock = threading.Lock()
        self._samples = np.zeros(N_FFT, dtype=np.float32)
        self._fresh = False
        self._window = np.hanning(N_FFT)
        self._lut = build_colormap()
        self._buf = np.full((ROWS, COLUMNS), self._lut[20], dtype=np.uint32)
        self.trace = np.full(COLUMNS, DB_LOW, dtype=np.float32)
        self.rows_added = 0
        self._drag = None                  # "cut" | "notch"
        self._hover_x: float | None = None
        self.setMinimumSize(260, 150)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("Audio you are hearing. Click to put a notch on a whistle; right-click "
                        "clears it. Drag the dashed high-cut line to trim hiss (drag to the far "
                        "right to turn it off)."
                        + (" Drag the left dashed line for low-cut (far left = off)."
                           if low_cut_range else ""))

    # -- data --------------------------------------------------------------
    def feed(self, audio) -> None:
        a = np.asarray(audio, dtype=np.float32)
        if a.ndim == 2:
            a = a.mean(axis=1)
        if len(a) == 0:
            return
        a = a[-N_FFT:]
        with self._lock:
            self._samples = np.concatenate((self._samples[len(a):], a))
            self._fresh = True

    def column_of(self, hz: float) -> int:
        return int(min(COLUMNS - 1, max(0, hz / self.fmax * COLUMNS)))

    def spectrum_db(self) -> np.ndarray:
        with self._lock:
            x = self._samples.copy()
        mag = np.abs(np.fft.rfft(x * self._window)) * 4.0 / N_FFT      # 0 dB = full-scale sine
        db = 20 * np.log10(mag + 1e-9)
        bins = int(np.ceil(self.fmax / (FS / N_FFT))) + 1
        freqs = np.arange(bins) * FS / N_FFT
        centers = (np.arange(COLUMNS) + 0.5) * self.fmax / COLUMNS
        out = np.interp(centers, freqs, db[:bins])
        col = np.minimum((freqs / self.fmax * COLUMNS).astype(int), COLUMNS - 1)
        np.maximum.at(out, col, db[:bins])      # keep narrow whistles visible
        return out.astype(np.float32)

    def advance(self) -> None:
        with self._lock:
            fresh, self._fresh = self._fresh, False
        db = self.spectrum_db() if fresh else np.full(COLUMNS, DB_LOW, np.float32)
        self.trace = db if not fresh else (0.5 * self.trace + 0.5 * db).astype(np.float32)
        idx = np.clip((db - DB_LOW) / (DB_HIGH - DB_LOW) * 255, 0, 255).astype(np.uint8)
        self._buf[1:] = self._buf[:-1]
        self._buf[0] = self._lut[idx]
        self.rows_added += 1
        self.update()

    def set_message(self, text: str | None) -> None:
        if text != self.message:
            self.message = text
            self.update()

    # -- settings (no signals) ---------------------------------------------
    def set_notch(self, hz: float | None) -> None:
        self.notch_hz = None if hz is None else float(hz)
        self.update()

    def set_high_cut(self, hz: float | None) -> None:
        self.high_cut_hz = None if hz is None else float(hz)
        self.update()

    def set_low_cut(self, hz: float | None) -> None:
        self.low_cut_hz = None if not hz else float(hz)
        self.update()

    # -- geometry ------------------------------------------------------------
    def x_of(self, hz: float) -> float:
        return hz / self.fmax * self.width()

    def freq_from_x(self, x: float) -> float:
        return min(self.fmax, max(0.0, x / max(1, self.width()) * self.fmax))

    def handle_x(self) -> float:
        if self.high_cut_hz is None:
            return self.width() - 3.0
        return min(self.width() - 3.0, self.x_of(self.high_cut_hz))

    def low_handle_x(self) -> float:
        if self.low_cut_hz is None:
            return 3.0
        return max(3.0, self.x_of(self.low_cut_hz))

    def _user_low_cut(self, x: float) -> None:
        lo, hi = self.low_cut_range
        hz = None
        if x > GRAB_PX:
            hz = float(min(hi, max(lo, round(self.freq_from_x(x) / 10) * 10)))
        if hz != self.low_cut_hz:
            self.set_low_cut(hz)
            self.low_cut_changed.emit(hz)

    def _near_low(self, x: float) -> bool:
        return self.low_cut_range is not None and abs(x - self.low_handle_x()) <= GRAB_PX

    # -- mouse -----------------------------------------------------------------
    def _user_notch(self, x: float) -> None:
        hz = float(max(50, round(self.freq_from_x(x))))
        self.set_notch(hz)
        self.notch_changed.emit(hz)

    def _user_high_cut(self, x: float) -> None:
        hz = None
        if x < self.width() - GRAB_PX:
            hz = float(max(self.high_cut_min, round(self.freq_from_x(x) / 50) * 50))
        if hz != self.high_cut_hz:
            self.set_high_cut(hz)
            self.high_cut_changed.emit(hz)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        near_cut = abs(x - self.handle_x()) <= GRAB_PX
        if event.button() == Qt.MouseButton.RightButton:
            if self._near_low(x) and self.low_cut_hz is not None:
                self.set_low_cut(None)
                self.low_cut_changed.emit(None)
            elif near_cut and self.high_cut_hz is not None:
                self.set_high_cut(None)
                self.high_cut_changed.emit(None)
            elif self.notch_hz is not None:
                self.set_notch(None)
                self.notch_changed.emit(None)
        elif event.button() == Qt.MouseButton.LeftButton:
            if self._near_low(x):
                self._drag = "low"
            elif near_cut:
                self._drag = "cut"
            else:
                self._drag = "notch"
                self._user_notch(x)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        self._hover_x = x
        if self._drag == "cut":
            self._user_high_cut(x)
        elif self._drag == "low":
            self._user_low_cut(x)
        elif self._drag == "notch":
            self._user_notch(x)
        self.setCursor(Qt.CursorShape.SizeHorCursor
                       if self._drag in ("cut", "low") or self._near_low(x)
                       or abs(x - self.handle_x()) <= GRAB_PX
                       else Qt.CursorShape.CrossCursor)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag = None
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_x = None
        self.update()
        super().leaveEvent(event)

    # -- painting ----------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        spec_h = int(max(0, h - AXIS_HEIGHT) * SPECTRUM_FRACTION)
        p.fillRect(self.rect(), QColor("#080b10"))
        image = QImage(self._buf.tobytes(), COLUMNS, ROWS, COLUMNS * 4, QImage.Format.Format_RGB32)
        p.drawImage(QRectF(0, spec_h + AXIS_HEIGHT, w, h - spec_h - AXIS_HEIGHT), image)

        frac = np.clip((self.trace - DB_LOW) / (DB_HIGH - DB_LOW), 0, 1)
        xs = (np.arange(COLUMNS) + 0.5) * w / COLUMNS
        ys = spec_h - 2 - frac * max(1, spec_h - 6)
        path = QPainterPath(QPointF(float(xs[0]), float(ys[0])))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(float(x), float(y))
        p.setPen(QPen(QColor("#8cf0a8"), 1.2))
        p.drawPath(path)

        font = QFont(self.font())
        font.setPointSizeF(8)
        p.setFont(font)
        p.fillRect(QRectF(0, spec_h, w, AXIS_HEIGHT), QColor("#111720"))
        step = 500 if self.fmax <= 5000 else 2000
        for f in range(0, int(self.fmax) + 1, step):
            x = self.x_of(f)
            p.setPen(QPen(QColor("#5b6678"), 1))
            p.drawLine(QPointF(x, spec_h), QPointF(x, spec_h + 5))
            if 14 <= x <= w - 14 and (self.fmax > 5000 or w > 400 or f % 1000 == 0):
                p.setPen(QPen(QColor("#8b94a3")))
                p.drawText(QRectF(x - 24, spec_h + 5, 48, AXIS_HEIGHT - 6),
                           Qt.AlignmentFlag.AlignCenter, f"{f / 1000:g}k")
        p.setPen(QPen(QColor("#8cf0a8")))
        p.drawText(QPointF(6, 14), f"AUDIO 0-{self.fmax / 1000:g} kHz")

        hx = self.handle_x()
        if self.high_cut_hz is not None:
            p.fillRect(QRectF(hx, 0, w - hx, h), QColor(0, 0, 0, 90))
        p.setPen(QPen(QColor("#ffd257") if self.high_cut_hz else QColor("#4fd8d8"), 2,
                      Qt.PenStyle.DashLine))
        p.drawLine(QPointF(hx, 0), QPointF(hx, h))
        label = f"High-cut {self.high_cut_hz:.0f} Hz" if self.high_cut_hz else "High-cut off"
        p.drawText(QRectF(max(0.0, min(hx - 126, w - 130)), 18, 120, 14),
                   Qt.AlignmentFlag.AlignRight, label)

        if self.low_cut_range is not None:
            lx = self.low_handle_x()
            if self.low_cut_hz is not None:
                p.fillRect(QRectF(0, 0, lx, h), QColor(0, 0, 0, 90))
            colour = QColor("#ffd257") if self.low_cut_hz else QColor("#4fd8d8")
            p.setPen(QPen(colour, 2, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(lx, 0), QPointF(lx, h))
            label = f"Low-cut {self.low_cut_hz:.0f} Hz" if self.low_cut_hz else "Low-cut off"
            p.drawText(QRectF(lx + 8, 34, 120, 14), Qt.AlignmentFlag.AlignLeft, label)
            p.fillRect(QRectF(lx - 4, spec_h - 30, 8, 26), colour)         # grab handle
        p.fillRect(QRectF(hx - 4, spec_h - 30, 8, 26),
                   QColor("#ffd257") if self.high_cut_hz else QColor("#4fd8d8"))

        if self.notch_hz is not None and self.notch_hz <= self.fmax:
            x = self.x_of(self.notch_hz)
            p.setPen(QPen(QColor("#ff7043"), 2))
            p.drawLine(QPointF(x, 0), QPointF(x, h))
            p.drawText(QRectF(min(max(2.0, x + 4), w - 90), 34, 88, 14),
                       Qt.AlignmentFlag.AlignLeft, f"Notch {self.notch_hz:.0f} Hz")

        if self._hover_x is not None:
            p.setPen(QPen(QColor(255, 255, 255, 80), 1))
            p.drawLine(QPointF(self._hover_x, 0), QPointF(self._hover_x, h))
            p.setPen(QPen(QColor("#e6e9ef")))
            p.drawText(QPointF(min(self._hover_x + 6, w - 60), spec_h - 6),
                       f"{self.freq_from_x(self._hover_x):.0f} Hz")
        if self.message:
            p.setPen(QPen(QColor("#c9d1dc")))
            p.drawText(self.rect().adjusted(20, 0, -20, 0),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
        p.end()


class WaterfallPanel(QWidget):
    """Zoom bar + splitter holding the RF waterfall and (optionally) the audio waterfall."""

    side_by_side_changed = Signal(bool)

    def __init__(self, rf, audio: AudioWaterfallWidget, parent=None) -> None:
        super().__init__(parent)
        self.rf = rf
        self.audio = audio
        self._rf_min_width = rf.minimumWidth()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        bar = QHBoxLayout()
        bar.setSpacing(4)
        bar.addWidget(QLabel("RF zoom:"))

        def button(text, tip, slot, width):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setFixedWidth(width)
            b.setStyleSheet("padding: 1px 2px;")
            b.clicked.connect(slot)
            bar.addWidget(b)
            return b

        self.zoom_out_button = button("-", "Zoom out (Ctrl+wheel down)", lambda: rf.zoom_out(), 28)
        self.zoom_label = QLabel("1x")
        self.zoom_label.setFixedWidth(30)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bar.addWidget(self.zoom_label)
        self.zoom_in_button = button("+", "Zoom in (Ctrl+wheel up)", lambda: rf.zoom_in(), 28)
        self.zoom_reset_button = button("Reset", "Back to the full span", lambda: rf.set_zoom(1), 52)
        bar.addStretch(1)
        self.side_button = button("Side-by-side audio", "Show the audio waterfall next to the RF "
                                  "waterfall", lambda: None, 140)
        self.side_button.setCheckable(True)
        self.side_button.toggled.connect(self.set_side_by_side)
        layout.addLayout(bar)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(rf)
        self.splitter.addWidget(audio)
        audio.hide()
        layout.addWidget(self.splitter, stretch=1)
        rf.zoom_changed.connect(lambda z: self.zoom_label.setText(f"{z}x"))

    def is_side_by_side(self) -> bool:
        return self.side_button.isChecked()

    def set_side_by_side(self, on: bool) -> None:
        if self.side_button.isChecked() != bool(on):
            self.side_button.setChecked(bool(on))     # re-enters through toggled
            return
        self.side_button.setText("\u2713 Side-by-side audio" if on else "Side-by-side audio")
        self.rf.setMinimumWidth(280 if on else self._rf_min_width)
        self.audio.setVisible(bool(on))
        if on:
            half = max(280, self.width() // 2)
            self.splitter.setSizes([half, half])
        self.side_by_side_changed.emit(bool(on))
