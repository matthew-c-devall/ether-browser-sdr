"""RF spectrum bar for the monitor view (display only - it never tunes or changes audio).

Scale: logarithmic from 0.5 MHz to 1.8 GHz. A linear scale would squeeze everything
below ~50 MHz (AM broadcast, HF ham bands) into the first 3 % of the bar, so the full
zoom-out uses log10; when zoomed in the log scale is locally almost linear anyway.

View coordinates are in "decades": u = log10(f_hz). The visible window is
[u0, u0 + span]; zoom changes the span around the cursor, pan moves u0.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QScrollBar, QSizePolicy, QVBoxLayout, QWidget,
)

F_MIN_HZ = 500_000
F_MAX_HZ = 1_800_000_000
MIN_SPAN_HZ = 100_000
SCROLL_UNITS = 10_000

# (low MHz, high MHz, label, kind)  kind: "ham" or "other"
BANDS = (
    (0.53, 1.70, "AM broadcast", "other"),
    (1.80, 2.00, "160m", "ham"),
    (3.50, 4.00, "80m", "ham"),
    (5.33, 5.41, "60m", "ham"),
    (7.00, 7.30, "40m", "ham"),
    (10.10, 10.15, "30m", "ham"),
    (14.00, 14.35, "20m", "ham"),
    (18.068, 18.168, "17m", "ham"),
    (21.00, 21.45, "15m", "ham"),
    (24.89, 24.99, "12m", "ham"),
    (26.965, 27.405, "CB", "other"),
    (28.00, 29.70, "10m", "ham"),
    (50.00, 54.00, "6m", "ham"),
    (88.0, 108.0, "FM broadcast", "other"),
    (108.0, 137.0, "Airband", "other"),
    (144.0, 148.0, "2m", "ham"),
    (162.40, 162.55, "NOAA WX", "other"),
    (222.0, 225.0, "1.25m", "ham"),
    (420.0, 450.0, "70cm", "ham"),
    (902.0, 928.0, "33cm", "ham"),
    (1240.0, 1300.0, "23cm", "ham"),
)

BAND_COLORS = {"ham": QColor(70, 130, 200, 70), "other": QColor(200, 150, 60, 60)}


def u_of(freq_hz: float) -> float:
    return math.log10(max(float(freq_hz), 1.0))


def f_of(u: float) -> float:
    return 10.0 ** u


U_MIN = u_of(F_MIN_HZ)
U_MAX = u_of(F_MAX_HZ)


def fmt_hz(hz: float) -> str:
    if hz >= 1e9:
        return f"{hz / 1e9:.3f} GHz"
    if hz >= 1e6:
        return f"{hz / 1e6:.3f}".rstrip("0").rstrip(".") + " MHz"
    return f"{hz / 1e3:.1f} kHz"


class SpectrumBar(QWidget):
    """The painted strip."""

    marker_clicked = Signal(object)

    LEFT = 6
    RIGHT = 6

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(118)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.u0 = U_MIN
        self.span = U_MAX - U_MIN
        self.markers: dict = {}       # key -> {"freq", "label", "in_range", "playing", "active"}
        self.window: tuple[int, int] | None = None
        self.selected = None
        self.view_changed = None      # callback set by the container
        self._drag_x: float | None = None
        self._drag_u0 = 0.0
        self._hits: list[tuple[QRectF, object]] = []

    # -- mapping ---------------------------------------------------------------
    def plot_width(self) -> float:
        return max(1.0, self.width() - self.LEFT - self.RIGHT)

    def x_of(self, freq_hz: float) -> float:
        return self.LEFT + (u_of(freq_hz) - self.u0) / self.span * self.plot_width()

    def freq_at(self, x: float) -> float:
        return f_of(self.u0 + (x - self.LEFT) / self.plot_width() * self.span)

    def visible(self) -> tuple[float, float]:
        return f_of(self.u0), f_of(self.u0 + self.span)

    def min_span(self, u0: float | None = None) -> float:
        """Smallest span in decades: about MIN_SPAN_HZ wide wherever the view is."""
        u0 = self.u0 if u0 is None else u0
        return u_of(f_of(u0) + MIN_SPAN_HZ) - u0

    # -- view control ------------------------------------------------------------
    def _clamp(self) -> None:
        self.span = min(max(self.span, self.min_span()), U_MAX - U_MIN)
        self.u0 = min(max(self.u0, U_MIN), U_MAX - self.span)

    def _changed(self) -> None:
        self.update()
        if self.view_changed is not None:
            self.view_changed()

    def zoom(self, factor: float, x: float | None = None) -> None:
        """factor > 1 zooms in. The frequency under x stays under x."""
        if x is None:
            x = self.LEFT + self.plot_width() / 2
        frac = min(max((x - self.LEFT) / self.plot_width(), 0.0), 1.0)
        anchor = self.u0 + frac * self.span
        span = self.span / float(factor)
        span = min(span, U_MAX - U_MIN)
        u0 = anchor - frac * span
        span = max(span, self.min_span(max(u0, U_MIN)))
        self.span = span
        self.u0 = anchor - frac * span
        self._clamp()
        self._changed()

    def pan_fraction(self, frac: float) -> None:
        self.u0 += frac * self.span
        self._clamp()
        self._changed()

    def pan_to_fraction(self, t: float) -> None:
        """t in 0..1: position of the left edge within the scrollable range."""
        room = (U_MAX - U_MIN) - self.span
        self.u0 = U_MIN + min(max(t, 0.0), 1.0) * room
        self._clamp()
        self.update()
        if self.view_changed is not None:
            self.view_changed()

    def reset_view(self) -> None:
        self.u0, self.span = U_MIN, U_MAX - U_MIN
        self._changed()

    def show_window(self) -> None:
        """Zoom to the capture window (with margin)."""
        if self.window is None:
            return
        lo, hi = self.window
        margin = (hi - lo) * 0.5
        a, b = u_of(max(F_MIN_HZ, lo - margin)), u_of(min(F_MAX_HZ, hi + margin))
        self.span = b - a
        self.u0 = a
        self._clamp()
        self._changed()

    # -- data --------------------------------------------------------------------
    def set_markers(self, markers: dict) -> None:
        if markers != self.markers:
            self.markers = dict(markers)
            self.update()

    def set_window(self, window) -> None:
        window = None if window is None else (int(window[0]), int(window[1]))
        if window != self.window:
            self.window = window
            self.update()

    def set_selected(self, key) -> None:
        if key != self.selected:
            self.selected = key
            self.update()

    # -- events ------------------------------------------------------------------
    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.angleDelta().x()
        if not delta:
            event.ignore()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(1.25 ** (delta / 120.0), event.position().x())
        else:
            # plain wheel pans; a vertical wheel scrolls right when rolled down
            horiz = event.angleDelta().x()
            step = (-horiz if horiz else delta) / 120.0
            self.pan_fraction(-step * 0.15 if not horiz else step * 0.15)
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        for rect, key in reversed(self._hits):
            if rect.contains(pos):
                self.marker_clicked.emit(key)
                return
        best, best_d = None, 7.0
        for key, m in self.markers.items():
            d = abs(self.x_of(m["freq"]) - pos.x())
            if d < best_d:
                best, best_d = key, d
        if best is not None:
            self.marker_clicked.emit(best)
            return
        self._drag_x = pos.x()
        self._drag_u0 = self.u0
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_x is None:
            return
        dx = event.position().x() - self._drag_x
        self.u0 = self._drag_u0 - dx / self.plot_width() * self.span
        self._clamp()
        self._changed()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_x = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.reset_view()

    # -- painting ----------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#11161e"))
        band_top, band_h = 44, 30
        axis_y = band_top + band_h + 6
        f_lo, f_hi = self.visible()

        # bands
        small = QFont(self.font())
        small.setPointSizeF(7.5)
        p.setFont(small)
        for lo, hi, label, kind in BANDS:
            if hi * 1e6 < f_lo or lo * 1e6 > f_hi:
                continue
            x1 = max(self.LEFT, self.x_of(lo * 1e6))
            x2 = min(w - self.RIGHT, self.x_of(hi * 1e6))
            rect = QRectF(x1, band_top, max(1.5, x2 - x1), band_h)
            p.fillRect(rect, BAND_COLORS[kind])
            if rect.width() >= p.fontMetrics().horizontalAdvance(label) + 4:
                p.setPen(QColor("#d6dbe3"))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)

        # capture window shading
        if self.window is not None:
            lo, hi = self.window
            x1, x2 = self.x_of(lo), self.x_of(hi)
            if x2 >= self.LEFT and x1 <= w - self.RIGHT:
                rect = QRectF(x1, 6, max(2.0, x2 - x1), axis_y - 6)
                p.fillRect(rect, QColor(64, 220, 160, 45))
                p.setPen(QPen(QColor(64, 220, 160, 170), 1.0))
                p.drawRect(rect)

        # axis ticks: 1-2-5 per decade, thinned when crowded
        p.setPen(QPen(QColor("#3a4454"), 1.0))
        p.drawLine(QPointF(self.LEFT, axis_y), QPointF(w - self.RIGHT, axis_y))
        ticks = []
        for dec in range(int(math.floor(U_MIN)), int(math.ceil(U_MAX)) + 1):
            for m in (1, 2, 3, 5, 7):
                f = m * 10.0 ** dec
                if F_MIN_HZ <= f <= F_MAX_HZ:
                    ticks.append(f)
        last_label_x = -1e9
        p.setFont(small)
        for f in ticks:
            x = self.x_of(f)
            if x < self.LEFT - 1 or x > w - self.RIGHT + 1:
                continue
            p.setPen(QPen(QColor("#55606f"), 1.0))
            p.drawLine(QPointF(x, axis_y), QPointF(x, axis_y + 5))
            text = fmt_hz(f)
            tw = p.fontMetrics().horizontalAdvance(text)
            if x - tw / 2 > last_label_x + 8:
                p.setPen(QColor("#8b94a3"))
                p.drawText(QRectF(x - 40, axis_y + 6, 80, 14), Qt.AlignmentFlag.AlignCenter, text)
                last_label_x = x + tw / 2

        # markers
        self._hits = []
        label_font = QFont(self.font())
        label_font.setPointSizeF(8)
        p.setFont(label_font)
        rows_right = [-1e9, -1e9]
        for key, m in sorted(self.markers.items(), key=lambda kv: kv[1]["freq"]):
            x = self.x_of(m["freq"])
            if x < self.LEFT - 2 or x > w - self.RIGHT + 2:
                continue
            in_range = m.get("in_range", True)
            color = QColor("#40dca0") if m.get("playing") else (
                QColor("#2fb7ff") if in_range else QColor("#6b7482"))
            if m.get("active") and in_range:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(64, 220, 160, 70))
                p.drawEllipse(QPointF(x, band_top + band_h / 2), 9, 9)
            p.setPen(QPen(color, 2.0))
            p.drawLine(QPointF(x, 16), QPointF(x, axis_y))
            text = m.get("label") or fmt_hz(m["freq"])
            tw = p.fontMetrics().horizontalAdvance(text) + 8
            row = 0 if x - tw / 2 > rows_right[0] + 2 else 1
            rows_right[row] = x + tw / 2
            rect = QRectF(x - tw / 2, 2 + row * 15, tw, 14)
            selected = key == self.selected
            p.setPen(QPen(QColor("#ffffff") if selected else color, 1.0))
            p.setBrush(QColor("#243042") if not selected else QColor("#2c6f9c"))
            p.drawRoundedRect(rect, 3, 3)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
            self._hits.append((rect.adjusted(-2, -2, 2, 2), key))
        p.end()


class SpectrumBarPanel(QWidget):
    """Spectrum bar with zoom buttons and a horizontal scrollbar."""

    marker_clicked = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.bar = SpectrumBar(self)
        self.bar.marker_clicked.connect(self.marker_clicked)
        self.bar.view_changed = self._sync_scrollbar
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.zoom_out_button = QPushButton("\u2212")
        self.zoom_in_button = QPushButton("+")
        self.full_button = QPushButton("Full range")
        self.window_button = QPushButton("Capture window")
        for b, tip in ((self.zoom_out_button, "Zoom out"), (self.zoom_in_button, "Zoom in"),
                       (self.full_button, "Show 0.5 MHz to 1.8 GHz (or double-click the bar)"),
                       (self.window_button, "Zoom to the dongle's capture window")):
            b.setToolTip(tip)
            b.setFixedHeight(24)
        self.zoom_out_button.setFixedWidth(30)
        self.zoom_in_button.setFixedWidth(30)
        self.zoom_in_button.clicked.connect(lambda: self.bar.zoom(1.5))
        self.zoom_out_button.clicked.connect(lambda: self.bar.zoom(1 / 1.5))
        self.full_button.clicked.connect(self.bar.reset_view)
        self.window_button.clicked.connect(self.bar.show_window)
        title = QLabel("RF spectrum")
        title.setStyleSheet("font-weight: 600; color: #f2f5fa;")
        row.addWidget(title)
        row.addSpacing(8)
        row.addWidget(self.zoom_out_button)
        row.addWidget(self.zoom_in_button)
        row.addWidget(self.full_button)
        row.addWidget(self.window_button)
        self.range_label = QLabel("")
        self.range_label.setStyleSheet("color: #8b94a3;")
        row.addSpacing(8)
        row.addWidget(self.range_label)
        row.addStretch(1)
        hint = QLabel("Ctrl+wheel: zoom \u00b7 wheel / drag: pan \u00b7 click a marker: select its tile")
        hint.setStyleSheet("color: #6b7482;")
        row.addWidget(hint)
        lay.addLayout(row)
        lay.addWidget(self.bar)
        self.scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.scrollbar.setRange(0, SCROLL_UNITS)
        self.scrollbar.valueChanged.connect(self._on_scroll)
        lay.addWidget(self.scrollbar)
        self._syncing = False
        self._sync_scrollbar()

    def _sync_scrollbar(self) -> None:
        bar = self.bar
        full = U_MAX - U_MIN
        room = full - bar.span
        self._syncing = True
        page = max(1, int(round(SCROLL_UNITS * bar.span / full)))
        self.scrollbar.setPageStep(page)
        self.scrollbar.setRange(0, max(0, SCROLL_UNITS - page))
        if room <= 1e-12:
            self.scrollbar.setValue(0)
            self.scrollbar.setEnabled(False)
        else:
            self.scrollbar.setEnabled(True)
            self.scrollbar.setValue(int(round((bar.u0 - U_MIN) / room * (SCROLL_UNITS - page))))
        self._syncing = False
        lo, hi = bar.visible()
        self.range_label.setText(f"{fmt_hz(lo)} \u2013 {fmt_hz(hi)}")

    def _on_scroll(self, value: int) -> None:
        if self._syncing:
            return
        page = self.scrollbar.pageStep()
        room_units = max(1, SCROLL_UNITS - page)
        self.bar.pan_to_fraction(value / room_units)
        lo, hi = self.bar.visible()
        self.range_label.setText(f"{fmt_hz(lo)} \u2013 {fmt_hz(hi)}")
