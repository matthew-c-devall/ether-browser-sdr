"""Spectrum + scrolling waterfall widget and a simulated FM RF source.

Only PySide6 and numpy are used. The widget draws everything with QPainter:
a live spectrum trace on top, a frequency axis, and a scrolling waterfall
below. Clicking anywhere tunes (snapped to 0.1 MHz) via frequency_clicked.
"""

from __future__ import annotations

import os
import time

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QWidget

from modules.fm_utils import fmt_mhz, snap_fm_mhz
from modules.fm_reception import clamp_edge
from modules.wbfm import (
    DEFAULT_BANDWIDTH_HZ,
    STEREO_MIN_BANDWIDTH_HZ,
    clamp_bandwidth,
)

from modules.spectrum import (  # noqa: F401  (re-exported for callers and tests)
    CHANNEL_BW_MHZ,
    DB_MAX,
    DB_MIN,
    DEFAULT_BINS,
    DEFAULT_SIM_STATIONS,
    DEFAULT_SPAN_MHZ,
    NOISE_FLOOR_DB,
    SimStation,
    SimulatedFmSource,
    build_colormap,
    estimate_snr,
    freq_from_x,
)

SPEC_DB_MAX = -20.0  # spectrum trace has extra headroom for the passband label

ACCENT = QColor("#2fb7ff")
MUTED = QColor("#8b94a3")


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------
class WaterfallWidget(QWidget):
    """Spectrum (top ~35%) plus scrolling waterfall (bottom ~65%)."""

    frequency_clicked = Signal(float)
    bandwidth_changed = Signal(int)    # Hz, live while dragging
    bandwidth_committed = Signal(int)  # Hz, once when the drag ends or it is reset
    edges_changed = Signal(int, int)   # (below, above) the station in Hz, live while dragging
    edges_committed = Signal(int, int)
    edges_user_changed = Signal()      # the user dragged an edge or double-clicked to reset

    am_bandwidth_dragged = Signal(float)  # kHz (0.1 kHz steps), AM edge dragged by the mouse
    sideband_requested = Signal(str)    # v3.8.4: "SAM" / "SAM-USB" / "SAM-LSB"
    zoom_changed = Signal(int)

    EDGE_GRAB_PX = 7
    ZOOMS = (1, 2, 4, 8, 16)
    AM_MIN_BANDWIDTH_HZ = 1000      # free-form AM passband, 0.1 kHz steps
    AM_MAX_BANDWIDTH_HZ = 12000

    AXIS_HEIGHT = 24
    SPECTRUM_FRACTION = 0.35

    def __init__(self, parent: QWidget | None = None, bins: int = DEFAULT_BINS,
                 rows: int = 220, span_mhz: float = DEFAULT_SPAN_MHZ) -> None:
        super().__init__(parent)
        self._bins = bins
        self._rows = rows
        self._span = span_mhz
        self._center: float | None = None
        self._lut = build_colormap()
        self._floor_color = self._lut[int(0.12 * 255)]
        self._buf = np.full((rows, bins), self._floor_color, dtype=np.uint32)
        self._rng = np.random.default_rng()
        self._trace: np.ndarray | None = None
        self._hover_x: float | None = None
        self._zoom = 1
        self._ctrl_wheel = 0
        self.demod_mode = "AM"
        self._message: str | None = None
        self.setMinimumSize(420, 300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # clicking gives focus (arrow keys tune)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._lo_hz = self._hi_hz = DEFAULT_BANDWIDTH_HZ // 2
        self._drag_edge = False
        self._drag_single = None          # "lo" / "hi" while Shift-dragging one edge
        self._static = None               # StaticReport overlay (static detection mode)
        self._row_marks = np.zeros(rows, dtype=bool)   # impulse-noise rows
        self._hover_edge = False
        self._prior_center: float | None = None
        self.paint_ms = 0.0
        self.light_gfx = os.environ.get("RADIO_BROWSER_LIGHT_GFX", "") == "1"
        self.setToolTip(
            "Click to tune. Drag a passband edge to change the channel bandwidth "
            "(50-250 kHz; below about 120 kHz stereo is lost). Shift+drag moves one "
            "edge only (asymmetric filter). Double-click inside the passband to reset to the default width.")

    # -- public API ------------------------------------------------------
    @property
    def span_mhz(self) -> float:
        return self._span

    # -- v3.8.4 zoom (X axis only; history rows are kept) ------------------
    @property
    def zoom(self) -> int:
        return self._zoom

    @property
    def view_span_mhz(self) -> float:
        return self._span / self._zoom

    def set_zoom(self, zoom: float) -> int:
        z = min(self.ZOOMS, key=lambda v: abs(v - zoom))
        if z != self._zoom:
            self._zoom = z
            self.update()
            self.zoom_changed.emit(z)
        return z

    def zoom_in(self) -> int:
        return self.set_zoom(self.ZOOMS[min(len(self.ZOOMS) - 1, self.ZOOMS.index(self._zoom) + 1)])

    def zoom_out(self) -> int:
        return self.set_zoom(self.ZOOMS[max(0, self.ZOOMS.index(self._zoom) - 1)])

    def wheelEvent(self, event) -> None:  # noqa: N802
        """Ctrl+wheel zooms. Everything else goes to the tab (tuning)."""
        if not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            event.ignore()
            return
        self._ctrl_wheel += event.angleDelta().y() or event.angleDelta().x()
        while self._ctrl_wheel >= 120:
            self._ctrl_wheel -= 120
            self.zoom_in()
        while self._ctrl_wheel <= -120:
            self._ctrl_wheel += 120
            self.zoom_out()
        event.accept()

    def set_demod_mode(self, mode: str) -> None:
        self.demod_mode = str(mode).upper()
        self.update()

    def _view_columns(self) -> tuple[float, float]:
        """(first column, number of columns) of the buffer currently on screen."""
        count = self._bins / self._zoom
        return (self._bins - count) / 2, count

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def center_mhz(self) -> float | None:
        return self._center

    @property
    def _bw_hz(self) -> int:
        return int(self._lo_hz + self._hi_hz)

    @property
    def bandwidth_hz(self) -> int:
        return self._bw_hz

    @property
    def edges_hz(self) -> tuple[int, int]:
        return int(self._lo_hz), int(self._hi_hz)

    def is_asymmetric(self) -> bool:
        return self._lo_hz != self._hi_hz

    def set_bandwidth_hz(self, hz: float, commit: bool = False) -> int:
        """Set a symmetric passband. FM: 0.1 kHz steps, 50-300 kHz. AM: 0.1 kHz, 1-12 kHz."""
        if getattr(self, "am_mode", False):     # v3.8.5: any width, 0.1 kHz steps
            hz = int(round(max(self.AM_MIN_BANDWIDTH_HZ, min(self.AM_MAX_BANDWIDTH_HZ, hz)) / 100)) * 100
        else:
            hz = clamp_bandwidth(hz)
        changed = hz != self._bw_hz or self.is_asymmetric()
        self._lo_hz = self._hi_hz = hz / 2
        if changed:
            self.update()
            self.bandwidth_changed.emit(hz)
            self.edges_changed.emit(*self.edges_hz)
        if commit:
            self.bandwidth_committed.emit(hz)
            self.edges_committed.emit(*self.edges_hz)
        return hz

    def set_edges_hz(self, lo_hz: float, hi_hz: float, commit: bool = False) -> tuple[int, int]:
        """Set each side of the passband separately (25-125 kHz from the station)."""
        lo, hi = clamp_edge(lo_hz), clamp_edge(hi_hz)
        changed = (lo, hi) != self.edges_hz
        self._lo_hz, self._hi_hz = lo, hi
        if changed:
            self.update()
            self.bandwidth_changed.emit(self._bw_hz)
            self.edges_changed.emit(lo, hi)
        if commit:
            self.bandwidth_committed.emit(self._bw_hz)
            self.edges_committed.emit(lo, hi)
        return lo, hi

    def passband_label(self) -> str:
        if getattr(self, "ssb_mode", False):
            return f"{self._bw_hz / 1000:g} kHz SSB"
        if getattr(self, "am_mode", False):
            return f"{self._bw_hz / 1000:g} kHz AM"
        if self.is_asymmetric():
            text = f"-{self._lo_hz / 1000:g} / +{self._hi_hz / 1000:g} kHz WBFM"
        else:
            text = f"{self._bw_hz / 1000:g} kHz WBFM"
        if self._bw_hz < STEREO_MIN_BANDWIDTH_HZ:
            text += " (mono)"
        return text

    def set_static_report(self, report) -> None:
        """Static detection overlay (None hides it). Drawn in paintEvent only."""
        self._static = report
        if report is None:
            self._row_marks[:] = False
        self.update()

    def _edge_xs(self) -> tuple[float, float] | None:
        if self._center is None:
            return None
        return (self._x_of(self._center - self._lo_hz / 1e6),
                self._x_of(self._center + self._hi_hz / 1e6))

    def _near_edge(self, x: float) -> bool:
        edges = self._edge_xs()
        if edges is None:
            return False
        grab = self.EDGE_GRAB_PX
        if getattr(self, "am_mode", False):     # narrow AM filters: keep the centre clickable
            grab = min(grab, max(3.0, (edges[1] - edges[0]) * 0.3))
        return any(abs(x - e) <= grab for e in edges)

    def _inside_passband(self, x: float) -> bool:
        edges = self._edge_xs()
        return edges is not None and edges[0] < x < edges[1] and not self._near_edge(x)

    def freq_from_x(self, x: float) -> float:
        """Raw (unsnapped) frequency at pixel x."""
        center = self._center if self._center is not None else 0.0
        return freq_from_x(x, self.width(), center, self.view_span_mhz)

    def set_span(self, span_mhz: float) -> None:
        """Change the displayed span (clears history, since bins no longer line up)."""
        if abs(span_mhz - self._span) < 1e-9:
            return
        self._span = float(span_mhz)
        self.clear()

    def set_center(self, mhz: float) -> None:
        """Re-center the display, sliding history so stations stay put."""
        old = self._center
        self._center = float(mhz)
        if old is None or abs(old - mhz) < 1e-9:
            return
        shift = int(round((mhz - old) / self._span * self._bins))
        if shift == 0:
            return
        if abs(shift) >= self._bins:
            self.clear()
            return
        self._buf = np.roll(self._buf, -shift, axis=1)
        columns = slice(-shift, None) if shift > 0 else slice(None, -shift)
        exposed = self._buf[:, columns]
        self._buf[:, columns] = self._lut[
            self._rng.integers(22, 44, size=exposed.shape)]
        if self._trace is not None:
            self._trace = np.roll(self._trace, -shift)
            if shift > 0:
                self._trace[-shift:] = DB_MIN
            else:
                self._trace[:-shift] = DB_MIN
        self.update()

    def push_frame(self, frame_db: np.ndarray, impulse: bool = False) -> None:
        """Add one spectrum frame: updates the trace and scrolls the waterfall."""
        frame = np.asarray(frame_db, dtype=np.float32)
        if frame.shape[0] != self._bins:
            x_old = np.linspace(0, 1, frame.shape[0])
            x_new = np.linspace(0, 1, self._bins)
            frame = np.interp(x_new, x_old, frame).astype(np.float32)
        idx = np.clip((frame - DB_MIN) / (DB_MAX - DB_MIN) * 255, 0, 255).astype(np.uint8)
        self._buf[1:] = self._buf[:-1]
        self._buf[0] = self._lut[idx]
        self._row_marks[1:] = self._row_marks[:-1]
        self._row_marks[0] = bool(impulse)
        if self._trace is None:
            self._trace = frame.copy()
        else:
            self._trace = 0.5 * self._trace + 0.5 * frame
        self.update()

    def clear(self) -> None:
        self._buf[:] = self._floor_color
        self._trace = None
        self.update()

    def set_message(self, text: str | None) -> None:
        """Show a centered overlay message (None hides it)."""
        self._message = text or None
        self.update()

    # -- mouse -----------------------------------------------------------
    # -- v3.8.4 AM sideband controls --------------------------------------
    def sideband_badge_rect(self) -> QRectF | None:
        if not getattr(self, "am_mode", False) or self._center is None:
            return None
        xm = self._x_of(self._center)
        return QRectF(xm - 24, 19, 48, 15)

    def sideband_badge_text(self) -> str:
        if self.demod_mode.endswith("USB"):
            return "USB"
        if self.demod_mode.endswith("LSB"):
            return "LSB"
        return "DSB"

    def _am_sideband_press(self, event) -> bool:
        if not getattr(self, "am_mode", False) or self._center is None:
            return False
        x = event.position().x()
        left = event.button() == Qt.MouseButton.LeftButton
        badge = self.sideband_badge_rect()
        if left and badge.contains(event.position()):
            order = ["SAM", "SAM-USB", "SAM-LSB"]
            now = {"DSB": 0, "USB": 1, "LSB": 2}[self.sideband_badge_text()]
            self.sideband_requested.emit(order[(now + 1) % 3])
            return True
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if event.button() == Qt.MouseButton.RightButton or (left and shift and not self._near_edge(x)):
            mode = "SAM-USB" if self.freq_from_x(x) >= self._center else "SAM-LSB"
            self.sideband_requested.emit("SAM" if mode == self.demod_mode else mode)
            return True
        return False

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._am_sideband_press(event):
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._center is not None:
            x = event.position().x()
            if self._near_edge(x):
                self._drag_edge = True
                self._drag_single = None
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and not getattr(self, "am_mode", False):
                    x0, x1 = self._edge_xs()
                    self._drag_single = "lo" if abs(x - x0) <= abs(x - x1) else "hi"
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            else:
                self._prior_center = self._center  # a double-click undoes this retune
                freq = self.freq_from_x(x) if getattr(self, "am_mode", False) else snap_fm_mhz(self.freq_from_x(x))
                self.frequency_clicked.emit(freq)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._center is not None \
                and not getattr(self, "am_mode", False) \
                and self._inside_passband(event.position().x()):
            if self._prior_center is not None and abs(self._prior_center - self._center) > 1e-9:
                self.frequency_clicked.emit(self._prior_center)
            self.set_bandwidth_hz(DEFAULT_BANDWIDTH_HZ, commit=True)
            self.edges_user_changed.emit()
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        self._hover_x = x
        if self._drag_edge and self._center is not None:
            off_hz = (self.freq_from_x(x) - self._center) * 1e6
            if self._drag_single == "lo":
                self.set_edges_hz(-off_hz, self._hi_hz)
            elif self._drag_single == "hi":
                self.set_edges_hz(self._lo_hz, off_hz)
            else:
                before = self._bw_hz
                self.set_bandwidth_hz(2 * abs(off_hz))
                if getattr(self, "am_mode", False) and self._bw_hz != before:
                    self.am_bandwidth_dragged.emit(round(self._bw_hz / 1000, 1))
        else:
            near = self._near_edge(x)
            badge = self.sideband_badge_rect()
            if badge is not None and badge.contains(event.position()):
                self._hover_edge = False
                self.setCursor(Qt.CursorShape.WhatsThisCursor)
            elif near != self._hover_edge or self.cursor().shape() == Qt.CursorShape.WhatsThisCursor:
                self._hover_edge = near
                self.setCursor(Qt.CursorShape.SizeHorCursor if near
                               else Qt.CursorShape.PointingHandCursor)
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_edge:
            self._drag_edge = False
            self._drag_single = None
            self.bandwidth_committed.emit(self._bw_hz)
            self.edges_committed.emit(*self.edges_hz)
            self.edges_user_changed.emit()
            if not self._near_edge(event.position().x()):
                self._hover_edge = False
                self.setCursor(Qt.CursorShape.PointingHandCursor)
        super().mouseReleaseEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().focusOutEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_x = None
        self.update()
        super().leaveEvent(event)

    # -- painting --------------------------------------------------------
    def _rects(self) -> tuple[QRect, QRect, QRect]:
        w, h = self.width(), self.height()
        plot_h = max(0, h - self.AXIS_HEIGHT)
        spec_h = int(plot_h * self.SPECTRUM_FRACTION)
        spec = QRect(0, 0, w, spec_h)
        axis = QRect(0, spec_h, w, self.AXIS_HEIGHT)
        wf = QRect(0, spec_h + self.AXIS_HEIGHT, w, h - spec_h - self.AXIS_HEIGHT)
        return spec, axis, wf

    def _tick_freqs(self) -> list[float]:
        if self._center is None:
            return []
        span = self.view_span_mhz
        lo = self._center - span / 2
        hi = self._center + span / 2
        if getattr(self, "am_mode", False) or self._zoom > 1:
            step = self._tick_step_mhz()
            return [round(k * step, 6) for k in range(int(np.ceil(lo / step - 1e-6)),
                                                      int(np.floor(hi / step + 1e-6)) + 1)]
        ticks = []
        for k in range(int(lo * 10) - 1, int(hi * 10) + 2):
            if k % 2 == 0:
                f = k / 10
                if lo <= f <= hi:
                    ticks.append(f)
        return ticks

    def _tick_step_mhz(self) -> float:
        most = max(2.0, min(10.0, self.width() / 64))
        for khz in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500):
            if self.view_span_mhz * 1000 / khz <= most:
                return khz / 1000
        return 1.0

    def tick_label(self, f: float) -> str:
        fine = self._zoom > 1 or getattr(self, "am_mode", False)
        step = self._tick_step_mhz() if fine else 0.2
        if getattr(self, "am_mode", False):
            return f"{f * 1000:.1f}" if step < 0.001 else f"{f * 1000:.0f}"
        if step < 0.01:
            return f"{f:.3f}"
        return f"{f:.2f}" if step < 0.1 else f"{f:.1f}"

    def _x_of(self, freq: float) -> float:
        lo = (self._center or 0.0) - self.view_span_mhz / 2
        return (freq - lo) / self.view_span_mhz * self.width()

    def paintEvent(self, event) -> None:  # noqa: N802
        t0 = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, not self.light_gfx)
        spec, axis, wf = self._rects()
        p.fillRect(self.rect(), QColor("#080b10"))
        self._paint_spectrum(p, spec)
        self._paint_waterfall(p, wf)
        self._paint_axis(p, axis)
        if self._static is not None:
            self._paint_static(p, spec, axis, wf)
        self._paint_passband(p, spec, axis, wf)
        self._paint_hover(p, spec)
        self._paint_message(p)
        if self.hasFocus():  # subtle focus hint
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            p.setPen(QPen(QColor(47, 183, 255, 110), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.end()
        ms = (time.perf_counter() - t0) * 1000
        self.paint_ms = ms if self.paint_ms == 0 else 0.8 * self.paint_ms + 0.2 * ms
        if self.paint_ms > 30 and not self.light_gfx:
            self.light_gfx = True  # slow (software) rendering: drop antialiasing and smoothing

    def _paint_spectrum(self, p: QPainter, rect: QRect) -> None:
        p.fillRect(rect, QColor("#0a0e14"))
        small = QFont(self.font())
        small.setPointSizeF(7.5)
        p.setFont(small)
        usable = max(1, rect.height() - 6)

        def y_of(db: float) -> float:
            frac = (min(SPEC_DB_MAX, max(DB_MIN, db)) - DB_MIN) / (SPEC_DB_MAX - DB_MIN)
            return rect.bottom() - 2 - frac * usable

        for db in range(-100, -30, 10):
            y = y_of(db)
            p.setPen(QPen(QColor(255, 255, 255, 20), 1))
            p.drawLine(QPointF(0, y), QPointF(rect.width(), y))
            p.setPen(QPen(MUTED))
            p.drawText(QPointF(6, y - 2), f"{db}")
        for f in self._tick_freqs():
            x = self._x_of(f)
            p.setPen(QPen(QColor(255, 255, 255, 14), 1))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

        if self._trace is None:
            return
        xs, values = self._visible_trace(rect.width())
        frac = (np.clip(values, DB_MIN, SPEC_DB_MAX) - DB_MIN) / (SPEC_DB_MAX - DB_MIN)
        ys = rect.bottom() - 2 - frac * usable
        path = QPainterPath(QPointF(float(xs[0]), float(ys[0])))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(float(x), float(y))
        fill = QPainterPath(path)
        fill.lineTo(float(xs[-1]), rect.bottom())
        fill.lineTo(float(xs[0]), rect.bottom())
        fill.closeSubpath()
        gradient = QLinearGradient(0, rect.top(), 0, rect.bottom())
        gradient.setColorAt(0.0, QColor(47, 183, 255, 120))
        gradient.setColorAt(1.0, QColor(47, 183, 255, 6))
        p.setPen(Qt.PenStyle.NoPen)
        p.fillPath(fill, QBrush(gradient))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#5fd4ff"), 1.3))
        p.drawPath(path)

    def _visible_trace(self, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Pixel x and dB of the trace points on screen (peaks kept when there are many)."""
        first, count = self._view_columns()
        n = len(self._trace)
        i0 = max(0, int(np.floor(first)) - 1)
        i1 = min(n, int(np.ceil(first + count)) + 1)
        xs = (np.arange(i0, i1) + 0.5 - first) * width / count
        values = self._trace[i0:i1]
        group = len(values) // max(1, width)
        if group > 1:
            m = len(values) // group * group
            xs = xs[:m].reshape(-1, group).mean(axis=1)
            values = values[:m].reshape(-1, group).max(axis=1)
        return xs, values

    def _paint_waterfall(self, p: QPainter, rect: QRect) -> None:
        data = self._buf.tobytes()
        image = QImage(data, self._bins, self._rows, self._bins * 4,
                       QImage.Format.Format_RGB32)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self.light_gfx)
        first, count = self._view_columns()
        p.drawImage(QRectF(rect), image, QRectF(first, 0, count, self._rows))

    def _paint_axis(self, p: QPainter, rect: QRect) -> None:
        p.fillRect(rect, QColor("#111720"))
        p.setPen(QPen(QColor("#2a3342"), 1))
        p.drawLine(rect.left(), rect.top(), rect.right(), rect.top())
        p.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())
        font = QFont(self.font())
        font.setPointSizeF(8.5)
        p.setFont(font)
        for f in self._tick_freqs():
            x = self._x_of(f)
            is_center = self._center is not None and abs(f - self._center) < 1e-6
            p.setPen(QPen(ACCENT if is_center else QColor("#5b6678"), 1))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.top() + 5))
            if 22 <= x <= rect.width() - 22:
                p.setPen(QPen(ACCENT if is_center else MUTED))
                box = QRectF(x - 24, rect.top() + 5, 48, rect.height() - 6)
                text = self.tick_label(f)
                p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_passband(self, p: QPainter, spec: QRect, axis: QRect, wf: QRect) -> None:
        if self._center is None:
            return
        x0, x1 = self._edge_xs()
        top, bottom = spec.top(), wf.bottom()
        p.fillRect(QRectF(x0, top, x1 - x0, bottom - top), QColor(47, 183, 255, 32))
        am = getattr(self, "am_mode", False)
        if am and self.demod_mode.endswith("SB"):   # shade the sideband really being heard
            width_hz = self._bw_hz if self.demod_mode in ("USB", "LSB") else self._bw_hz / 2
            sign = 1 if self.demod_mode.endswith("USB") else -1
            xa = self._x_of(self._center)
            xb = self._x_of(self._center + sign * width_hz / 1e6)
            p.fillRect(QRectF(min(xa, xb), top, abs(xb - xa), bottom - top), QColor(120, 230, 160, 48))
        active = self._hover_edge or self._drag_edge
        p.setPen(QPen(QColor(150, 225, 255, 255) if active else QColor(47, 183, 255, 170),
                      2.5 if active else 1))
        p.drawLine(QPointF(x0, top), QPointF(x0, bottom))
        p.drawLine(QPointF(x1, top), QPointF(x1, bottom))
        if active:  # grab handles
            mid = (top + bottom) / 2
            p.setPen(QPen(QColor(230, 245, 255), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for xe in (x0, x1):
                p.drawLine(QPointF(xe, mid - 10), QPointF(xe, mid + 10))
        xc = (x0 + x1) / 2
        dash = QPen(QColor(255, 255, 255, 110), 1, Qt.PenStyle.DashLine)
        p.setPen(dash)
        p.drawLine(QPointF(xc, top), QPointF(xc, bottom))
        font = QFont(self.font())
        font.setPointSizeF(8)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QPen(QColor("#9fe0ff")))
        xm = (x0 + x1) / 2
        label = QRectF(xm - 90, top + 3, 180, 14)
        p.drawText(label, Qt.AlignmentFlag.AlignCenter, self.passband_label())
        badge = self.sideband_badge_rect()
        if badge is not None:
            p.setPen(QPen(QColor(47, 183, 255, 200), 1))
            p.setBrush(QColor(16, 26, 40, 235))
            p.drawRoundedRect(badge, 4, 4)
            p.setPen(QPen(QColor("#e6f6ff")))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, self.sideband_badge_text())
            p.setBrush(Qt.BrushStyle.NoBrush)

    STATIC_COLORS = {
        "neighbor": (255, 82, 82), "splatter": (255, 152, 0), "spur": (224, 64, 251),
        "impulse": (255, 214, 0), "floor": (150, 120, 255),
    }

    def _paint_static(self, p: QPainter, spec: QRect, axis: QRect, wf: QRect) -> None:
        rep = self._static
        if self._center is None:
            return
        top, bottom = spec.top(), wf.bottom()
        for f in rep.flags:
            r, g, b = self.STATIC_COLORS.get(f.kind, (255, 255, 255))
            if f.kind == "impulse":
                continue
            x0 = self._x_of(self._center + f.lo_hz / 1e6)
            x1 = self._x_of(self._center + f.hi_hz / 1e6)
            if f.kind == "spur":
                xc = (x0 + x1) / 2
                p.setPen(QPen(QColor(r, g, b, 220), 2, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(xc, top), QPointF(xc, bottom))
                continue
            alpha = int(30 + 50 * f.severity)
            p.fillRect(QRectF(x0, top, max(2.0, x1 - x0), spec.height()), QColor(r, g, b, alpha))
            p.fillRect(QRectF(x0, wf.top(), max(2.0, x1 - x0), wf.height()),
                       QColor(r, g, b, alpha // 2))
            p.fillRect(QRectF(x0, axis.bottom() - 3, max(2.0, x1 - x0), 3), QColor(r, g, b, 230))
        # the station's own occupied bandwidth: a bracket under the axis
        lo, hi = rep.occupied_hz
        if rep.has_station and hi > 0:
            xa = self._x_of(self._center - lo / 1e6)
            xb = self._x_of(self._center + hi / 1e6)
            p.setPen(QPen(QColor(64, 220, 160, 230), 2))
            y = axis.top() + 2
            p.drawLine(QPointF(xa, y), QPointF(xb, y))
            p.drawLine(QPointF(xa, y), QPointF(xa, y + 5))
            p.drawLine(QPointF(xb, y), QPointF(xb, y + 5))
        # impulse rows: ticks down the right side of the waterfall
        if self._row_marks.any():
            r, g, b = self.STATIC_COLORS["impulse"]
            row_h = wf.height() / self._rows
            for i in np.flatnonzero(self._row_marks):
                p.fillRect(QRectF(wf.right() - 10, wf.top() + i * row_h, 10, max(1.0, row_h)),
                           QColor(r, g, b, 230))
        # legend
        kinds = rep.kinds()
        font = QFont(self.font())
        font.setPointSizeF(7.5)
        p.setFont(font)
        x = spec.right() - 8
        y = spec.top() + 14
        entries = [("Station", (64, 220, 160))] if rep.has_station else []
        entries += [(f.label, self.STATIC_COLORS[f.kind]) for f in
                    [next(fl for fl in rep.flags if fl.kind == k) for k in kinds]]
        for text, (r, g, b) in entries:
            w = p.fontMetrics().horizontalAdvance(text)
            p.fillRect(QRectF(x - w - 14, y - 8, 9, 9), QColor(r, g, b, 230))
            p.setPen(QPen(QColor(230, 236, 245)))
            p.drawText(QPointF(x - w, y), text)
            y += 13

    def hover_text(self, x: float) -> str:
        """Label shown next to the hover cursor."""
        if getattr(self, "am_mode", False):
            # v3.8.2: AM hover in kHz (snap_fm_mhz would clamp to 88.1 MHz)
            khz = self.freq_from_x(x) * 1000
            return f"{khz:.1f} kHz" if self._zoom >= 4 else f"{round(khz)} kHz"
        snapped = snap_fm_mhz(self.freq_from_x(x))
        return f"{fmt_mhz(snapped)} MHz"

    def _paint_hover(self, p: QPainter, spec: QRect) -> None:
        if self._hover_x is None or self._center is None:
            return
        x = self._hover_x
        p.setPen(QPen(QColor(255, 255, 255, 70), 1))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        text = self.hover_text(x)
        font = QFont(self.font())
        font.setPointSizeF(9)
        font.setBold(True)
        p.setFont(font)
        box_w = 78.0
        bx = min(max(x + 8, 2), self.width() - box_w - 2)
        box = QRectF(bx, spec.bottom() - 24, box_w, 18)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(20, 28, 40, 230))
        p.drawRoundedRect(box, 4, 4)
        p.setPen(QPen(QColor("#e6e9ef")))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_message(self, p: QPainter) -> None:
        if not self._message:
            return
        p.fillRect(self.rect(), QColor(8, 11, 16, 200))
        font = QFont(self.font())
        font.setPointSizeF(12)
        p.setFont(font)
        p.setPen(QPen(QColor("#c9d1dc")))
        p.drawText(self.rect().adjusted(30, 0, -30, 0),
                   Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                   self._message)
