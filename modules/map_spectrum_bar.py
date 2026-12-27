"""Interactive RF spectrum bar for the Station Map (v3.8.0).

Compact log-scale strip from 500 kHz to 1.8 GHz. Known band blocks are hoverable
(highlight + tooltip with the frequency range) and clickable (selects the band).
"""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

F_MIN_HZ = 500_000.0
F_MAX_HZ = 1_800_000_000.0
U_MIN = math.log10(F_MIN_HZ)
U_MAX = math.log10(F_MAX_HZ)

# label, low MHz, high MHz, map band preset (or None -> Custom), modulation, display name
MAP_BANDS = (
    ("AM broadcast", 0.530, 1.700, "Commercial AM", "AM", "AM broadcast"),
    ("160m", 1.80, 2.00, None, "AM", "160m Ham"),
    ("80m", 3.50, 4.00, None, "AM", "80m Ham"),
    ("40m", 7.00, 7.30, None, "AM", "40m Ham"),
    ("CB", 26.965, 27.405, None, "AM", "CB"),
    ("10m", 28.00, 29.70, None, "NFM", "10m Ham"),
    ("6m", 50.00, 54.00, None, "NFM", "6m Ham"),
    ("FM broadcast", 88.0, 108.0, "Commercial FM", "WBFM", "FM broadcast"),
    ("Airband", 118.0, 137.0, "Airband", "AM", "Airband"),
    ("2m Ham", 144.0, 148.0, "2m Ham", "NFM", "2m Ham"),
    ("NOAA Weather", 162.40, 162.55, "NOAA Weather", "NFM", "NOAA Weather"),
    ("70cm Ham", 420.0, 450.0, "70cm Ham", "NFM", "70cm Ham"),
    ("33cm", 902.0, 928.0, None, "NFM", "33cm Ham"),
    ("23cm", 1240.0, 1300.0, None, "NFM", "23cm Ham"),
)


def fmt_range(lo_mhz: float, hi_mhz: float) -> str:
    if hi_mhz < 3.0:
        return f"{lo_mhz * 1000:.0f}\u2013{hi_mhz * 1000:.0f} kHz"
    def f(v):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return f"{f(lo_mhz)}\u2013{f(hi_mhz)} MHz"


class MapSpectrumBar(QWidget):
    band_clicked = Signal(object)     # tuple from MAP_BANDS

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("mapSpectrumBar")
        self.setFixedHeight(34)
        self.setMouseTracking(True)
        self.setMinimumWidth(300)
        self.hover = None
        self.selected = None
        self.setToolTip("")

    def _x(self, mhz: float) -> float:
        u = math.log10(max(mhz * 1e6, F_MIN_HZ))
        w = self.width() - 8
        return 4 + (u - U_MIN) / (U_MAX - U_MIN) * w

    def band_rects(self) -> list[tuple[tuple, QRectF]]:
        out = []
        for b in MAP_BANDS:
            x0, x1 = self._x(b[1]), self._x(b[2])
            if x1 - x0 < 3:
                x1 = x0 + 3
            out.append((b, QRectF(x0, 3, x1 - x0, self.height() - 6)))
        return out

    def band_at(self, x: float, y: float):
        for b, r in reversed(self.band_rects()):
            if r.adjusted(-1, 0, 1, 0).contains(x, y):
                return b
        return None

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        p = event.position()
        b = self.band_at(p.x(), p.y())
        if b is not self.hover:
            self.hover = b
            if b is not None:
                self.setToolTip(f"{b[5]}: {fmt_range(b[1], b[2])}")
            else:
                self.setToolTip("RF spectrum 500.0 kHz \u2013 1.800 GHz (log scale). Click a band to select it.")
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.hover = None
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            p = event.position()
            b = self.band_at(p.x(), p.y())
            if b is not None:
                self.selected = b
                self.update()
                self.band_clicked.emit(b)
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#0f141c"))
        font = QFont(self.font())
        font.setPointSizeF(7.5)
        p.setFont(font)
        for b, r in self.band_rects():
            ham = "Ham" in b[5] or b[0] in ("160m", "80m", "40m", "10m", "6m", "33cm", "23cm")
            col = QColor(70, 140, 220, 150) if ham else QColor(230, 170, 60, 160)
            if b is self.selected:
                col = QColor(90, 230, 160, 220)
            elif b is self.hover:
                col = col.lighter(150)
                col.setAlpha(230)
            p.fillRect(r, col)
            p.setPen(QPen(QColor(255, 255, 255, 90), 1))
            p.drawRect(r)
            if r.width() > 34:
                p.setPen(QColor("#ffffff"))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, b[0])
        p.setPen(QColor("#cfefff"))
        p.drawText(QRectF(6, 3, 90, self.height() - 6), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "")
        p.end()
