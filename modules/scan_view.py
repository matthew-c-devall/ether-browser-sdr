"""Scan view: FM auto-scan controls, saved scan history and the results table (v3.6)."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QHBoxLayout,
                               QHeaderView, QLabel, QMenu, QProgressBar, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from modules import scan_compare as cmp
from modules import scanner
from modules.presets import PresetStore

GAIN_CHOICES = [("Auto", ("auto", 0.0))] + [
    (f"{g:.1f} dB", (float(g), float(g))) for g in
    (0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9,
     25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6)
]

STYLE = """
QWidget#scanView { background: #1e2128; color: #e6e6e6; }
QWidget#scanView QLabel { color: #e6e6e6; }
QWidget#scanView QPushButton, QWidget#scanView QComboBox, QWidget#scanView QDoubleSpinBox {
    background: #2b303b; color: #e6e6e6; border: 1px solid #3a4150; border-radius: 4px;
    padding: 3px 8px; min-height: 20px; }
QWidget#scanView QPushButton:hover { background: #353c4a; }
QWidget#scanView QPushButton:disabled { color: #6b7280; }
QWidget#scanView QPushButton#quickButton, QWidget#scanView QPushButton#deepButton {
    background: #1d6a99; border-color: #2c8fc9; font-weight: 600; }
QWidget#scanView QTableWidget { background: #171a20; alternate-background-color: #1c2027;
    color: #e6e6e6; gridline-color: #2b303b; border: 1px solid #2b303b; }
QWidget#scanView QHeaderView::section { background: #2b303b; color: #e6e6e6; border: none;
    padding: 4px; font-weight: 600; }
QWidget#scanView QProgressBar { background: #171a20; border: 1px solid #3a4150; border-radius: 4px;
    text-align: center; color: #e6e6e6; max-height: 16px; }
QWidget#scanView QProgressBar::chunk { background: #2c8fc9; }
"""


class NumItem(QTableWidgetItem):
    """Sorts by the numeric value stored in UserRole."""

    def __lt__(self, other):
        a, b = self.data(Qt.ItemDataRole.UserRole), other.data(Qt.ItemDataRole.UserRole)
        if a is None or b is None:
            return super().__lt__(other)
        return float(a) < float(b)


class ScanView(QWidget):
    tune_requested = Signal(float, str)        # freq MHz, label
    preset_added = Signal(float, str)
    scan_started = Signal(str)                 # source kind
    scan_ended = Signal()

    COLS = ["Freq (MHz)", "Station / RDS", "SNR (dB)", "Quality", "Signal (dBFS)", "Stereo", "Actions",
            cmp.COLUMN_TITLE]
    COL_SNR = 2
    COL_QUALITY = 3
    COL_SIGNAL = 4
    COL_STEREO = 5
    COL_ACTIONS = 6
    COL_DELTA = 7             # v3.8.6: shown right after SNR
    hunt_requested = Signal(float)             # v3.8.6: "Hunt on Station Map"
    QUALITY_COLORS = {"Strong": "#7dffc0", "Good": "#9fd3ff", "Weak": "#ffd36b", "Marginal": "#ff9a8a"}

    def __init__(self, preset_store: PresetStore | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("scanView")
        self.setStyleSheet(STYLE)
        self.preset_store = preset_store or PresetStore()
        self.thread: scanner.ScanThread | None = None
        self.record: dict | None = None
        self.record_path: Path | None = None
        self.source_kind = "sim"
        self.library_factory = None
        self._hits: set = set()
        # v3.6.1: remember the user's sort so re-populating (returning to Scan view,
        # history switch, preset click) never resets it. Default: strongest first.
        self._sort_col = self.COL_SNR
        self._sort_order = Qt.SortOrder.DescendingOrder
        self._filling = False
        self._user_source = False

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        top = QHBoxLayout()
        self.title = QLabel("FM Auto-scan")
        self.title.setStyleSheet("font-size: 16px; font-weight: 700;")
        top.addWidget(self.title)
        self.quick_button = QPushButton("Quick Scan")
        self.quick_button.setObjectName("quickButton")
        self.quick_button.setToolTip("Sweep 88.1-107.9 MHz and list stations by signal strength")
        self.deep_button = QPushButton("Deep Scan")
        self.deep_button.setObjectName("deepButton")
        self.deep_button.setToolTip("Quick Scan, then listen briefly on each station for stereo and RDS")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        for b in (self.quick_button, self.deep_button, self.cancel_button):
            b.setFixedHeight(28)
            top.addWidget(b)
        top.addSpacing(10)
        top.addWidget(QLabel("Band"))
        self.band_combo = QComboBox()
        self.band_combo.setObjectName("scanBandCombo")
        self.band_combo.addItem("Commercial FM", "WBFM")
        self.band_combo.addItem("Commercial AM", "AM")
        self.band_combo.currentIndexChanged.connect(self._band_changed)
        top.addWidget(self.band_combo)
        self.am_step_combo = QComboBox()
        self.am_step_combo.setObjectName("scanAmStepCombo")
        self.am_step_combo.addItem("10 kHz", 0.010)
        self.am_step_combo.addItem("9 kHz", 0.009)
        self.am_step_combo.setToolTip("AM channel spacing: 10 kHz North America, 9 kHz international")
        self.am_step_combo.setVisible(False)
        top.addWidget(self.am_step_combo)
        top.addWidget(QLabel("Threshold (dB)"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 60.0)
        self.threshold_spin.setSingleStep(1.0)
        self.threshold_spin.setDecimals(1)
        self.threshold_spin.setValue(scanner.DEFAULT_THRESHOLD_DB)
        self.threshold_spin.setFixedWidth(80)
        self.threshold_spin.setToolTip("Channels this many dB above the noise floor count as stations")
        top.addWidget(self.threshold_spin)
        top.addWidget(QLabel("RF Gain"))
        self.gain_combo = QComboBox()
        for label, data in GAIN_CHOICES:
            self.gain_combo.addItem(label, data)
        self.gain_combo.setFixedWidth(90)
        top.addWidget(self.gain_combo)
        top.addWidget(QLabel("Source"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("Simulated RF", "sim")
        self.source_combo.addItem("RTL-SDR", "rtlsdr")
        self.source_combo.setFixedWidth(110)
        top.addWidget(self.source_combo)
        top.addStretch(1)
        self.back_button = QPushButton("Back to tabs")
        self.back_button.setFixedHeight(28)
        top.addWidget(self.back_button)
        root.addLayout(top)

        hist = QHBoxLayout()
        hist.addWidget(QLabel("Scan History"))
        self.history_combo = QComboBox()
        self.history_combo.setMinimumWidth(320)
        self.history_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        hist.addWidget(self.history_combo)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setFixedHeight(28)
        hist.addWidget(self.delete_button)
        hist.addWidget(QLabel("Compare to:"))
        self.compare_combo = QComboBox()
        self.compare_combo.setObjectName("scanCompareCombo")
        self.compare_combo.setMinimumContentsLength(14)
        self.compare_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.compare_combo.addItem("Previous scan", cmp.PREVIOUS)
        self.compare_combo.addItem("None", "")
        self.compare_combo.activated.connect(lambda _i: self.show_record(self.record, self.record_path))
        hist.addWidget(self.compare_combo)
        self.summary_label = QLabel("")
        hist.addSpacing(10)
        hist.addWidget(self.summary_label, 1)
        root.addLayout(hist)

        prog = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(260)
        self.progress_bar.setTextVisible(False)
        prog.addWidget(self.progress_bar)
        self.status_label = QLabel("Ready")
        prog.addWidget(self.status_label, 1)
        root.addLayout(prog)

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        hh = self.table.horizontalHeader()
        for i in range(len(self.COLS)):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch if i == 1
                                    else QHeaderView.ResizeMode.Interactive)
        hh.setSectionResizeMode(self.COL_ACTIONS, QHeaderView.ResizeMode.Fixed)
        hh.setStretchLastSection(False)
        hh.moveSection(self.COL_DELTA, 3)
        self.table.horizontalHeaderItem(self.COL_DELTA).setData(Qt.ItemDataRole.InitialSortOrderRole,
                                                                Qt.SortOrder.DescendingOrder)
        self.table.setColumnWidth(self.COL_DELTA, 80)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.table.setColumnWidth(0, 110)
        self.table.setColumnWidth(2, 90)
        self.table.setColumnWidth(3, 90)
        self.table.setColumnWidth(4, 120)
        self.table.setColumnWidth(5, 90)
        self.table.setColumnWidth(6, 190)
        self.table.horizontalHeader().setSortIndicator(self._sort_col, self._sort_order)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().sortIndicatorChanged.connect(self._sort_changed)
        root.addWidget(self.table, 1)

        self.source_combo.activated.connect(lambda _i: setattr(self, "_user_source", True))
        self.quick_button.clicked.connect(lambda: self.start_scan("quick"))
        self.deep_button.clicked.connect(lambda: self.start_scan("deep"))
        self.cancel_button.clicked.connect(self.cancel_scan)
        self.history_combo.activated.connect(self._history_chosen)
        self.delete_button.clicked.connect(self.delete_current)
        self.table.cellDoubleClicked.connect(self._double_clicked)
        self.refresh_history(select_latest=True)

    # -- history ---------------------------------------------------------
    @staticmethod
    def _label(rec: dict) -> str:
        ts = rec.get("timestamp_iso", "")
        try:
            ts = _dt.datetime.fromisoformat(ts).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
        mode = rec.get("scan_mode", "?")
        n = len(rec.get("stations", []))
        src = "live" if rec.get("source") == "rtlsdr" else "sim"
        return f"{ts}  {mode}  {n} station{'s' if n != 1 else ''}  ({src})"

    def refresh_history(self, select_latest: bool = False, select_path=None) -> None:
        scans = scanner.list_scans()
        self.history_combo.blockSignals(True)
        self.history_combo.clear()
        for s in scans:
            self.history_combo.addItem(self._label(s["record"]), str(s["path"]))
        self.history_combo.blockSignals(False)
        keep = self.compare_combo.currentData()
        while self.compare_combo.count() > 2:
            self.compare_combo.removeItem(2)
        for s in scans:
            self.compare_combo.addItem(self._label(s["record"]), str(s["path"]))
        self.compare_combo.setCurrentIndex(max(0, self.compare_combo.findData(keep)))
        self.delete_button.setEnabled(bool(scans))
        if not scans:
            self.show_record(None, None)
            return
        idx = 0
        if select_path is not None:
            i = self.history_combo.findData(str(select_path))
            idx = i if i >= 0 else 0
        elif not select_latest and self.record_path is not None:
            i = self.history_combo.findData(str(self.record_path))
            idx = i if i >= 0 else 0
        self.history_combo.setCurrentIndex(idx)
        path = Path(self.history_combo.itemData(idx))
        try:
            self.show_record(scanner.load_scan(path), path)
        except Exception:
            self.show_record(None, None)

    def _history_chosen(self, idx: int) -> None:
        data = self.history_combo.itemData(idx)
        if data:
            try:
                self.show_record(scanner.load_scan(data), Path(data))
            except Exception as exc:
                self.set_status(f"Could not load scan: {exc}")

    def delete_current(self) -> None:
        if self.record_path is None:
            return
        scanner.delete_scan(self.record_path)
        self.record_path = None
        self.refresh_history(select_latest=True)

    def on_shown(self) -> None:
        """Opening the view shows the most recent saved scan (unless scanning)."""
        if not self.is_scanning():
            keep = self.record_path
            self.refresh_history(select_latest=keep is None, select_path=keep)

    # -- table -----------------------------------------------------------
    def _sort_changed(self, col: int, order) -> None:
        if not self._filling and col != self.COL_ACTIONS:
            self._sort_col, self._sort_order = int(col), order

    def sort_state(self) -> tuple:
        h = self.table.horizontalHeader()
        return h.sortIndicatorSection(), h.sortIndicatorOrder()

    def show_record(self, rec: dict | None, path: Path | None) -> None:
        self.record = rec
        self.record_path = Path(path) if path else None
        t = self.table
        # Keep the sort the table currently shows (the user may have clicked a header).
        h = t.horizontalHeader()
        if not self._filling and t.isSortingEnabled() and h.sortIndicatorSection() >= 0 \
                and h.sortIndicatorSection() != self.COL_ACTIONS:
            self._sort_col, self._sort_order = h.sortIndicatorSection(), h.sortIndicatorOrder()
        self._filling = True
        t.setSortingEnabled(False)
        t.setRowCount(0)
        if not rec:
            t.setSortingEnabled(True)
            self._filling = False
            self.summary_label.setText("No saved scans yet. Click Quick Scan or Deep Scan.")
            return
        stations = sorted(rec.get("stations", []), key=lambda s: float(s["freq_mhz"]))
        am_rec = rec.get("band") == "am" or rec.get("mode") == "am"
        other = self._compare_record(rec)
        t.setRowCount(len(stations))
        for row, st in enumerate(stations):
            freq = float(st["freq_mhz"])
            it = NumItem(f"{freq * 1000:.0f} kHz" if am_rec else f"{freq:.1f}")
            it.setData(Qt.ItemDataRole.UserRole, freq)
            it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setItem(row, 0, it)
            ps = (st.get("rds_ps") or "").strip()
            name = ps or self._preset_label(freq)
            rt = (st.get("rds_rt") or "").strip()
            text = name + (f"  -  {rt}" if rt and rt != name else "")
            t.setItem(row, 1, QTableWidgetItem(text))
            q = scanner.quality_label(st.get("snr_db"))
            qi = QTableWidgetItem(q)
            qi.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if q in self.QUALITY_COLORS:
                qi.setForeground(QColor(self.QUALITY_COLORS[q]))
            qi.setToolTip("Strong: SNR 25 dB or more. Good: 16 dB or more. "
                          "Weak: 11 dB or more. Marginal: below 11 dB.")
            t.setItem(row, self.COL_QUALITY, qi)
            for col, key in ((self.COL_SNR, "snr_db"), (self.COL_SIGNAL, "signal_db")):
                v = st.get(key)
                it = NumItem("" if v is None else f"{float(v):.1f}")
                it.setData(Qt.ItemDataRole.UserRole, float(v) if v is not None else -999.0)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                t.setItem(row, col, it)
            value = cmp.delta(rec, other, freq, st.get("snr_db"))
            di = NumItem(cmp.delta_text(value))
            di.setData(Qt.ItemDataRole.UserRole, cmp.sort_value(value, st.get("snr_db")))
            di.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setItem(row, self.COL_DELTA, di)
            sp = st.get("stereo_pilot")
            stext = "" if sp is None else ("Stereo" if sp else "Mono")
            if sp and st.get("stereo_blend") is not None:
                stext += f" {int(st['stereo_blend'])}%"
            it = QTableWidgetItem(stext)
            it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setItem(row, self.COL_STEREO, it)
        t.setSortingEnabled(True)
        t.sortItems(self._sort_col, self._sort_order)
        h.setSortIndicator(self._sort_col, self._sort_order)
        # Cell widgets do not move when rows are sorted, so attach the buttons after sorting.
        for row in range(t.rowCount()):
            f = float(t.item(row, 0).data(Qt.ItemDataRole.UserRole))
            t.setCellWidget(row, self.COL_ACTIONS, self._actions(f, self.station_name(f)))
        self._filling = False
        self.summary_label.setText(self._label(rec) + f"   threshold {rec.get('threshold_db', '')} dB")

    def _compare_record(self, rec: dict) -> dict | None:
        data = self.compare_combo.currentData()
        try:
            if data == cmp.PREVIOUS:
                return cmp.previous_scan(rec, self.record_path, scanner.list_scans())
            if data and str(data) != str(self.record_path):
                return scanner.load_scan(data)
        except Exception:
            pass
        return None

    def _table_menu(self, pos) -> None:
        row = self.table.rowAt(pos.y())
        it = self.table.item(row, 0) if row >= 0 else None
        if it is None:
            return
        freq = float(it.data(Qt.ItemDataRole.UserRole))
        menu = QMenu(self)
        menu.addAction("Hunt on Station Map", lambda: self.hunt_requested.emit(freq))
        menu.addAction("Tune", lambda: self.tune(freq))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _preset_label(self, freq: float) -> str:
        try:
            p = self.preset_store.get(freq)
        except Exception:
            p = None
        label = getattr(p, "label", "") if p is not None else ""
        return label or (f"AM {freq * 1000:.0f} kHz" if freq < 2.0 else f"FM {freq:.1f}")

    def _row_for_freq(self, freq: float) -> int:
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it is not None and abs(float(it.data(Qt.ItemDataRole.UserRole)) - freq) < 0.05:
                return r
        return -1

    def _actions(self, freq: float, name: str) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(4)
        tune = QPushButton("Tune")
        tune.setFixedSize(70, 24)
        tune.clicked.connect(lambda _=False, f=freq: self.tune(f))
        saved = self._is_preset(freq)
        pre = QPushButton("Saved" if saved else "+ Preset")
        pre.setFixedSize(80, 24)
        pre.setEnabled(not saved)
        pre.clicked.connect(lambda _=False, f=freq, b=pre: self.add_preset(f, b))
        lay.addWidget(tune)
        lay.addWidget(pre)
        return w

    def _is_preset(self, freq: float) -> bool:
        try:
            return self.preset_store.get(freq) is not None
        except Exception:
            return False

    def station_name(self, freq: float) -> str:
        for st in (self.record or {}).get("stations", []):
            if abs(float(st["freq_mhz"]) - freq) < 0.05:
                ps = (st.get("rds_ps") or "").strip()
                if ps:
                    return ps
        try:
            p = self.preset_store.get(freq)
            if p is not None and getattr(p, "label", ""):
                return p.label
        except Exception:
            pass
        return f"AM {freq * 1000:.0f} kHz" if freq < 2.0 else f"FM {freq:.1f}"

    def tune(self, freq: float) -> None:
        self.tune_requested.emit(float(freq), self.station_name(freq))

    def add_preset(self, freq: float, button: QPushButton | None = None) -> None:
        name = self.station_name(freq)
        if not self._is_preset(freq):
            self.preset_store.add(freq, name, mode="am" if float(freq) < 2.0 else "fm")
        if button is not None:
            button.setText("Saved")
            button.setEnabled(False)
        self.set_status(f"Saved preset {name} ({freq:.1f} MHz)")
        self.preset_added.emit(float(freq), name)

    def _double_clicked(self, row: int, _col: int) -> None:
        it = self.table.item(row, 0)
        if it is not None:
            self.tune(float(it.data(Qt.ItemDataRole.UserRole)))

    # -- scanning --------------------------------------------------------
    def set_status(self, text: str) -> None:
        if self.status_label.text() != text:
            self.status_label.setText(text)

    def is_scanning(self) -> bool:
        return self.thread is not None and self.thread.isRunning()

    def set_gain(self, auto: bool, db: float) -> None:
        if auto:
            self.gain_combo.setCurrentIndex(0)
            return
        for i in range(self.gain_combo.count()):
            d = self.gain_combo.itemData(i)
            if d and d[0] != "auto" and abs(float(d[0]) - db) < 0.05:
                self.gain_combo.setCurrentIndex(i)
                return

    def scan_modulation(self) -> str:
        return self.band_combo.currentData() or "WBFM"

    def _band_changed(self, _i=0) -> None:
        am = self.scan_modulation() == "AM"
        self.am_step_combo.setVisible(am)
        self.title.setText("AM Auto-scan" if am else "FM Auto-scan")

    def set_scan_band(self, modulation: str) -> None:
        i = self.band_combo.findData(modulation)
        if i >= 0:
            self.band_combo.setCurrentIndex(i)

    def start_scan(self, mode: str) -> None:
        if self.is_scanning():
            return
        if getattr(self, "external_scan_running", None) is not None and self.external_scan_running():
            self.set_status("A scan is already running from the Station Map.")
            return
        kind = self.source_combo.currentData() or "sim"
        gain = self.gain_combo.currentData() or ("auto", 0.0)
        self.scan_started.emit(kind)            # window releases the dongle first
        factory = None
        if kind == "rtlsdr" and self.library_factory is not None:
            factory = lambda: scanner.RtlScanSource(self.library_factory)  # noqa: E731
        kw = {}
        if self.scan_modulation() == "AM":
            step = float(self.am_step_combo.currentData() or 0.010)
            kw = dict(modulation="AM", start_mhz=0.531 if step < 0.0095 else 0.530,
                      end_mhz=1.710, step_mhz=step, band_name="am")
        th = scanner.ScanThread(mode, kind, gain, self.threshold_spin.value(),
                                source_factory=factory, parent=self, **kw)
        self.thread = th
        self._hits = set()
        th.progress.connect(self._on_progress)
        th.hit_found.connect(self._on_hit)
        th.finished_scan.connect(self._on_finished)
        th.failed.connect(self._on_failed)
        th.cancelled.connect(self._on_cancelled)
        th.finished.connect(self._thread_done)
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.set_status(f"{mode.capitalize()} scan starting ({'RTL-SDR' if kind == 'rtlsdr' else 'Simulated RF'})...")
        th.start()

    def _set_busy(self, busy: bool) -> None:
        self.quick_button.setEnabled(not busy)
        self.deep_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.history_combo.setEnabled(not busy)
        self.delete_button.setEnabled(not busy and self.history_combo.count() > 0)

    def cancel_scan(self) -> None:
        if self.thread is not None:
            self.thread.cancel()
            self.set_status("Cancelling...")

    def _on_progress(self, text: str, frac: float) -> None:
        self.progress_bar.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        self.set_status(f"{text}  {len(self._hits)} stations found" if "found" not in text else text)

    def _on_hit(self, st: dict) -> None:
        self._hits.add(round(float(st.get("freq_mhz", 0.0)), 1))

    def _on_finished(self, record: dict, path: str) -> None:
        self.progress_bar.setValue(1000)
        self.refresh_history(select_path=path or None)
        n = len(record.get("stations", []))
        self.set_status(f"{record.get('scan_mode', '').capitalize()} scan done: {n} stations found"
                        + (f", saved {Path(path).name}" if path else ""))

    def _on_failed(self, msg: str) -> None:
        self.set_status(f"Scan failed: {msg}")

    def _on_cancelled(self) -> None:
        self.set_status("Scan cancelled")

    def _thread_done(self) -> None:
        self._set_busy(False)
        self.thread = None
        self.scan_ended.emit()

    def shutdown(self) -> None:
        if self.thread is not None:
            self.thread.cancel()
            self.thread.wait(5000)
