"""Map view: map-based Visual Station Identifier (v3.7).

Location-neutral: with no saved default location the view asks the user for one
(ZIP, City/State, lat/lon, or an explicit Auto-detect click). All network calls run
on background QThreads.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QSizePolicy, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QHBoxLayout, QHeaderView, QLabel, QDoubleSpinBox, QLineEdit, QListWidget,
                               QMessageBox, QProgressBar, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QSpinBox, QVBoxLayout, QWidget)

from modules import location as loc
from modules.map_dx import DELTA_COL, HISTORY_VIEW, MapDxMixin, call_text
from modules.scan_compare import COLUMN_TITLE
from modules import propagation as prop
from modules import scanner
from modules import station_db as sdb
from modules import station_history as hist_mod
from modules.map_tiles import MapTileServer

try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
    HAVE_WEB = True
except Exception:  # pragma: no cover
    HAVE_WEB = False

STYLE = """
QWidget#mapView { background: #1e2128; color: #e6e6e6; }
QWidget#mapView QLabel, QWidget#mapView QCheckBox { color: #e6e6e6; }
QWidget#mapView QPushButton, QWidget#mapView QComboBox, QWidget#mapView QLineEdit {
    background: #2b303b; color: #e6e6e6; border: 1px solid #3a4150; border-radius: 4px;
    padding: 3px 8px; min-height: 20px; }
QWidget#mapView QPushButton:hover { background: #353c4a; }
QWidget#mapView QPushButton:checked { background: #1d6a99; border-color: #2c8fc9; }
QWidget#mapView QTableWidget, QWidget#mapView QListWidget { background: #171a20; color: #e6e6e6;
    border: 1px solid #2b303b; alternate-background-color: #1c2027; }
QWidget#mapView QHeaderView::section { background: #2b303b; color: #e6e6e6; border: none; padding: 3px; }
QWidget#mapView QPushButton:disabled { color: #6b7280; }
QWidget#mapView QPushButton#mapQuickButton, QWidget#mapView QPushButton#mapDeepButton {
    background: #1d6a99; border-color: #2c8fc9; font-weight: 600; }
QWidget#mapView QProgressBar { background: #171a20; border: 1px solid #3a4150; border-radius: 4px;
    max-height: 12px; }
QWidget#mapView QProgressBar::chunk { background: #2c8fc9; }
"""

STATUS_ORDER = ["Strong", "Good", "Weak", "Marginal", "Heard previously", "Unheard nearby",
                "Confirmed", "Candidate", "Ruled out"]


def is_am(s: dict) -> bool:
    return s.get("band") == "am" or float(s.get("freq_mhz") or 0) < 30.0


def freq_text(s: dict, unit: bool = False) -> str:
    """AM in kHz (1090), FM and the rest in MHz (97.9)."""
    if is_am(s):
        return f"{float(s['freq_mhz']) * 1000:.0f}" + (" kHz" if unit else "")
    return f"{float(s['freq_mhz']):.1f}" + (" MHz" if unit else "")


class _Job(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as exc:
            self.failed.emit(str(exc) or exc.__class__.__name__)


class NumItem(QTableWidgetItem):
    def __lt__(self, other):
        a, b = self.data(Qt.ItemDataRole.UserRole), other.data(Qt.ItemDataRole.UserRole)
        if a is None or b is None:
            return super().__lt__(other)
        return float(a) < float(b)


class LocationDialog(QDialog):
    """Ask for a location: text entry or explicit Auto-detect."""

    def __init__(self, parent=None, title="Set your location"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.result_location: dict | None = None
        self._jobs: list[_Job] = []
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Enter a street address, lat, lon, US ZIP code or City/State:"))
        row = QHBoxLayout()
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("e.g. 123 Main St, Springfield IL  or  39.80000, -89.64000")
        self.find_button = QPushButton("Find")
        row.addWidget(self.edit, 1)
        row.addWidget(self.find_button)
        lay.addLayout(row)
        self.auto_button = QPushButton("Auto-detect location")
        self.auto_button.setToolTip("Approximate your location from your internet address (only when you click)")
        lay.addWidget(self.auto_button)
        self.pick_requested = False
        self.pick_button = QPushButton("Pick on Map")
        self.pick_button.setToolTip("Click the exact spot (your roof) on the map")
        self.pick_button.setAutoDefault(False)
        lay.addWidget(self.pick_button)
        hint = QLabel("Saved only on this PC. Address searches are sent to OpenStreetMap's Nominatim.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8b93a1;")
        lay.addWidget(hint)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        lay.addWidget(self.buttons)
        self.find_button.clicked.connect(self.find)
        self.edit.returnPressed.connect(self.find)
        self.auto_button.clicked.connect(self.auto_detect)
        self.pick_button.clicked.connect(self.pick_on_map)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def _run(self, fn):
        self.status.setText("Looking up...")
        job = _Job(fn, self)
        job.done.connect(self._found)
        job.failed.connect(lambda m: self.status.setText(m))
        self._jobs.append(job)
        job.start()

    def find(self):
        text = self.edit.text()
        self._run(lambda: loc.geocode(text))

    def auto_detect(self):
        self._run(loc.auto_detect)

    def _found(self, result: dict):
        self.result_location = result
        text = f"Found: {result['label']} ({result['lat']:.5f}, {result['lon']:.5f})"
        if result.get("approximate"):
            text += "\nThis is the street or area, not the exact house. Press OK, then use Set on Map to move the pin."
        self.status.setText(text)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)

    def pick_on_map(self):
        self.pick_requested = True
        self.reject()

    def wait_jobs(self):
        for j in self._jobs:
            j.wait(20000)


class MapView(MapDxMixin, QWidget):
    restore_requested = Signal(float, str, dict)     # v3.8.6: tune + restore saved settings
    tune_requested = Signal(float, str)
    preset_requested = Signal(float, str)
    scan_started = Signal(str)                 # v3.7.2: source kind, so the window releases the dongle
    scan_ended = Signal()

    def __init__(self, preset_store=None, parent=None):
        super().__init__(parent)
        self.setObjectName("mapView")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)   # v3.7.1: paint the dark map toolbar
        self.setStyleSheet(STYLE)
        self.preset_store = preset_store
        self.qth: dict | None = None
        self.session_only = False
        self.fcc: list[dict] = []
        self.fcc_info: dict = {}
        self.scan_record: dict | None = None
        self.scan_path: Path | None = None
        self.stations: list[dict] = []
        self.analysis: dict = {}
        self.history = hist_mod.load_history()
        self.selected_id: str | None = None
        self.set_location_mode = False
        self.loop_overlay = loc.load_loop_overlay()
        self._style_before_pick = None
        self.online_tiles = True
        self.radius_km = sdb.DEFAULT_RADIUS_KM
        self._jobs: list[_Job] = []
        self._prompted = False
        self.network_enabled = True      # tests can switch this off
        self.tile_style = "dark"      # v3.7.2: CARTO Dark Matter by default (no forests/rivers)
        self.tile_server: MapTileServer | None = None
        self._split_sized = False
        self._init_dx()
        self._sort_col = 3                      # SNR
        self._sort_order = Qt.SortOrder.DescendingOrder
        self._filling = False
        self.console_errors: list[str] = []
        self._built_sig = None
        self._scans_sig = None
        self.rebuild_count = 0
        # v3.7.2: scans started from the map
        self.scan_thread = None
        self.scan_settings_provider = None      # set by the window: () -> (kind, gain, threshold)
        self.external_scan_running = None       # set by the window: () -> bool (Scan view scanning)
        self._scan_hits: set = set()
        self.last_scan_path: str | None = None
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(5)

        top = QHBoxLayout()
        title = QLabel("Station Map")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        top.addWidget(title)
        self.location_label = QLabel("Location: not set")
        self.location_label.setMaximumWidth(260)
        top.addWidget(self.location_label)
        self.change_location_button = QPushButton("Location...")
        self.change_location_button.setToolTip("Change your location")
        self.set_on_map_button = QPushButton("Set on Map")
        self.set_on_map_button.setCheckable(True)
        self.set_on_map_button.setToolTip("Click the map or drag the home pin to set your exact location")
        self.refresh_button = QPushButton("Refresh FCC")
        self.refresh_button.setToolTip("Download fresh FCC station data for this area")
        self.center_button = QPushButton("Center")
        for b in (self.change_location_button, self.set_on_map_button, self.refresh_button, self.center_button):
            b.setFixedHeight(28)
            top.addWidget(b)
        top.addSpacing(8)
        top.addWidget(QLabel("Scan"))
        self.scan_combo = QComboBox()
        self.scan_combo.setMinimumWidth(150)
        self.scan_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.scan_combo.setMinimumContentsLength(12)
        self.scan_combo.setMaximumWidth(230)
        top.addWidget(self.scan_combo)
        root.addLayout(top)

        layers = QHBoxLayout()
        layers.addWidget(QLabel("Layers:"))
        self.layer_known = QCheckBox("Known")
        self.layer_known.setToolTip("Known Stations: show nearby FCC transmitters that were not heard in the selected scan")
        self.layer_heard = QCheckBox("Heard")
        self.layer_heard.setToolTip("Heard Stations")
        self.layer_rays = QCheckBox("Rays")
        self.layer_rays.setToolTip("Reception Rays")
        self.layer_overlay = QCheckBox("Overlay")
        self.layer_overlay.setToolTip("Propagation Overlay")
        for c in (self.layer_heard, self.layer_rays, self.layer_overlay):
            c.setChecked(True)
        self.layer_known.setChecked(False)   # v3.7.1: start with only the stations heard in the scan
        for c in (self.layer_known, self.layer_heard, self.layer_rays, self.layer_overlay):
            if c is not self.layer_known:
                c.toggled.connect(self.push_to_map)
            layers.addWidget(c)
        self.style_combo = QComboBox()
        self.style_combo.addItem("Map: Dark Matter", "dark")
        self.style_combo.addItem("Map: Streets (dark)", "osm")
        self.style_combo.addItem("Map: Voyager (dark)", "voyager")
        self.style_combo.addItem("Map: Satellite", "satellite")
        self.style_combo.currentIndexChanged.connect(self._style_changed)
        layers.addWidget(self.style_combo)
        self.tiles_check = QCheckBox("Tiles")
        self.tiles_check.setToolTip("Online tiles")
        self.tiles_check.setChecked(True)
        self.tiles_check.toggled.connect(self._tiles_toggled)
        layers.addWidget(self.tiles_check)
        legend = QLabel("  ".join(f"<span style='color:{c}'>&#9679;</span>" for c in
                                  ["#3ddc84", "#4aa3ff", "#ffc84a", "#ff7a59", "#b58cff", "#9aa0aa"]))
        legend.setToolTip("Station colours: " + ", ".join(STATUS_ORDER))
        # v3.7.2: run a scan straight from the map
        self.band_combo = QComboBox()
        for name, *_rest in scanner.BAND_PRESETS:
            self.band_combo.addItem(name, name)
        self.band_combo.addItem("Custom", "Custom")
        self.band_combo.setToolTip("Band preset: sets Start, End and Modulation (Custom = pick your own)")
        self.band_combo.setFixedHeight(28)
        self.band_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        layers.addWidget(self.band_combo)
        self.mod_combo = QComboBox()
        for mod in ("WBFM", "NFM", "AM"):
            self.mod_combo.addItem(mod, mod)
        self.mod_combo.setToolTip("Modulation: WBFM 88.1-107.9, NFM 144-148, AM 0.53-1.71 MHz")
        self.mod_combo.setFixedHeight(28)
        layers.addWidget(self.mod_combo)
        self.start_spin = QDoubleSpinBox()
        self.end_spin = QDoubleSpinBox()
        for sp, tip in ((self.start_spin, "Start frequency (MHz)"), (self.end_spin, "End frequency (MHz)")):
            sp.setRange(0.1, 1766.0)
            sp.setDecimals(3)
            sp.setSingleStep(0.1)
            sp.setFixedWidth(66)
            sp.setFixedHeight(28)
            sp.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            sp.setToolTip(tip)
            sp.setKeyboardTracking(False)
        self.start_spin.setPrefix("")
        layers.addWidget(self.start_spin)
        dash = QLabel("-")
        layers.addWidget(dash)
        layers.addWidget(self.end_spin)
        self.band_combo.activated.connect(self._band_changed)
        self.mod_combo.activated.connect(self._modulation_edited)
        self.start_spin.editingFinished.connect(self._range_edited)
        self.end_spin.editingFinished.connect(self._range_edited)
        self._band_changed()
        layers.addSpacing(8)
        thresh_label = QLabel("Thresh:")
        thresh_label.setToolTip("Scan Threshold (dB)")
        layers.addWidget(thresh_label)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setObjectName("mapThresholdSpin")
        self.threshold_spin.setRange(0.0, 60.0)
        self.threshold_spin.setSingleStep(1.0)
        self.threshold_spin.setDecimals(1)
        self.threshold_spin.setValue(scanner.DEFAULT_THRESHOLD_DB)
        self.threshold_spin.setMinimumWidth(96)     # v3.8.6: "60.0 dB" never clips
        self.threshold_spin.setSuffix(" dB")
        self.threshold_spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.UpDownArrows)
        self.threshold_spin.setFixedHeight(28)
        self.threshold_spin.setToolTip("Scan Threshold: channels this many dB above the noise floor count "
                                       "as stations (same setting as the Scan view)")
        layers.addWidget(self.threshold_spin)
        self.quick_scan_button = QPushButton("Quick Scan")
        self.quick_scan_button.setObjectName("mapQuickButton")
        self.quick_scan_button.setToolTip("Scan 88.1-107.9 MHz now and show the stations heard on the map")
        self.deep_scan_button = QPushButton("Deep Scan")
        self.deep_scan_button.setObjectName("mapDeepButton")
        self.deep_scan_button.setToolTip("Quick Scan, then listen briefly on each station for stereo and RDS")
        self.cancel_scan_button = QPushButton("Cancel")
        self.cancel_scan_button.setEnabled(False)
        self.cancel_scan_button.setToolTip("Stop the scan in progress")
        for b in (self.quick_scan_button, self.deep_scan_button, self.cancel_scan_button):
            b.setFixedHeight(26)
            layers.addWidget(b)
        self.scan_progress = QProgressBar()
        self.scan_progress.setRange(0, 1000)
        self.scan_progress.setValue(0)
        self.scan_progress.setTextVisible(False)
        self.scan_progress.setFixedSize(110, 14)
        self.scan_progress.setVisible(False)
        self.scan_progress.setFixedSize(60, 14)
        self.quick_scan_button.clicked.connect(lambda: self.start_scan("quick"))
        self.deep_scan_button.clicked.connect(lambda: self.start_scan("deep"))
        self.cancel_scan_button.clicked.connect(self.cancel_scan)
        layers.addStretch(1)
        self.status_label = QLabel("")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status_label.setMinimumWidth(80)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addSpacing(8)
        top.addWidget(self.scan_progress)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.status_label, 1)
        self.back_button = QPushButton("Back to tabs")
        self.back_button.setFixedHeight(28)
        top.addWidget(self.back_button)
        root.addLayout(layers)

        # v3.8.0: interactive RF spectrum bar + inline band action bar
        from modules.map_spectrum_bar import MapSpectrumBar, fmt_range
        spec_row = QHBoxLayout()
        spec_row.setSpacing(6)
        self.spectrum_bar = MapSpectrumBar()
        self.spectrum_bar.band_clicked.connect(self._spectrum_band_clicked)
        spec_row.addWidget(self.spectrum_bar, 1)
        spec_row.addWidget(legend)               # v3.8.5: moved down to make room for Threshold
        self.band_action_label = QLabel("")
        self.band_action_label.setObjectName("mapBandActionLabel")
        self.band_action_label.setStyleSheet("color: #e8fbff; font-weight: 600;")
        spec_row.addWidget(self.band_action_label)
        self.band_quick_button = QPushButton("Quick Scan")
        self.band_quick_button.setObjectName("mapBandQuickButton")
        self.band_deep_button = QPushButton("Deep Scan")
        self.band_deep_button.setObjectName("mapBandDeepButton")
        for b in (self.band_quick_button, self.band_deep_button):
            b.setFixedHeight(24)
            b.setVisible(False)
            spec_row.addWidget(b)
        self.band_quick_button.clicked.connect(lambda: self.start_scan("quick"))
        self.band_deep_button.clicked.connect(lambda: self.start_scan("deep"))
        root.addLayout(spec_row)

        split = QSplitter(Qt.Orientation.Horizontal)
        if HAVE_WEB:
            self.web = _MapWebView()
            self.web.setMinimumWidth(300)
            self.web.page().setBackgroundColor(QColor("#11161f"))
            self.web.setStyleSheet("background: #11161f;")
            self.web.console_message.connect(self._on_console)
            self.web.page().titleChanged.connect(self._on_title)
            split.addWidget(self.web)
        else:  # pragma: no cover
            self.web = None
            split.addWidget(QLabel("QtWebEngine not available"))

        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(4, 0, 0, 0)
        frow = QHBoxLayout()
        frow.addWidget(QLabel("Show"))
        self.filter_combo = QComboBox()
        for name in ("All", "Heard in Scan", "Ever Heard", "Unheard Nearby", HISTORY_VIEW):
            self.filter_combo.addItem(name)
        self.filter_combo.setCurrentText("Heard in Scan")
        self.filter_combo.currentIndexChanged.connect(self._filter_changed)
        self.layer_known.toggled.connect(self._known_toggled)
        frow.addWidget(self.filter_combo, 1)
        sl.addLayout(frow)
        sl.addLayout(self._build_compare_row())
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Freq", "Call", "Status", "SNR", "Dist mi", "Bearing", "City",
                                              COLUMN_TITLE])
        self.table.horizontalHeaderItem(DELTA_COL).setData(Qt.ItemDataRole.InitialSortOrderRole,
                                                           Qt.SortOrder.DescendingOrder)
        self.table.horizontalHeaderItem(DELTA_COL).setToolTip(
            "SNR change against the scan picked in Compare to. Click to sort by biggest improvement.")
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hh = self.table.horizontalHeader()
        for c in range(6):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(DELTA_COL, QHeaderView.ResizeMode.ResizeToContents)
        hh.moveSection(DELTA_COL, 4)          # shown right after SNR
        hh.setStretchLastSection(False)
        self._setup_table_menu()
        hh.setSortIndicator(self._sort_col, self._sort_order)
        hh.sortIndicatorChanged.connect(self._sort_changed)
        self.table.cellClicked.connect(self._row_clicked)
        self.table.cellDoubleClicked.connect(self._row_double_clicked)
        sl.addWidget(self.table, 1)

        loop_row = QHBoxLayout()
        self.loop_check = QCheckBox("Loop Overlay")
        self.loop_check.setToolTip("Draw your loop antenna's peak and null directions from your home pin")
        self.loop_check.setChecked(self.loop_overlay["enabled"])
        self.loop_spin = QSpinBox()
        self.loop_spin.setRange(0, 179)
        self.loop_spin.setWrapping(True)
        self.loop_spin.setSuffix("°")
        self.loop_spin.setToolTip("Compass direction the loop's flat plane points along: 0 = N/S, 90 = E/W")
        self.loop_spin.setValue(int(round(self.loop_overlay["angle"])) % 180)
        self.loop_ns_button = QPushButton("N/S")
        self.loop_ew_button = QPushButton("E/W")
        loop_row.addWidget(self.loop_check)
        loop_row.addWidget(self.loop_spin)
        loop_row.addWidget(self.loop_ns_button)
        loop_row.addWidget(self.loop_ew_button)
        loop_row.addStretch(1)
        sl.addLayout(loop_row)
        self.loop_check.toggled.connect(self._loop_changed)
        self.loop_spin.valueChanged.connect(self._loop_changed)
        self.loop_ns_button.clicked.connect(lambda: self.set_loop(0))
        self.loop_ew_button.clicked.connect(lambda: self.set_loop(90))

        self.detail = QLabel("Click a station pin or row for details.")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        self.detail.setMinimumHeight(150)
        self.detail.setStyleSheet("background: #171a20; border: 1px solid #2b303b; padding: 6px;")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        sl.addWidget(self.detail)
        drow = QHBoxLayout()
        self.tune_button = QPushButton("Tune")
        self.preset_button = QPushButton("+ Preset")
        self.tune_button.setEnabled(False)
        self.preset_button.setEnabled(False)
        self.tune_button.clicked.connect(self._tune_selected)
        self.preset_button.clicked.connect(self._preset_selected)
        drow.addWidget(self.tune_button)
        drow.addWidget(self.preset_button)
        sl.addLayout(drow)
        sl.addLayout(self._build_hunt_row())
        side.setMinimumWidth(330)
        self.splitter = split
        split.setChildrenCollapsible(False)
        split.addWidget(side)
        split.setStretchFactor(0, 65)
        split.setStretchFactor(1, 35)
        root.addWidget(split, 1)

        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        self.change_location_button.clicked.connect(lambda: self.prompt_location(force=True))
        self.set_on_map_button.toggled.connect(self._toggle_set_mode)
        self.refresh_button.clicked.connect(lambda: self.load_fcc(refresh=True))
        self.center_button.clicked.connect(self._center)
        self.scan_combo.activated.connect(self._scan_chosen)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_split_sizes)
        QTimer.singleShot(150, self._nudge_repaint)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._split_sized:
            QTimer.singleShot(0, self._apply_split_sizes)

    def _apply_split_sizes(self) -> None:
        total = self.splitter.width()
        if total < 200:
            return
        side = max(330, int(total * 0.36))
        self.splitter.setSizes([total - side, side])
        self._split_sized = True

    def _nudge_repaint(self) -> None:
        """Ask the page to redraw and repaint the view (Windows software compositing
        can otherwise keep showing an older frame until the user clicks)."""
        if self.web is None:
            return
        if getattr(self, "_page_ready", False):
            self.web.page().runJavaScript("draw()")
        self.web.update()

    def _on_console(self, level, msg, line) -> None:
        if "error" in str(level).lower() or "Uncaught" in str(msg):
            self.console_errors.append(f"{msg} @{line}")

    def _style_changed(self, _i: int) -> None:
        self.tile_style = self.style_combo.currentData() or "osm"
        self.push_to_map()

    # ------------------------------------------------------------ lifecycle
    def set_status(self, text: str):
        if self.status_label.text() != text:
            self.status_label.setText(text)
            self.status_label.setToolTip(text)

    def on_shown(self):
        """Called whenever Map view opens."""
        if self.qth is None:
            saved = loc.load_default_location()
            if saved is not None:
                self.set_location(saved, session_only=False, ask_save=False)
            elif not self._prompted:
                self._prompted = True
                self.prompt_location(force=False)
                return
        self.refresh_scans()
        if not self._is_current():
            self.rebuild()
        else:
            QTimer.singleShot(0, self._nudge_repaint)

    def prompt_location(self, force: bool = False):
        dlg = LocationDialog(self, "Set your location" if self.qth is None else "Change location")
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        if getattr(dlg, "pick_requested", False) is True:
            self.set_on_map_button.setChecked(True)
            self.set_status("Click your exact spot on the map.")
        elif accepted and dlg.result_location:
            self._ask_save_default(dlg.result_location)
        elif self.qth is None:
            self.set_status("No location set. Click Change Location to choose one.")
        self.refresh_scans()
        if self.qth is not None:
            self.rebuild()

    def _ask_save_default(self, location: dict):
        box = QMessageBox(self)
        box.setWindowTitle("Save default location?")
        box.setText(f"Use {location['label']} as your location.\n\nSave it as your default location?")
        save = box.addButton("Save as default", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Just this session", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        self.set_location(location, session_only=box.clickedButton() is not save,
                          ask_save=False)

    def set_location(self, location: dict, session_only: bool = True, ask_save: bool = False):
        self.qth = {"lat": float(location["lat"]), "lon": float(location["lon"]),
                    "label": location.get("label") or f"{location['lat']:.5f}, {location['lon']:.5f}"}
        self.session_only = session_only
        if not session_only:
            loc.save_default_location(self.qth["lat"], self.qth["lon"], self.qth["label"])
        self.location_label.setText(f"Location: {self.qth['label']}" + (" (this session)" if session_only else ""))
        if not self._fcc_covers(self.qth):      # v3.8.4: keep the list for a nearby move
            self.fcc, self.fcc_info = [], {}
            self.load_fcc(refresh=False)
        self.rebuild()

    def _fcc_covers(self, qth: dict) -> bool:
        info = self.fcc_info or {}
        if not self.fcc or info.get("lat") is None or info.get("lon") is None:
            return False
        if int(round(info.get("radius_km", self.radius_km))) != int(round(self.radius_km)):
            return False
        return sdb.haversine_km(qth["lat"], qth["lon"], info["lat"], info["lon"]) <= sdb.NEARBY_CACHE_KM

    # ------------------------------------------------------------ data
    def _start_job(self, fn, done, failed):
        job = _Job(fn, self)
        job.done.connect(done)
        job.failed.connect(failed)
        job.finished.connect(lambda: self._jobs.remove(job) if job in self._jobs else None)
        self._jobs.append(job)
        job.start()

    def load_fcc(self, refresh: bool = False):
        if self.qth is None:
            return
        lat, lon, r = self.qth["lat"], self.qth["lon"], self.radius_km
        cached = None if refresh else sdb.load_cached_near(lat, lon, r)
        if cached is not None or not self.network_enabled:
            self._fcc_loaded(dict(cached, from_cache=True, stale=False, message="FCC data from local cache")
                             if cached else {"stations": [], "message": "No FCC data cached yet"})
            return
        self.set_status("Refreshing FCC data..." if refresh else "Loading FCC station data...")
        if refresh:
            self.refresh_wide()
        self.refresh_button.setEnabled(False)
        am_radius = max(r, 160.0)
        rec = self.scan_record or {}
        want_am = refresh and (rec.get("band") == "am" or rec.get("mode") == "am"
                               or sdb.load_cached_am_near(lat, lon, am_radius) is not None)

        def job():
            if want_am:       # Refresh FCC also renews the AM list
                try:
                    sdb.fetch_fcc_am(lat, lon, am_radius, refresh=True)
                except Exception:
                    pass
            return sdb.fetch_fcc(lat, lon, r, refresh=refresh)

        self._start_job(job, self._fcc_loaded, self._fcc_failed)

    def _fcc_loaded(self, data: dict):
        self.refresh_button.setEnabled(True)
        if self.qth and data.get("lat") is not None and data.get("lon") is not None and \
                sdb.haversine_km(self.qth["lat"], self.qth["lon"], data["lat"], data["lon"]) > sdb.NEARBY_CACHE_KM:
            return            # a slow download for a location the user has already left
        self.fcc = list(data.get("stations") or [])
        self.fcc_info = data
        self.set_status(data.get("message", ""))
        self.rebuild()

    def _fcc_failed(self, msg: str):
        self.refresh_button.setEnabled(True)
        self.set_status(msg + ". Check your connection or try Refresh FCC Data.")
        self.rebuild()

    def _scan_files_sig(self):
        try:
            d = scanner.scans_dir()
            return tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in d.glob("*.json")))
        except OSError:
            return ()

    def _signature(self):
        q = self.qth or {}
        try:
            hp = hist_mod.history_path()
            hsig = hp.stat().st_mtime_ns if hp.exists() else 0
        except OSError:
            hsig = 0
        return (q.get("lat"), q.get("lon"), str(self.scan_path or ""), id(self.fcc) if self.fcc else 0,
                len(self.fcc), self._scan_files_sig(), hsig)

    def _is_current(self) -> bool:
        return self._built_sig is not None and self._built_sig == self._signature()

    def refresh_scans(self, select_path=None):
        files_sig = self._scan_files_sig()
        if select_path is None and self._scans_sig == files_sig and self.scan_combo.count() > 0:
            return                      # nothing on disk changed: keep the current list
        self._scans_sig = files_sig
        scans = scanner.list_scans()
        keep = str(select_path or self.scan_path or "")
        self.scan_combo.blockSignals(True)
        self.scan_combo.clear()
        self.scan_combo.addItem("No scan selected", "")
        for s in scans:
            rec = s["record"]
            ts = rec.get("timestamp_iso", "")[:19].replace("T", " ")
            self.scan_combo.addItem(f"{ts}  {rec.get('scan_mode', '?')}  {len(rec.get('stations', []))} stations",
                                    str(s["path"]))
        idx = self.scan_combo.findData(keep) if keep else -1
        if idx < 0:
            # v3.7.2: start on "No scan selected"; older scans stay listed for manual choice.
            idx = 0
        self.scan_combo.setCurrentIndex(idx)
        self.scan_combo.blockSignals(False)
        self._fill_compare(scans)
        self._load_selected_scan()

    def _scan_chosen(self, _i: int):
        self._load_selected_scan()
        self.rebuild()

    def _load_selected_scan(self):
        data = self.scan_combo.currentData()
        self.scan_record, self.scan_path = None, None
        if data:
            try:
                self.scan_record = scanner.load_scan(data)
                self.scan_path = Path(data)
            except Exception:
                pass
        self._resolve_compare()

    def _am_stations(self) -> list:
        """FCC AM stations around the QTH (cache first; network fetch when allowed)."""
        lat, lon, r = self.qth["lat"], self.qth["lon"], max(self.radius_km, 160.0)
        cached = sdb.load_cached_am_near(lat, lon, r)
        if cached is None and self.network_enabled:
            try:
                cached = sdb.fetch_fcc_am(lat, lon, r)
            except Exception:
                cached = None
        return list((cached or {}).get("stations") or [])

    def rebuild(self):
        if self.qth is None:
            self.stations = []
            self.populate_table()
            return
        rec = self.scan_record
        if rec is not None and (rec.get("band") == "am" or rec.get("mode") == "am"):
            self.stations = prop.match_am_scan(rec, self._am_stations(), self.qth)
            self.apply_dx(self.stations)
        else:
            self.stations = prop.match_scan(rec, self.fcc, self.qth)
        if self.scan_record is not None and self.scan_path is not None:
            self.history = hist_mod.load_history()
            if hist_mod.ingest_scan(self.history, self.scan_path.name, self.scan_record,
                                    self.stations, self.qth):
                hist_mod.save_history(self.history)
        prop.apply_history(self.stations, self.history)
        for s in self.stations:
            s["status"] = prop.status_of(s)
        # Unconfirmed far candidates must not count as distance records.
        self.analysis = prop.analyze_propagation(
            [dict(s, distance_km=None, distance_mi=None, bearing_deg=None, dx=False) if s.get("distant") else s
             for s in self.stations], self.scan_record)
        self._refresh_views()
        self.populate_table()
        self.update_summary()
        self.push_to_map()
        self._built_sig = self._signature()
        self.rebuild_count += 1

    # ------------------------------------------------------------ table / details
    def _filter_changed(self, _i: int = 0) -> None:
        f = self.filter_combo.currentText()
        if f == HISTORY_VIEW:
            self.selected_id = None
            self._fit_token += 1
            self._show_views()
            return
        if f in ("All", "Unheard Nearby") and not self.layer_known.isChecked():
            self.layer_known.setChecked(True)      # showing unheard rows also shows their pins
        elif f == "Heard in Scan" and self.layer_known.isChecked():
            self.layer_known.setChecked(False)
        self.populate_table()
        self.push_to_map()

    def _known_toggled(self, on: bool) -> None:
        f = self.filter_combo.currentText()
        if on and f == "Heard in Scan":
            self.filter_combo.blockSignals(True)
            self.filter_combo.setCurrentText("All")
            self.filter_combo.blockSignals(False)
        elif not on and f in ("All", "Unheard Nearby"):
            self.filter_combo.blockSignals(True)
            self.filter_combo.setCurrentText("Heard in Scan")
            self.filter_combo.blockSignals(False)
        self.populate_table()
        self.push_to_map()

    def _passes_filter(self, s: dict) -> bool:
        f = self.filter_combo.currentText()
        if f == "Heard in Scan":
            return bool(s.get("heard"))
        if f == "Ever Heard":
            return bool(s.get("ever_heard") or s.get("heard"))
        if f == "Unheard Nearby":
            return not s.get("heard") and not s.get("ever_heard")
        return True

    def _sort_changed(self, col: int, order) -> None:
        if not self._filling:
            self._sort_col, self._sort_order = int(col), order

    def populate_table(self):
        t = self.table
        t.setUpdatesEnabled(False)
        h = t.horizontalHeader()
        if not self._filling and h.sortIndicatorSection() >= 0:
            self._sort_col, self._sort_order = h.sortIndicatorSection(), h.sortIndicatorOrder()
        self._filling = True
        t.setSortingEnabled(False)
        if self.view_mode() == "scan":
            rows = [s for s in self.stations if self._passes_filter(s)]
        else:
            rows = self.view_stations()
        t.setRowCount(len(rows))
        for r, s in enumerate(rows):
            vals = [
                (freq_text(s), s["freq_mhz"]),
                (call_text(s), None),
                (s.get("status", ""), (STATUS_ORDER.index(s.get("status")) if s.get("status") in STATUS_ORDER else 9)
                 + s.get("rank", 0) / 1000.0),
                ("" if s.get("snr_db") is None else f"{float(s['snr_db']):.1f}",
                 -999 if s.get("snr_db") is None else float(s["snr_db"])),
                ("" if s.get("distance_mi") is None else f"{s['distance_mi']:.0f}",
                 1e9 if s.get("distance_mi") is None else s["distance_mi"]),
                (loc.bearing_text(s.get("bearing_deg"), s.get("bearing_compass", "")),
                 1e9 if s.get("bearing_deg") is None else s["bearing_deg"]),
                (", ".join(x for x in (s.get("city"), s.get("state")) if x), None),
                self.delta_item(s),
            ]
            for c, (text, num) in enumerate(vals):
                it = NumItem(text) if num is not None else QTableWidgetItem(text)
                if num is not None:
                    it.setData(Qt.ItemDataRole.UserRole, float(num))
                if c == 0:
                    it.setData(Qt.ItemDataRole.UserRole + 1, s["id"])
                t.setItem(r, c, it)
        t.setSortingEnabled(True)
        t.sortItems(self._sort_col, self._sort_order)
        t.horizontalHeader().setSortIndicator(self._sort_col, self._sort_order)
        self._filling = False
        t.setUpdatesEnabled(True)

    def _station(self, sid: str | None) -> dict | None:
        for s in self.view_stations():
            if s["id"] == sid:
                return s
        return None

    def _row_id(self, row: int) -> str | None:
        it = self.table.item(row, 0)
        return it.data(Qt.ItemDataRole.UserRole + 1) if it is not None else None

    def _row_clicked(self, row: int, _c: int):
        self.select_station(self._row_id(row), focus=True)

    def _row_double_clicked(self, row: int, _c: int):
        self.selected_id = self._row_id(row)
        self._tune_selected()

    def select_station(self, sid: str | None, focus: bool = False):
        self.selected_id = sid
        s = self._station(sid)
        self.tune_button.setEnabled(s is not None)
        self.preset_button.setEnabled(s is not None)
        self._selection_changed(s)
        if self.preset_button.text() != "+ Preset":
            self.preset_button.setText("+ Preset")
        self.detail.setText(self.describe(s) if s else "Click a station pin or row for details.")
        if self.web is not None and sid:
            js = f"focusStation({json.dumps(sid)})" if focus else f"DATA.selected={json.dumps(sid)};draw()"
            self.web.page().runJavaScript(js)

    def describe(self, s: dict) -> str:
        def fmt(v, unit="", nd=1):
            return "n/a" if v in (None, "") else (f"{float(v):.{nd}f}{unit}" if isinstance(v, (int, float)) else f"{v}{unit}")
        name = s.get("callsign") or "Unmatched scan hit"
        if is_am(s):
            lines = [f"<b>{name}</b> &nbsp; {freq_text(s)} kHz AM &nbsp; <i>{s.get('status', '')}</i>"]
        else:
            lines = [f"<b>{name}</b> &nbsp; {s['freq_mhz']:.1f} MHz &nbsp; <i>{s.get('status', '')}</i>"]
        place = ", ".join(x for x in (s.get("city"), s.get("state")) if x)
        if place:
            lines.append(place)
        if s.get("distance_km") is not None:
            lines.append(f"Distance: {s['distance_mi']:.1f} mi ({s['distance_km']:.1f} km) &nbsp; "
                         f"Bearing: {loc.bearing_text(s['bearing_deg'], s['bearing_compass'])}")
            loop = getattr(self, "loop_overlay", None)
            if loop and loop["enabled"] and is_am(s):
                off = loc.angle_off_loop(s["bearing_deg"], loop["angle"])
                where = "near the peak" if off <= 30 else ("near the NULL" if off >= 60 else "partly off peak")
                lines.append(f"Loop: {off:.0f}&deg; off the peak axis, {where}")
        lines.append(f"ERP: {fmt(s.get('erp_kw'), ' kW')} &nbsp; HAAT: {fmt(s.get('haat_m'), ' m', 0)} &nbsp; "
                     f"Class: {s.get('station_class') or 'n/a'} / {s.get('service') or 'n/a'}")
        if s.get("band") == "am":
            lines.append(f"Day power: {fmt(s.get('day_power_kw'), ' kW')} &nbsp; "
                         f"Night power: {fmt(s.get('night_power_kw'), ' kW')} &nbsp; "
                         f"{s.get('class_label') or ''}")
        if s.get("pi_expected"):
            lines.append(f"Expected RDS PI: {s['pi_expected']}")
        if s.get("heard"):
            lines.append(f"Scan SNR: {fmt(s.get('snr_db'), ' dB')} &nbsp; Quality: {s.get('quality') or ''}"
                         + (f" &nbsp; match: {s.get('match')} ({s.get('match_confidence')})" if s.get("match") else ""))
            rds = [x for x in (f"PS {s['rds_ps']}" if s.get("rds_ps") else "",
                               f"PI {s['rds_pi']}" if s.get("rds_pi") else "",
                               f"RT {s['rds_rt']}" if s.get("rds_rt") else "") if x]
            if rds:
                lines.append("RDS: " + " | ".join(rds))
            if s.get("dx"):
                lines.append("<b>DX</b>: unusually distant catch")
        alts = s.get("alternates") or []
        if alts:
            txt = "; ".join(
                f"{a.get('callsign') or '?'}"
                + (f" ({', '.join(x for x in (a.get('city'), a.get('state')) if x)}"
                   + (f", {a['distance_mi']:.0f} mi)" if a.get('distance_mi') is not None else ")")
                   if (a.get('city') or a.get('state') or a.get('distance_mi') is not None) else "")
                for a in alts[:6])
            lines.append(f"Other stations on {freq_text(s, unit=True)}: {txt}")
        lines += self.describe_extra(s)
        h = s.get("history")
        if h:
            lines.append(f"History: heard {h.get('times_heard', 0)}x, best SNR {fmt(h.get('best_snr_db'), ' dB')}, "
                         f"last {str(h.get('last_heard', ''))[:16].replace('T', ' ')}")
        return "<br>".join(lines)

    def _tune_selected(self):
        s = self._station(self.selected_id)
        if not s:
            return
        if self.view_mode() == "history" and s.get("settings"):
            self.restore_requested.emit(float(s["freq_mhz"]), s.get("callsign") or "", dict(s["settings"]))
        else:
            self.tune_requested.emit(float(s["freq_mhz"]), s.get("callsign") or "")

    def _preset_selected(self):
        s = self._station(self.selected_id)
        if s:
            label = s.get("callsign") or s.get("rds_ps") or f"{'AM' if is_am(s) else 'FM'} {freq_text(s)}"
            self.preset_requested.emit(float(s["freq_mhz"]), label)
            self.preset_button.setText("Saved")

    def update_summary(self):
        a = self.analysis or {}
        if not a:
            return
        parts = [f"Heard: {a.get('heard_count', 0)}",
                 f"Max distance: {'n/a' if a.get('max_distance_mi') is None else str(a['max_distance_mi']) + ' mi'}",
                 f"Avg SNR: {'n/a' if a.get('avg_snr_db') is None else str(a['avg_snr_db']) + ' dB'}",
                 f"Best direction: {a.get('best_direction') or 'n/a'}",
                 f"Weakest direction: {a.get('weakest_direction') or 'n/a'}"]
        dx = a.get("dx") or []
        parts.append("DX: " + (", ".join(f"{d['callsign'] or freq_text(d, unit=True)} {d['distance_mi']:.0f} mi" for d in dx)
                               if dx else "none"))
        text = "  |  ".join(parts)
        if self.summary_label.text() != text:
            self.summary_label.setText(text)

    # ------------------------------------------------------------ map bridge
    def map_data(self) -> dict:
        qth = self.qth or {"lat": 39.5, "lon": -98.35, "label": ""}   # view centre only, never saved
        return {
            "qth": qth,
            "online": self.online_tiles,
            "style": self.tile_style,
            "set_location_mode": self.set_location_mode,
            "loop": dict(self.loop_overlay),
            "selected": self.selected_id,
            "has_location": self.qth is not None,
            "has_scan": self.scan_record is not None,
            "layers": {"known": self.layer_known.isChecked(), "heard": self.layer_heard.isChecked(),
                       "rays": self.layer_rays.isChecked(), "overlay": self.layer_overlay.isChecked()},
            "view": self.view_mode(),
            "fit": self._fit_token,
            "stations": [dict({k: s.get(k) for k in ("id", "callsign", "freq_mhz", "lat", "lon", "heard",
                                                     "status", "dx", "distant", "confirmed")},
                              label=call_text(s) if s.get("callsign") else "",
                              freq_label=freq_text(s), freq_unit=freq_text(s, unit=True),
                              bearing_label=loc.bearing_text(s.get("bearing_deg"), s.get("bearing_compass", "")),
                              distance_mi=s.get("distance_mi")) for s in self.view_stations()],
            "propagation": {"sectors": (self.analysis or {}).get("sectors", [])},
        }

    def map_html(self) -> str:
        html = (Path(__file__).parent / "map_page.html").read_text(encoding="utf-8")
        return html.replace("__DATA__", json.dumps(self.map_data()))

    def push_to_map(self, *_):
        if self.web is None:
            return
        if not getattr(self, "_loaded", False):
            self._loaded = True
            self._page_ready = False
            self.web.loadFinished.connect(self._on_page_loaded)
            try:
                self.tile_server = MapTileServer(self.map_html)
                self.web.load(QUrl(self.tile_server.url))
            except Exception:
                self.tile_server = None
                self.web.setHtml(self.map_html(), QUrl("https://map.local/"))
        elif getattr(self, "_page_ready", False):
            self._send_data()

    def _send_data(self):
        self.web.page().runJavaScript(f"setData({json.dumps(self.map_data())})")

    def _on_page_loaded(self, _ok: bool):
        self._page_ready = True
        self._send_data()

    def _tiles_toggled(self, on: bool):
        self.online_tiles = bool(on)
        self.push_to_map()

    def _toggle_set_mode(self, on: bool):
        self.set_location_mode = bool(on)
        # v3.8.3: show aerial imagery while picking, then go back to the chosen style.
        if on and self._style_before_pick is None:
            self._style_before_pick = self.tile_style
            self.style_combo.setCurrentIndex(self.style_combo.findData("satellite"))
        elif not on and self._style_before_pick is not None:
            previous, self._style_before_pick = self._style_before_pick, None
            if self.tile_style == "satellite":
                self.style_combo.setCurrentIndex(max(0, self.style_combo.findData(previous)))
        self.push_to_map()

    # ------------------------------------------------------------ loop overlay (v3.8.3)
    def set_loop(self, angle: float, enabled: bool | None = None) -> None:
        self.loop_spin.setValue(int(round(angle)) % 180)
        self.loop_check.setChecked(True if enabled is None else bool(enabled))

    def _loop_changed(self, *_a) -> None:
        self.loop_overlay = {"enabled": self.loop_check.isChecked(), "angle": float(self.loop_spin.value())}
        loc.save_loop_overlay(self.loop_overlay["enabled"], self.loop_overlay["angle"])
        s = self._station(self.selected_id)
        if s:
            self.detail.setText(self.describe(s))
        self.push_to_map()

    def _center(self):
        if self.web is not None:
            self.web.page().runJavaScript("centerQth()")

    def handle_map_message(self, msg: str):
        if msg.startswith("pin:"):
            self.select_station(msg[4:], focus=False)
        elif msg.startswith("menu:"):
            self.select_station(msg[5:], focus=False)
            s = self._station(msg[5:])
            if s and self.hunt:
                self.rule_out_selected()          # right-click a candidate: rule out / restore
            elif s:
                self.start_hunt(float(s["freq_mhz"]))
        elif msg.startswith("setloc:"):
            try:
                lat, lon = (float(x) for x in msg[7:].split(","))
            except ValueError:
                return
            self.set_on_map_button.setChecked(False)
            self._ask_save_default({"lat": lat, "lon": lon, "label": f"{lat:.5f}, {lon:.5f}"})

    def _on_title(self, title: str):
        msg = title.split("|")[0]
        if msg.startswith(("pin:", "setloc:", "menu:")):
            self.handle_map_message(msg)

    # ------------------------------------------------------------ scanning (v3.7.2)
    def is_scanning(self) -> bool:
        return self.scan_thread is not None and self.scan_thread.isRunning()

    def scan_settings(self):
        if self.scan_settings_provider is not None:
            try:
                return self.scan_settings_provider()
            except Exception:
                pass
        kind = "sim" if os.environ.get("RADIO_BROWSER_SOURCE", "").lower() == "sim" else "rtlsdr"
        return kind, ("auto", 0.0), float(self.threshold_spin.value())

    def _band_changed(self, _i: int = 0) -> None:
        name = self.band_combo.currentData()
        for preset in scanner.BAND_PRESETS:
            if preset[0] == name:
                _n, mod, lo, hi, step = preset
                self._preset_step = step
                self.mod_combo.blockSignals(True)
                self.mod_combo.setCurrentIndex(max(0, self.mod_combo.findData(mod)))
                self.mod_combo.blockSignals(False)
                for sp, v in ((self.start_spin, lo), (self.end_spin, hi)):
                    sp.blockSignals(True)
                    sp.setValue(v)
                    sp.blockSignals(False)
                return
        self._preset_step = None     # Custom: keep whatever the user entered

    def _spectrum_band_clicked(self, band) -> None:
        """A known band on the map spectrum bar was clicked: load it into the scan controls."""
        from modules.map_spectrum_bar import fmt_range
        _label, lo, hi, preset, mod, name = band
        if preset and self.band_combo.findData(preset) >= 0:
            self.band_combo.setCurrentIndex(self.band_combo.findData(preset))
            self._band_changed()
        else:
            self.mod_combo.blockSignals(True)
            self.mod_combo.setCurrentIndex(max(0, self.mod_combo.findData(mod)))
            self.mod_combo.blockSignals(False)
            for sp, v in ((self.start_spin, lo), (self.end_spin, hi)):
                sp.blockSignals(True)
                sp.setValue(v)
                sp.blockSignals(False)
            self._preset_step = None
            i = self.band_combo.findData("Custom")
            self.band_combo.blockSignals(True)
            self.band_combo.setCurrentIndex(i)
            self.band_combo.blockSignals(False)
        self.selected_spectrum_band = band
        self.band_action_label.setText(f"Selected: {name} ({fmt_range(lo, hi)})")
        self.band_quick_button.setVisible(True)
        self.band_deep_button.setVisible(True)

    def _modulation_edited(self, _i: int = 0) -> None:
        """Picking a modulation loads its default Start/End, then marks the band Custom
        (or the matching preset, e.g. NFM -> 2m Ham)."""
        p = scanner.MODULATIONS.get(self.mod_combo.currentData() or "WBFM", scanner.MODULATIONS["WBFM"])
        for sp, key in ((self.start_spin, "start_mhz"), (self.end_spin, "end_mhz")):
            sp.blockSignals(True)
            sp.setValue(p[key])
            sp.blockSignals(False)
        self._preset_step = None
        mod, lo, hi = self.scan_range()
        match = next((pr[0] for pr in scanner.BAND_PRESETS
                      if pr[1] == mod and abs(pr[2] - lo) < 1e-6 and abs(pr[3] - hi) < 1e-6), "Custom")
        self.band_combo.blockSignals(True)
        self.band_combo.setCurrentIndex(self.band_combo.findData(match))
        self.band_combo.blockSignals(False)
        if match != "Custom":
            self._preset_step = next(pr[4] for pr in scanner.BAND_PRESETS if pr[0] == match)

    def _range_edited(self, *_a) -> None:
        """Manual edits to Start / End / Modulation switch the Band preset to Custom."""
        mod, lo, hi = self.scan_range()
        for preset in scanner.BAND_PRESETS:
            if preset[0] == self.band_combo.currentData() and preset[1] == mod \
                    and abs(preset[2] - lo) < 1e-6 and abs(preset[3] - hi) < 1e-6:
                return
        if self.band_combo.currentData() != "Custom":
            i = self.band_combo.findData("Custom")
            self.band_combo.blockSignals(True)
            self.band_combo.setCurrentIndex(i)
            self.band_combo.blockSignals(False)
            self._preset_step = None

    def scan_range(self) -> tuple:
        return (self.mod_combo.currentData() or "WBFM", float(self.start_spin.value()),
                float(self.end_spin.value()))

    def start_scan(self, mode: str) -> bool:
        if self.is_scanning():
            return False
        if self.external_scan_running is not None and self.external_scan_running():
            self.set_status("A scan is already running in Scan view.")
            return False
        self.exit_hunt()                 # v3.8.6: a new scan shows the normal map again
        kind, gain, threshold = self.scan_settings()
        self.scan_started.emit(kind)            # window releases the dongle first
        factory = None
        lib = getattr(self, "library_factory", None)
        if kind == "rtlsdr" and lib is not None:
            factory = lambda: scanner.RtlScanSource(lib)  # noqa: E731
        mod, start, end = self.scan_range()
        preset = self.band_combo.currentData()
        th = scanner.ScanThread(mode, kind, gain, threshold, source_factory=factory, parent=self,
                                modulation=mod, start_mhz=start, end_mhz=end,
                                step_mhz=getattr(self, "_preset_step", None),
                                band_name=None)
        self.scan_thread = th
        self._scan_mode = mode
        self._scan_hits = set()
        th.progress.connect(self._scan_progress)
        th.hit_found.connect(self._scan_hit)
        th.finished_scan.connect(self._scan_finished)
        th.failed.connect(self._scan_failed)
        th.cancelled.connect(self._scan_cancelled)
        th.finished.connect(self._scan_thread_done)
        self._set_scan_busy(True)
        self.scan_progress.setValue(0)
        self.set_status(f"{mode.capitalize()} scan starting ({'RTL-SDR' if kind == 'rtlsdr' else 'Simulated RF'})...")
        th.start()
        return True

    def _set_scan_busy(self, busy: bool) -> None:
        self.quick_scan_button.setEnabled(not busy)
        self.threshold_spin.setEnabled(not busy)
        self.deep_scan_button.setEnabled(not busy)
        self.cancel_scan_button.setEnabled(busy)
        self.scan_combo.setEnabled(not busy)
        self.scan_progress.setVisible(busy)

    def cancel_scan(self) -> None:
        if self.scan_thread is not None:
            self.scan_thread.cancel()
            self.set_status("Cancelling scan...")

    def _scan_progress(self, text: str, frac: float) -> None:
        self.scan_progress.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        self.set_status(text if "found" in text else f"{text}  {len(self._scan_hits)} stations found")

    def _scan_hit(self, st: dict) -> None:
        self._scan_hits.add(round(float(st.get("freq_mhz", 0.0)), 1))

    def _scan_finished(self, record: dict, path: str) -> None:
        self.last_scan_path = path or None
        self.scan_progress.setValue(1000)
        n = len(record.get("stations", []))
        # Show the new scan: refresh the list, select it, update history and redraw.
        self.scan_path = Path(path) if path else self.scan_path
        self._scans_sig = None
        self.refresh_scans(select_path=path or None)
        self._built_sig = None
        self.rebuild()
        self.set_status(f"{record.get('scan_mode', '').capitalize()} scan done: {n} stations found"
                        + (f", saved {Path(path).name}" if path else ""))

    def _scan_failed(self, msg: str) -> None:
        self._scan_end_status = f"Scan failed: {msg}"

    def _scan_cancelled(self) -> None:
        self._scan_end_status = "Scan cancelled"

    def _scan_thread_done(self) -> None:
        self.scan_thread = None
        self._set_scan_busy(False)
        end = getattr(self, "_scan_end_status", None)
        if end:
            self.set_status(end)
            self._scan_end_status = None
        self.scan_ended.emit()

    def shutdown(self):
        if self.scan_thread is not None:
            self.scan_thread.cancel()
            self.scan_thread.wait(5000)
        for j in list(self._jobs):
            j.wait(3000)
        if self.tile_server is not None:
            self.tile_server.stop()
            self.tile_server = None


class _MapWebView(QWebEngineView if HAVE_WEB else QWidget):
    console_message = Signal(str, str, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        if HAVE_WEB:
            page = _MapPage(self)
            page.console_message.connect(self.console_message)
            self.setPage(page)


if HAVE_WEB:
    from PySide6.QtWebEngineCore import QWebEnginePage

    class _MapPage(QWebEnginePage):
        console_message = Signal(str, str, int)

        def javaScriptConsoleMessage(self, level, message, line, source):  # noqa: N802
            self.console_message.emit(str(level), str(message), int(line))

