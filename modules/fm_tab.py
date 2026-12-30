"""Commercial FM radio tab (rf.fm.<freq>).

Five panels (Simulated RF by default, or a live RTL-SDR):
  1. Tuner header   - frequency readout, +/-0.2 MHz steps, Start/Stop, Mute, source
  2. Spectrum and click-to-tune scrolling waterfall (modules/waterfall.py)
  3. Signal and audio strip - SNR / S-meter, volume, RF gain, MONO/STEREO
  4. Station presets bar (modules/presets.py)
  5. RDS info slot (decoder arrives with Module #6)

Out of the box the tab runs on a simulated FM band so everything is alive
before the RTL-SDR hookup exists.
"""

from __future__ import annotations

import os

import numpy as np

from pathlib import Path

from PySide6.QtCore import QEvent, QRect, QTimer, Qt, Signal
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit, QToolTip
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from modules.station_settings import SettingsTracker
from modules.base import RadioTabWidget, register_module
from modules.fm_utils import (
    FM_STEP_MHZ,
    fmt_mhz,
    s_meter_text,
    step_fm_mhz,
)
from modules.presets import PresetStore
from modules.audio_out import AudioOutput
from modules.audio_delay import AudioDelay, DEFAULT_MAX_DELAY_S
from modules.audio_fx import AudioChain, make_params
from modules.audio_settings import AudioPresetStore, AudioSettingsDialog
from modules.live_fm import LIVE_SPAN_HZ
from modules.settings import Settings
from modules.rds import RdsBitDecoder, SimRdsFeeder
from modules.wbfm import (DEFAULT_BANDWIDTH_HZ, LEGACY_BANDWIDTH_HZ, STEREO_MIN_BANDWIDTH_HZ,
                          clamp_bandwidth)
from modules.fm_reception import simulated_gain_point
from modules.sdr_devices import detect_active_sdr as detect_rtlsdr
from modules.rtlsdr_worker import RtlSdrWorker
from modules.rtlsdr_source import RtlSdrError
from modules.iq_replay import FileIqLibrary, read_info
from modules.audio_waterfall import AudioWaterfallWidget, WaterfallPanel
from modules.recording_log import (RecordingLog, gain_text, hz_or_off, loop_orientation_text, on_off,
                                   settings_path)
from modules.recorder import (IQ_WARNING, IqRecorder, RecorderError, WavRecorder, fmt_elapsed,
                              fmt_size, make_path, recordings_dir)
from modules.wbfm import FS_IN, OFFSET_HZ
from version import APP_NAME, __version__
from modules.fm_reception import (DEFAULT_EDGE_HZ, EDGE_MAX_HZ, EDGE_MIN_HZ, PpmEstimator,
                                  StereoBlend, choose_best_gain, clamp_edge, edges_text,
                                  simulated_gain_point, sweep_steps)
from modules.iq_replay import GAIN_STEPS_DB
from modules.radio_settings import RadioSettingsDialog
from modules.static_detect import AutoWidthController, StaticDetector, fit_edges, plan_fit
import time
from PySide6.QtWidgets import QCheckBox, QFileDialog
from modules.waterfall import (
    DEFAULT_SPAN_MHZ,
    SimulatedFmSource,
    WaterfallWidget,
    estimate_snr,
)
from rf_router import RfTarget, format_rf_address, parse_address

SOURCE_SIM = "sim"
SOURCE_RTL = "rtlsdr"
SOURCE_FILE = "iqfile"
LIVE_SOURCES = (SOURCE_RTL, SOURCE_FILE)    # sources that run through RtlSdrWorker
SOURCE_LABELS = {
    SOURCE_SIM: "Simulated RF (Demo)",
    SOURCE_RTL: "RTL-SDR (Live)",
    SOURCE_FILE: "IQ file replay (.cu8)...",
}

GAIN_MAX_DB = 49.6
GAIN_DEFAULT_DB = 28.0
SNR_METER_MAX = 60
STEREO_ON_DB = 32.0
STEREO_OFF_DB = 26.0
PAUSED_TEXT = "Paused: another tab is using the radio. Select this tab to resume."
PAUSED_MONITOR_TEXT = "Paused: the monitor view is using the radio."
RDS_WAITING_TEXT = "Listening for RDS (station name and RadioText)..."

STYLE = """
#fmTab { background: #0e1218; }
#fmTab QLabel { background: transparent; color: #e6e9ef; border: none; }
#fmTab QLabel[role="muted"] { color: #8b94a3; }
#fmTab QLabel[role="caption"] { color: #6f7a8a; font-size: 11px; font-weight: 600; }
#fmTab QLabel[role="value"] { color: #e6e9ef; font-size: 14px; }
#fmTab QLabel[role="waiting"] { color: #6f7a8a; font-style: italic; }
#fmTab QLabel[role="ps"] { color: #f2f5fa; font-size: 24px; font-weight: 700; letter-spacing: 1px; }
#fmTab QLabel[role="rt"] { color: #c9d1dc; font-size: 14px; }
#fmTab QLabel[role="small"] { color: #8b94a3; font-size: 11px; }
#fmTab QFrame#card { background: #161c25; border: 1px solid #252d3a; border-radius: 10px; }
#fmTab QFrame#sep { background: #252d3a; border: none; max-width: 1px; min-width: 1px; }
#fmTab QPushButton {
    background: #222b38; color: #e6e9ef; border: 1px solid #323d4d;
    border-radius: 6px; padding: 7px 14px;
}
#fmTab QPushButton:hover { background: #2a3546; }
#fmTab QPushButton:pressed { background: #1b2330; }
#fmTab QPushButton:disabled { color: #566070; background: #1a2029; border-color: #262e3a; }
#fmTab QPushButton:checked { background: #1d6a99; border-color: #2fb7ff; color: #ffffff; }
#fmTab QPushButton#runButton[running="true"] { background: #6e2230; border-color: #d8495c; color: #ffffff; }
#fmTab QPushButton#runButton[running="false"] { background: #1c6b45; border-color: #35c27d; color: #ffffff; }
#fmTab QPushButton#muteButton:checked { background: #7a5410; border-color: #e0a030; color: #ffffff; }
#fmTab QPushButton#saveButton { background: #1d3a52; border-color: #2c6f9c; }
#fmTab QPushButton#saveButton:hover { background: #24495f; }
#fmTab QComboBox {
    background: #222b38; color: #e6e9ef; border: 1px solid #323d4d;
    border-radius: 15px; padding: 6px 16px; min-width: 260px;
}
#fmTab QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: center right;
    width: 30px; border: none; background: transparent;
}
#fmTab QComboBox::down-arrow { image: url("@ARROW@"); width: 12px; height: 8px; margin-right: 6px; }
#fmTab QComboBox QAbstractItemView {
    background: #1b232e; color: #e6e9ef; border: 1px solid #323d4d;
    selection-background-color: #1d6a99; outline: 0;
}
#fmTab QSlider { min-height: 22px; background: transparent; }
#fmTab QSlider::groove:horizontal { height: 6px; background: #2a3342; border: none; border-radius: 3px; }
#fmTab QSlider::add-page:horizontal { background: #2a3342; border-radius: 3px; }
#fmTab QSlider::sub-page:horizontal { background: #2fb7ff; border-radius: 3px; }
#fmTab QSlider::handle:horizontal {
    background: #e6e9ef; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
}
#fmTab QSlider[dim="true"]::sub-page:horizontal { background: #55606f; }
#fmTab QSlider::sub-page:horizontal:disabled { background: #3a4454; }
#fmTab QSlider::handle:horizontal:disabled { background: #6b7585; }
#fmTab QProgressBar { background: #2a3342; border: none; border-radius: 5px; max-height: 10px; min-height: 10px; }
#fmTab QProgressBar::chunk {
    border-radius: 5px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1fa3ff, stop:0.65 #38e0a0, stop:1 #f5c542);
}
#fmTab QCheckBox { color: #e6e9ef; spacing: 8px; background: transparent; }
#fmTab QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #4a5568; border-radius: 4px; background: #1b232e; }
#fmTab QCheckBox::indicator:checked { background: #2fb7ff; border-color: #2fb7ff; }
#fmTab QLabel#stereoBadge {
    border-radius: 5px; padding: 3px 10px; font-weight: 700; font-size: 12px;
    background: #222b38; color: #6f7a8a;
}
#fmTab QLabel#stereoBadge[state="stereo"] { background: #14573a; color: #7dffc0; }
#fmTab QLabel#stereoBadge[state="mono"] { background: #5a4510; color: #ffd36b; }
#fmTab QLabel#clipBadge { border-radius: 4px; padding: 1px 6px; font-size: 11px; color: #6f7a8a; }
#fmTab QLabel#clipBadge[state="ok"] { color: #7dffc0; }
#fmTab QLabel#clipBadge[state="clip"] { background: #6b1f1f; color: #ffb3b3; font-weight: 700; }
#fmTab QPushButton#delayNudge { padding: 2px 4px; }
#fmTab QPushButton#delayPause, #fmTab QPushButton#delayLive { padding: 2px 6px; }
#fmTab QLabel#delayBadge { border-radius: 4px; padding: 1px 6px; font-size: 11px; font-weight: 700; }
#fmTab QLabel#delayBadge[state="live"] { background: #14573a; color: #7dffc0; }
#fmTab QLabel#delayBadge[state="delayed"] { background: #1d4f91; color: #d6e8ff; }
#fmTab QLabel#delayBadge[state="buffering"] { background: #5a4510; color: #ffd36b; }
#fmTab QLabel#delayBadge[state="paused"] { background: #3a3f4b; color: #e0c27a; }
#fmTab QLabel#eqBadge { border-radius: 4px; padding: 1px 6px; font-size: 11px; font-weight: 700; }
#fmTab QLabel#eqBadge[state="off"] { background: #222b38; color: #8a94a6; }
#fmTab QLabel#eqBadge[state="idle"] { background: #222b38; color: #8a94a6; }
#fmTab QLabel#eqBadge[state="on"] { background: #1d4f91; color: #d6e8ff; }
#fmTab QLabel#eqBadge[state="active"] { background: #14573a; color: #7dffc0; }
#fmTab QLabel#eqBadge[state="clean"] { background: #3a3f4b; color: #d0d5df; }
#fmTab QLabel#eqBadge[state="unstable"] { background: #6b3a12; color: #ffc58a; }
#fmTab QLabel#stereoBadge[state="blend"] { background: #1d4f91; color: #d6e8ff; }
#fmTab QLabel#stereoBadge[state="weak"] { background: #5a4510; color: #ffd36b; }
#fmTab QScrollArea { background: transparent; border: none; }
#fmTab QWidget#presetHost { background: transparent; }
QMenu { background: #1b232e; color: #e6e9ef; border: 1px solid #323d4d; }
QMenu::item:selected { background: #1d6a99; }
"""


_ARROW_PATH = (Path(__file__).parent / "assets" / "arrow_down.svg").as_posix()
STYLE = STYLE.replace("@ARROW@", _ARROW_PATH)


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _label(text: str = "", role: str | None = None) -> QLabel:
    label = QLabel(text)
    if role:
        label.setProperty("role", role)
    return label


def _set_style(widget: QWidget, style: str) -> None:
    """setStyleSheet only when it changes: every call re-polishes the widget and
    invalidates layouts, and doing that on each resize can feed a resize/layout loop."""
    if widget.property("_rb_style") != style:
        widget.setProperty("_rb_style", style)
        widget.setStyleSheet(style)


def _set_text(label: QLabel, text: str) -> None:
    if label.text() != text:
        label.setText(text)


def _set_tip(widget: QWidget, tip: str) -> None:
    if widget.toolTip() != tip:
        widget.setToolTip(tip)


def _card() -> QFrame:
    frame = QFrame()
    frame.setObjectName("card")
    return frame

OPTIMIZE_GAIN_TIP = "Sweep the RF gain and keep the best SNR"


class FmRadioTab(RadioTabWidget):
    """Native tab for commercial FM broadcast stations."""

    FRAME_INTERVAL_MS = 66  # about 15 waterfall rows per second
    detect_rtlsdr = staticmethod(detect_rtlsdr)
    default_live_library_factory = None     # tests inject a fake dongle here
    gain_sweep_progress = Signal(object)
    gain_sweep_finished = Signal(object)
    ppm_estimate_done = Signal(object)
    radio_caps_changed = Signal(object)
    bias_tee_on = False                     # app-wide, never saved: always starts off

    def __init__(self, target: RfTarget, parent: QWidget | None = None,
                 preset_store: PresetStore | None = None,
                 auto_start: bool = True, settings: Settings | None = None) -> None:
        super().__init__(target, parent)
        self._rds_ps = ""
        self._sim_rds = None
        self._sim_rds_key = None
        self._wheel_accum = 0
        self._retune_pending = False
        self.settings = settings if settings is not None else Settings()
        saved_bw = self.settings.get("fm_bandwidth_hz", DEFAULT_BANDWIDTH_HZ)
        if saved_bw == LEGACY_BANDWIDTH_HZ and not self.settings.get("fm_filter_v35"):
            saved_bw = DEFAULT_BANDWIDTH_HZ     # the old 200 kHz default clipped FM sidebands
        self._bandwidth_hz = clamp_bandwidth(saved_bw)
        self._clip = None                       # ADC clipped share (live), None = unknown
        self._clip_state = ""
        self._clip_warned = False
        self._edges = self._load_edges()
        mode = self.settings.get("fm_eq_mode")
        if mode not in ("off", "auto", "on"):
            # v3.5.1: Auto is the default. Someone who switched the v3.5 EQ on keeps it On.
            mode = "on" if self.settings.get("fm_equalizer", False) else "auto"
        self._eq_mode = mode
        self._eq_on = mode != "off"
        self._eq_state = "off" if mode == "off" else ("on" if mode == "on" else "clean")
        self._auto_width = bool(self.settings.get("fm_auto_width", False))
        self._auto_ctl = AutoWidthController()
        self._auto_static = None
        self._setting_edges = False
        self._blend_on = bool(self.settings.get("fm_stereo_blend", True))
        try:
            self._ppm = int(self.settings.get("rtl_ppm", 0) or 0)
        except (TypeError, ValueError):
            self._ppm = 0
        self._caps = {"bias_tee": False, "ppm": False,
                      "bias_tee_note": "Start the radio on the RTL-SDR to check bias-tee support."}
        self._static: StaticDetector | None = None
        self._static_count = 0
        self._static_report = None
        self._static_summary = ""
        self._sim_blend = StereoBlend()
        self._sweeping = False
        self._sim_sweep = None
        self._sim_sweep_timer = QTimer(self)
        self._sim_sweep_timer.setInterval(120)
        self._sim_sweep_timer.timeout.connect(self._sim_sweep_step)
        self._ppm_est: PpmEstimator | None = None
        self._ppm_last_t = None
        self._radio_dialog = None
        self.audio_store = AudioPresetStore(self.settings)
        self.audio_chain = AudioChain(self.audio_store.last_params())
        self.audio_dialog = None
        self.presets = preset_store if preset_store is not None else PresetStore()
        self._sim = SimulatedFmSource()
        self._source_key = SOURCE_SIM
        self._source_before_file = SOURCE_SIM
        self._iq_path: str | None = None        # recorded .cu8 chosen for replay
        self._wav_rec: WavRecorder | None = None
        self._iq_rec: IqRecorder | None = None
        self._rec_freq: int | None = None
        self._rec_last = ""                     # last saved file, shown until the next recording
        self._device_desc = ""
        self._rec_log: RecordingLog | None = None
        self._rec_timer = QTimer(self)
        self._rec_timer.setInterval(500)
        self._rec_timer.timeout.connect(self._update_rec_ui)
        self._running = False
        self._muted = False
        self._snr = 0.0
        self._snr_primed = False
        self._stereo = False
        self._prefilled = False
        # Live RTL-SDR state. live_library_factory / audio sink are injectable for tests.
        self.live_library_factory = type(self).default_live_library_factory
        self._suspended = False             # another tab / the monitor owns the dongle
        self._worker: RtlSdrWorker | None = None
        self._live_generation = 0
        self._live_active = False
        self._pilot_stereo = False
        self._device_gains: list[float] = []
        self._audio_note = ""
        self.audio = AudioOutput(self)
        self.audio_delay = AudioDelay(DEFAULT_MAX_DELAY_S)
        self.preset_buttons: dict[float, QPushButton] = {}

        self._timer = QTimer(self)
        self._timer.setInterval(self.FRAME_INTERVAL_MS)
        self._timer.timeout.connect(self.tick)

        self.setObjectName("fmTab")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(STYLE)
        self._build_ui()
        self.waterfall.frequency_clicked.connect(self.tune_to_mhz)
        self.waterfall.set_bandwidth_hz(self._bandwidth_hz)
        if self._edges[0] != self._edges[1]:
            self.waterfall.set_edges_hz(*self._edges)
        self.waterfall.bandwidth_changed.connect(self._on_bandwidth_changed)
        self.waterfall.bandwidth_committed.connect(self._on_bandwidth_committed)
        self.waterfall.edges_changed.connect(self._on_edges_changed)
        self.waterfall.edges_committed.connect(self._on_edges_committed)
        self.waterfall.edges_user_changed.connect(self._on_edges_user_changed)
        self._sync_edge_spins()
        self._update_eq_label()
        self._update_blend_label(None)
        self._retune_timer = QTimer(self)
        self._retune_timer.setSingleShot(True)
        self._retune_timer.setInterval(150)
        self._retune_timer.timeout.connect(self._flush_retune)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._diag_timer = QTimer(self)
        self._diag_timer.setInterval(500)
        self._diag_timer.timeout.connect(self.update_diagnostics)
        if os.environ.get("RADIO_BROWSER_DIAG", "") == "1":
            self.diag_button.setChecked(True)

        self._apply_frequency()
        self._rebuild_presets()
        self._update_gain_ui()
        self._update_volume_ui()
        self.clear_rds()
        self._update_signal_ui()
        self.tracker = SettingsTracker(self._tracker_key, self.station_snapshot, self)   # v3.8.6
        if self._want_live_by_default():
            self.set_source(SOURCE_RTL)      # a dongle is present: new tabs go live
        if auto_start:
            self.start_stream()
        else:
            self._update_run_ui()
            self.set_status("Stopped. Press Start to run the simulated band.")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # v3.6: the tab body lives inside a borderless scroll area, so on short screens
        # (laptop + Windows taskbar) nothing at the bottom (RDS RadioText) is cut off.
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setObjectName("fmScroll")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet(
            "#fmScroll { background: #1e2128; border: none; }"
            "#fmScroll > QWidget > QWidget { background: #1e2128; }")
        self.scroll_area.viewport().setStyleSheet("background: #1e2128;")
        # Arrow keys must keep tuning (not scroll): the scroll area and its viewport
        # never take keyboard focus, so Left/Right still reach the FM tab.
        self.scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll_area.viewport().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.body = QWidget()
        self.body.setObjectName("fmBody")
        outer_layout.addWidget(self.scroll_area)
        root = QVBoxLayout(self.body)
        root.setContentsMargins(12, 6, 12, 6)
        root.setSpacing(5)
        root.addWidget(self._build_header())
        self.waterfall = WaterfallWidget()
        self.waterfall.setMinimumHeight(154)   # v3.8.4: plus the zoom bar = the old 180
        self.audio_waterfall = AudioWaterfallWidget(fmax=16000, high_cut_min=1500)
        self.audio_waterfall.notch_changed.connect(self.set_manual_notch)
        self.audio_waterfall.high_cut_changed.connect(self.set_high_cut)
        self.panel = WaterfallPanel(self.waterfall, self.audio_waterfall)
        root.addWidget(self.panel, stretch=1)
        root.addWidget(self._build_signal_strip())
        root.addWidget(self._build_delay_strip())
        root.addWidget(self._build_presets_bar())
        root.addWidget(self._build_rds_card())
        self.eq_combo.setFixedWidth(84)   # setMinimumWidth on other widgets re-polishes and drops the combo's minimum
        self.body.setStyleSheet("#fmBody { background: #1e2128; }")
        self.scroll_area.setWidget(self.body)
        self.body.installEventFilter(self)   # v3.6: Left/Right keep tuning inside the scroll area

    def _build_header(self) -> QFrame:
        card = _card()
        outer = QVBoxLayout(card)
        outer.setContentsMargins(18, 8, 18, 8)
        outer.setSpacing(6)

        top = QHBoxLayout()
        left = QVBoxLayout()
        left.setSpacing(0)
        self.freq_label = QLabel("97.9 MHz")
        self.freq_label.setStyleSheet("font-size: 42px; font-weight: 600;")   # v3.6: was 54px
        self.subtitle_label = _label("Commercial FM \u00b7 WBFM", "muted")
        self.subtitle_label.setStyleSheet("font-size: 15px;")
        left.addWidget(self.freq_label)
        left.addWidget(self.subtitle_label)
        top.addLayout(left)
        top.addStretch(1)

        right = QVBoxLayout()
        right.setSpacing(4)
        right.addWidget(_label("SOURCE", "caption"), alignment=Qt.AlignmentFlag.AlignRight)
        self.source_combo = QComboBox()
        self.source_combo.addItem(SOURCE_LABELS[SOURCE_SIM], SOURCE_SIM)
        self.source_combo.addItem(SOURCE_LABELS[SOURCE_RTL], SOURCE_RTL)
        self.source_combo.addItem(SOURCE_LABELS[SOURCE_FILE], SOURCE_FILE)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.source_combo.activated.connect(self._on_source_activated)
        right.addWidget(self.source_combo)
        top.addLayout(right)
        outer.addLayout(top)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.step_down_button = QPushButton(f"-{FM_STEP_MHZ:g} MHz")
        self.step_up_button = QPushButton(f"+{FM_STEP_MHZ:g} MHz")
        self.step_down_button.clicked.connect(lambda: self.step(-FM_STEP_MHZ))
        self.step_up_button.clicked.connect(lambda: self.step(FM_STEP_MHZ))
        self.run_button = QPushButton("Stop radio")
        self.run_button.setObjectName("runButton")
        self.run_button.setMinimumWidth(90)
        self.run_button.clicked.connect(self.toggle_running)
        self.mute_button = QPushButton("Mute")
        self.mute_button.setObjectName("muteButton")
        self.mute_button.setCheckable(True)
        self.mute_button.setMinimumWidth(90)
        self.mute_button.toggled.connect(self.set_muted)
        for button in (self.step_down_button, self.step_up_button):
            button.setMinimumWidth(100)
            controls.addWidget(button)
        controls.addSpacing(12)
        controls.addWidget(self.run_button)
        controls.addWidget(self.mute_button)
        controls.addSpacing(16)
        self.status_label = _label("", "muted")
        self.status_label.setWordWrap(False)   # one line: status text never changes the layout
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status_label.ensurePolished()
        self.status_label.setFixedHeight(self.status_label.fontMetrics().lineSpacing() + 4)
        self._install_status_popup()
        controls.addWidget(self.status_label, stretch=1)
        self.radio_button = QPushButton("Radio...")
        self.radio_button.setObjectName("radioButton")
        self.radio_button.setToolTip("Radio settings: gain optimizer, ppm correction, bias-tee")
        self.radio_button.clicked.connect(self.open_radio_settings)
        self.optimize_gain_button = QPushButton("Optimize Gain")
        self.optimize_gain_button.setObjectName("optimizeGainButton")
        self.optimize_gain_button.setToolTip(OPTIMIZE_GAIN_TIP)
        self.optimize_gain_button.clicked.connect(self.start_gain_optimizer)
        controls.addWidget(self.optimize_gain_button)
        controls.addWidget(self.radio_button)
        self.diag_button = QPushButton("Diag")
        self.diag_button.setObjectName("diagButton")
        self.diag_button.setCheckable(True)
        self.diag_button.setToolTip("Show audio buffer, underruns and DSP timing")
        self.diag_button.toggled.connect(self._on_diag_toggled)
        controls.addWidget(self.diag_button)
        self.audio_button = QPushButton("Audio")
        self.audio_button.setObjectName("audioButton")
        self.audio_button.setToolTip("Audio settings: EQ, noise reduction, AGC, squelch...")
        self.audio_button.clicked.connect(self.open_audio_settings)
        controls.addWidget(self.audio_button)
        outer.addLayout(controls)
        outer.addLayout(self._build_record_row())
        self.diag_label = _label("", "muted")
        self.diag_label.setWordWrap(True)
        self.diag_label.setObjectName("diagLabel")
        self.diag_label.setVisible(False)
        outer.addWidget(self.diag_label)
        return card

    def _add_static_buttons(self, row: QHBoxLayout) -> None:
        """Static detection, Fit edges and Reset edges, on the record row (fixed widths, so the
        tab gets no taller; filter numbers live in Radio settings)."""
        self.static_button = QPushButton("Static detection")
        self.static_button.setObjectName("staticButton")
        self.static_button.setCheckable(True)
        self.static_button.setFixedWidth(132)
        self.static_button.setToolTip(
            "Mark probable causes of static on the waterfall: strong neighbours, splatter, "
            "spurs/birdies, impulse bursts and raised noise floor")
        self.static_button.toggled.connect(self.set_static_detection)
        row.addWidget(self.static_button)
        self.fit_button = QPushButton("Fit edges")
        self.fit_button.setFixedWidth(84)
        self.fit_button.setEnabled(False)
        self.fit_button.setToolTip("Move the filter edges in, away from the marked interference, "
                                   "without cutting into the station itself")
        self.fit_button.clicked.connect(lambda: self.fit_edges_now())
        row.addWidget(self.fit_button)
        self.edge_reset_button = QPushButton("Reset edges")
        self.edge_reset_button.setFixedWidth(96)
        self.edge_reset_button.setToolTip(f"Filter back to the standard {2 * DEFAULT_EDGE_HZ // 1000} kHz "
                                          f"({DEFAULT_EDGE_HZ // 1000} kHz each side). "
                                          "Exact edges: Radio... button, or Shift+drag one edge "
                                          "on the waterfall.")
        self.edge_reset_button.clicked.connect(self.reset_edges)
        row.addWidget(self.edge_reset_button)

    def _signal_caption_row(self) -> QHBoxLayout:
        """SIGNAL caption plus the compact equalizer and stereo-blend toggles and readouts."""
        cap = QHBoxLayout()
        cap.setSpacing(6)
        cap.addWidget(_label("SIGNAL", "caption"))
        cap.addStretch(1)
        cap.addWidget(_label("EQ", "caption"))
        self.eq_combo = QComboBox()
        self.eq_combo.addItems(["Off", "Auto", "On"])
        self.eq_combo.setCurrentIndex(("off", "auto", "on").index(self._eq_mode))
        self.eq_combo.setFixedWidth(84)
        self.eq_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.eq_combo.setMinimumContentsLength(4)
        self.eq_combo.setObjectName("eqModeCombo")
        self.eq_combo.setStyleSheet(
            "QComboBox#eqModeCombo { min-width: 0px; padding: 3px 6px; border-radius: 6px; }"
            "QComboBox#eqModeCombo::drop-down { width: 16px; }")
        self.eq_combo.setFixedWidth(84)   # widget stylesheet resets the minimum, so fix it after
        self.eq_combo.setToolTip(
            "Smart equalizer (adaptive CMA) on the channel before the FM demodulator.\n"
            "Auto (default): switches the equalizer in only while it clearly helps (multipath, "
            "or static on some weak stations) and bypasses it on clean signals or if it turns "
            "unstable.\nOn: always on. Off: never.\n"
            "The badge shows what it is doing right now.")
        self.eq_combo.currentIndexChanged.connect(
            lambda i: self.set_eq_mode(("off", "auto", "on")[max(0, i)]))
        cap.addWidget(self.eq_combo)
        self.eq_check = self.eq_combo          # v3.5 name, kept for compatibility
        self.blend_check = QCheckBox("Blend")
        self.blend_check.setChecked(self._blend_on)
        self.blend_check.setToolTip("Stereo blend: fade smoothly toward mono as the stereo signal "
                                    "gets noisy, instead of switching hard. The readout is how "
                                    "much stereo you are hearing.")
        self.blend_check.toggled.connect(self.set_stereo_blend)
        cap.addWidget(self.blend_check)
        self.blend_label = _label("", "muted")
        self.blend_label.setFixedWidth(64)
        cap.addWidget(self.blend_label)
        return cap

    def _build_record_row(self) -> QHBoxLayout:
        """Recording controls. Everything here is fixed-size so recording never reflows the tab."""
        row = QHBoxLayout()
        row.setSpacing(8)
        self.record_button = QPushButton("\u25cf Record")
        self.record_button.setObjectName("recordButton")
        self.record_button.setFixedWidth(120)
        self.record_button.setToolTip("Record what you hear to a 48 kHz 16-bit WAV in the "
                                      "recordings folder. Tick IQ to also save the raw radio signal.")
        self.record_button.clicked.connect(self.toggle_recording)
        row.addWidget(self.record_button)
        self.rec_wav_check = QCheckBox("Audio (WAV)")
        self.rec_wav_check.setChecked(True)
        self.rec_iq_check = QCheckBox("Record IQ")
        self.rec_iq_check.setToolTip("Also save the raw radio signal (.cu8 plus a .json sidecar) "
                                     "for later analysis before demodulation.\n" + IQ_WARNING)
        self.rec_iq_check.toggled.connect(lambda _on: self._update_rec_ui())
        row.addWidget(self.rec_wav_check)
        row.addWidget(self.rec_iq_check)
        row.addSpacing(8)
        self.rec_info = _label("", "muted")
        self.rec_info.setWordWrap(False)
        self.rec_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.rec_info.ensurePolished()
        self.rec_info.setFixedHeight(self.rec_info.fontMetrics().lineSpacing() + 4)
        row.addWidget(self.rec_info, stretch=1)
        # v3.5.1: the fixed-width EQ badge joins this row; let the info text give up its
        # space (it is elided, full text in its tooltip) so the tab's minimum width stays put.
        self._add_static_buttons(row)
        self.open_iq_button = QPushButton("Open IQ file...")
        self.open_iq_button.setToolTip("Replay a recorded .cu8 file as the radio source")
        self.open_iq_button.clicked.connect(lambda: self.choose_iq_file())
        row.addWidget(self.open_iq_button)
        self._update_rec_ui()
        return row

    def _build_signal_strip(self) -> QFrame:
        card = _card()
        row = QHBoxLayout(card)
        row.setContentsMargins(18, 8, 18, 8)
        row.setSpacing(18)

        # Signal group
        signal = QVBoxLayout()
        signal.setSpacing(6)
        signal.addLayout(self._signal_caption_row())
        srow = QHBoxLayout()
        srow.setSpacing(10)
        self.snr_bar = QProgressBar()
        self.snr_bar.setRange(0, SNR_METER_MAX)
        self.snr_bar.setTextVisible(False)
        self.snr_bar.setMinimumWidth(150)
        self.snr_label = QLabel("")
        self.snr_label.setMinimumWidth(120)
        self.stereo_badge = QLabel("MONO")
        self.stereo_badge.setObjectName("stereoBadge")
        self.stereo_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stereo_badge.setMinimumWidth(72)
        self.stereo_badge.setFixedWidth(90)       # fits "MONO (weak)" / "BLEND 100%"
        self.stereo_badge.setStyleSheet("QLabel#stereoBadge { padding: 1px 3px; }")
        srow.addWidget(self.snr_bar, stretch=1)
        srow.addWidget(self.snr_label)
        srow.addWidget(self.stereo_badge)
        signal.addLayout(srow)
        row.addLayout(signal, stretch=3)
        row.addWidget(self._separator())

        # Volume group
        volume = QVBoxLayout()
        volume.setSpacing(6)
        volume.addWidget(_label("VOLUME", "caption"))
        vrow = QHBoxLayout()
        vrow.setSpacing(10)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(70)
        self.volume_slider.setMinimumWidth(110)
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        self.volume_label = QLabel("70%")
        self.volume_label.setMinimumWidth(52)
        vrow.addWidget(self.volume_slider, stretch=1)
        vrow.addWidget(self.volume_label)
        volume.addLayout(vrow)
        row.addLayout(volume, stretch=2)
        row.addWidget(self._separator())

        # RF gain group
        gain = QVBoxLayout()
        gain.setSpacing(6)
        gcap = QHBoxLayout()
        gcap.setSpacing(6)
        gcap.addWidget(_label("RF GAIN", "caption"))
        gcap.addStretch(1)
        self.clip_label = QLabel("")
        self.clip_label.setObjectName("clipBadge")
        self.clip_label.setProperty("state", "idle")
        self.clip_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clip_label.setFixedWidth(96)
        self.clip_label.setToolTip(
            "ADC overload: the share of 8-bit samples stuck at the limits (0 or 255).\n"
            "Above 1 % it turns red: the RF gain is too high (or AGC is pushing it). Lower the RF "
            "gain, or use Radio... > Optimize gain. Watch this number while you move the slider.")
        gcap.addWidget(self.clip_label)
        gain.addLayout(gcap)
        grow = QHBoxLayout()
        grow.setSpacing(10)
        self.gain_auto_check = QCheckBox("Auto")
        self.gain_auto_check.setChecked(True)
        self.gain_auto_check.toggled.connect(self._on_gain_changed)
        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        self.gain_slider.setRange(0, int(round(GAIN_MAX_DB * 10)))
        self.gain_slider.setValue(int(round(GAIN_DEFAULT_DB * 10)))
        self.gain_slider.setMinimumWidth(110)
        self.gain_slider.valueChanged.connect(self._on_gain_changed)
        self.gain_label = QLabel("")
        self.gain_label.setMinimumWidth(64)
        grow.addWidget(self.gain_auto_check)
        grow.addWidget(self.gain_slider, stretch=1)
        grow.addWidget(self.gain_label)
        gain.addLayout(grow)
        row.addLayout(gain, stretch=3)
        return card

    @staticmethod
    def _separator() -> QFrame:
        sep = QFrame()
        sep.setObjectName("sep")
        sep.setFixedWidth(1)
        return sep

    # ------------------------------------------------------------------
    # Audio delay / timeshift (v3.5.4)
    # ------------------------------------------------------------------
    def _build_delay_strip(self) -> QFrame:
        card = _card()
        row = QHBoxLayout(card)
        row.setContentsMargins(18, 4, 14, 4)
        row.setSpacing(6)
        row.addWidget(_label("AUDIO DELAY", "caption"))
        self.delay_pause_button = QPushButton("Pause")
        self.delay_pause_button.setObjectName("delayPause")
        self.delay_pause_button.setFixedSize(76, 26)
        self.delay_pause_button.setToolTip(
            "Pause the audio. Live radio keeps being buffered (up to 10:00), and Resume "
            "continues from where you paused, delayed.")
        self.delay_pause_button.clicked.connect(self.toggle_delay_pause)
        row.addWidget(self.delay_pause_button)
        row.addSpacing(6)
        row.addWidget(_label("Delay", "caption"))
        self.delay_edit = QLineEdit("0:00")
        self.delay_edit.setFixedSize(58, 26)
        self.delay_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.delay_edit.setToolTip("Audio delay behind live, m:ss (0:00 to 10:00). Press Enter to apply.")
        self.delay_edit.editingFinished.connect(self._on_delay_edited)
        row.addWidget(self.delay_edit)
        self.delay_nudge_buttons = {}
        for text, delta, tip in (("-10s", -10, "10 s closer to live"), ("-1s", -1, "1 s closer to live"),
                                 ("+1s", 1, "Delay 1 s more (further behind live)"),
                                 ("+10s", 10, "Delay 10 s more (further behind live)")):
            b = QPushButton(text)
            b.setObjectName("delayNudge")
            b.setFixedSize(58, 26)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, d=delta: self.nudge_delay(d))
            row.addWidget(b)
            self.delay_nudge_buttons[text] = b
        self.delay_live_button = QPushButton("Live")
        self.delay_live_button.setObjectName("delayLive")
        self.delay_live_button.setFixedSize(52, 26)
        self.delay_live_button.setToolTip("Back to live audio (0:00) and resume if paused.")
        self.delay_live_button.clicked.connect(self.delay_go_live)
        row.addWidget(self.delay_live_button)
        row.addStretch(1)
        self.delay_badge = QLabel("Live")
        self.delay_badge.setObjectName("delayBadge")
        self.delay_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.delay_badge.setFixedSize(190, 24)
        self.delay_badge.setToolTip("What you are hearing: Live, Delayed, Buffering or Paused.")
        row.addWidget(self.delay_badge)
        card.setFixedHeight(36)
        self._delay_badge_state = None
        self._delay_ui_timer = QTimer(self)
        self._delay_ui_timer.setInterval(250)
        self._delay_ui_timer.timeout.connect(lambda: self._update_delay_ui())
        self._delay_ui_timer.start()
        self._update_delay_ui()
        return card

    @staticmethod
    def _fmt_mss(seconds: float) -> str:
        s = int(max(0, round(seconds)))
        return f"{s // 60}:{s % 60:02d}"

    def toggle_delay_pause(self) -> None:
        self.audio_delay.toggle_pause()
        self._update_delay_ui()

    def nudge_delay(self, delta_s: float) -> None:
        self.audio_delay.nudge_s(delta_s)
        self._update_delay_ui()

    def delay_go_live(self) -> None:
        self.audio_delay.go_live()
        self._update_delay_ui()

    def _on_delay_edited(self) -> None:
        text = self.delay_edit.text().strip()
        try:
            if ":" in text:
                m, sec = text.split(":", 1)
                value = int(m or 0) * 60 + float(sec or 0)
            else:
                value = float(text)
        except ValueError:
            self._update_delay_ui(force_edit=True)
            return
        self.audio_delay.set_delay_s(max(0.0, value))
        self._update_delay_ui(force_edit=True)

    def _update_delay_ui(self, force_edit: bool = False) -> None:
        if not hasattr(self, "delay_badge"):
            return
        st = self.audio_delay.status()
        state = st["state"]
        if state == "live":
            text = "Live"
        elif state == "delayed":
            text = f"Delayed -{self._fmt_mss(st['delay_s'])}"
        elif state == "buffering":
            text = f"Buffering {self._fmt_mss(st['buffered_s'])} / {self._fmt_mss(st['target_s'])}"
        else:
            text = f"Paused (-{self._fmt_mss(st['delay_s'])})"
            if st["at_max"]:
                text += f" (max {self._fmt_mss(st['max_delay_s'])})"
        _set_text(self.delay_badge, text)
        if self._delay_badge_state != state:
            self._delay_badge_state = state
            self.delay_badge.setProperty("state", state)
            _repolish(self.delay_badge)
        _set_text(self.delay_pause_button, "Resume" if st["paused"] else "Pause")
        live = state == "live"
        if self.delay_live_button.isEnabled() == live:
            self.delay_live_button.setEnabled(not live)
        if force_edit or not self.delay_edit.hasFocus():
            shown = st["target_s"] if state == "buffering" else st["delay_s"]
            if force_edit or state != "paused":
                _set_text(self.delay_edit, self._fmt_mss(shown))

    def _build_presets_bar(self) -> QFrame:
        card = _card()
        row = QHBoxLayout(card)
        row.setContentsMargins(18, 5, 14, 5)
        row.setSpacing(12)
        row.addWidget(_label("PRESETS", "caption"))
        self.preset_scroll = QScrollArea()
        self.preset_scroll.setWidgetResizable(True)
        self.preset_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.preset_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.preset_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.preset_scroll.setFixedHeight(52)
        self.preset_scroll.viewport().setAutoFillBackground(False)
        self.preset_host = QWidget()
        self.preset_host.setObjectName("presetHost")
        self.preset_layout = QHBoxLayout(self.preset_host)
        self.preset_layout.setContentsMargins(0, 4, 0, 4)
        self.preset_layout.setSpacing(8)
        self.preset_scroll.setWidget(self.preset_host)
        row.addWidget(self.preset_scroll, stretch=1)
        self.eq_label = QLabel("")
        self.eq_label.setObjectName("eqBadge")
        self.eq_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.eq_label.setFixedWidth(172)
        self.eq_label.setStyleSheet("QLabel#eqBadge { padding: 1px 3px; }")
        row.addWidget(self.eq_label)
        self.save_button = QPushButton("+ Save Preset")
        self.save_button.setObjectName("saveButton")
        self.save_button.setToolTip("Save the current frequency as a preset. "
                                    "Right-click a preset to remove it.")
        self.save_button.clicked.connect(self._on_save_clicked)
        row.addWidget(self.save_button)
        return card

    def _build_rds_card(self) -> QFrame:
        card = _card()
        row = QHBoxLayout(card)
        row.setContentsMargins(18, 6, 18, 6)
        row.setSpacing(18)
        row.addWidget(_label("RDS", "caption"), alignment=Qt.AlignmentFlag.AlignTop)

        self.rds_waiting_label = _label(RDS_WAITING_TEXT, "waiting")
        self.rds_waiting_label.setAlignment(Qt.AlignmentFlag.AlignLeft
                                            | Qt.AlignmentFlag.AlignVCenter)
        # Both pages share one cell, and the cell is always as tall as the RDS fields,
        # so switching between "waiting" and decoded text never changes the layout.
        self.rds_stack = QStackedWidget()
        self.rds_stack.setObjectName("rdsStack")
        self.rds_stack.setStyleSheet("#rdsStack { background: transparent; border: none; }")
        self.rds_stack.addWidget(self.rds_waiting_label)

        self.rds_fields = QWidget()
        col = QVBoxLayout(self.rds_fields)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        self.rds_ps_value = _label("", "ps")
        self.rds_text_value = _label("", "rt")
        self.rds_text_value.setWordWrap(True)
        self.rds_song_value = _label("", "small")   # PI / PTY / TP / TA / clock line
        col.addWidget(self.rds_ps_value)
        col.addWidget(self.rds_text_value)
        col.addWidget(self.rds_song_value)
        self.rds_stack.addWidget(self.rds_fields)
        row.addWidget(self.rds_stack, stretch=1)
        self.rds_sync_label = _label("", "small")
        self.rds_sync_label.setToolTip("RDS block sync and the share of error-free blocks")
        row.addWidget(self.rds_sync_label, alignment=Qt.AlignmentFlag.AlignTop)
        self._reserve_rds_space()
        return card

    def _reserve_rds_space(self) -> None:
        """Fixed line heights: PS 1 line, RadioText 2 lines (clipped), detail line 1 line."""
        self.ensurePolished()
        for w in (self.rds_ps_value, self.rds_text_value, self.rds_song_value,
                  self.rds_sync_label, self.rds_waiting_label):
            w.ensurePolished()
        self.rds_ps_value.setFixedHeight(self.rds_ps_value.fontMetrics().lineSpacing() + 2)
        rt_fm = self.rds_text_value.fontMetrics()
        self._rt_line_h = rt_fm.lineSpacing()
        self.rds_text_value.setFixedHeight(2 * rt_fm.lineSpacing() + 2)
        self.rds_text_value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.rds_song_value.setFixedHeight(self.rds_song_value.fontMetrics().lineSpacing() + 2)
        self.rds_sync_label.setFixedHeight(self.rds_sync_label.fontMetrics().lineSpacing() + 2)
        for w in (self.rds_text_value, self.rds_song_value):
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._rt_full = ""

    def _set_rt_text(self, text: str) -> None:
        """RadioText, limited to the two reserved lines (the full text is the tooltip)."""
        text = text or ""
        if text == self._rt_full:
            return
        self._rt_full = text
        lab = self.rds_text_value
        width = max(50, lab.width() - 2)
        limit = 2 * self._rt_line_h + 2
        shown = text
        if text and self._wrapped_height(text, width) > limit:
            lo, hi = 0, len(text)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._wrapped_height(text[:mid].rstrip() + "\u2026", width) <= limit:
                    lo = mid
                else:
                    hi = mid - 1
            shown = text[:lo].rstrip() + "\u2026"
        lab.setText(shown)
        lab.setToolTip(text if shown != text else "")

    def _wrapped_height(self, text: str, width: int) -> int:
        fm = self.rds_text_value.fontMetrics()
        r = fm.boundingRect(QRect(0, 0, width, 10000),
                            int(Qt.TextFlag.TextWordWrap), text)
        return r.height()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if getattr(self, "_rt_full", ""):
            full, self._rt_full = self._rt_full, ""
            self._set_rt_text(full)
        # Only re-elide label text here. No style, tooltip or layout changes: on scaled
        # (high-DPI) Windows displays those fed back into another resize, endlessly.
        if getattr(self, "_status_full", ""):
            self._elide_into(self.status_label, self._status_full)
        if getattr(self, "_rec_full", ""):
            self._elide_into(self.rec_info, self._rec_full)

    def _install_status_popup(self) -> None:
        """Click the status line to read the whole message (it is elided when long)."""
        self.status_label.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802
        if obj is getattr(self, "status_label", None) and event.type() == QEvent.Type.MouseButtonRelease:
            full = getattr(self, "_status_full", "")
            if full and self.status_label.text() != full:
                QToolTip.showText(event.globalPosition().toPoint(), full, self.status_label)
        if obj is getattr(self, "body", None) and event.type() == QEvent.Type.KeyPress:
            # v3.6: Left/Right pressed inside the scroll area's body keep tuning.
            key = event.key()
            mods = event.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                        | Qt.KeyboardModifier.AltModifier)
            if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not mods \
                    and not self._is_text_input(QApplication.focusWidget()):
                self.step(FM_STEP_MHZ if key == Qt.Key.Key_Right else -FM_STEP_MHZ)
                return True
        return super().eventFilter(obj, event)

    @staticmethod
    def _elide_into(label: QLabel, text: str) -> None:
        _set_text(label, label.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(20, label.width() - 4)))

    # Tuning
    # ------------------------------------------------------------------
    def current_mhz(self) -> float:
        return self.target.freq_hz / 1_000_000

    # ---------------------------------------------------- station settings (v3.8.6)
    def _tracker_key(self):
        if not self._running or self._suspended or self._source_key == SOURCE_FILE:
            return None
        return ("fm", round(self.current_mhz(), 1))

    def station_snapshot(self) -> dict:
        return {"gain_auto": self.gain_auto(), "gain_db": round(self.gain_db(), 1),
                "bandwidth_hz": int(self._bandwidth_hz),
                "audio": {k: (list(v) if isinstance(v, tuple) else v)
                          for k, v in self.audio_chain._pending.items()}}

    def restore_station_settings(self, values: dict) -> None:
        values = dict(values or {})
        if "gain_db" in values:
            self._set_gain_controls(bool(values.get("gain_auto", True)), float(values["gain_db"]))
            self._update_gain_ui()
        if values.get("bandwidth_hz"):
            self.set_bandwidth_hz(values["bandwidth_hz"])
        if values.get("audio"):
            try:
                self.set_audio_params(values["audio"])
            except (TypeError, ValueError, KeyError):
                pass              # saved by a different version

    def tune(self, target: RfTarget) -> None:
        """Re-tune from the browser (address bar). Does not emit tuned."""
        if hasattr(self, "tracker"):
            self.tracker.flush()
        super().tune(target)
        self._apply_frequency()

    def tune_to_mhz(self, mhz: float) -> None:
        """Tune from inside the tab and tell the browser (address bar, title)."""
        target = parse_address(f"rf.fm.{fmt_mhz(mhz)}")
        if not isinstance(target, RfTarget):  # pragma: no cover - defensive
            return
        self.tune(target)
        self.tuned.emit(format_rf_address(target))

    def step(self, delta_mhz: float) -> None:
        self.tune_to_mhz(step_fm_mhz(self.current_mhz(), delta_mhz))

    def _quick_tune(self, freq: str) -> None:
        self.tune_to_mhz(float(freq))

    def _apply_frequency(self) -> None:
        mhz = self.current_mhz()
        self.freq_label.setText(f"{fmt_mhz(mhz)} MHz")
        self.waterfall.set_center(mhz)
        self.step_down_button.setEnabled(step_fm_mhz(mhz, -FM_STEP_MHZ) != mhz)
        self.step_up_button.setEnabled(step_fm_mhz(mhz, FM_STEP_MHZ) != mhz)
        self._refresh_preset_checks()
        self.clear_rds()
        self._snr_primed = False
        self._pilot_stereo = False
        if getattr(self, "audio_chain", None) is not None:
            self.audio_chain.reset()          # v3.5.2: no stale state across a retune
        if getattr(self, "audio_delay", None) is not None:
            self.audio_delay.reset()          # v3.5.4: new station starts Live, old audio dropped
            self._update_delay_ui()
        if self.is_recording() and self.target.freq_hz != self._rec_freq:
            if self._rec_log is not None:
                self._rec_log.note_change("Frequency", f"{fmt_mhz(mhz)} MHz")
            self.stop_recording("retuned")
        if getattr(self, "_auto_static", None) is not None:
            self._auto_static = None
            self._auto_ctl.reset()
        if getattr(self, "_static", None) is not None:
            self._static.reset()
            self._static_report = None
            self.waterfall.set_static_report(None)
        if getattr(self, "_ppm_est", None) is not None:
            self._ppm_est = None
            self.ppm_estimate_done.emit({"text": "Estimate cancelled: you retuned.", "ppm": None})
        self._queue_retune()
        if self._running and not self._suspended and self._source_key == SOURCE_SIM:
            self.tick()  # draw the new spectrum right away
        else:
            self._update_signal_ui()

    def tab_title(self) -> str:
        if self._rds_ps:
            return f"{fmt_mhz(self.current_mhz())} \u00b7 {self._rds_ps}"
        return f"FM {fmt_mhz(self.current_mhz())}"

    def _want_live_by_default(self) -> bool:
        if os.environ.get("RADIO_BROWSER_SOURCE", "").lower() == "sim":
            return False
        if type(self).default_live_library_factory is not None:
            return True
        found, _message = self.detect_rtlsdr()
        return bool(found)

    def is_suspended(self) -> bool:
        return self._suspended

    def suspend_for_handoff(self, reason: str | None = None) -> bool:
        """Give the dongle (and the speakers) to another tab. The tab keeps its
        frequency, bandwidth, gain and audio settings and resumes when selected."""
        if self._suspended:
            return False
        self._suspended = True
        self._timer.stop()
        self._retune_timer.stop()
        self._retune_pending = False
        self._stop_live()               # joins the DSP thread, closes the device, stops audio
        self._snr = 0.0
        self._snr_primed = False
        self._update_signal_ui()
        if self._source_key in LIVE_SOURCES:
            self.waterfall.set_message(None)
        self.set_status(reason or PAUSED_TEXT)
        return True

    def resume_from_handoff(self) -> bool:
        if not self._suspended:
            return False
        self._suspended = False
        if self._running:
            self._timer.start()
            self._announce_source()
            self.tick()
        else:
            self.set_status("Stopped. Press Start to resume.")
        return True

    def pause_for_monitor(self) -> bool:
        """The monitor view shares the dongle; release it while the monitor runs."""
        was_active = not self._suspended and self._running
        self.suspend_for_handoff(PAUSED_MONITOR_TEXT)
        return was_active

    def resume_after_monitor(self) -> None:
        self.resume_from_handoff()

    def monitor_info(self) -> dict:
        return {"freq_hz": self.target.freq_hz, "mode": "fm", "label": "Commercial FM",
                "name": self._rds_ps}

    # ------------------------------------------------------------------
    # Start / stop / source
    # ------------------------------------------------------------------
    def is_running(self) -> bool:
        return self._running

    def is_live(self) -> bool:
        """True once the RTL-SDR is open and streaming."""
        return self._live_active

    def _prefill_waterfall(self) -> None:
        """Fill the waterfall with simulated history so it never starts empty."""
        mhz = self.current_mhz()
        for _ in range(self.waterfall.rows):
            self.waterfall.push_frame(self._sim.read_frame(mhz))
        self._prefilled = True

    def start_stream(self) -> None:
        if not self._prefilled and self._source_key == SOURCE_SIM:
            self._prefill_waterfall()
        self._running = True
        self._update_run_ui()
        if self._suspended:              # resumes when the tab is selected again
            self.set_status(PAUSED_TEXT)
            return
        self._timer.start()
        self._announce_source()
        self.tick()

    def stop_stream(self) -> None:
        self._running = False
        self._timer.stop()
        self._stop_live()
        self._snr = 0.0
        self._snr_primed = False
        self._update_run_ui()
        self._update_signal_ui()
        self.set_status("Stopped. Press Start to resume.")

    def toggle_running(self) -> None:
        if self._running:
            self.stop_stream()
        else:
            self.start_stream()

    def stop(self) -> None:
        """Called by the browser when the tab closes: release everything."""
        self._running = False
        self._timer.stop()
        self._stop_live()

    def _update_run_ui(self) -> None:
        self.run_button.setText("Stop radio" if self._running else "Start radio")
        self.run_button.setProperty("running", "true" if self._running else "false")
        _repolish(self.run_button)

    def source_key(self) -> str:
        return self._source_key

    def set_source(self, key: str) -> None:
        index = self.source_combo.findData(key)
        if index >= 0:
            self.source_combo.setCurrentIndex(index)

    def _on_source_activated(self, index: int) -> None:
        """User picked an entry. Choosing the file source asks which file."""
        if self.source_combo.itemData(index) != SOURCE_FILE:
            return
        if self.choose_iq_file():
            return
        if self._iq_path is None:               # cancelled and nothing loaded: go back
            self.set_source(self._source_before_file)

    def _on_source_changed(self, _index: int) -> None:
        new_key = self.source_combo.currentData() or SOURCE_SIM
        if new_key == SOURCE_FILE and self._source_key != SOURCE_FILE:
            self._source_before_file = self._source_key
        self._source_key = new_key
        self._snr_primed = False
        self._announce_source()
        if self._running and not self._suspended and self._source_key == SOURCE_SIM:
            self.tick()
        else:
            self._update_signal_ui()

    def _announce_source(self) -> None:
        if self._suspended:
            self._stop_live()
            self.set_status(PAUSED_TEXT)
            return
        if self._source_key == SOURCE_SIM:
            self._stop_live()
            self._set_caps({"bias_tee": False, "ppm": False,
                            "bias_tee_note": "Simulated RF: no dongle, so no bias-tee."})
            self._update_eq_label()
            self.waterfall.set_span(DEFAULT_SPAN_MHZ)
            self.waterfall.set_message(None)
            if self._running:
                self.set_status("Running on simulated RF. Click the spectrum or waterfall to tune.")
            return
        if self._source_key == SOURCE_FILE and not self._iq_path:
            self._stop_live()
            self.waterfall.set_message("Choose a recorded .cu8 file (Open IQ file...).")
            self.set_status("No IQ file chosen yet. Use Open IQ file... below.", warn=True)
            return
        if self._running:
            self._start_live()
        else:
            self.waterfall.set_message(None)
            self.set_status("IQ file selected. Press Start to replay." if self._source_key == SOURCE_FILE
                            else "RTL-SDR selected. Press Start to go live.")

    def set_status(self, text: str, warn: bool = False) -> None:
        self._status_warn = warn
        lab = self.status_label
        _set_tip(lab, text)
        self._status_full = text
        self._elide_into(lab, text)
        _set_style(lab, "color: #f0b429;" if warn else "")

    # ------------------------------------------------------------------
    # Live RTL-SDR source
    # ------------------------------------------------------------------
    def _start_live(self) -> None:
        self._stop_live()
        if self._suspended:
            return
        factory = self.live_library_factory
        if self._source_key == SOURCE_FILE:
            path = self._iq_path
            try:
                read_info(path)
            except RtlSdrError as exc:
                found, message = False, str(exc)
            else:
                found, message = True, f"Replaying {Path(path).name}"
                factory = lambda: FileIqLibrary(path)
        else:
            found, message = self.detect_rtlsdr()
        if not found:
            self.waterfall.set_message(
                "The IQ file can't be replayed.\nSee the status message above."
                if self._source_key == SOURCE_FILE else
                "RTL-SDR isn't available.\nSee the status message above, "
                "or switch back to Simulated RF.")
            self.set_status(message, warn=True)
            self._update_signal_ui()
            return
        self._live_generation += 1
        self.waterfall.set_span(LIVE_SPAN_HZ / 1e6)
        self.waterfall.set_message("Starting the RTL-SDR...")
        self.set_status(message)
        audio_ok = self.audio.start()
        if audio_ok:
            self.audio.set_volume(self.volume(), self._muted)
        else:
            self._audio_note = f" Audio is off: {self.audio.error}"
        worker = RtlSdrWorker(self.target.freq_hz, self.gain_auto(), self.gain_db(),
                              generation=self._live_generation,
                              library_factory=factory,
                              audio_write=self._write_audio,
                              bandwidth_hz=self._bandwidth_hz,
                              edges_hz=self._edges if self._edges[0] != self._edges[1] else None,
                              equalizer=self._eq_mode, stereo_blend=self._blend_on,
                              ppm=self._ppm,
                              bias_tee=FmRadioTab.bias_tee_on and self._source_key == SOURCE_RTL)
        worker.sweep_progress.connect(self._on_sweep_progress)
        worker.sweep_done.connect(self._on_sweep_done)
        worker.opened.connect(self._on_live_opened)
        worker.block_ready.connect(self._on_live_block)
        worker.failed.connect(self._on_live_failed)
        self._worker = worker
        worker.start()
        self._update_diag_timer()

    def _stop_live(self) -> None:
        self.stop_recording("radio stopped")
        if getattr(self, "audio_chain", None) is not None:
            self.audio_chain.reset()          # v3.5.2
        if getattr(self, "audio_delay", None) is not None:
            self.audio_delay.reset()          # v3.5.4
            self._update_delay_ui()
        if self._sweeping and self._sim_sweep is None:
            self._sweeping = False
            self.gain_sweep_finished.emit({"text": "Gain sweep stopped: the radio stopped.",
                                           "cancelled": True, "points": [], "best": None})
        self._ppm_est = None
        worker, self._worker = self._worker, None
        if worker is not None:
            self._live_generation += 1  # ignore anything still queued from it
            worker.stop_and_wait()
            worker.deleteLater()
        self._live_active = False
        self._pilot_stereo = False
        self._update_clip(None)
        self._device_gains = []
        self._audio_note = ""
        self.audio.stop()
        self._update_diag_timer()

    # ------------------------------------------------------------------
    # IQ file replay
    # ------------------------------------------------------------------
    def choose_iq_file(self) -> bool:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open IQ recording", str(recordings_dir()),
            "IQ recordings (*.cu8);;All files (*)")
        if not path:
            return False
        return self.open_iq_file(path) is None

    def open_iq_file(self, path) -> str | None:
        """Use a recorded .cu8 (plus its .json sidecar) as the source. Returns an error text or None."""
        try:
            info = read_info(path)
        except RtlSdrError as exc:
            self.set_status(str(exc), warn=True)
            return str(exc)
        self.stop_recording("source changed")
        self._iq_path = str(info.path)
        start = info.start_station_hz()
        if start and abs(start / 1e6 - self.current_mhz()) > 1e-6 and 1_000_000 <= start <= 6e9:
            self.tune_to_mhz(start / 1e6)
        if self._source_key == SOURCE_FILE:
            self._snr_primed = False
            self._announce_source()
        else:
            self.set_source(SOURCE_FILE)
        return None

    # ------------------------------------------------------------------
    # Recording (audio WAV and raw IQ). Disk writes happen in recorder threads.
    # ------------------------------------------------------------------
    def is_recording(self) -> bool:
        return self._wav_rec is not None or self._iq_rec is not None

    def _record_blocker(self, want_iq: bool) -> str:
        if self._suspended:
            return "Select this tab (it is paused) before recording."
        if self._source_key == SOURCE_SIM:
            return ("Simulated RF has no real audio or signal to record. "
                    "Switch the source to RTL-SDR (or an IQ file).")
        if not self._running or self._worker is None:
            return "Press Start first, then record."
        if want_iq and self._source_key == SOURCE_FILE:
            return "This is already an IQ recording. Untick Record IQ to save the audio only."
        return ""

    def toggle_recording(self) -> None:
        if self.is_recording():
            self.stop_recording("stopped")
        else:
            self.start_recording()

    def start_recording(self, audio: bool | None = None, iq: bool | None = None) -> bool:
        if self.is_recording():
            return True
        audio = self.rec_wav_check.isChecked() if audio is None else audio
        iq = self.rec_iq_check.isChecked() if iq is None else iq
        if not audio and not iq:
            self.rec_info.setText("Tick Audio (WAV) and/or Record IQ first.")
            return False
        problem = self._record_blocker(iq)
        if problem:
            self.set_status(problem, warn=True)
            self.rec_info.setText(problem)
            return False
        freq = self.target.freq_hz
        wav = iqr = None
        try:
            if audio:
                wav = WavRecorder(make_path("fm", freq, "wav")).start()
            if iq:
                iqr = IqRecorder(make_path("fm", freq, "cu8"), self._iq_info(freq)).start()
        except (OSError, RecorderError) as exc:
            if wav is not None:
                wav.stop()
            self.set_status(f"Can't start recording: {exc}", warn=True)
            self.rec_info.setText(f"Can't start recording: {exc}")
            return False
        self._wav_rec, self._iq_rec, self._rec_freq = wav, iqr, freq
        self._start_log(freq, wav, iqr)
        if iqr is not None and self._worker is not None:
            self._worker.iq_tap = iqr.write
        self._rec_last = ""
        self._rec_timer.start()
        self._update_rec_ui()
        names = ", ".join(r.path.name for r in (wav, iqr) if r is not None)
        self.set_status(f"Recording to {recordings_dir()}: {names}")
        return True

    # -- v3.8.4 manual notch / high-cut and the recording settings log ----------
    def set_manual_notch(self, freq_hz: float | None) -> None:
        self.audio_chain.set_manual_notch(freq_hz)
        self.audio_waterfall.set_notch(freq_hz)
        self._log_changes()

    def set_high_cut(self, freq_hz: float | None) -> None:
        self.audio_chain.set_high_cut(freq_hz)
        self.audio_waterfall.set_high_cut(freq_hz)
        self._log_changes()

    def _log_changes(self) -> None:
        if getattr(self, "_rec_log", None) is not None:
            self._rec_log.check()

    def log_settings(self) -> dict:
        chain = self.audio_chain
        p = chain._pending
        lo, hi = self.edges_hz()
        bandwidth = f"{self._bandwidth_hz / 1000:g} kHz"
        if lo != hi:
            bandwidth += f" (-{lo / 1000:g} / +{hi / 1000:g} kHz)"
        out = {
            "Frequency": f"{fmt_mhz(self.current_mhz())} MHz",
            "Mode": "FM",
            "Demod": "WBFM",
            "IF BW": bandwidth,
            "RF gain": gain_text(self.gain_auto(), self.gain_db()),
            "AGC": p["agc"],
            "Audio DNR": f"On ({p['nr_strength']:g})" if p["nr"] else "Off",
            "Noise blanker": on_off(p["blanker"]),
            "Auto-notch": on_off(p["notch"]),
            "Manual notch": hz_or_off(chain.tone.notch_hz),
            "Audio high-cut": hz_or_off(chain.tone.high_cut_hz),
            "EQ": (f"{p['eq_preset']} {list(p['eq_gains'])}" if p["eq_enabled"] else "Off"),
            "Smart EQ": self._eq_mode,
            "Preset": self._audio_preset_name(),
            "Volume": f"{self.volume()}%",
            "Mute": on_off(self._muted),
            "Stereo blend": on_off(self._blend_on),
            "Auto width": on_off(self._auto_width),
            "PPM correction": str(self._ppm),
            "Bias tee": on_off(self.bias_tee_on),
            "Source": str(self._source_key),
            "Loop orientation": loop_orientation_text(),
        }
        for key in sorted(p):
            if key not in ("agc", "nr", "nr_strength", "blanker", "notch", "eq_enabled", "eq_gains",
                           "eq_preset"):
                out[f"Audio FX {key}"] = str(p[key])
        return out

    def _audio_preset_name(self) -> str:
        current = self.audio_chain._pending
        for name, params in self.audio_store.profiles().items():
            if make_params(**params) == current:
                return name
        return "Custom"

    def _start_log(self, freq: int, wav, iqr) -> None:
        recs = [r for r in (wav, iqr) if r is not None]
        label = next((p.label for p in self.presets.presets()
                      if getattr(p, "mode", "fm") == "fm" and abs(p.freq_mhz * 1e6 - freq) < 1000), "")
        name = " ".join(s for s in (self.rds_ps(), f"({label})" if label else "") if s)
        header = [("Station", f"FM {fmt_mhz(freq / 1e6)} MHz" + (f" {name}" if name else "")),
                  ("Device", self._device_desc or "n/a"),
                  ("Audio sample rate", "48000 Hz"), ("IQ sample rate", f"{int(FS_IN)} Hz")]
        outputs = [r.path for r in recs] + ([iqr.path.with_suffix(".json")] if iqr is not None else [])
        self._rec_log = RecordingLog(settings_path(recs[0].path), self.log_settings,
                                     lambda: self._snr, header, outputs, parent=self)

    def _iq_info(self, freq: int) -> dict:
        worker = self._worker
        pipe = worker.pipeline if worker is not None else None
        center = pipe.hardware_center(freq) if pipe is not None else freq - OFFSET_HZ
        auto, db = worker._gain if worker is not None else (True, 0.0)
        applied = worker.applied_gain_db if worker is not None else None
        return {
            "center_freq_hz": int(center),
            "sample_rate_hz": FS_IN,
            "station_freq_hz": int(freq),
            "mode": "fm",
            "bandwidth_hz": int(self._bandwidth_hz),
            "gain_auto": bool(auto),
            "gain_db": float(applied if applied is not None else db),
            "device": self._device_desc,
            "tuned_by": APP_NAME + " " + __version__,
        }

    def stop_recording(self, reason: str = "") -> str:
        """Stop and finalize any recording. Returns a short summary (empty if none was running)."""
        wav, iqr = self._wav_rec, self._iq_rec
        if wav is None and iqr is None:
            return ""
        self._wav_rec = self._iq_rec = None
        self._rec_freq = None
        self._rec_timer.stop()
        if self._worker is not None:
            self._worker.iq_tap = None
        parts, problems = [], []
        for rec in (wav, iqr):
            if rec is None:
                continue
            rec.stop()
            size = rec.bytes_written + (44 if isinstance(rec, WavRecorder) else 0)
            parts.append(f"{rec.path.name} ({fmt_size(size)})")
            if rec.error:
                problems.append(rec.error)
        log, self._rec_log = self._rec_log, None
        if log is not None:
            log.stop(reason, problems)
            parts.append(log.path.name)
        summary = "Saved " + ", ".join(parts)
        if problems:
            summary += " - " + "; ".join(problems)
        self._rec_last = summary
        if reason and reason != "stopped":
            summary += f" ({reason})"
        self._update_rec_ui()
        self.set_status(summary, warn=bool(problems))
        return summary

    def _update_rec_ui(self) -> None:
        if not hasattr(self, "rec_info"):
            return
        wav, iqr = self._wav_rec, self._iq_rec
        recording = wav is not None or iqr is not None
        problem = next((r.error for r in (wav, iqr) if r is not None and r.error), "")
        if problem:
            self.stop_recording("recorder error")
            self.set_status(f"Recording stopped: {problem}", warn=True)
            return
        if self.record_button.property("recording") != recording:
            self.record_button.setProperty("recording", recording)
            self.record_button.setText("\u25a0 Stop rec" if recording else "\u25cf Record")
            _set_style(self.record_button, "color: #ff5252; font-weight: 600;" if recording else "")
        if self.rec_wav_check.isEnabled() == recording:
            self.rec_wav_check.setEnabled(not recording)
            self.rec_iq_check.setEnabled(not recording)
        if recording:
            first = wav if wav is not None else iqr
            text = f"\u25cf REC {fmt_elapsed(first.elapsed)}"
            if wav is not None:
                text += f"   WAV {fmt_size(wav.bytes_written + 44)}"
            if iqr is not None:
                text += f"   IQ {fmt_size(iqr.bytes_written)}"
                if iqr.dropped_chunks:
                    text += f" ({iqr.dropped_chunks} dropped!)"
            style = "color: #ff5252; font-weight: 600;"
        elif self._rec_last:
            text, style = self._rec_last, ""
        elif self.rec_iq_check.isChecked():
            text, style = IQ_WARNING, "color: #f0b429;"
        else:
            text, style = "Files go to the recordings folder in the project directory.", ""
        _set_style(self.rec_info, style)
        _set_tip(self.rec_info, text)
        self._rec_full = text
        self._elide_into(self.rec_info, text)

    def _on_live_opened(self, generation: int, description: str, gains) -> None:
        if generation != self._live_generation:
            return
        self._live_active = True
        self._device_desc = description
        self._device_gains = list(gains or [])
        self.waterfall.set_message(None)
        caps = dict(getattr(self._worker, "caps", {}) or {})
        if self._source_key == SOURCE_FILE:
            caps.update(bias_tee=False, bias_tee_note="IQ replay: no dongle, so no bias-tee.")
        elif not caps.get("bias_tee") and not caps.get("bias_tee_note"):
            caps["bias_tee_note"] = ("This rtlsdr.dll doesn't have rtlsdr_set_bias_tee. Install the "
                                     "RTL-SDR Blog driver release (the V4 needs it anyway).")
        self._set_caps(caps)
        self._update_eq_label()
        verb = "Replaying" if self._source_key == SOURCE_FILE else "Live"
        self.set_status(f"{verb}: {description}. Click the spectrum or waterfall to tune."
                        + self._audio_note)
        self._update_gain_ui()

    def _note_recovery(self) -> None:
        '''v3.5.2: the EQ diverged or non-finite samples were cleaned up; say so once.'''
        now = time.monotonic()
        if now - getattr(self, "_recovery_note_at", -1e9) < 5.0:
            return
        self._recovery_note_at = now
        self.set_status("EQ diverged, reset: audio recovered automatically.", warn=True)

    def _on_live_block(self, block) -> None:
        worker = self._worker
        try:
            if (block.generation != self._live_generation or not self._running
                    or self._source_key not in LIVE_SOURCES):
                return
            self._live_active = True
            if block.tuned_hz == self.target.freq_hz:
                self.waterfall.push_frame(block.spectrum_db, self._static_feed(block.spectrum_db))
                if self.panel.is_side_by_side():
                    self.audio_waterfall.set_message(None)
                    self.audio_waterfall.advance()
                self._feed_snr(block.snr_db)
                if self._eq_on:
                    self._update_eq_label(block.eq_quality, block.eq_improvement_db,
                                          getattr(block, "eq_state", None))
                self._update_blend_label(block.blend if block.stereo else 0.0)
                self._update_clip(getattr(block, "clip", None))
                if getattr(block, "recovered", False):
                    self._note_recovery()
                if self._ppm_est is not None:
                    self._feed_ppm(block.freq_offset_hz)
                self._pilot_stereo = bool(block.stereo)
                self._update_signal_ui()
                if block.rds is not None:
                    self.apply_rds_state(block.rds)
        finally:
            if worker is not None:
                worker.ack_display()  # audio never waits on this; it just paces the frames

    def _on_live_failed(self, generation: int, message: str) -> None:
        if generation != self._live_generation:
            return
        self._stop_live()
        self.waterfall.set_message(
            "The SDR stopped.\nSee the status message above, or switch back to Simulated RF.")
        self.set_status(message, warn=True)
        self._update_signal_ui()

    # ------------------------------------------------------------------
    # Simulated RDS, keyboard / wheel tuning
    # ------------------------------------------------------------------
    def _sim_rds_tick(self, mhz: float) -> None:
        from modules.spectrum import sim_rds_for
        info = sim_rds_for(mhz)
        if info is None or self._snr < 15:
            return
        key = round(mhz, 2)
        if self._sim_rds_key != key:
            self._sim_rds_key = key
            self._sim_rds = (SimRdsFeeder(*info), RdsBitDecoder())
        feeder, decoder = self._sim_rds
        decoder.push_bits(feeder.take(self.FRAME_INTERVAL_MS / 1000))
        self.apply_rds_state(decoder.state)

    def _queue_retune(self) -> None:
        """Forward the frequency to the live worker at most every 150 ms (leading + trailing)."""
        if self._worker is None:
            return
        if self._retune_timer.isActive():
            self._retune_pending = True
            return
        self._worker.set_frequency(self.target.freq_hz)
        self._retune_pending = False
        self._retune_timer.start()

    def _flush_retune(self) -> None:
        if self._retune_pending and self._worker is not None:
            self._retune_pending = False
            self._worker.set_frequency(self.target.freq_hz)
            self._retune_timer.start()

    @staticmethod
    def _is_text_input(widget) -> bool:
        if isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return True
        return isinstance(widget, QComboBox) and widget.isEditable()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        mods = event.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                    | Qt.KeyboardModifier.AltModifier)
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not mods \
                and not self._is_text_input(QApplication.focusWidget()):
            self.step(FM_STEP_MHZ if key == Qt.Key.Key_Right else -FM_STEP_MHZ)
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        """Shift+wheel tunes. Windows may report Shift+wheel as a horizontal delta."""
        if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            event.ignore()
            return
        delta = event.angleDelta().y() or event.angleDelta().x()
        self._wheel_accum += delta
        steps = int(self._wheel_accum / 120)
        if steps:
            self._wheel_accum -= steps * 120
            self.step(steps * FM_STEP_MHZ)
        event.accept()

    # ------------------------------------------------------------------
    # Channel bandwidth (draggable passband)
    # ------------------------------------------------------------------
    def bandwidth_hz(self) -> int:
        return self._bandwidth_hz

    def set_bandwidth_hz(self, hz: float) -> None:
        """Programmatic change (same path as dragging the passband edges)."""
        self.waterfall.set_bandwidth_hz(hz, commit=True)

    def _on_bandwidth_changed(self, hz: int) -> None:
        self._bandwidth_hz = int(hz)          # the worker is updated from _on_edges_changed
        self._refresh_stereo_tip()
        if self._source_key == SOURCE_SIM:
            self._update_signal_ui()

    def _on_bandwidth_committed(self, hz: int) -> None:
        self._bandwidth_hz = int(hz)
        self.settings.set("fm_filter_v35", True)
        ok = self.settings.set("fm_bandwidth_hz", self._bandwidth_hz)
        note = f"Channel bandwidth {self._bandwidth_hz / 1000:g} kHz."
        if self._bandwidth_hz < STEREO_MIN_BANDWIDTH_HZ:
            note += " Below about 120 kHz stereo is lost (mono)."
        if not ok:
            note += " (Couldn't save the setting.)"
        self.set_status(note)

    def _load_edges(self) -> tuple[int, int]:
        saved = self.settings.get("fm_edges")
        try:
            lo, hi = (int(saved[0]), int(saved[1]))
            if lo + hi == self._bandwidth_hz or abs(lo + hi - self._bandwidth_hz) < 1000:
                return clamp_edge(lo), clamp_edge(hi)
        except (TypeError, ValueError, IndexError, KeyError):
            pass
        half = self._bandwidth_hz / 2
        return half, half

    def edges_hz(self) -> tuple[int, int]:
        return int(self._edges[0]), int(self._edges[1])

    def set_edges_hz(self, lo_hz: float, hi_hz: float, commit: bool = True) -> tuple[int, int]:
        return self.waterfall.set_edges_hz(lo_hz, hi_hz, commit=commit)

    def reset_edges(self) -> None:
        if self._auto_width:
            self.set_auto_width(False, announce=False)
        self.waterfall.set_bandwidth_hz(2 * DEFAULT_EDGE_HZ, commit=True)

    def _on_edges_changed(self, lo: int, hi: int) -> None:
        self._edges = (lo, hi)
        self._bandwidth_hz = int(lo + hi)
        if self._worker is not None:
            if lo == hi:
                self._worker.set_bandwidth(self._bandwidth_hz)
            else:
                self._worker.set_edges(lo, hi)
        self._sync_edge_spins()

    def _on_edges_committed(self, lo: int, hi: int) -> None:
        self._edges = (lo, hi)
        self.settings.set("fm_edges", [int(lo), int(hi)])
        self.settings.set("fm_filter_v35", True)
        if lo != hi:
            note = f"Channel filter {edges_text(int(lo), int(hi))} (asymmetric)."
            if lo + hi < STEREO_MIN_BANDWIDTH_HZ:
                note += " Below about 120 kHz stereo is lost (mono)."
            self.set_status(note)
        if self._rec_log is not None:          # v3.8.5: log the width as soon as the drag ends
            self._rec_log.check()

    def _sync_edge_spins(self) -> None:
        dlg = self._radio_dialog
        if dlg is not None:
            dlg.sync_edges()

    def edges_hz(self) -> tuple[int, int]:
        return (int(self._edges[0]), int(self._edges[1]))

    def set_edges_hz(self, lo_hz: float, hi_hz: float) -> None:
        """Numeric edge entry (Radio settings): same path as dragging and committing."""
        if self._auto_width:
            self.set_auto_width(False, announce=False)
        self.waterfall.set_edges_hz(lo_hz, hi_hz, commit=True)

    # ------------------------------------------------------------------
    # Static detection (waterfall overlay) and Fit edges
    # ------------------------------------------------------------------
    def static_detection_on(self) -> bool:
        return self._static is not None

    def set_static_detection(self, on: bool) -> None:
        on = bool(on)
        if self.static_button.isChecked() != on:
            self.static_button.blockSignals(True)
            self.static_button.setChecked(on)
            self.static_button.blockSignals(False)
        self.fit_button.setEnabled(on)
        if on and self._static is None:
            self._static = StaticDetector(self.waterfall.span_mhz * 1e6, 512)
            self._static_count = 0
            self._static_summary = ""
            self.set_status("Static detection on: collecting a few seconds of spectrum...")
        elif not on:
            self._static = None
            self._static_report = None
            self.waterfall.set_static_report(None)

    def _static_feed(self, frame) -> bool:
        impulse = False
        if self._auto_width:
            impulse = self._auto_width_feed(frame)
        det = self._static
        if det is None:
            return impulse
        span = self.waterfall.span_mhz * 1e6
        if abs(det.span_hz - span) > 1 or det.bins != len(frame):
            det.configure(span, len(frame))
        impulse = det.feed(frame)
        self._static_count += 1
        if self._static_count % 8 == 0:
            rep = det.analyze()
            self._static_report = rep
            self.waterfall.set_static_report(rep)
            summary = rep.summary()
            if summary != self._static_summary:
                self._static_summary = summary
                self.set_status(summary, warn=bool(rep.flags or rep.in_band))
        return impulse

    def static_report(self):
        return self._static_report

    def fit_edges_now(self) -> str:
        if self._static is None:
            self.set_static_detection(True)
            return ""
        if len(self._static.frames) < 4:
            text = "Static detection needs a couple more seconds of spectrum before fitting."
            self.set_status(text, warn=True)
            return text
        rep = self._static.analyze()
        self._static_report = rep
        self.waterfall.set_static_report(rep)
        lo, hi, text = fit_edges(rep, self.edges_hz())
        if self._auto_width:
            self.set_auto_width(False, announce=False)
            text += " (Auto width turned off.)"
        self.waterfall.set_edges_hz(lo, hi, commit=True)
        self.set_status(text, warn=bool(rep.in_band))
        return text

    # ------------------------------------------------------------------
    # Auto width (adaptive IF bandwidth)
    # ------------------------------------------------------------------
    def auto_width_on(self) -> bool:
        return self._auto_width

    def set_auto_width(self, on: bool, announce: bool = True) -> None:
        on = bool(on)
        self._auto_width = on
        self.settings.set("fm_auto_width", on)
        self._auto_ctl.reset()
        self._auto_static = None
        self._auto_count = 0
        dlg = self._radio_dialog
        if dlg is not None:
            dlg.sync_auto_width()
        if announce:
            self.set_status("Auto width on: the filter follows the signal and interference, "
                            "gradually. Dragging an edge turns it off." if on else "Auto width off.")

    def _on_edges_user_changed(self) -> None:
        if self._auto_width:
            self.set_auto_width(False, announce=False)
            self.set_status("Auto width off: you moved the edges yourself.")

    def _auto_width_feed(self, frame) -> bool:
        det = self._auto_static
        span = self.waterfall.span_mhz * 1e6
        if det is None:
            det = self._auto_static = StaticDetector(span, len(frame))
            self._auto_count = 0
        if abs(det.span_hz - span) > 1 or det.bins != len(frame):
            det.configure(span, len(frame))
        impulse = det.feed(frame)
        self._auto_count += 1
        if self._auto_count % 8 == 0 and len(det.frames) >= 6:
            rep = det.analyze()
            plan = plan_fit(rep, self.edges_hz())
            new = self._auto_ctl.update(self.edges_hz(), plan)
            if new is not None:
                self._setting_edges = True
                try:
                    self.waterfall.set_edges_hz(new[0], new[1], commit=False)
                finally:
                    self._setting_edges = False
        return impulse

    # ------------------------------------------------------------------
    # Equalizer and stereo blend
    # ------------------------------------------------------------------
    def set_equalizer(self, on) -> None:
        """True / False (v3.5) or a mode name: "off", "auto", "on"."""
        if isinstance(on, str):
            self.set_eq_mode(on)
        else:
            self.set_eq_mode("on" if on else "off")

    def set_eq_mode(self, mode: str) -> None:
        mode = mode if mode in ("off", "auto", "on") else "auto"
        self._eq_mode = mode
        self._eq_on = mode != "off"
        idx = ("off", "auto", "on").index(mode)
        if self.eq_combo.currentIndex() != idx:
            self.eq_combo.blockSignals(True)
            self.eq_combo.setCurrentIndex(idx)
            self.eq_combo.blockSignals(False)
        self.settings.set("fm_eq_mode", mode)
        self.settings.set("fm_equalizer", mode == "on")
        if self._worker is not None:
            self._worker.set_equalizer(mode)
        self._eq_state = "off" if mode == "off" else ("on" if mode == "on" else "clean")
        self._update_eq_label()

    def eq_mode(self) -> str:
        return self._eq_mode

    def equalizer_on(self) -> bool:
        return self._eq_on

    CLIP_ON = 0.01          # red above 1 % clipped samples
    CLIP_OFF = 0.005        # back to normal below 0.5 % (hysteresis)

    def clip_fraction(self) -> float | None:
        return self._clip

    def _update_clip(self, clip) -> None:
        """ADC overload readout next to RF GAIN. Text/style change only when the value does."""
        self._clip = None if clip is None else float(clip)
        if clip is None:
            state, text = "idle", ""
        else:
            was = self._clip_state == "clip"
            over = clip > (self.CLIP_OFF if was else self.CLIP_ON)
            state = "clip" if over else "ok"
            if state == self._clip_state and not self._reading_due("clip"):
                return
            pct = clip * 100
            text = (f"CLIP {pct:.0f}%" if pct >= 9.5 else f"CLIP {pct:.1f}%") if over else                    ("ADC ok" if pct < 0.05 else f"clip {pct:.1f}%")
            if over and not self._clip_warned:
                self._clip_warned = True
                self.set_status(f"The dongle is overloaded ({pct:.0f}% of samples clipped). Lower "
                                "the RF gain or use Radio... > Optimize gain.", warn=True)
        _set_text(self.clip_label, text)
        if state != self._clip_state:
            self._clip_state = state
            self.clip_label.setProperty("state", state)
            _repolish(self.clip_label)

    def _reading_due(self, key: str, every: float = 0.5) -> bool:
        """Live readouts change at most twice a second (no per-frame setText)."""
        stamps = self.__dict__.setdefault("_reading_stamps", {})
        now = time.monotonic()
        if now - stamps.get(key, -1e9) < every:
            return False
        stamps[key] = now
        return True

    EQ_BADGE = {
        "off": "EQ: Off",
        "on": "EQ: On",
        "active": "EQ: Auto, active",
        "clean": "EQ: Auto, bypassed (clean)",
        "unstable": "EQ: Auto, bypassed (unstable)",
        "idle": "EQ: Auto (live/IQ only)",
    }

    def eq_badge_state(self) -> str:
        if self._eq_mode == "off":
            return "off"
        if self._eq_mode == "on":
            return "on"
        if self._source_key == SOURCE_SIM:
            return "idle"
        return self._eq_state if self._eq_state in ("active", "clean", "unstable") else "clean"

    def _update_eq_label(self, quality=None, gain_db: float = 0.0, state: str | None = None) -> None:
        """Smart EQ badge: always shows the real state, with a colour per state. Text and
        style change only when the state changes."""
        if not hasattr(self, "eq_label"):
            return
        if state is not None and self._eq_mode == "auto":
            self._eq_state = state
        st = self.eq_badge_state()
        text = self.EQ_BADGE[st]
        if quality is not None and st in ("on", "active") and self._reading_due("eq", 1.0):
            self.eq_label.setToolTip(f"Envelope flatness {quality * 100:.0f}%, "
                                     f"ripple {gain_db:+.1f} dB vs. before the equalizer")
        _set_text(self.eq_label, text)
        if self.eq_label.property("state") != st:
            self.eq_label.setProperty("state", st)
            _repolish(self.eq_label)

    def set_stereo_blend(self, on: bool) -> None:
        self._blend_on = bool(on)
        if self.blend_check.isChecked() != self._blend_on:
            self.blend_check.blockSignals(True)
            self.blend_check.setChecked(self._blend_on)
            self.blend_check.blockSignals(False)
        self.settings.set("fm_stereo_blend", self._blend_on)
        if self._worker is not None:
            self._worker.set_stereo_blend(self._blend_on)
        self._update_blend_label(None)

    def stereo_blend_on(self) -> bool:
        return self._blend_on

    def _update_blend_label(self, amount: float | None) -> None:
        if not hasattr(self, "blend_label"):
            return
        if not self._blend_on:
            text = "hard"
        elif amount is None:
            text = "--"
        else:
            self._blend_amount = amount
            if not self._reading_due("blend") and self.blend_label.text().endswith("%"):
                return
            text = f"{int(round(amount * 20)) * 5}%"
        _set_text(self.blend_label, text)
        self._blend_amount = amount

    def blend_amount(self) -> float | None:
        return getattr(self, "_blend_amount", None)

    # ------------------------------------------------------------------
    # Radio settings: gain optimizer, ppm, bias-tee
    # ------------------------------------------------------------------
    def open_radio_settings(self) -> RadioSettingsDialog:
        if self._radio_dialog is None:
            self._radio_dialog = RadioSettingsDialog(self, self)
        self._radio_dialog.refresh()
        self._radio_dialog.show()
        self._radio_dialog.raise_()
        return self._radio_dialog

    def radio_caps(self) -> dict:
        return dict(self._caps)

    def _set_caps(self, caps: dict) -> None:
        self._caps = caps
        note = caps.get("gain_note") or ""      # this SDR sets its own gain here
        self.gain_auto_check.setEnabled(not note)
        self.gain_slider.setToolTip(note)
        self.gain_auto_check.setToolTip(note)
        self.optimize_gain_button.setEnabled(not note)
        self.optimize_gain_button.setToolTip(note or OPTIMIZE_GAIN_TIP)
        self._update_gain_ui()
        self.radio_caps_changed.emit(dict(caps))

    def is_gain_sweeping(self) -> bool:
        return self._sweeping

    def _gain_blocker(self) -> str:
        if self._suspended:
            return "Select this tab first (it is paused)."
        if not self._running:
            return "Press Start first."
        if self._source_key == SOURCE_FILE:
            return "The gain is baked into an IQ recording; the optimizer needs the live dongle."
        if self._source_key == SOURCE_RTL and (self._worker is None or not self._live_active):
            return "Wait for the RTL-SDR to start, then try again."
        return self._caps.get("gain_note") or ""

    def start_gain_optimizer(self) -> str:
        if self._sweeping:
            return ""
        problem = self._gain_blocker()
        if problem:
            self.set_status(problem, warn=True)
            self.gain_sweep_finished.emit({"text": problem, "cancelled": True, "points": [],
                                           "best": None})
            return problem
        gains = self._device_gains or GAIN_STEPS_DB
        steps = sweep_steps(gains, 15)
        self._sweeping = True
        self._sweep_restore = (self.gain_auto(), self.gain_db())
        if self._source_key == SOURCE_SIM:
            self._sim_sweep = {"steps": steps, "i": 0, "points": []}
            self._sim_sweep_timer.start()
        else:
            self._worker.start_gain_sweep(steps)
        self.set_status(f"Optimizing gain: trying {len(steps)} settings...")
        self.radio_caps_changed.emit(dict(self._caps))
        return ""

    def cancel_gain_optimizer(self) -> None:
        if not self._sweeping:
            return
        if self._sim_sweep is not None:
            self._sim_sweep_timer.stop()
            pts = self._sim_sweep["points"]
            self._sim_sweep = None
            self._on_sweep_done({"best": None, "points": pts, "cancelled": True,
                                 "message": "Gain sweep cancelled; gain put back."})
        elif self._worker is not None:
            self._worker.cancel_gain_sweep()

    def _sim_sweep_step(self) -> None:
        sw = self._sim_sweep
        if sw is None:
            self._sim_sweep_timer.stop()
            return
        g = sw["steps"][sw["i"]]
        p = simulated_gain_point(g, max(5.0, self._snr))
        sw["points"].append(p)
        sw["i"] += 1
        self._on_sweep_progress({"index": sw["i"], "total": len(sw["steps"]), "gain_db": g,
                                 "snr_db": p.snr_db, "clip": p.clip, "points": list(sw["points"])})
        if sw["i"] >= len(sw["steps"]):
            self._sim_sweep_timer.stop()
            self._sim_sweep = None
            self._on_sweep_done({"best": choose_best_gain(sw["points"]), "points": sw["points"],
                                 "cancelled": False, "message": "", "simulated": True})

    def _on_sweep_progress(self, info: dict) -> None:
        self.set_status(f"Optimizing gain: {info['index']}/{info['total']} "
                        f"({info['gain_db']:.1f} dB, SNR {info['snr_db']:.1f} dB)")
        self.gain_sweep_progress.emit(info)

    def _on_sweep_done(self, info: dict) -> None:
        self._sweeping = False
        best = info.get("best")
        pts = info.get("points") or []
        if info.get("cancelled") or best is None:
            auto, db = getattr(self, "_sweep_restore", (self.gain_auto(), self.gain_db()))
            self._set_gain_controls(auto, db)
            text = info.get("message") or "Gain sweep stopped."
            warn = True
        else:
            self._set_gain_controls(False, best.gain_db)
            text = f"Best gain {best.gain_db:.1f} dB (SNR {best.snr_db:.1f} dB)"
            if best.overloaded:
                text += ". Every setting overloaded: the station is very strong; consider an attenuator."
            elif any(p.overloaded for p in pts):
                over = min(p.gain_db for p in pts if p.overloaded)
                text += f"; overload starts at {over:.1f} dB."
            if info.get("simulated"):
                text += " (simulated)"
            warn = False
        self.set_status(text, warn=warn)
        self.gain_sweep_finished.emit({**info, "text": text})
        self.radio_caps_changed.emit(dict(self._caps))

    def _set_gain_controls(self, auto: bool, db: float) -> None:
        self.gain_slider.blockSignals(True)
        self.gain_auto_check.blockSignals(True)
        self.gain_slider.setValue(int(round(db * 10)))
        self.gain_auto_check.setChecked(bool(auto))
        self.gain_slider.blockSignals(False)
        self.gain_auto_check.blockSignals(False)
        self._update_gain_ui()

    def ppm(self) -> int:
        return self._ppm

    def set_ppm(self, ppm: int) -> None:
        ppm = int(ppm)
        if ppm == self._ppm:
            return
        self._ppm = ppm
        self.settings.set("rtl_ppm", ppm)
        if self._worker is not None:
            self._worker.set_ppm(ppm)
        self.set_status(f"Frequency correction {ppm:+d} ppm.")

    def start_ppm_estimate(self) -> str:
        if self._source_key == SOURCE_SIM or not self._running or self._worker is None:
            text = ("The ppm estimate needs real signal: the live RTL-SDR or an IQ recording, "
                    "tuned to a strong, clear FM station.")
            self.ppm_estimate_done.emit({"text": text, "ppm": None})
            return text
        self._ppm_est = PpmEstimator(self.target.freq_hz, self._ppm)
        self._ppm_last_t = None
        text = "Measuring the station's carrier for about 4 seconds..."
        self.set_status(text)
        self.ppm_estimate_done.emit({"text": text, "ppm": None})
        return ""

    def _feed_ppm(self, offset_hz: float) -> None:
        est = self._ppm_est
        now = time.monotonic()
        dt = 0.0 if self._ppm_last_t is None else now - self._ppm_last_t
        self._ppm_last_t = now
        est.feed(offset_hz, dt)
        if not est.done:
            return
        self._ppm_est = None
        ppm = est.result()
        off, spread = est.offset_hz(), est.spread_hz()
        text = (f"Carrier offset {off:+.0f} Hz (spread {spread:.0f} Hz) at "
                f"{self.current_mhz():g} MHz: suggested correction {ppm:+d} ppm "
                f"(now {self._ppm:+d}).")
        if self._snr < 20:
            text += " The signal is weak, so this may be off: try a stronger station."
        if spread > 400:
            text += " The reading wandered a lot; measure again on a steadier station."
        can_apply = self._source_key == SOURCE_RTL
        if not can_apply:
            text += " (Measured from the IQ recording; applying it only affects the live dongle.)"
        self.set_status(text)
        self.ppm_estimate_done.emit({"text": text, "ppm": ppm, "offset_hz": off,
                                     "spread_hz": spread, "can_apply": can_apply})

    def bias_tee(self) -> bool:
        return bool(FmRadioTab.bias_tee_on)

    def set_bias_tee(self, on: bool) -> bool:
        on = bool(on)
        if on and not self._caps.get("bias_tee"):
            self.set_status(self._caps.get("bias_tee_note") or "Bias-tee isn't available.", warn=True)
            self.radio_caps_changed.emit(dict(self._caps))
            return False
        FmRadioTab.bias_tee_on = on
        if self._worker is not None:
            self._worker.set_bias_tee(on)
        self.set_status("Bias-tee ON: 5 V on the antenna port (powered LNA/antenna only)."
                        if on else "Bias-tee off.", warn=on)
        self.radio_caps_changed.emit(dict(self._caps))
        return True

    # ------------------------------------------------------------------
    # Diagnostics (Diag button, or RADIO_BROWSER_DIAG=1)
    # ------------------------------------------------------------------
    def _on_diag_toggled(self, on: bool) -> None:
        self.diag_label.setVisible(bool(on))
        self._update_diag_timer()
        if on:
            self.update_diagnostics()

    def _update_diag_timer(self) -> None:
        if self.diag_button.isChecked():
            self._diag_timer.start()
        else:
            self._diag_timer.stop()

    def diagnostics_text(self) -> str:
        worker = self._worker
        if worker is None or not self._live_active:
            return "Diagnostics: waiting for live RTL-SDR audio..."
        a = self.audio.stats()
        w = worker.stats()
        speed = (w["budget_ms"] / w["dsp_ms"]) if w["dsp_ms"] > 0 else 0.0
        return (
            f"Audio buffer {a['fill_ms']:.0f} ms"
            f"{' (prebuffering)' if a['prebuffering'] else ''}"
            f" | underruns {a['underruns']} (silence {a['silence_ms']:.0f} ms,"
            f" overrun {a['overrun_ms']:.0f} ms) | drift trim {a['trim_ppm']:+.0f} ppm"
            f" | DSP {w['dsp_ms']:.1f} ms/chunk (peak {w['dsp_peak_ms']:.1f}) of"
            f" {w['budget_ms']:.0f} ms budget = {speed:.0f}x real time, late {w['late_chunks']}"
            f" | USB {w['read_mode']}, dropped {w['usb_dropped']}"
            f" | display {w['frames_sent']} frames sent, {w['frames_skipped']} skipped,"
            f" paint {self.waterfall.paint_ms:.0f} ms"
            f"{self._eq_diag(worker)}"
            f"{' (light gfx)' if self.waterfall.light_gfx else ''}")

    @staticmethod
    def _eq_diag(worker) -> str:
        pipe = worker.pipeline
        if pipe is None or not pipe.demod.eq_enabled:
            return ""
        return f" | equalizer {pipe.demod.eq_ms:.1f} ms/chunk"

    def update_diagnostics(self) -> None:
        if not self.diag_label.isHidden():
            self.diag_label.setText(self.diagnostics_text())

    # ------------------------------------------------------------------
    # Frame loop
    # ------------------------------------------------------------------
    def tick(self) -> None:
        """Produce one simulated spectrum/waterfall frame (called by the timer)."""
        if not self._running or self._source_key != SOURCE_SIM:
            return
        mhz = self.current_mhz()
        frame = self._sim.read_frame(mhz)
        self.waterfall.push_frame(frame, self._static_feed(frame))
        if self.panel.is_side_by_side():
            self.audio_waterfall.set_message("Simulated FM has no audio. Switch the source to "
                                             "RTL-SDR (or an IQ file).")
            self.audio_waterfall.advance()
        self._feed_snr(estimate_snr(frame, mhz, self.waterfall.span_mhz,
                                    self._bandwidth_hz / 1e6))
        # Simulated ADC: the toy model clips above about 46 dB of manual gain.
        self._update_clip(0.0 if self.gain_auto() else simulated_gain_point(self.gain_db(), 35.0).clip)
        if self._blend_on:
            amount = self._sim_blend.update(self._snr - 14.0, self._snr >= STEREO_OFF_DB)
            self._update_blend_label(amount)
        self._update_signal_ui()
        self._sim_rds_tick(mhz)

    def _feed_snr(self, snr: float) -> None:
        if self._snr_primed:
            self._snr = 0.7 * self._snr + 0.3 * snr
        else:
            self._snr = snr
            self._snr_primed = True
        self.audio_chain.snr_db = self._snr

    def _write_audio(self, audio) -> None:
        """Called in the DSP thread: run the post-demod chain, then the jitter buffer."""
        out = self.audio_chain.process(audio)
        if len(out):
            self.audio_waterfall.feed(out)
            rec = self._wav_rec
            if rec is not None:             # before volume/mute: muting doesn't pause recording
                rec.write(out.copy())
            if len(out):
                delayed = self.audio_delay.process(out)
                self.audio.write(delayed.astype(np.float32) / 32767.0)

    def open_audio_settings(self) -> None:
        if self.audio_dialog is None:
            self.audio_dialog = AudioSettingsDialog(self.audio_chain.params, self.audio_store,
                                                    f"Audio settings - {self.tab_title()}", self)
            self.audio_dialog.params_changed.connect(self.set_audio_params)
        self.audio_dialog.set_cost(self.audio_chain.last_ms)
        self.audio_dialog.show()
        self.audio_dialog.raise_()

    def set_audio_params(self, params: dict) -> None:
        self.audio_chain.set_params(params)
        self._log_changes()
        self.audio_store.save_last(params)

    def snr_db(self) -> float:
        return self._snr

    def _update_signal_ui(self) -> None:
        sim = self._source_key == SOURCE_SIM
        live = self._running and (sim or self._live_active)
        if not live:
            self._snr = 0.0
            self.snr_bar.setValue(0)
            self.snr_label.setText("\u2014 dB")
            self._stereo = False
            self._set_stereo_badge("off")
            return
        snr = self._snr
        self.snr_bar.setValue(int(min(SNR_METER_MAX, max(0, round(snr)))))
        text = f"{snr:4.1f} dB \u00b7 {s_meter_text(snr)}"
        if self.snr_label.text() != text:
            self.snr_label.setText(text)
        if not sim:
            self._stereo = self._pilot_stereo  # real 19 kHz pilot detection
        elif self._stereo:
            self._stereo = snr >= STEREO_OFF_DB
        else:
            self._stereo = snr >= STEREO_ON_DB
        self._update_stereo_badge()

    def _heard_blend(self) -> float:
        """Stereo share actually heard: 0 mono .. 1 full stereo."""
        if not self._stereo:
            return 0.0
        if self._bandwidth_hz < STEREO_MIN_BANDWIDTH_HZ:
            return 0.0
        if not self._blend_on:
            return 1.0
        amt = getattr(self, "_blend_amount", None)
        return 1.0 if amt is None else float(amt)

    def _update_stereo_badge(self) -> None:
        if not self._stereo:
            self._set_stereo_badge("mono", "MONO")
        else:
            b = self._heard_blend()
            if b <= 0.05:
                self._set_stereo_badge("weak", "MONO (weak)")
            elif b >= 0.95:
                self._set_stereo_badge("stereo", "STEREO")
            else:
                pct = int(round(b * 20)) * 5
                self._set_stereo_badge("blend", f"BLEND {pct}%")
        self._refresh_stereo_tip()

    def _refresh_stereo_tip(self) -> None:
        pilot = "detected" if self._stereo else "not detected"
        if self._stereo:
            heard = self._heard_blend()
            tip = f"19 kHz stereo pilot: {pilot}. Stereo heard: {int(round(heard * 100))}%"
            if heard < 0.95:
                tip += " (stereo blend is fading to mono because the stereo signal is weak or noisy)"
            tip += "."
        else:
            tip = f"19 kHz stereo pilot: {pilot}. Playing mono."
        if self._bandwidth_hz < STEREO_MIN_BANDWIDTH_HZ:
            tip += " Stereo is off: the channel is narrower than 120 kHz."
        _set_tip(self.stereo_badge, tip)

    def _set_stereo_badge(self, state: str, text: str | None = None) -> None:
        if text is None:
            text = "STEREO" if state == "stereo" else "MONO"
        _set_text(self.stereo_badge, text)
        if self.stereo_badge.property("state") == state:
            return  # re-polishing the stylesheet every frame is costly under software rendering
        self.stereo_badge.setProperty("state", state)
        _repolish(self.stereo_badge)

    def is_stereo(self) -> bool:
        return self._stereo

    # ------------------------------------------------------------------
    # Audio and gain controls
    # ------------------------------------------------------------------
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self.mute_button.isChecked() != self._muted:
            self.mute_button.setChecked(self._muted)  # re-enters with same value
            return
        self.mute_button.setText("Muted" if self._muted else "Mute")
        self._update_volume_ui()

    def volume(self) -> int:
        return self.volume_slider.value()

    def set_volume(self, percent: int) -> None:
        self.volume_slider.setValue(int(percent))

    def _on_volume_changed(self, _value: int) -> None:
        self.audio_chain.volume = self.volume_slider.value() / 100.0
        # Moving the volume slider while muted unmutes, like most players.
        if self._muted:
            self.set_muted(False)
        self._update_volume_ui()

    def _update_volume_ui(self) -> None:
        if self._muted:
            self.volume_label.setText("Muted")
        else:
            self.volume_label.setText(f"{self.volume_slider.value()}%")
        self.volume_slider.setProperty("dim", "true" if self._muted else "false")
        _repolish(self.volume_slider)
        self.audio.set_volume(self.volume_slider.value(), self._muted)

    def gain_auto(self) -> bool:
        return self.gain_auto_check.isChecked()

    def gain_db(self) -> float:
        return self.gain_slider.value() / 10

    def _on_gain_changed(self, *_args) -> None:
        self._update_gain_ui()

    def _update_gain_ui(self) -> None:
        auto = self.gain_auto()
        fixed = bool(self._caps.get("gain_note"))
        self.gain_slider.setEnabled(not auto and not fixed)
        if auto or fixed:
            self.gain_label.setText("AGC")
        elif self._device_gains:
            actual = min(self._device_gains, key=lambda g: abs(g - self.gain_db()))
            self.gain_label.setText(f"{actual:.1f} dB")
        else:
            self.gain_label.setText(f"{self.gain_db():.1f} dB")
        self._sim.set_gain(auto, self.gain_db())
        if self._worker is not None:
            self._worker.set_gain(auto, self.gain_db())
            if self._iq_rec is not None:
                self._iq_rec.note_gain_change(auto, self.gain_db())

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------
    def _rebuild_presets(self) -> None:
        while self.preset_layout.count():
            item = self.preset_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.preset_buttons = {}
        for preset in self.presets.presets():
            if getattr(preset, "mode", "fm") == "am":
                continue
            text = f"{fmt_mhz(preset.freq_mhz)}  \u00b7  {preset.label}"
            button = QPushButton(text)
            button.setCheckable(True)
            button.setToolTip("Click to tune. Right-click to remove.")
            button.clicked.connect(
                lambda _checked=False, f=preset.freq_mhz: self._tune_preset(f))
            button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            button.customContextMenuRequested.connect(
                lambda pos, f=preset.freq_mhz, b=button: self._preset_menu(f, b, pos))
            self.preset_layout.addWidget(button)
            self.preset_buttons[preset.freq_mhz] = button
        self.preset_layout.addStretch(1)
        self._refresh_preset_checks()

    def _tune_preset(self, freq: float) -> None:
        self.tune_to_mhz(freq)
        preset = self.presets.get(freq)
        if preset is not None and preset.edges:
            self.waterfall.set_edges_hz(*preset.edges)

    def _refresh_preset_checks(self) -> None:
        mhz = self.current_mhz()
        for freq, button in self.preset_buttons.items():
            button.setChecked(abs(freq - mhz) < 1e-6)

    def _preset_menu(self, freq: float, button: QPushButton, pos) -> None:
        menu = QMenu(button)
        action = menu.addAction(f"Remove preset {fmt_mhz(freq)}")
        if menu.exec(button.mapToGlobal(pos)) is action:
            self.remove_preset(freq)

    def _prompt_label(self, default: str) -> str | None:
        """Ask for a preset label. Returns None if cancelled. Tests override."""
        text, ok = QInputDialog.getText(
            self, "Save preset",
            f"Label for {fmt_mhz(self.current_mhz())} MHz:", text=default)
        return text if ok else None

    def _on_save_clicked(self) -> None:
        default = f"FM {fmt_mhz(self.current_mhz())}"
        label = self._prompt_label(default)
        if label is None:
            return
        self.save_current_preset(label)

    def save_current_preset(self, label: str | None = None) -> None:
        mhz = self.current_mhz()
        try:
            self.presets.add(mhz, label or "", self.edges_hz())
        except OSError as exc:
            self.set_status(f"Couldn't save presets: {exc}", warn=True)
        else:
            self.set_status(f"Saved preset {fmt_mhz(mhz)} MHz.")
        self._rebuild_presets()

    def remove_preset(self, freq_mhz: float) -> None:
        try:
            removed = self.presets.remove(freq_mhz)
        except OSError as exc:
            self.set_status(f"Couldn't save presets: {exc}", warn=True)
            removed = False
        if removed:
            self.set_status(f"Removed preset {fmt_mhz(freq_mhz)} MHz.")
        self._rebuild_presets()

    # ------------------------------------------------------------------
    # RDS (decoder arrives with Module #6)
    # ------------------------------------------------------------------
    def update_rds(self, ps: str | None = None, radio_text: str | None = None,
                   song: str | None = None) -> None:
        if not (ps or radio_text or song):
            self.clear_rds()
            return
        self.rds_ps_value.setText(ps or "\u2014")
        self._set_rt_text(radio_text or "\u2014")
        self.rds_song_value.setText(song or "\u2014")
        self._show_rds_fields(True)

    def _show_rds_fields(self, on: bool) -> None:
        self.rds_stack.setCurrentWidget(self.rds_fields if on else self.rds_waiting_label)

    def apply_rds_state(self, st) -> None:
        """Show a decoder RdsState (only touches widgets whose text changed)."""
        if st is None:
            return
        sync = (f"\u25cf Sync {st.quality * 100:.0f}%" if st.synced
                else ("\u25cb No sync" if st.groups == 0 else "\u25cb Sync lost"))
        if self.rds_sync_label.text() != sync:
            self.rds_sync_label.setText(sync)
        if st.pi is None and not st.ps:
            return
        info = []
        if st.pi is not None:
            info.append(f"PI {st.pi:04X}")
        if st.pty is not None:
            info.append(f"PTY {st.pty_name}")
        if st.tp:
            info.append("TP")
        if st.ta:
            info.append("TA")
        if st.clock:
            info.append(st.clock)
        ps = st.ps or ""
        values = (ps or "\u2026", st.radiotext, "  \u00b7  ".join(info))
        for widget, text in zip((self.rds_ps_value, self.rds_text_value, self.rds_song_value),
                                values):
            if widget is self.rds_text_value:
                self._set_rt_text(text)
            elif widget.text() != text:
                widget.setText(text)
        if self.rds_fields.isHidden():
            self._show_rds_fields(True)
        if ps != self._rds_ps:
            self._rds_ps = ps
            self.title_changed.emit()

    def rds_ps(self) -> str:
        return self._rds_ps

    def clear_rds(self) -> None:
        for value in (self.rds_ps_value, self.rds_text_value, self.rds_song_value):
            value.setText("")
        if hasattr(self, "rds_sync_label"):
            self.rds_sync_label.setText("")
        self._rt_full = ""
        self._show_rds_fields(False)
        self._sim_rds = None
        self._sim_rds_key = None
        if getattr(self, "_rds_ps", ""):
            self._rds_ps = ""
            self.title_changed.emit()
        self._rds_ps = ""

    def rds_has_data(self) -> bool:
        return not self.rds_fields.isHidden()

    # ------------------------------------------------------------------
    # Visibility: don't burn CPU while the tab is in the background
    # ------------------------------------------------------------------
    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        if self._running and not self._timer.isActive():
            self._timer.start()
        super().showEvent(event)


register_module("fm", FmRadioTab)
