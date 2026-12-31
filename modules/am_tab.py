"""Commercial AM radio tab (v3.8.0), rf.am.<kHz>.

530-1700 kHz AM broadcast. Live RTL-SDR Blog V4 reception uses its built-in HF
upconverter through rtlsdr_set_center_freq(); the dongle is tuned AM_OFFSET_HZ
above the station so the DC spike never lands on the carrier. With
RADIO_BROWSER_SOURCE=sim (or no dongle) a simulated AM band is generated.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (QDialog, QFormLayout, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QPushButton, QSlider, QVBoxLayout, QWidget)

from modules.am_dsp import (AGC_SPEEDS, DEMOD_MODES, DNR_LEVELS, EQ_RANGE_DB, IF_BANDWIDTHS_KHZ,
                            LOW_CUT_RANGE_HZ, NB_LEVELS, PRESET_NAMES, match_preset, norm_bandwidth,
                            preset_settings)
from modules.am_live import AM_OFFSET_HZ, LiveAmPipeline
from modules.audio_out import AudioOutput
from modules.audio_waterfall import AudioWaterfallWidget, WaterfallPanel
from modules.recording_log import (RecordingLog, gain_text, hz_or_off, loop_orientation_text, on_off,
                                   settings_path)
from modules.base import RadioTabWidget, register_module
from modules.iq_replay import GAIN_STEPS_DB
from modules.presets import PresetStore
from modules.recorder import (IQ_WARNING, IqRecorder, RecorderError, WavRecorder, fmt_elapsed,
                              fmt_size, make_path, recordings_dir)
from modules import sdr_devices
from modules.rtlsdr_source import RtlSdrLibrary, detect_rtlsdr
from modules.replay import ReplayBuffer
from modules.rtlsdr_worker import RtlSdrWorker
from modules.station_settings import SettingsTracker
from modules.ui_widgets import ClipBadge, ElidedLabel, GainControl
from modules.waterfall import WaterfallWidget
from modules.wbfm import FS_IN
from rf_router import RfTarget, parse_address
from version import APP_NAME, __version__

AM_MIN_KHZ = 530
AM_MAX_KHZ = 1700
STEPS_KHZ = (10, 9, 1)
HIGH_CUT_MIN_HZ, HIGH_CUT_MAX_HZ, HIGH_CUT_STEP_HZ = 800, 5000, 50

# Simulated AM broadcast stations: kHz -> (program tone Hz, strength)
SIM_AM_STATIONS = {
    540: (600, 0.25), 670: (800, 0.45), 720: (700, 0.35), 780: (1000, 0.5),
    890: (900, 0.4), 1000: (1200, 0.3), 1090: (1000, 0.6), 1120: (1100, 0.45),
    1200: (750, 0.3), 1380: (850, 0.25), 1500: (950, 0.3), 1680: (650, 0.2),
}


def clamp_khz(khz: float) -> int:
    return int(max(AM_MIN_KHZ, min(AM_MAX_KHZ, round(float(khz)))))


def configure_demod(d, s: dict) -> None:
    """Apply the tab's AM settings to a demodulator."""
    d.set_mode(s["demod"])
    d.set_bandwidth(s["bandwidth_khz"])
    d.set_agc(s["agc"])
    d.set_noise_blanker(s["nb"])
    d.set_auto_notch(s["notch"])
    d.set_eq(s["eq"])
    d.set_tone(s.get("bass", 0), s.get("mid", 0), s.get("treble", 0), s.get("low_cut"))
    d.set_dnr(s.get("dnr", "Off"))
    d.set_manual_notch(s.get("manual_notch"))
    d.set_high_cut(s.get("high_cut"))
    d.set_antifade(s.get("antifade", False))


def am_address(khz: float) -> str:
    return f"rf.am.{int(round(khz))}"


class SimAmSource:
    """Generates realistic AM broadcast I/Q at 1.92 Msps around a hardware center."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.center_hz = 0

    def read_iq(self, count: int) -> np.ndarray:
        t = (np.arange(count) + self.n) / FS_IN
        self.n += count
        iq = (self.rng.normal(0, 0.01, count) + 1j * self.rng.normal(0, 0.01, count))
        for khz, (tone, strength) in SIM_AM_STATIONS.items():
            off = khz * 1000.0 - self.center_hz
            if abs(off) > FS_IN * 0.48:
                continue
            mod = 1.0 + 0.6 * np.sin(2 * np.pi * tone * t) + 0.15 * np.sin(2 * np.pi * 2.3 * tone * t)
            iq += strength * mod * np.exp(2j * np.pi * off * t)
        # occasional impulse noise (static crashes)
        spikes = self.rng.random(count) < 2e-5
        iq[spikes] += self.rng.normal(0, 1.5, int(spikes.sum()))
        return iq.astype(np.complex64)


class SimAmWorker(QThread):
    """Drives LiveAmPipeline from SimAmSource in real time."""

    block_ready = Signal(object)
    opened = Signal(int, str, list)
    failed = Signal(int, str)
    sweep_progress = Signal(dict)
    sweep_done = Signal(dict)

    def __init__(self, tuned_hz: int, generation: int = 0, audio_write=None) -> None:
        super().__init__()
        self.generation = generation
        self.audio_write = audio_write
        self.pipeline = LiveAmPipeline()
        self.source = SimAmSource()
        self._freq = int(tuned_hz)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sweep = None
        self.gain_db = 20.0
        # v3.8.2: optional IQ recorder hook, same interface as RtlSdrWorker.iq_tap.
        self.iq_tap = None

    def set_frequency(self, hz: int) -> None:
        with self._lock:
            self._freq = int(hz)

    def set_gain(self, auto: bool, gain_db: float) -> None:
        self.gain_db = float(gain_db)

    def start_gain_sweep(self, gains) -> None:
        self._sweep = list(gains)

    def cancel_gain_sweep(self) -> None:
        self._sweep = None
        self.sweep_done.emit({"best": None, "points": [], "cancelled": True,
                              "message": "Gain sweep cancelled."})

    def ack_display(self) -> None:
        """Interface parity with RtlSdrWorker (the simulated worker has no backpressure)."""

    def stop_and_wait(self, timeout_ms: int = 4000) -> None:
        self._stop.set()
        self.wait(timeout_ms)

    def run(self) -> None:
        chunk = FS_IN // 20          # 50 ms
        self.opened.emit(self.generation, "Simulated AM band, 1.92 Msps", [])
        applied = None
        while not self._stop.is_set():
            t0 = time.perf_counter()
            with self._lock:
                freq = self._freq
            if freq != applied:
                self.pipeline.reset()
                applied = freq
            self.source.center_hz = self.pipeline.hardware_center(freq)
            iq = self.source.read_iq(chunk)
            tap = self.iq_tap
            if tap is not None:
                try:
                    tap(iq)
                except Exception:
                    self.iq_tap = None      # a broken recorder must never break the radio
            result = self.pipeline.demodulate(iq)
            if self.audio_write is not None:
                self.audio_write(result.audio)
            block = self.pipeline.display(iq, freq, result, self.generation)
            block.audio = block.audio[:0]
            self.block_ready.emit(block)
            if self._sweep is not None:
                gains, self._sweep = self._sweep, None
                pts = []
                for i, g in enumerate(gains):
                    snr = 20.0 + 12.0 * np.exp(-((g - 28.0) / 10.0) ** 2)
                    pts.append(type("P", (), {"gain_db": g, "snr_db": snr})())
                    self.sweep_progress.emit({"index": i + 1, "total": len(gains), "gain_db": g,
                                              "snr_db": snr, "clip": 0.0, "rms": 0.1,
                                              "points": list(pts)})
                best = max(pts, key=lambda p: p.snr_db)
                self.sweep_done.emit({"best": best, "points": pts, "cancelled": False, "message": ""})
            dt = chunk / FS_IN - (time.perf_counter() - t0)
            if dt > 0:
                self._stop.wait(dt)


class AmRadioTab(RadioTabWidget):
    default_live_library_factory = None

    def __init__(self, target: RfTarget, parent=None, preset_store: PresetStore | None = None,
                 auto_start: bool = True) -> None:
        super().__init__(target, parent)
        self.setObjectName("amRadioTab")
        self.presets = preset_store if preset_store is not None else PresetStore()
        self._khz = clamp_khz(target.freq_hz / 1000.0)
        self._step = 10
        self._running = False
        self._suspended = False
        self._worker = None
        self._generation = 0
        self._sim = os.environ.get("RADIO_BROWSER_SOURCE", "").lower() == "sim"
        self.live_library_factory = type(self).default_live_library_factory or sdr_devices.active_library_factory()  # v3.8.8: active SDR
        self.audio = AudioOutput(self)
        self._muted = False
        self.settings = dict(preset_settings("AM Talk / News"), antifade=False)
        self.replay = ReplayBuffer()
        self._gain_auto = True
        self._gain_db = 20.0
        self._gain_note = ""            # why RF gain does nothing on this SDR ("" = it works)
        self._sweeping = False
        # v3.8.2: recording (audio WAV + raw IQ), same recorders as the FM tab.
        self._wav_rec: WavRecorder | None = None
        self._iq_rec: IqRecorder | None = None
        self._rec_khz: int | None = None
        self._rec_last = ""
        self._rec_log: RecordingLog | None = None
        self._snr: float | None = None
        self._rec_timer = QTimer(self)
        self._rec_timer.setInterval(500)
        self._rec_timer.timeout.connect(self._update_rec_ui)
        self._build_ui()
        self.apply_settings(self.settings, preset="AM Talk / News")
        self._refresh_freq_ui()
        # v3.8.6: remember the last-used settings for each station.
        self.tracker = SettingsTracker(self._tracker_key, self.station_snapshot, self)
        # v3.8.1: auto-start like FM tabs. If this tab is not the active one, the
        # browser's ownership sync suspends it right away and resumes it on selection.
        if auto_start:
            self.start_stream()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)

        row = QHBoxLayout()
        self.freq_label = QLabel()
        self.freq_label.setObjectName("amFreqLabel")
        self.freq_label.setStyleSheet("font-size: 26px; font-weight: 600;")
        row.addWidget(self.freq_label)
        self.down_button = QPushButton("◀")
        self.down_button.clicked.connect(lambda: self.step(-1))
        row.addWidget(self.down_button)
        self.up_button = QPushButton("▶")
        self.up_button.clicked.connect(lambda: self.step(1))
        row.addWidget(self.up_button)
        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setRange(AM_MIN_KHZ, AM_MAX_KHZ)
        self.freq_spin.setDecimals(0)
        self.freq_spin.setSuffix(" kHz")
        self.freq_spin.valueChanged.connect(lambda v: self.tune_khz(v))
        row.addWidget(self.freq_spin)
        row.addWidget(QLabel("Step:"))
        self.step_combo = QComboBox()
        self.step_combo.setObjectName("amStepCombo")
        for s, name in ((10, "10 kHz (N. America)"), (9, "9 kHz (Intl DX)"), (1, "1 kHz fine")):
            self.step_combo.addItem(name, s)
        self.step_combo.currentIndexChanged.connect(
            lambda _i: setattr(self, "_step", int(self.step_combo.currentData())))
        row.addWidget(self.step_combo)
        self.run_button = QPushButton("Start radio")
        self.run_button.clicked.connect(self.toggle_running)
        row.addWidget(self.run_button)
        row.addStretch(1)
        self.snr_label = QLabel("SNR -- dB")
        row.addWidget(self.snr_label)
        outer.addLayout(row)

        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Demod:"))
        self.demod_combo = QComboBox()
        self.demod_combo.setObjectName("amDemodCombo")
        self.demod_combo.addItems(list(DEMOD_MODES))
        self.demod_combo.currentTextChanged.connect(lambda v: self._user_change(demod=v))
        ctl.addWidget(self.demod_combo)
        ctl.addWidget(QLabel("IF BW:"))
        self.bw_buttons = {}
        for bw in IF_BANDWIDTHS_KHZ:
            b = QPushButton(f"{bw} kHz")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, bw=bw: self._user_change(bandwidth_khz=bw))
            ctl.addWidget(b)
            self.bw_buttons[bw] = b
        self.bw_label = QLabel("")
        self.bw_label.setObjectName("amBwLabel")
        self.bw_label.setFixedWidth(118)          # fixed: dragging must not reflow the row
        self.bw_label.setToolTip("IF bandwidth in use. Drag a passband edge on the waterfall for any width.")
        ctl.addWidget(self.bw_label)
        ctl.addWidget(QLabel("Noise blanker:"))
        self.nb_combo = QComboBox()
        self.nb_combo.addItems(list(NB_LEVELS))
        self.nb_combo.currentTextChanged.connect(lambda v: self._user_change(nb=v))
        ctl.addWidget(self.nb_combo)
        self.notch_check = QCheckBox("Auto-Notch")
        self.notch_check.toggled.connect(lambda v: self._user_change(notch=bool(v)))
        ctl.addWidget(self.notch_check)
        ctl.addWidget(QLabel("AGC:"))
        self.agc_combo = QComboBox()
        self.agc_combo.addItems(list(AGC_SPEEDS))
        self.agc_combo.currentTextChanged.connect(lambda v: self._user_change(agc=v))
        ctl.addWidget(self.agc_combo)
        ctl.addStretch(1)
        outer.addLayout(ctl)

        pr = QHBoxLayout()
        pr.addWidget(QLabel("AM Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.setObjectName("amAudioPresetCombo")
        self.preset_combo.addItems(PRESET_NAMES)
        self.preset_combo.activated.connect(lambda i: self.select_audio_preset(self.preset_combo.itemText(i)))
        pr.addWidget(self.preset_combo)
        pr.addWidget(QLabel("Audio DNR:"))
        self.dnr_combo = QComboBox()
        self.dnr_combo.setObjectName("amDnrCombo")
        self.dnr_combo.addItems(list(DNR_LEVELS))
        self.dnr_combo.setToolTip("Audio noise reduction: knocks down steady hiss (adds 21 ms of delay)")
        self.dnr_combo.currentTextChanged.connect(lambda v: self._user_change(dnr=v))
        pr.addWidget(self.dnr_combo)
        pr.addWidget(QLabel("Volume:"))
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(70)
        self.volume_slider.setFixedWidth(120)
        self.volume_slider.valueChanged.connect(lambda _v: self.audio.set_volume(self.volume(), self._muted))
        pr.addWidget(self.volume_slider)
        self.mute_check = QCheckBox("Mute")
        self.mute_check.toggled.connect(self._on_mute)
        pr.addWidget(self.mute_check)
        self.add_preset_button = QPushButton("+ Preset")
        self.add_preset_button.clicked.connect(self.add_current_preset)
        pr.addWidget(self.add_preset_button)
        self.status_label = ElidedLabel("Press Start radio to listen.")
        pr.addWidget(self.status_label, 1)
        outer.addLayout(pr)

        # v3.8.6 reception row (its own line so the window stays laptop-sized)
        dxr = QHBoxLayout()
        dxr.addWidget(QLabel("RF Gain:"))
        self.gain_combo = QComboBox()
        self.gain_combo.setObjectName("amGainCombo")
        self.gain_combo.setToolTip("RF gain: Auto (tuner AGC) or a fixed hardware step")
        self.gain_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._fill_gains(GAIN_STEPS_DB)
        self.gain_combo.currentIndexChanged.connect(self._on_gain_selected)
        dxr.addWidget(self.gain_combo)
        self.gain_combo.hide()            # v3.8.6: kept as the step list behind the slider
        self.gain_control = GainControl()
        self.gain_control.chosen.connect(self._gain_chosen)
        self._sync_gain_steps()
        dxr.addWidget(self.gain_control)
        self.clip_badge = ClipBadge()
        dxr.addWidget(self.clip_badge)
        self.optimize_button = QPushButton("Optimize Gain")
        self.optimize_button.setObjectName("amOptimizeGainButton")
        self.optimize_button.setToolTip("Sweep the RF gain and keep the best SNR")
        self.optimize_button.clicked.connect(self.start_gain_optimizer)
        dxr.addWidget(self.optimize_button)
        dxr.addSpacing(8)
        self.quick_preset_buttons = {}
        for name in ("Local Hi-Fi", "AM DX Voice"):
            b = QPushButton(name)
            b.clicked.connect(lambda _c=False, n=name: self.select_audio_preset(n))
            dxr.addWidget(b)
            self.quick_preset_buttons[name] = b
        dxr.addSpacing(8)
        self.antifade_check = QCheckBox("Anti-Fade")
        self.antifade_check.setObjectName("amAntiFadeCheck")
        self.antifade_check.setToolTip(
            "Synchronous detection with automatic sideband blending: favours whichever sideband is "
            "cleaner, and gently smooths the audio in deep fades. Overrides the SAM-USB/LSB choice.")
        self.antifade_check.toggled.connect(lambda v: self._user_change(antifade=bool(v)))
        dxr.addWidget(self.antifade_check)
        self.antifade_label = QLabel("")
        self.antifade_label.setObjectName("amAntiFadeLean")
        self.antifade_label.setFixedWidth(66)
        dxr.addWidget(self.antifade_label)
        self.replay_button = QPushButton("Replay 5s")
        self.replay_button.setObjectName("amReplayButton")
        self.replay_button.setFixedWidth(96)
        self.replay_button.setToolTip("Play the last 5 seconds again (live audio is muted meanwhile)")
        self.replay_button.clicked.connect(self.toggle_replay)
        dxr.addWidget(self.replay_button)
        self.loop_check = QCheckBox("Loop")
        self.loop_check.setToolTip("Keep repeating the replay until you press Stop replay")
        self.loop_check.toggled.connect(lambda v: setattr(self.replay, "loop", bool(v)))
        dxr.addWidget(self.loop_check)
        dxr.addStretch(1)
        outer.addLayout(dxr)

        outer.addLayout(self._build_record_row())

        self.preset_layout = QHBoxLayout()
        outer.addLayout(self.preset_layout)
        self._rebuild_presets()

        self.waterfall = WaterfallWidget()
        self.waterfall.am_mode = True
        self.waterfall.frequency_clicked.connect(lambda mhz: self.tune_khz(round(mhz * 1000)))
        self.waterfall.set_span(0.24)
        self.waterfall._bins = 2048
        self.waterfall._buf = np.full((self.waterfall.rows, 2048), self.waterfall._floor_color,
                                      dtype=np.uint32)
        self.waterfall.setToolTip(
            "Click to tune. Drag a passband edge for any IF BW from 1 to 12 kHz. Right-click or "
            "Shift+click above/below the carrier for SAM-USB / SAM-LSB (again for SAM), or click "
            "the DSB/USB/LSB badge. Ctrl+wheel zooms.")
        self.waterfall.am_bandwidth_dragged.connect(lambda khz: self._user_change(bandwidth_khz=khz))
        self.waterfall.bandwidth_committed.connect(lambda _hz: self._log_changes())
        self.waterfall.sideband_requested.connect(lambda mode: self._user_change(demod=mode))
        self.audio_waterfall = AudioWaterfallWidget(fmax=5000, high_cut_min=800,
                                                    low_cut_range=LOW_CUT_RANGE_HZ)
        self.audio_waterfall.low_cut_changed.connect(self.set_low_cut)
        self.audio_waterfall.notch_changed.connect(self.set_manual_notch)
        self.audio_waterfall.high_cut_changed.connect(self.set_high_cut)
        self.panel = WaterfallPanel(self.waterfall, self.audio_waterfall)
        outer.addWidget(self.panel, stretch=1)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def volume(self) -> int:
        return int(self.volume_slider.value())

    def _on_mute(self, on: bool) -> None:
        self._muted = bool(on)
        self.audio.set_volume(self.volume(), self._muted)
        self._log_changes()

    def set_manual_notch(self, freq_hz: float | None) -> None:
        self.audio_waterfall.set_notch(freq_hz)
        self._user_change(manual_notch=freq_hz)

    def set_high_cut(self, freq_hz: float | None) -> None:
        self.audio_waterfall.set_high_cut(freq_hz)
        self._user_change(high_cut=freq_hz)

    def set_low_cut(self, freq_hz: float | None) -> None:
        self.audio_waterfall.set_low_cut(freq_hz)
        self._user_change(low_cut=None if freq_hz is None else float(freq_hz))

    # ---------------------------------------------------- station settings (v3.8.6)
    def _tracker_key(self):
        if not self._running or self._suspended:
            return None
        return ("am", self._khz / 1000.0)

    def station_snapshot(self) -> dict:
        return dict(self.settings, gain_auto=self._gain_auto, gain_db=round(float(self._gain_db), 1))

    def restore_station_settings(self, values: dict) -> None:
        values = dict(values or {})
        if not values:
            return
        auto = values.pop("gain_auto", self._gain_auto)
        db = values.pop("gain_db", self._gain_db)
        known = {k: v for k, v in values.items() if k in self.settings or k == "manual_notch"}
        self.apply_settings(known)
        self._set_gain(bool(auto), float(db))

    # ---------------------------------------------------- replay (v3.8.6)
    def toggle_replay(self) -> None:
        if self.replay.playing:
            self.replay.stop()
        elif not self.replay.start():
            self.status_label.setText("Nothing to replay yet: let the radio play for a moment.")
        self._update_replay_ui()

    def _update_replay_ui(self) -> None:
        text = "\u25a0 Stop replay" if self.replay.playing else "Replay 5s"
        if self.replay_button.text() != text:
            self.replay_button.setText(text)

    # ---------------------------------------------------- recording log
    def _adjusting(self) -> bool:
        """A passband edge or an audio slider is being dragged: log once, on release."""
        dlg = getattr(self, "_audio_dialog", None)
        return bool(self.waterfall._drag_edge or (dlg is not None and dlg.slider_down()))

    def _log_changes(self) -> None:
        if getattr(self, "_rec_log", None) is not None and not self._adjusting():
            self._rec_log.check()

    def log_settings(self) -> dict:
        s = self.settings
        return {
            "Frequency": f"{self._khz} kHz",
            "Mode": "AM",
            "Demod": s.get("demod"),
            "IF BW": f"{s.get('bandwidth_khz', 0):g} kHz",
            "RF gain": gain_text(self._gain_auto, self._gain_db),
            "AGC": s.get("agc"),
            "Audio DNR": s.get("dnr", "Off"),
            "Noise blanker": s.get("nb"),
            "Auto-notch": on_off(s.get("notch")),
            "Manual notch": hz_or_off(s.get("manual_notch")),
            "Audio high-cut": hz_or_off(s.get("high_cut")),
            "Audio low-cut": hz_or_off(s.get("low_cut")),
            "EQ": (f"Bass {s.get('bass', 0):+d} / Mid {s.get('mid', 0):+d} / "
                   f"Treble {s.get('treble', 0):+d} dB"),
            "Smart EQ": "n/a (FM only)",
            "Preset": self.current_audio_preset(),
            "Volume": f"{self.volume()}%",
            "Mute": on_off(self._muted),
            "Anti-Fade": on_off(s.get("antifade")),
            "Loop orientation": loop_orientation_text(),
        }

    def _start_log(self, khz: int, wav, iqr) -> None:
        recs = [r for r in (wav, iqr) if r is not None]
        station = next((p.label for p in self.presets.presets()
                        if getattr(p, "mode", "fm") == "am" and int(round(p.freq_mhz * 1000)) == khz), "")
        header = [("Station", f"AM {khz} kHz" + (f" ({station})" if station else "")),
                  ("Source", "RTL-SDR" if isinstance(self._worker, RtlSdrWorker) else "Simulated AM"),
                  ("Audio sample rate", "48000 Hz"), ("IQ sample rate", f"{int(FS_IN)} Hz")]
        outputs = [r.path for r in recs] + ([iqr.path.with_suffix(".json")] if iqr is not None else [])
        self._rec_log = RecordingLog(settings_path(recs[0].path), self.log_settings, lambda: self._snr,
                                     header, outputs, parent=self)

    # ---------------------------------------------------------- settings
    def apply_settings(self, s: dict, preset: str | None = None) -> None:
        self.settings.update(s)
        self.settings["bandwidth_khz"] = norm_bandwidth(self.settings["bandwidth_khz"])
        for w in (self.demod_combo, self.nb_combo, self.agc_combo, self.notch_check, self.preset_combo,
                  self.dnr_combo):
            w.blockSignals(True)
        self.demod_combo.setCurrentText(self.settings["demod"])
        self.nb_combo.setCurrentText(self.settings["nb"])
        self.agc_combo.setCurrentText(self.settings["agc"])
        self.dnr_combo.setCurrentText(self.settings.get("dnr", "Off"))
        self.notch_check.setChecked(bool(self.settings["notch"]))
        name = preset or match_preset(self.settings)
        self.preset_combo.setCurrentText(name)
        for w in (self.demod_combo, self.nb_combo, self.agc_combo, self.notch_check, self.preset_combo,
                  self.dnr_combo):
            w.blockSignals(False)
        for bw, b in self.bw_buttons.items():
            b.setChecked(bw == self.settings["bandwidth_khz"])
        self.bw_label.setText(self.bandwidth_text())
        self.waterfall.set_bandwidth_hz(round(self.settings["bandwidth_khz"] * 1000))
        self.waterfall.set_demod_mode(self.settings["demod"])
        self.audio_waterfall.set_notch(self.settings.get("manual_notch"))
        self.audio_waterfall.set_high_cut(self.settings.get("high_cut"))
        self.audio_waterfall.set_low_cut(self.settings.get("low_cut"))
        self.antifade_check.blockSignals(True)
        self.antifade_check.setChecked(bool(self.settings.get("antifade")))
        self.antifade_check.blockSignals(False)
        if not self.settings.get("antifade"):
            self.antifade_label.setText("")
        self._push_settings()
        dlg = getattr(self, "_audio_dialog", None)
        if dlg is not None:
            dlg.sync_from_tab()
        self._log_changes()

    def bandwidth_text(self) -> str:
        bw = self.settings["bandwidth_khz"]
        return f"{bw:g} kHz" if bw in IF_BANDWIDTHS_KHZ else f"Custom ({bw:g} kHz)"

    # ---------------------------------------------------------- RF gain
    def gain_auto(self) -> bool:
        return self._gain_auto

    def gain_db(self) -> float:
        return self._gain_db

    def _fill_gains(self, gains) -> None:
        self.gain_combo.blockSignals(True)
        self.gain_combo.clear()
        self.gain_combo.addItem("Auto", None)
        for g in gains:
            self.gain_combo.addItem(f"{float(g):.1f} dB", float(g))
        self.gain_combo.blockSignals(False)
        self._sync_gain_steps()
        self._sync_gain_combo()

    def _sync_gain_steps(self) -> None:
        if hasattr(self, "gain_control"):
            combo = self.gain_combo
            self.gain_control.set_steps([combo.itemData(i) for i in range(1, combo.count())])
            self.gain_control.show_gain(self._gain_auto, self._gain_db)

    def _gain_chosen(self, value) -> None:
        self._set_gain(value is None, self._gain_db if value is None else float(value))

    def _set_gain(self, auto: bool, db: float) -> None:
        combo = self.gain_combo
        index = 0 if auto or combo.count() < 2 else \
            min(range(1, combo.count()), key=lambda i: abs(combo.itemData(i) - db))
        if index == combo.currentIndex():
            if bool(auto) != self._gain_auto or (not auto and combo.itemData(index) != self._gain_db):
                self._on_gain_selected(index)
            else:
                self._sync_gain_combo()
        else:
            combo.setCurrentIndex(index)          # runs _on_gain_selected

    def _sync_gain_combo(self) -> None:
        """Show the gain in use without triggering another change."""
        combo = self.gain_combo
        index = 0
        if not getattr(self, "_gain_auto", True) and combo.count() > 1:
            index = min(range(1, combo.count()), key=lambda i: abs(combo.itemData(i) - self._gain_db))
        combo.blockSignals(True)
        combo.setCurrentIndex(index)
        combo.blockSignals(False)
        if hasattr(self, "gain_control"):
            self.gain_control.show_gain(self._gain_auto, self._gain_db)

    def _on_gain_selected(self, index: int) -> None:
        value = self.gain_combo.itemData(index)
        self._gain_auto = value is None
        if value is not None:
            self._gain_db = float(value)
        if self._worker is not None:
            self._worker.set_gain(self._gain_auto, self._gain_db)
        if self._iq_rec is not None:
            self._iq_rec.note_gain_change(self._gain_auto, self._gain_db)
        self.gain_control.show_gain(self._gain_auto, self._gain_db)
        self.clip_badge.reset()
        self._log_changes()

    def _user_change(self, **kw) -> None:
        self.settings.update(kw)
        self.apply_settings({})

    def select_audio_preset(self, name: str) -> None:
        if name in PRESET_NAMES and name != "Custom":
            self.apply_settings(preset_settings(name), preset=name)

    def current_audio_preset(self) -> str:
        return self.preset_combo.currentText()

    def _push_settings(self) -> None:
        w = self._worker
        pipe = getattr(w, "pipeline", None) if w is not None else None
        if pipe is None:
            return
        configure_demod(pipe.demod, self.settings)

    def _pipeline_factory(self):
        """Pipeline that already has the current settings before its first block."""
        snapshot = dict(self.settings)

        def make() -> LiveAmPipeline:
            pipe = LiveAmPipeline()
            configure_demod(pipe.demod, snapshot)
            return pipe
        return make

    def _on_opened(self, generation: int, desc: str, _gains=None) -> None:
        """The dongle finished opening: apply whatever is selected now."""
        if generation != self._generation or self._worker is None:
            return
        self._push_settings()
        if _gains:
            self._fill_gains(_gains)
        caps = getattr(self._worker, "caps", None)
        self._show_gain_note(caps.get("gain_note") or "" if isinstance(caps, dict) else "")
        self.status_label.setText(f"Listening ({desc})")

    def _show_gain_note(self, note: str) -> None:
        self._gain_note = note
        if self._sweeping:
            return
        self.gain_control.setEnabled(not note)
        self.gain_control.setToolTip(note)
        self.optimize_button.setEnabled(not note)
        self.optimize_button.setToolTip(note or "Sweep the RF gain and keep the best SNR")

    # ------------------------------------------------------------ tuning
    def current_khz(self) -> int:
        return self._khz

    def current_mhz(self) -> float:
        return self._khz / 1000.0

    def tune_khz(self, khz: float, emit: bool = True) -> None:
        khz = clamp_khz(khz)
        if khz == self._khz and self.freq_spin.value() == khz:
            return
        if self.is_recording() and khz != self._rec_khz:
            if self._rec_log is not None:
                self._rec_log.note_change("Frequency", f"{khz} kHz")
            self.stop_recording("retuned")
        if hasattr(self, "tracker"):
            self.tracker.flush()
        if khz != self._khz:
            self.replay.stop()
            self.replay.clear()
            self.clip_badge.reset()
            self._update_replay_ui()
        self._khz = khz
        self._refresh_freq_ui()
        if self._worker is not None:
            self._worker.set_frequency(khz * 1000)
        if emit:
            self.tuned.emit(am_address(khz))

    def tune_to_mhz(self, mhz: float) -> None:
        self.tune_khz(mhz * 1000.0)

    def step(self, direction: int) -> None:
        if self._step == 9:
            base = 531 + round((self._khz - 531) / 9.0) * 9
            self.tune_khz(base + 9 * direction)
        else:
            self.tune_khz(self._khz + self._step * direction)

    def tune(self, target: RfTarget) -> None:
        self.target = target
        if target.mode == "am":
            self.tune_khz(target.freq_hz / 1000.0, emit=False)

    def _refresh_freq_ui(self) -> None:
        self.freq_label.setText(f"{self._khz} kHz  \u00b7  {am_address(self._khz)}")
        self.freq_spin.blockSignals(True)
        self.freq_spin.setValue(self._khz)
        self.freq_spin.blockSignals(False)
        self.waterfall.set_center(self._khz / 1000.0)
        self._refresh_preset_checks()
        self.title_changed.emit()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        k = event.key()
        if k in (Qt.Key.Key_Right, Qt.Key.Key_Up):
            self.step(1)
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Down):
            self.step(-1)
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        self.step(1 if event.angleDelta().y() > 0 else -1)
        event.accept()

    def tab_title(self) -> str:
        return f"AM {self._khz} kHz"

    def address(self) -> str:
        return am_address(self._khz)

    def monitor_info(self) -> dict:
        return {"freq_hz": self._khz * 1000, "mode": "am", "label": f"{self._khz} kHz", "name": "AM",
                "am_settings": dict(self.settings)}

    # ------------------------------------------------------------ presets
    def _rebuild_presets(self) -> None:
        while self.preset_layout.count():
            item = self.preset_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.preset_buttons = {}
        for p in self.presets.presets():
            if getattr(p, "mode", "fm") != "am":
                continue
            khz = int(round(p.freq_mhz * 1000))
            b = QPushButton(f"{khz} kHz  \u00b7  {p.label}")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, k=khz: self.tune_khz(k))
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda _pos, f=p.freq_mhz: self._remove_preset(f))
            self.preset_layout.addWidget(b)
            self.preset_buttons[khz] = b
        self.preset_layout.addStretch(1)
        self._refresh_preset_checks()

    def _refresh_preset_checks(self) -> None:
        for khz, b in getattr(self, "preset_buttons", {}).items():
            b.setChecked(khz == self._khz)

    def add_current_preset(self, label: str = "") -> None:
        self.presets.add(self._khz / 1000.0, label or f"AM {self._khz}", mode="am")
        self._rebuild_presets()

    def _remove_preset(self, freq_mhz: float) -> None:
        self.presets.remove(freq_mhz)
        self._rebuild_presets()

    # -------------------------------------------------------- start/stop
    def is_running(self) -> bool:
        return self._running

    def start_stream(self) -> None:
        if self._running and self._worker is not None:
            return
        self._running = True
        self.run_button.setText("Stop radio")
        if not self._suspended:
            self._start_worker()

    def stop_stream(self) -> None:
        self._running = False
        self.stop_recording("radio stopped")
        self._stop_worker()
        self.run_button.setText("Start radio")
        self.status_label.setText("Stopped. Press Start to resume.")

    def toggle_running(self) -> None:
        if self._running:
            self.stop_stream()
        else:
            self.start_stream()

    def _write_audio(self, audio) -> None:
        a = np.asarray(audio, dtype=np.float32)
        self.audio_waterfall.feed(a)
        rec = self._wav_rec
        if rec is not None:                 # before volume/mute: muting doesn't pause recording
            try:
                rec.write(a.copy())
            except Exception:
                pass
        self.audio.write(self.replay.push(a))    # live, or the 5 s replay (v3.8.6)

    def _start_worker(self) -> None:
        self._stop_worker()
        self._generation += 1
        freq = self._khz * 1000
        use_live = False
        if not self._sim:
            try:
                use_live = bool(self.detect()[0])
            except Exception:
                use_live = False
        if use_live:
            worker = RtlSdrWorker(freq, self._gain_auto, self._gain_db, generation=self._generation,
                                  library_factory=self.live_library_factory,
                                  audio_write=self._write_audio, pipeline_factory=self._pipeline_factory())
            kind = "RTL-SDR"
        else:
            worker = SimAmWorker(freq, self._generation, audio_write=self._write_audio)
            kind = "Simulated AM"
        worker.block_ready.connect(self._on_block)
        worker.opened.connect(self._on_opened)
        worker.failed.connect(lambda _g, msg: self.status_label.setText(msg))
        worker.sweep_done.connect(self._on_sweep_done)
        self._worker = worker
        self.audio.start()
        self.audio.set_volume(self.volume(), self._muted)
        self._push_settings()        # simulated pipeline already exists
        worker.start()
        self.status_label.setText(f"Starting {kind}...")

    def detect(self):
        return sdr_devices.detect_active_sdr()

    def _stop_worker(self) -> None:
        w, self._worker = self._worker, None
        if self._sweeping:
            self._sweeping = False
            self.optimize_button.setEnabled(True)
            self.gain_combo.setEnabled(True)
            self.gain_control.setEnabled(True)
        if w is not None:
            try:
                w.stop_and_wait()
            except Exception:
                pass
        self.audio.stop()

    def _on_block(self, block) -> None:
        # v3.8.2: always acknowledge the frame (even stale ones), like FmRadioTab,
        # otherwise RtlSdrWorker's display backpressure stops sending frames.
        worker = self._worker
        try:
            if worker is None or block.generation != self._generation:
                return
            fine = getattr(block, "fine_db", None)
            self.waterfall.push_frame(block.spectrum_db if fine is None else fine)
            if self.panel.is_side_by_side():
                self.audio_waterfall.advance()
            self._snr = float(block.snr_db)
            self.snr_label.setText(f"SNR {block.snr_db:.1f} dB")
            self.clip_badge.feed(getattr(block, "adc_clip", getattr(block, "clip", 0.0)))
            self._update_replay_ui()
            pipe = getattr(worker, "pipeline", None)
            if self.settings.get("antifade") and pipe is not None:
                fade = pipe.demod.antifade
                active = pipe.demod.mode not in ("USB", "LSB")
                self.antifade_label.setText((fade.lean + (" ~" if fade.amount > 0.2 else ""))
                                            if active else "off (SSB)")
                self.antifade_label.setToolTip(
                    f"Sideband mix: LSB {fade.w_lsb * 100:.0f}% / USB {fade.w_usb * 100:.0f}%, "
                    f"fade {fade.fade_db:.0f} dB (~ = smoothing)")
        finally:
            if worker is not None and hasattr(worker, "ack_display"):
                worker.ack_display()

    def stop(self) -> None:
        self._running = False
        self.stop_recording("tab closed")
        self._stop_worker()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_recording("tab closed")
        super().closeEvent(event)

    def suspend_for_handoff(self, reason: str | None = None) -> bool:
        if self._suspended:
            return False
        self._suspended = True
        self.stop_recording("tab paused")
        self._stop_worker()
        self.status_label.setText(reason or "Paused: another tab is using the radio.")
        return True

    def resume_from_handoff(self) -> bool:
        if not self._suspended:
            return False
        self._suspended = False
        if self._running:
            self._start_worker()
        return True

    def pause_for_monitor(self) -> bool:
        return self.suspend_for_handoff("Paused while the monitor runs.")

    def resume_after_monitor(self) -> None:
        self.resume_from_handoff()

    # ---------------------------------------------------------- recording
    def _build_record_row(self) -> QHBoxLayout:
        """v3.8.2: Record controls, like the FM tab (fixed sizes so nothing reflows)."""
        row = QHBoxLayout()
        row.setSpacing(8)
        self.record_button = QPushButton("\u25cf Record")
        self.record_button.setObjectName("amRecordButton")
        self.record_button.setFixedWidth(120)
        self.record_button.setToolTip("Record the AM audio you hear to a 48 kHz 16-bit WAV in the "
                                      "recordings folder. Tick Record IQ to also save the raw radio signal.")
        self.record_button.clicked.connect(self.toggle_recording)
        row.addWidget(self.record_button)
        self.rec_wav_check = QCheckBox("Audio (WAV)")
        self.rec_wav_check.setObjectName("amRecWavCheck")
        self.rec_wav_check.setChecked(True)
        self.rec_iq_check = QCheckBox("Record IQ")
        self.rec_iq_check.setObjectName("amRecIqCheck")
        self.rec_iq_check.setToolTip("Also save the raw radio signal (.cu8 plus a .json sidecar with the "
                                     "AM settings) for later analysis before demodulation.\n" + IQ_WARNING)
        self.rec_iq_check.toggled.connect(lambda _on: self._update_rec_ui())
        row.addWidget(self.rec_wav_check)
        row.addWidget(self.rec_iq_check)
        row.addSpacing(8)
        self.rec_info = ElidedLabel("")
        self.rec_info.setObjectName("amRecInfo")
        row.addWidget(self.rec_info, stretch=1)
        self._update_rec_ui()
        return row

    def is_recording(self) -> bool:
        return self._wav_rec is not None or self._iq_rec is not None

    def _record_blocker(self) -> str:
        if self._suspended:
            return "Select this tab (it is paused) before recording."
        if not self._running or self._worker is None:
            return "Press Start first, then record."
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
        problem = self._record_blocker()
        if problem:
            self.status_label.setText(problem)
            self.rec_info.setText(problem)
            return False
        khz = self._khz
        label = f"{khz}kHz"
        wav = iqr = None
        try:
            if audio:
                wav = WavRecorder(make_path("am", label=label, ext="wav")).start()
            if iq:
                iqr = IqRecorder(make_path("am", label=label, ext="cu8"), self._iq_info(khz)).start()
        except (OSError, RecorderError) as exc:
            if wav is not None:
                wav.stop()
            self.status_label.setText(f"Can't start recording: {exc}")
            self.rec_info.setText(f"Can't start recording: {exc}")
            return False
        self._wav_rec, self._iq_rec, self._rec_khz = wav, iqr, khz
        self._start_log(khz, wav, iqr)
        if iqr is not None and self._worker is not None:
            self._worker.iq_tap = iqr.write
        self._rec_last = ""
        self._rec_timer.start()
        self._update_rec_ui()
        names = ", ".join(r.path.name for r in (wav, iqr) if r is not None)
        self.status_label.setText(f"Recording {(wav or iqr).path.name}")
        self.status_label.setToolTip(f"Recording to {recordings_dir()}: {names}")
        return True

    def _iq_info(self, khz: int) -> dict:
        tuned = int(khz) * 1000
        worker = self._worker
        pipe = getattr(worker, "pipeline", None)
        center = pipe.hardware_center(tuned) if pipe is not None else tuned + AM_OFFSET_HZ
        if isinstance(worker, RtlSdrWorker):
            auto, db = worker.gain_setting
            applied = worker.applied_gain_db
            source = "RTL-SDR"
        else:
            auto, db = True, float(getattr(worker, "gain_db", self._gain_db))
            applied = None
            source = "Simulated AM"
        s = self.settings
        return {
            "center_freq_hz": int(center),
            "sample_rate_hz": int(FS_IN),
            "station_freq_hz": tuned,
            "tuned_hz": tuned,
            "station_khz": int(khz),
            "if_offset_hz": int(center) - tuned,
            "mode": "am",
            "demod": s.get("demod"),
            "bandwidth_khz": s.get("bandwidth_khz", 0),
            "noise_blanker": s.get("nb"),
            "auto_notch": bool(s.get("notch")),
            "agc": s.get("agc"),
            "eq": s.get("eq"),
            "eq_db": [s.get("bass", 0), s.get("mid", 0), s.get("treble", 0)],
            "low_cut_hz": s.get("low_cut"),
            "high_cut_hz": s.get("high_cut"),
            "dnr": s.get("dnr", "Off"),
            "preset": self.current_audio_preset(),
            "gain_auto": bool(auto),
            "gain_db": float(applied if applied is not None else db),
            "source": source,
            "tuned_by": APP_NAME + " " + __version__,
        }

    def stop_recording(self, reason: str = "") -> str:
        """Stop and finalize any AM recording. Returns a short summary (empty if none)."""
        wav, iqr = self._wav_rec, self._iq_rec
        if wav is None and iqr is None:
            return ""
        self._wav_rec = self._iq_rec = None
        self._rec_khz = None
        self._rec_timer.stop()
        worker = self._worker
        if worker is not None and hasattr(worker, "iq_tap"):
            worker.iq_tap = None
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
        # v3.8.6: short text on screen, full file list in the tooltip.
        extras = (["+IQ"] if iqr is not None and wav is not None else []) + (["log"] if log is not None else [])
        short = f"Saved {(wav or iqr).path.name}" + (f" ({', '.join(extras)})" if extras else "")
        if problems:
            short += " - " + "; ".join(problems)
        self._rec_last, self._rec_full = short, summary
        if reason and reason != "stopped":
            summary += f" ({reason})"
            short += f" ({reason})"
        self._update_rec_ui()
        self.status_label.setText(short)
        self.status_label.setToolTip(summary)
        return summary

    def _update_rec_ui(self) -> None:
        if not hasattr(self, "rec_info"):
            return
        wav, iqr = self._wav_rec, self._iq_rec
        recording = wav is not None or iqr is not None
        problem = next((r.error for r in (wav, iqr) if r is not None and r.error), "")
        if problem:
            self.stop_recording("recorder error")
            self.status_label.setText(f"Recording stopped: {problem}")
            return
        if bool(self.record_button.property("recording")) != recording:
            self.record_button.setProperty("recording", recording)
            self.record_button.setText("\u25a0 Stop rec" if recording else "\u25cf Record")
            self.record_button.setStyleSheet("color: #ff5252; font-weight: 600;" if recording else "")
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
            self.rec_info.setStyleSheet("color: #ff5252; font-weight: 600;")
        elif self._rec_last:
            text = self._rec_last
            self.rec_info.setStyleSheet("")
        elif self.rec_iq_check.isChecked():
            text = IQ_WARNING
            self.rec_info.setStyleSheet("color: #f0b429;")
        else:
            text = "Files go to the recordings folder in the project directory."
            self.rec_info.setStyleSheet("")
        self.rec_info.setText(text)
        self.rec_info.setToolTip(getattr(self, "_rec_full", text) if text == self._rec_last else text)

    # ------------------------------------------------------------- gain
    def start_gain_optimizer(self) -> str:
        w = self._worker
        if w is None:
            self.status_label.setText("Press Start first.")
            return "Press Start first."
        if self._gain_note:
            self.status_label.setText(self._gain_note)
            return self._gain_note
        if self._sweeping:
            return ""
        self._sweeping = True
        self.optimize_button.setEnabled(False)
        self.gain_combo.setEnabled(False)
        self.gain_control.setEnabled(False)
        gains = [round(g, 1) for g in np.linspace(0.0, 49.6, 12)]
        try:
            w.start_gain_sweep(gains)
        except Exception as exc:
            self._sweeping = False
            self.optimize_button.setEnabled(True)
            self.gain_combo.setEnabled(True)
            self.gain_control.setEnabled(True)
            self.status_label.setText(str(exc))
        self.status_label.setText("Optimizing gain...")
        return ""

    def _on_sweep_done(self, info: dict) -> None:
        self._sweeping = False
        self.optimize_button.setEnabled(True)
        self.gain_combo.setEnabled(True)
        self.gain_control.setEnabled(True)
        best = info.get("best")
        if best is not None and not info.get("cancelled"):
            self._gain_auto = False
            self._gain_db = float(best.gain_db)
            if self._worker is not None:
                self._worker.set_gain(False, self._gain_db)
            self._sync_gain_combo()
            if self._iq_rec is not None:
                self._iq_rec.note_gain_change(False, self._gain_db)
            self._log_changes()
            self.status_label.setText(f"Optimized gain: {self._gain_db:.1f} dB")
        else:
            self.status_label.setText(info.get("message") or "Gain sweep finished.")

    def open_audio_settings(self) -> None:
        """AM audio settings (separate from FM audio settings)."""
        dlg = getattr(self, "_audio_dialog", None)
        if dlg is None:                        # not modal: the waterfalls stay draggable
            dlg = self._audio_dialog = AmAudioSettingsDialog(self)
        dlg.sync_from_tab()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()


register_module("am", AmRadioTab)


class AmAudioSettingsDialog(QDialog):
    """AM-only audio settings. Changes here never touch FM audio settings."""

    def __init__(self, tab: "AmRadioTab") -> None:
        super().__init__(tab)
        self.tab = tab
        self.setWindowTitle("AM Audio Settings")
        form = QFormLayout(self)
        self.preset = QComboBox()
        self.preset.addItems(PRESET_NAMES)
        self.preset.setCurrentText(tab.current_audio_preset())
        form.addRow("AM Preset:", self.preset)
        self.demod = QComboBox()
        self.demod.addItems(list(DEMOD_MODES))
        form.addRow("Demodulation:", self.demod)
        self.bw = QComboBox()
        for b in IF_BANDWIDTHS_KHZ:
            self.bw.addItem(f"{b} kHz", b)
        form.addRow("IF bandwidth:", self.bw)
        self.nb = QComboBox()
        self.nb.addItems(list(NB_LEVELS))
        form.addRow("Noise blanker:", self.nb)
        self.notch = QCheckBox("Auto-Notch (heterodyne killer)")
        form.addRow("", self.notch)
        self.agc = QComboBox()
        self.agc.addItems(list(AGC_SPEEDS))
        form.addRow("AGC speed:", self.agc)
        self.dnr = QComboBox()
        self.dnr.addItems(list(DNR_LEVELS))
        form.addRow("Audio DNR:", self.dnr)
        self.sliders: dict = {}
        self.readouts: dict = {}
        for key, title in (("bass", "Bass"), ("mid", "Mid"), ("treble", "Treble")):
            self._add_slider(form, key, title, -EQ_RANGE_DB, EQ_RANGE_DB)
        self.flat_button = QPushButton("Reset / Flat EQ")
        self.flat_button.setAutoDefault(False)
        self.flat_button.clicked.connect(lambda: self._change(bass=0, mid=0, treble=0))
        form.addRow("", self.flat_button)
        # Slider positions: low-cut in 10 Hz units (one below the minimum = Off),
        # high-cut in 50 Hz units (one above the maximum = Off).
        self._add_slider(form, "low_cut", "Low-cut:", LOW_CUT_RANGE_HZ[0] // 10 - 1, LOW_CUT_RANGE_HZ[1] // 10)
        self._add_slider(form, "high_cut", "High-cut:", HIGH_CUT_MIN_HZ // HIGH_CUT_STEP_HZ,
                         HIGH_CUT_MAX_HZ // HIGH_CUT_STEP_HZ + 1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        form.addRow(close)
        self._loading = False
        self.sync_from_tab()
        self.preset.activated.connect(self._preset)
        self.demod.currentTextChanged.connect(lambda v: self._change(demod=v))
        self.bw.currentIndexChanged.connect(lambda _i: self._change(bandwidth_khz=self.bw.currentData()))
        self.nb.currentTextChanged.connect(lambda v: self._change(nb=v))
        self.notch.toggled.connect(lambda v: self._change(notch=bool(v)))
        self.agc.currentTextChanged.connect(lambda v: self._change(agc=v))
        self.dnr.currentTextChanged.connect(lambda v: self._change(dnr=v))

    def _add_slider(self, form, key: str, title: str, lo: int, hi: int) -> None:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setObjectName("am_" + key)
        slider.setRange(lo, hi)
        slider.setMinimumWidth(220)
        readout = QLabel("")
        readout.setFixedWidth(70)
        box = QHBoxLayout()
        box.addWidget(slider, 1)
        box.addWidget(readout)
        form.addRow(title if title.endswith(":") else title + ":", box)
        self.sliders[key], self.readouts[key] = slider, readout
        slider.valueChanged.connect(lambda v, k=key: self._slide(k, v))
        slider.sliderReleased.connect(self.tab._log_changes)

    def slider_down(self) -> bool:
        return any(s.isSliderDown() for s in self.sliders.values())

    def _slide(self, key: str, pos: int) -> None:
        if self._loading:
            return
        if key == "low_cut":
            self._change(low_cut=None if pos * 10 < LOW_CUT_RANGE_HZ[0] else pos * 10)
        elif key == "high_cut":
            hz = pos * HIGH_CUT_STEP_HZ
            self._loading = True
            self.tab.set_high_cut(None if hz > HIGH_CUT_MAX_HZ else float(hz))   # also moves the line
            self._loading = False
            self.sync_from_tab()
        else:
            self._change(**{key: int(pos)})

    def sync_from_tab(self) -> None:
        if getattr(self, "_loading", True) or not hasattr(self, "sliders"):
            return
        self._loading = True
        s = self.tab.settings
        self.preset.setCurrentText(self.tab.current_audio_preset())
        self.demod.setCurrentText(s["demod"])
        width = s["bandwidth_khz"]
        custom = self.bw.findText("Custom", Qt.MatchFlag.MatchStartsWith)
        if custom >= 0:
            self.bw.removeItem(custom)
        if width not in IF_BANDWIDTHS_KHZ:
            self.bw.addItem(self.tab.bandwidth_text(), width)
            self.bw.setCurrentIndex(self.bw.count() - 1)
        else:
            self.bw.setCurrentIndex(IF_BANDWIDTHS_KHZ.index(width))
        for key in ("bass", "mid", "treble"):
            v = int(s.get(key, 0))
            self.sliders[key].setValue(v)
            self.readouts[key].setText(f"{v:+d} dB")
        low, high = s.get("low_cut"), s.get("high_cut")
        self.sliders["low_cut"].setValue(int(round(low / 10)) if low else self.sliders["low_cut"].minimum())
        self.readouts["low_cut"].setText(f"{low:.0f} Hz" if low else "Off")
        self.sliders["high_cut"].setValue(int(round(high / HIGH_CUT_STEP_HZ)) if high
                                          else self.sliders["high_cut"].maximum())
        self.readouts["high_cut"].setText(f"{high:.0f} Hz" if high else "Off")
        self.nb.setCurrentText(s["nb"])
        self.notch.setChecked(bool(s["notch"]))
        self.agc.setCurrentText(s["agc"])
        self.dnr.setCurrentText(s.get("dnr", "Off"))
        self._loading = False

    def _preset(self, i: int) -> None:
        self.tab.select_audio_preset(self.preset.itemText(i))
        self.sync_from_tab()

    def _change(self, **kw) -> None:
        if self._loading:
            return
        self.tab._user_change(**kw)
        self.sync_from_tab()
