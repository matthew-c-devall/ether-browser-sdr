"""Shortwave single-sideband (SSB) ham radio tab (v3.10.0), rf.ssb.<MHz>.

Receive-only, 1.8-30 MHz, 10 Hz tuning. Reuses the AM tab's controls, waterfall,
recording and handoff code, the AM demodulator's USB / LSB modes and the live
AM pipeline. Not yet tested on real signals.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton

from modules.am_dsp import preset_settings
from modules.am_live import _Result
from modules.am_tab import AmRadioTab, SimAmWorker
from modules.base import RadioTabWidget, register_module
from modules.recorder import IqRecorder, RecorderError, WavRecorder, make_path, recordings_dir
from modules.recording_log import RecordingLog, settings_path
from modules.rtlsdr_worker import RtlSdrWorker
from modules.ssb_dsp import (HAM_BANDS, SSB_BANDWIDTHS_KHZ, SSB_DEFAULT_BW_KHZ, SSB_LOW_CUT_HZ,
                             SSB_MAX_HZ, SSB_MIN_HZ, STEP_CHOICES_HZ, band_for, clamp_hz,
                             default_sideband, format_mhz, round_10hz, ssb_address)
from modules.ssb_live import SSB_OFFSET_HZ, LiveSsbPipeline
from modules.station_settings import SettingsTracker
from modules import sdr_devices
from modules.wbfm import FS_IN
from rf_router import RfTarget
from version import APP_NAME, __version__

RANGE_TEXT = "Shortwave SSB in Ether Browser covers 1.8 to 30 MHz."
SIM_LABEL = "Simulated SSB (demo, not a real signal)"

# Simulated SSB stations: dial Hz -> (sideband, audio tones Hz, strength)
SIM_SSB_STATIONS = {
    1_900_000: ("LSB", (700, 1700), 0.20),
    3_900_000: ("LSB", (600, 1500), 0.22),
    5_357_500: ("USB", (800, 1900), 0.18),
    7_200_000: ("LSB", (500, 1400), 0.25),
    14_250_000: ("USB", (1000, 2200), 0.25),
    18_130_000: ("USB", (900, 1800), 0.18),
    21_300_000: ("USB", (700, 1600), 0.20),
    24_950_000: ("USB", (1100, 2000), 0.15),
    28_400_000: ("USB", (800, 2100), 0.18),
}


def device_limit_message(freq_hz: int, backend_id: str) -> str:
    """Plain message when the selected SDR cannot tune freq_hz, else ''."""
    if backend_id == "airspy" and freq_hz < 24_000_000:
        return ("The Airspy R2 / Mini cannot tune below 24 MHz, so it cannot receive "
                f"{format_mhz(freq_hz)}. Shortwave SSB below 24 MHz needs a radio that covers HF, "
                "such as the RTL-SDR Blog V4, the Airspy HF+ or an SDRplay RSP.")
    if backend_id == "hackrf" and freq_hz < 1_000_000:
        return "The HackRF One cannot tune below 1 MHz."
    return ""


def _selected_backend() -> str:
    try:
        return sdr_devices.selected_backend_id() or "rtlsdr"
    except Exception:
        return "rtlsdr"


class SimSsbSource:
    """Simulated shortwave I/Q at 1.92 Msps with SSB voice-like tones. Demo only."""

    def __init__(self, seed: int = 11) -> None:
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.center_hz = 0

    def read_iq(self, count: int) -> np.ndarray:
        t = (np.arange(count) + self.n) / FS_IN
        self.n += count
        iq = self.rng.normal(0, 0.01, count) + 1j * self.rng.normal(0, 0.01, count)
        for dial, (sb, tones, strength) in SIM_SSB_STATIONS.items():
            sign = 1.0 if sb == "USB" else -1.0
            for k, tone in enumerate(tones):
                off = dial + sign * tone - self.center_hz
                if abs(off) < FS_IN * 0.48:
                    iq += strength / (k + 1) * np.exp(2j * np.pi * off * t)
        # a few shortwave broadcast carriers, so the band looks busy
        for f in (15_000_000, 9_000_000, 6_000_000):
            off = f - self.center_hz
            if abs(off) < FS_IN * 0.48:
                iq += 0.08 * np.exp(2j * np.pi * off * t)
        return iq.astype(np.complex64)


class SimSsbWorker(SimAmWorker):
    """SimAmWorker's real-time loop with the SSB pipeline and software tuning."""

    def __init__(self, tuned_hz: int, generation: int = 0, audio_write=None) -> None:
        super().__init__(tuned_hz, generation, audio_write)
        self.pipeline = LiveSsbPipeline()
        self.source = SimSsbSource()

    def run(self) -> None:
        chunk = FS_IN // 20
        self.opened.emit(self.generation, SIM_LABEL + ", 1.92 Msps", [])
        applied = None
        hw = None
        while not self._stop.is_set():
            t0 = time.perf_counter()
            with self._lock:
                freq = self._freq
            if freq != applied:
                center = self.pipeline.hardware_center(freq)
                if hw is not None and center != hw:
                    self.pipeline.reset()
                hw = center
                applied = freq
            self.source.center_hz = hw
            iq = self.source.read_iq(chunk)
            tap = self.iq_tap
            if tap is not None:
                try:
                    tap(iq)
                except Exception:
                    self.iq_tap = None
            result = self.pipeline.demodulate(iq)
            if self.audio_write is not None:
                self.audio_write(result.audio)
            block = self.pipeline.display(iq, freq, result, self.generation)
            block.audio = block.audio[:0]
            self.block_ready.emit(block)
            dt = chunk / FS_IN - (time.perf_counter() - t0)
            if dt > 0:
                self._stop.wait(dt)


class SsbRadioTab(AmRadioTab):
    default_live_library_factory = None

    def __init__(self, target: RfTarget, parent=None, preset_store=None, auto_start: bool = True) -> None:
        self._hz = clamp_hz(target.freq_hz)
        self._in_range = SSB_MIN_HZ <= int(target.freq_hz) <= SSB_MAX_HZ
        self._sideband = default_sideband(self._hz)
        self._sb_override = False
        self._band = band_for(self._hz)[0]
        self._ssb_step = 100
        self._ssb_ready = False
        self.live_library_factory = type(self).default_live_library_factory or sdr_devices.active_library_factory()
        super().__init__(target, parent, preset_store=preset_store, auto_start=False)
        self.setObjectName("ssbRadioTab")
        self._setup_ssb_ui()
        self.settings = dict(self._ssb_defaults(), demod=self._sideband)
        self.apply_settings(self.settings)
        self._refresh_freq_ui()
        self._ssb_ready = True
        self._update_device_note()
        if auto_start and self._in_range:
            self.start_stream()
        elif not self._in_range:
            self.run_button.setEnabled(False)
            self.status_label.setText(RANGE_TEXT)

    @staticmethod
    def _ssb_defaults() -> dict:
        return dict(preset_settings("AM Talk / News"), demod="USB", bandwidth_khz=SSB_DEFAULT_BW_KHZ,
                    agc="Slow", antifade=False, low_cut=SSB_LOW_CUT_HZ, high_cut=None,
                    bass=0, mid=0, treble=0, eq="flat", dnr="Off", nb="Off", notch=False)

    # ------------------------------------------------------------------ UI
    def _setup_ssb_ui(self) -> None:
        self.freq_spin.hide()
        self.step_combo.blockSignals(True)
        self.step_combo.clear()
        for hz, name in STEP_CHOICES_HZ:
            self.step_combo.addItem(name, hz)
        self.step_combo.setCurrentIndex(1)
        self.step_combo.blockSignals(False)
        self.step_combo.setToolTip("How far each arrow key, wheel step or arrow button moves the tuning")
        try:
            self.step_combo.currentIndexChanged.disconnect()
        except Exception:
            pass
        self.step_combo.currentIndexChanged.connect(
            lambda _i: setattr(self, "_ssb_step", int(self.step_combo.currentData() or 100)))
        self._ssb_step = 100

        # Sideband switch replaces the AM demod list.
        self.demod_combo.hide()
        self.usb_button = QPushButton("USB")
        self.lsb_button = QPushButton("LSB")
        for b, tip in ((self.usb_button, "Upper sideband: voice is above the dial frequency"),
                       (self.lsb_button, "Lower sideband: voice is below the dial frequency")):
            b.setCheckable(True)
            b.setToolTip(tip)
        self.usb_button.clicked.connect(lambda: self.set_sideband("USB", override=True))
        self.lsb_button.clicked.connect(lambda: self.set_sideband("LSB", override=True))
        outer = self.layout()
        ctl = None
        for i in range(outer.count()):
            lay = outer.itemAt(i).layout()
            if lay is not None and lay.indexOf(self.demod_combo) >= 0:
                ctl = lay
        # put the switch where the demod list was
        idx = ctl.indexOf(self.demod_combo)
        ctl.insertWidget(idx + 1, self.usb_button)
        ctl.insertWidget(idx + 2, self.lsb_button)

        # SSB bandwidth choices replace the AM ones.
        for b in self.bw_buttons.values():
            b.hide()
        self.ssb_bw_buttons = {}
        anchor = self.bw_label
        for bw in SSB_BANDWIDTHS_KHZ:
            b = QPushButton(f"{bw:g} kHz")
            b.setCheckable(True)
            b.setToolTip("Width of the voice filter")
            b.clicked.connect(lambda _c=False, bw=bw: self._user_change(bandwidth_khz=bw))
            ctl.insertWidget(ctl.indexOf(anchor), b)
            self.ssb_bw_buttons[bw] = b
        self.bw_label.setToolTip("Width of the voice filter in use")
        self.agc_combo.setToolTip("Speech automatic gain: fast attack, holds the level through short pauses, slow decay")
        self.agc_combo.blockSignals(True)
        self.agc_combo.clear()
        self.agc_combo.addItem("Speech")
        self.agc_combo.setEnabled(False)
        self.agc_combo.blockSignals(False)
        self.record_button.setToolTip("Record the SSB audio you hear to a 48 kHz 16-bit WAV in the recordings folder.")
        self.waterfall.ssb_mode = True

        # Controls that need a carrier do not apply to SSB.
        self.antifade_check.hide()
        self.antifade_label.hide()
        self.preset_combo.hide()
        for b in self.quick_preset_buttons.values():
            b.hide()
        for lay_i in range(self.layout().count()):
            item = self.layout().itemAt(lay_i)
            lay = item.layout() if item is not None else None
            if lay is not None:
                for j in range(lay.count()):
                    w = lay.itemAt(j).widget()
                    if isinstance(w, QLabel) and w.text() in ("AM Preset:", "Demod:"):
                        if w.text() == "AM Preset:":
                            w.hide()
                        else:
                            w.setText("Sideband:")

        # Ham band buttons
        self.band_layout = QHBoxLayout()
        self.band_layout.addWidget(QLabel("Ham bands:"))
        self.band_buttons = {}
        for name, _lo, _hi, hz, sb in HAM_BANDS:
            b = QPushButton(name)
            b.setToolTip(f"{name}: tune {format_mhz(hz)}, {sb}")
            b.clicked.connect(lambda _c=False, f=hz, s=sb: self.tune_band(f, s))
            self.band_layout.addWidget(b)
            self.band_buttons[name] = b
        self.band_layout.addStretch(1)
        self.layout().insertLayout(self.layout().indexOf(self.preset_layout), self.band_layout)
        # AM station presets do not apply here.
        while self.preset_layout.count():
            it = self.preset_layout.takeAt(0)
            if it.widget() is not None:
                it.widget().hide()
        self.add_preset_button.hide()

        self.device_note = QLabel("")
        self.device_note.setObjectName("ssbDeviceNote")
        self.device_note.setWordWrap(True)
        self.device_note.setStyleSheet("color: #e0b050;")
        self.device_note.hide()
        self.layout().insertWidget(1, self.device_note)

        self.waterfall.frequency_clicked.disconnect()
        self.waterfall.frequency_clicked.connect(lambda mhz: self.tune_hz(round(mhz * 1e6)))
        self.waterfall.sideband_requested.disconnect()
        self.waterfall.setToolTip("Click to tune (10 Hz). Mouse wheel or arrow keys step the tuning. "
                                  "Ctrl+wheel zooms.")
        self.range_label = QLabel("")
        self.range_label.setObjectName("ssbRangeLabel")
        self.range_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.range_label.setWordWrap(True)
        self.range_label.setStyleSheet("font-size: 18px;")
        self.layout().insertWidget(2, self.range_label)
        self.range_label.setVisible(not self._in_range)
        if not self._in_range:
            self.range_label.setText(
                f"{format_mhz(self.target.freq_hz)} is outside the shortwave SSB range.\n{RANGE_TEXT}")

    # ------------------------------------------------------------ sideband
    def set_sideband(self, sb: str, override: bool = False) -> None:
        sb = "LSB" if str(sb).upper() == "LSB" else "USB"
        if override:
            self._sb_override = True
        self._sideband = sb
        self.settings["demod"] = sb
        self.apply_settings({})

    def tune_band(self, hz: int, sb: str) -> None:
        self._sb_override = False
        self._sideband = sb
        self.settings["demod"] = sb
        self._band = band_for(hz)[0]
        self.tune_hz(hz)
        self.apply_settings({})

    def bandwidth_text(self) -> str:
        return f"{float(self.settings['bandwidth_khz']):g} kHz"

    def apply_settings(self, s: dict, preset: str | None = None) -> None:
        if not hasattr(self, "ssb_bw_buttons"):
            return super().apply_settings(s, preset)
        s = dict(s)
        if s.get("demod") not in (None, "USB", "LSB"):
            s["demod"] = self._sideband
        self.settings.update(s)
        if self.settings.get("demod") in ("USB", "LSB"):
            self._sideband = self.settings["demod"]
        self.settings["demod"] = self._sideband
        self.settings["antifade"] = False
        super().apply_settings({}, preset="Custom")
        for bw, b in self.ssb_bw_buttons.items():
            b.setChecked(abs(float(bw) - float(self.settings["bandwidth_khz"])) < 0.05)
        self.usb_button.setChecked(self._sideband == "USB")
        self.lsb_button.setChecked(self._sideband == "LSB")
        self.waterfall.set_demod_mode(self._sideband)

    # -------------------------------------------------------------- tuning
    def current_hz(self) -> int:
        return self._hz

    def tune_hz(self, hz: float, emit: bool = True, typed: bool = False) -> None:
        hz = clamp_hz(hz)
        band = band_for(hz)[0]
        if typed or band != self._band:
            if not self._sb_override or band != self._band or typed:
                self._sideband = default_sideband(hz)
                self._sb_override = False
        self._band = band
        self.settings["demod"] = self._sideband
        if hz == self._hz:
            self._refresh_freq_ui()
            self.apply_settings({})
            return
        if self.is_recording() and hz != self._rec_khz:
            if self._rec_log is not None:
                self._rec_log.note_change("Frequency", f"{format_mhz(hz)} {self._sideband}")
            self.stop_recording("retuned")
        if hasattr(self, "tracker"):
            self.tracker.flush()
        self.replay.stop()
        self.replay.clear()
        self.clip_badge.reset()
        self._update_replay_ui()
        self._hz = hz
        self._refresh_freq_ui()
        self.apply_settings({})
        if self._worker is not None:
            self._worker.set_frequency(hz)
        self._update_device_note()
        if emit:
            self.tuned.emit(ssb_address(hz))

    def tune_khz(self, khz: float, emit: bool = True) -> None:
        self.tune_hz(float(khz) * 1000.0, emit=emit)

    def step(self, direction: int) -> None:
        self.tune_hz(self._hz + self._ssb_step * direction)

    def tune(self, target: RfTarget) -> None:
        self.target = target
        if target.mode != "ssb":
            return
        in_range = SSB_MIN_HZ <= int(target.freq_hz) <= SSB_MAX_HZ
        self._in_range = in_range
        self.range_label.setVisible(not in_range)
        if not in_range:
            self.range_label.setText(f"{format_mhz(target.freq_hz)} is outside the shortwave SSB range.\n{RANGE_TEXT}")
            self.stop_stream()
            self.run_button.setEnabled(False)
            return
        self.run_button.setEnabled(True)
        sb = str(target.params.get("sb", "")).upper()
        self.tune_hz(target.freq_hz, emit=False, typed=True)
        if sb in ("USB", "LSB"):
            self.set_sideband(sb, override=True)
        if not self._running:
            self.start_stream()

    def _refresh_freq_ui(self) -> None:
        if not hasattr(self, "usb_button"):
            return
        self.freq_label.setText(f"{format_mhz(self._hz)}  {self._sideband}  \u00b7  {ssb_address(self._hz)}")
        self.waterfall.set_center(self._hz / 1e6)
        self.title_changed.emit()

    def tab_title(self) -> str:
        if not self._in_range:
            return f"SSB {self.target.freq_hz / 1e6:.5f}"
        return f"SSB {self._hz / 1e6:.5f}"

    def address(self) -> str:
        if not self._in_range:
            return ssb_address(self.target.freq_hz)
        return ssb_address(self._hz)

    def monitor_info(self) -> dict:
        return {"freq_hz": self._hz, "mode": "ssb", "label": format_mhz(self._hz),
                "name": f"SSB {self._sideband}"}

    def _tracker_key(self):
        if not self._running or self._suspended or not self._in_range:
            return None
        return ("ssb", self._hz / 1e6)

    def station_snapshot(self) -> dict:
        return dict(self.settings, sideband=self._sideband, gain_auto=self._gain_auto,
                    gain_db=round(float(self._gain_db), 1))

    def restore_station_settings(self, values: dict) -> None:
        values = dict(values or {})
        sb = values.pop("sideband", None)
        super().restore_station_settings(values)
        if sb in ("USB", "LSB"):
            self.set_sideband(sb, override=True)

    # ------------------------------------------------------------- worker
    def _pipeline_factory(self):
        snapshot = dict(self.settings)

        def make() -> LiveSsbPipeline:
            pipe = LiveSsbPipeline()
            self._configure(pipe.demod, snapshot)
            return pipe
        return make

    def _configure(self, d, s: dict) -> None:
        from modules.am_tab import configure_demod
        configure_demod(d, dict(s, demod=self._sideband, antifade=False))

    def _push_settings(self) -> None:
        w = self._worker
        pipe = getattr(w, "pipeline", None) if w is not None else None
        if pipe is None:
            return
        self._configure(pipe.demod, self.settings)

    def _update_device_note(self) -> None:
        if not hasattr(self, "device_note"):
            return
        msg = "" if self._sim else device_limit_message(self._hz, _selected_backend())
        self.device_note.setText(msg)
        self.device_note.setVisible(bool(msg))

    def _start_worker(self) -> None:
        self._stop_worker()
        self._generation += 1
        freq = int(self._hz)
        self._update_device_note()
        if not self._sim:
            msg = device_limit_message(freq, _selected_backend())
            if msg:
                self.status_label.setText(msg)
                self._worker = None
                return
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
            worker = SimSsbWorker(freq, self._generation, audio_write=self._write_audio)
            kind = SIM_LABEL
        worker.block_ready.connect(self._on_block)
        worker.opened.connect(self._on_opened)
        worker.failed.connect(lambda _g, msg: self.status_label.setText(msg))
        worker.sweep_done.connect(self._on_sweep_done)
        self._worker = worker
        self.audio.start()
        self.audio.set_volume(self.volume(), self._muted)
        self._push_settings()
        worker.start()
        self.status_label.setText(f"Starting {kind}...")

    def _on_opened(self, generation: int, desc: str, _gains=None) -> None:
        super()._on_opened(generation, desc, _gains)
        if self._worker is not None and not isinstance(self._worker, RtlSdrWorker):
            self.status_label.setText(f"Listening: {SIM_LABEL}")

    # ---------------------------------------------------------- recording
    def log_settings(self) -> dict:
        base = super().log_settings()
        base["Frequency"] = f"{format_mhz(self._hz)} ({self._hz} Hz)"
        base["Mode"] = "SSB (shortwave, receive-only)"
        base["Sideband"] = self._sideband
        base["Demod"] = self._sideband
        base.pop("Anti-Fade", None)
        base.pop("Preset", None)
        return base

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
        hz = int(self._hz)
        label = f"{hz / 1e6:.5f}MHz_{self._sideband}"
        wav = iqr = None
        try:
            if audio:
                wav = WavRecorder(make_path("ssb", label=label, ext="wav")).start()
            if iq:
                iqr = IqRecorder(make_path("ssb", label=label, ext="cu8"), self._iq_info(hz)).start()
        except (OSError, RecorderError) as exc:
            if wav is not None:
                wav.stop()
            self.status_label.setText(f"Can't start recording: {exc}")
            self.rec_info.setText(f"Can't start recording: {exc}")
            return False
        self._wav_rec, self._iq_rec, self._rec_khz = wav, iqr, hz
        recs = [r for r in (wav, iqr) if r is not None]
        live = isinstance(self._worker, RtlSdrWorker)
        header = [("Station", f"SSB {format_mhz(hz)} {self._sideband}"),
                  ("Source", "SDR" if live else SIM_LABEL),
                  ("Audio sample rate", "48000 Hz"), ("IQ sample rate", f"{int(FS_IN)} Hz")]
        outputs = [r.path for r in recs] + ([iqr.path.with_suffix(".json")] if iqr is not None else [])
        self._rec_log = RecordingLog(settings_path(recs[0].path), self.log_settings, lambda: self._snr,
                                     header, outputs, parent=self)
        if iqr is not None and self._worker is not None:
            self._worker.iq_tap = iqr.write
        self._rec_last = ""
        self._rec_timer.start()
        self._update_rec_ui()
        names = ", ".join(r.path.name for r in (wav, iqr) if r is not None)
        self.status_label.setText(f"Recording {(wav or iqr).path.name}")
        self.status_label.setToolTip(f"Recording to {recordings_dir()}: {names}")
        return True

    def _iq_info(self, hz: int) -> dict:
        hz = int(hz)
        worker = self._worker
        pipe = getattr(worker, "pipeline", None)
        center = pipe.hardware_center(hz) if pipe is not None else hz + SSB_OFFSET_HZ
        s = self.settings
        return {
            "center_freq_hz": int(center),
            "sample_rate_hz": int(FS_IN),
            "station_freq_hz": hz,
            "tuned_hz": hz,
            "frequency_mhz": hz / 1e6,
            "if_offset_hz": int(center) - hz,
            "mode": "ssb",
            "sideband": self._sideband,
            "demod": self._sideband,
            "bandwidth_khz": s.get("bandwidth_khz", 0),
            "agc": "Speech (fast attack, slow decay)",
            "low_cut_hz": s.get("low_cut"),
            "source": "SDR" if isinstance(worker, RtlSdrWorker) else SIM_LABEL,
            "tuned_by": APP_NAME + " " + __version__,
        }


class SsbOutOfRangeTab(RadioTabWidget):
    """Plain message for rf.ssb addresses outside 1.8-30 MHz."""

    def __init__(self, target: RfTarget, parent=None) -> None:
        super().__init__(target, parent)
        from PySide6.QtWidgets import QVBoxLayout
        lay = QVBoxLayout(self)
        self.message = QLabel()
        self.message.setObjectName("ssbOutOfRange")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        self.message.setStyleSheet("font-size: 18px;")
        lay.addWidget(self.message)
        self._refresh()

    def _refresh(self) -> None:
        self.message.setText(f"{format_mhz(self.target.freq_hz)} is outside the shortwave SSB range.\n\n{RANGE_TEXT}")

    def tune(self, target: RfTarget) -> None:
        super().tune(target)
        self._refresh()


def make_ssb_tab(target: RfTarget, parent=None):
    if SSB_MIN_HZ <= int(target.freq_hz) <= SSB_MAX_HZ:
        return SsbRadioTab(target, parent)
    return SsbOutOfRangeTab(target, parent)


register_module("ssb", SsbRadioTab)
