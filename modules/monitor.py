"""Monitor view: every open tab as a small tile, all visible at once.

rf tiles show frequency, mode, station name (RDS PS), a signal bar, a
status line (Playing / Muted / Out of range), a mute button and an activity glow. Web tiles show the
page title and URL. A MonitorEngine feeds the tiles from the simulated band or
from one shared RTL-SDR parked on the unmuted station (no scanning): tiles inside
the capture window are live, tiles outside it are dimmed and say "Out of range".
"""

from __future__ import annotations

import math
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal, QObject
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from modules.multichannel import (
    ActivityDetector,
    AudioMixer,
    Channelizer,
    DongleSpec,
    ParkState,
)
from modules.rds import RdsBitDecoder, SimRdsFeeder
from modules.spectrum_bar import SpectrumBarPanel, fmt_hz
from modules.am_tab import SIM_AM_STATIONS
from modules.spectrum import DEFAULT_SIM_STATIONS, sim_rds_for

TILE_W = 270
TILE_H = 150
STATUS_INTERVAL_MS = 250
DEFAULT_SQUELCH_DB = 12

# Simulated intermittent transmitters so the glow can be seen without hardware:
# (freq_hz, period_s, on_s, snr_db, name)
SIM_INTERMITTENT = (
    (89_500_000, 9.0, 3.5, 30.0, "DEMO RPT"),
    (146_880_000, 7.0, 2.5, 28.0, "W9DEMO RPT"),
    (146_940_000, 11.0, 4.0, 24.0, "W9TEST RPT"),
)
SIM_STEADY = ((162_550_000, 25.0, "NOAA WX"),)


def mode_name(mode: str) -> str:
    return {"fm": "WBFM broadcast", "am": "AM broadcast", "wx": "NOAA weather",
            "rpt": "Repeater (NBFM)", "aprs": "APRS"}.get(mode, mode.upper())


def fmt_freq(hz: int, mode: str) -> str:
    if mode == "am":
        return f"{hz / 1e3:.0f} kHz"
    mhz = hz / 1e6
    return f"{mhz:.1f} MHz" if mode == "fm" else f"{mhz:.3f} MHz"


# ---------------------------------------------------------------------------
# Tiles
# ---------------------------------------------------------------------------
class BaseTile(QWidget):
    open_requested = Signal(object)  # the tab key

    def __init__(self, key, parent=None) -> None:
        super().__init__(parent)
        self.key = key
        self.setFixedSize(TILE_W, TILE_H)
        self.expand_button = QToolButton(self)
        self.expand_button.setText("\u2922")
        self.expand_button.setToolTip("Open this tab")
        self.expand_button.setAutoRaise(True)
        self.expand_button.setStyleSheet("color: #c9d1dc; font-size: 14px;")
        self.expand_button.move(TILE_W - 34, 6)
        self.expand_button.clicked.connect(lambda: self.open_requested.emit(self.key))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.position().y() < 40:   # the title strip opens the tab
            self.open_requested.emit(self.key)
        super().mousePressEvent(event)


class WebTile(BaseTile):
    def __init__(self, key, title: str, url: str, parent=None) -> None:
        super().__init__(key, parent)
        self.title, self.url = title, url

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        p.setPen(QPen(QColor("#2a3240"), 1))
        p.setBrush(QColor("#151a22"))
        p.drawRoundedRect(r, 10, 10)
        f = QFont(self.font())
        f.setPointSizeF(11)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#e6e9ef"))
        p.drawText(r.adjusted(14, 10, -40, 0), Qt.TextFlag.TextSingleLine,
                   p.fontMetrics().elidedText(self.title or "Web page",
                                              Qt.TextElideMode.ElideRight, int(r.width() - 54)))
        f.setBold(False)
        f.setPointSizeF(9)
        p.setFont(f)
        p.setPen(QColor("#8b94a3"))
        p.drawText(r.adjusted(14, 38, -14, 0), Qt.TextFlag.TextSingleLine,
                   p.fontMetrics().elidedText(self.url or "", Qt.TextElideMode.ElideMiddle,
                                              int(r.width() - 28)))
        p.drawText(r.adjusted(14, 0, -14, -12), Qt.AlignmentFlag.AlignBottom, "Web tab")
        p.end()


class RfTile(BaseTile):
    mute_toggled = Signal(object, bool)

    def __init__(self, key, info: dict, muted: bool = True, parent=None) -> None:
        super().__init__(key, parent)
        self.freq_hz = int(info["freq_hz"])
        self.mode = info.get("mode", "fm")
        self.name = info.get("name", "") or ""
        self.label = info.get("label", "")
        self.snr = 0.0
        self.state = "idle"
        self.active = False
        self.glow = 0.0
        self.muted = muted
        self.in_range = True
        self.selected = False
        self.mute_button = QToolButton(self)
        self.mute_button.setCheckable(True)
        self.mute_button.setAutoRaise(True)
        self.mute_button.setStyleSheet("color: #c9d1dc;")
        self.mute_button.move(TILE_W - 70, TILE_H - 36)
        self.mute_button.toggled.connect(self._on_mute)
        self.mute_button.setChecked(muted)
        self._sync_mute_text()

    def _sync_mute_text(self) -> None:
        self.mute_button.setText("Muted" if self.muted else "Audio on")

    def _on_mute(self, checked: bool) -> None:
        self.muted = bool(checked)
        self._sync_mute_text()
        self.mute_toggled.emit(self.key, self.muted)
        self.update()

    def set_muted(self, muted: bool) -> None:
        self.mute_button.setChecked(bool(muted))

    def set_in_range(self, in_range: bool) -> None:
        if bool(in_range) != self.in_range:
            self.in_range = bool(in_range)
            if not self.in_range:
                self.active = False
                self.snr = 0.0
            self.update()

    def status_text(self) -> str:
        if not self.in_range:
            return "Out of range"
        if not self.muted:
            return "Playing"
        return "Muted \u00b7 in range"

    def set_status(self, snr: float, state: str, active: bool, name: str | None = None) -> None:
        if not self.in_range:
            snr, active = 0.0, False
        changed = (abs(snr - self.snr) > 0.4 or state != self.state or active != self.active
                   or (name is not None and name != self.name))
        self.snr, self.state, self.active = snr, state, active
        if name:
            self.name = name
        if changed:
            self.update()

    def step_glow(self, dt: float, t: float) -> bool:
        """Advance the glow animation. Returns True while it still needs frames."""
        target = (0.8 + 0.2 * math.sin(t * 3.0)) if (self.active and self.in_range) else 0.0
        rate = 4.0 if self.active else 1.8
        new = self.glow + (target - self.glow) * min(1.0, dt * rate)
        if not self.active and new < 0.02:
            new = 0.0
        moving = abs(new - self.glow) > 0.003 or self.active
        if abs(new - self.glow) > 0.003:
            self.glow = new
            self.update()
        return moving

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        if self.glow > 0:  # cheap glow: a few translucent rounded strokes
            for i, (grow, alpha) in enumerate(((5, 40), (3, 80), (1.5, 150))):
                p.setPen(QPen(QColor(64, 220, 160, int(alpha * self.glow)), 2.2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(r.adjusted(-grow, -grow, grow, grow), 12, 12)
        p.setPen(QPen(QColor(64, 220, 160) if self.glow > 0.3 else QColor("#2a3240"), 1.2))
        p.setBrush(QColor("#151a22"))
        p.drawRoundedRect(r, 10, 10)
        if self.selected:   # picked from the spectrum bar (display only)
            p.setPen(QPen(QColor("#f5c542"), 2.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(-3, -3, 3, 3), 12, 12)
        f = QFont(self.font())
        f.setPointSizeF(17)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#f2f5fa"))
        p.drawText(r.adjusted(14, 6, -40, 0), Qt.TextFlag.TextSingleLine,
                   fmt_freq(self.freq_hz, self.mode))
        f.setPointSizeF(10)
        p.setFont(f)
        p.setPen(QColor("#9fe0ff"))
        p.drawText(r.adjusted(14, 40, -14, 0), Qt.TextFlag.TextSingleLine,
                   self.name or "\u2014")
        f.setBold(False)
        f.setPointSizeF(8.5)
        p.setFont(f)
        p.setPen(QColor("#8b94a3"))
        p.drawText(r.adjusted(14, 60, -14, 0), Qt.TextFlag.TextSingleLine, mode_name(self.mode))
        text = self.status_text()
        color = "#40dca0" if text == "Playing" else ("#9aa4b2" if self.in_range else "#6b7482")
        p.setPen(QColor(color))
        p.drawText(r.adjusted(14, 78, -14, 0), Qt.TextFlag.TextSingleLine, text)
        if self.in_range:   # signal bar (activity meter) only for tiles in the window
            bar = QRectF(r.left() + 14, r.bottom() - 22, r.width() - 110, 8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#232a35"))
            p.drawRoundedRect(bar, 4, 4)
            frac = max(0.0, min(1.0, self.snr / 50.0))
            p.setBrush(QColor("#2fb7ff") if not self.active else QColor("#40dca0"))
            p.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * frac, bar.height()), 4, 4)
            p.setPen(QColor("#8b94a3"))
            p.drawText(QRectF(bar.left(), bar.top() - 16, bar.width(), 14),
                       Qt.AlignmentFlag.AlignLeft, f"{self.snr:4.1f} dB")
        else:
            p.setOpacity(0.45)   # dim the whole out-of-range tile
            p.fillRect(self.rect(), QColor(14, 18, 24, 150))
        p.end()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
from modules.recorder import (RecorderError, WavRecorder, fmt_elapsed, fmt_size, freq_token,
                              make_path, recordings_dir)
from modules.recording_log import RecordingLog, gain_text, loop_orientation_text, settings_path


def _token(hz: int, mode: str) -> str:
    """Frequency for file names and logs: AM in kHz."""
    return f"{round(hz / 1000)}kHz" if mode == "am" else freq_token(hz)


def _set_style(widget, style: str) -> None:
    """setStyleSheet only when it changes (each call re-polishes and invalidates layout)."""
    if widget.property("_rb_style") != style:
        widget.setProperty("_rb_style", style)
        widget.setStyleSheet(style)


class MonitorEngine(QObject):
    """Feeds channel status to the tiles. Simulated by default; RTL-SDR optional."""

    status = Signal(object)   # key -> {"snr", "state", "name"}
    mutes_changed = Signal(object)   # key -> muted (after the engine muted out-of-range tiles)
    message = Signal(str)
    recording_changed = Signal(str)   # summary text after a recording stops ("" when started)

    def __init__(self, parent=None, dongles: list[DongleSpec] | None = None) -> None:
        super().__init__(parent)
        self._auto_dongle = not dongles     # follow the selected SDR
        self.dongles = dongles or [DongleSpec()]
        self.source = "sim"
        self.dwell_s = 2.0
        self.channels: dict = {}          # key -> (freq_hz, mode)
        self.am_settings: dict = {}       # key -> that AM tab's audio settings
        self.muted: dict = {}
        self.park: ParkState | None = None
        self.focus_key = None
        self._timer = QTimer(self)
        self._timer.setInterval(STATUS_INTERVAL_MS)
        self._timer.timeout.connect(self._sim_step)
        self._rng = random.Random(1)
        self._rds: dict = {}
        self._held: dict = {}
        self.worker = None
        self.audio = None
        self.library_factory = None
        self.recorder: WavRecorder | None = None
        self._rec_log: RecordingLog | None = None
        self._last_status: dict = {}
        self.extra_log_settings = None    # the view adds its own controls (squelch)
        self.status.connect(self._remember_status)
        self._unmute_seq = 0
        self._unmuted_order: dict = {}    # key -> sequence number of when it was (last) unmuted
        self.gain = (True, 0.0)           # (auto, dB) - follows the active radio tab
        self.clock = time.monotonic

    def _push(self) -> None:
        if self.worker is not None and self.park is not None:
            self.worker.set_park(self.channels, self.park.muted, self.park.center_hz,
                                 self.am_settings)

    def set_channels(self, channels: dict, muted: dict, focus_key=None,
                     am_settings: dict | None = None) -> None:
        self.channels = dict(channels)
        self.am_settings = dict(am_settings or {})
        self.muted = dict(muted)
        self.focus_key = focus_key
        self.park = ParkState(self.channels, self.muted, self.dongles[0], focus=focus_key)
        self.muted = dict(self.park.muted)
        self._unmuted_order = {}
        self._track_unmuted(newest=focus_key)
        self._push()
        self._log_changes()

    def set_muted(self, key, muted: bool) -> None:
        """Tile mute button. Unmuting an out-of-range tile re-parks the dongle on it."""
        if self.park is None or key not in self.channels:
            return
        self.park.set_muted(key, muted)
        self.muted = dict(self.park.muted)
        self._track_unmuted(newest=None if muted else key)
        self._push()
        self.mutes_changed.emit(dict(self.park.muted))
        self._log_changes()

    def _track_unmuted(self, newest=None) -> None:
        """Remember the order tiles were unmuted in (for "Back to tabs")."""
        unmuted = [k for k, m in self.muted.items() if not m]
        self._unmuted_order = {k: v for k, v in self._unmuted_order.items() if k in unmuted}
        for k in unmuted:
            if k not in self._unmuted_order and k != newest:
                self._unmute_seq += 1
                self._unmuted_order[k] = self._unmute_seq
        if newest is not None and newest in unmuted:
            self._unmute_seq += 1
            self._unmuted_order[newest] = self._unmute_seq

    def last_unmuted_key(self):
        """The tile that is playing; with several, the one unmuted most recently. None if all muted."""
        playing = [k for k in self._unmuted_order
                   if not self.muted.get(k, True) and self.in_range(k)]
        return max(playing, key=lambda k: self._unmuted_order[k]) if playing else None

    def in_range(self, key) -> bool:
        return self.park.in_range(key) if self.park is not None else False

    def plan_text(self) -> str:
        if not self.park or not self.channels:
            return "No rf tabs to monitor."
        n = len(self.channels)
        inside = sum(1 for k in self.channels if self.park.in_range(k))
        lo, hi = self.park.window()
        win = f"{lo / 1e6:.2f}\u2013{hi / 1e6:.2f} MHz"
        if inside == n:
            return f"Parked: all {n} channel(s) are inside the capture window ({win})."
        return (f"Parked on the unmuted station: {inside} of {n} channels are inside the "
                f"capture window ({win}); the others are out of range. Unmute one to "
                f"move the window there.")

    def start(self, source: str = "sim") -> None:
        self.stop()
        self.source = source
        self._match_dongle()
        if source == "sim":
            self._timer.start()
            self._sim_step()
        else:
            self._start_live()

    def _match_dongle(self) -> None:
        """Use the selected SDR's bandwidth, and park again if that changes the window."""
        if not self._auto_dongle:
            return
        from modules.sdr_devices import active_window
        spec = DongleSpec()
        if self.source != "sim" and self.library_factory is None:     # else not the selected SDR
            usable, offset = active_window()
            spec = DongleSpec(usable_hz=usable, offset_hz=offset)
        if spec == self.dongles[0]:
            return
        self.dongles = [spec]
        if self.park is not None:
            self.set_channels(self.channels, self.muted, self.focus_key, self.am_settings)
            self.mutes_changed.emit(dict(self.muted))

    # -- recording (what is actually playing: the mix of unmuted tiles) -----------------
    def is_recording(self) -> bool:
        return self.recorder is not None

    def _remember_status(self, status) -> None:
        self._last_status = dict(status or {})

    def _log_changes(self) -> None:
        if self._rec_log is not None:
            self._rec_log.check()

    def playing_snr(self):
        info = self._last_status.get(self.last_unmuted_key()) or {}
        return info.get("snr")

    def log_settings(self) -> dict:
        def name(k):
            hz, mode = self.channels[k]
            return f"{_token(hz, mode)} {str(mode).upper()}"
        playing = [name(k) for k in self.channels
                   if not self.muted.get(k, True) and self.in_range(k)]
        out = {
            "Frequency": ", ".join(sorted(playing)) or "none (all muted)",
            "Mode": "Monitor mix",
            "Channels": ", ".join(sorted(f"{name(k)} [{'muted' if self.muted.get(k, True) else 'audio on'}]"
                                         for k in self.channels)) or "none",
            "Park center": f"{self.park.center_hz / 1e6:.3f} MHz" if self.park else "n/a",
            "RF gain": gain_text(*self.gain),
            "Source": str(self.source),
            "Loop orientation": loop_orientation_text(),
        }
        for k in self.channels:
            s = self.am_settings.get(k)
            if s and not self.muted.get(k, True) and self.in_range(k):
                out[f"{name(k)} audio"] = (f"{s['demod']}, IF BW {s['bandwidth_khz']:g} kHz, "
                                           f"DNR {s.get('dnr', 'Off')}, EQ {s.get('bass', 0):+d}/"
                                           f"{s.get('mid', 0):+d}/{s.get('treble', 0):+d} dB")
        if self.extra_log_settings is not None:
            out.update(self.extra_log_settings())
        return out

    def _mix_out(self, audio) -> None:
        """Worker thread: tee the mix to the recorder (queue only), then to the speakers."""
        rec = self.recorder
        if rec is not None:
            rec.write(audio.copy())
        audio_out = self.audio
        if audio_out is not None:
            audio_out.write(audio)

    def playing_label(self) -> str:
        freqs = sorted((f, m) for k, (f, m) in self.channels.items()
                       if not self.muted.get(k, True) and self.in_range(k))
        if not freqs:
            return "mix"
        tokens = [_token(f, m) for f, m in freqs[:3]]
        return "+".join(tokens) + (f"+{len(freqs) - 3}more" if len(freqs) > 3 else "")

    def start_recording(self) -> str:
        """Start a WAV of the mix. Returns "" on success or a plain-language problem."""
        if self.recorder is not None:
            return ""
        if self.source == "sim" or self.worker is None:
            return ("Simulated monitor has no real audio to record. "
                    "Switch the source to RTL-SDR (Live).")
        try:
            self.recorder = WavRecorder(make_path("monitor", label=self.playing_label())).start()
        except (OSError, RecorderError) as exc:
            return f"Can't start recording: {exc}"
        header = [("Station", "Monitor: " + self.playing_label()), ("Audio sample rate", "48000 Hz"),
                  ("IF BW / demod / DNR / notch", "FM fixed by the monitor; AM uses each AM tab's settings")]
        self._rec_log = RecordingLog(settings_path(self.recorder.path), self.log_settings,
                                     self.playing_snr, header, [self.recorder.path], parent=self)
        self.recording_changed.emit("")
        return ""

    def stop_recording(self) -> str:
        rec, self.recorder = self.recorder, None
        if rec is None:
            return ""
        rec.stop()
        text = f"Saved {rec.path.name} ({fmt_size(rec.bytes_written + 44)})"
        log, self._rec_log = self._rec_log, None
        if log is not None:
            log.stop("recorder error" if rec.error else "stopped", [rec.error] if rec.error else [])
            text += f", {log.path.name}"
        if rec.error:
            text += f" - {rec.error}"
        self.recording_changed.emit(text)
        return text

    def stop(self) -> None:
        self.stop_recording()
        self._timer.stop()
        if self.worker is not None:
            self.worker.stop_and_wait()
            self.worker.deleteLater()
            self.worker = None
        if self.audio is not None:
            self.audio.stop()

    # -- simulated band ------------------------------------------------------
    def sim_snr(self, freq_hz: int, t: float) -> tuple[float, str]:
        mhz = freq_hz / 1e6
        am = SIM_AM_STATIONS.get(int(round(freq_hz / 1000)))
        if am is not None:
            return 20.0 + 30.0 * am[1] + self._rng.gauss(0, 1.0), ""
        for st in DEFAULT_SIM_STATIONS:
            if abs(st.freq_mhz - mhz) < 0.06:
                return st.snr_db + self._rng.gauss(0, 1.2), ""
        for f, period, on, snr, name in SIM_INTERMITTENT:
            if abs(f - freq_hz) < 6_000:
                keyed = (t % period) < on
                return (snr + self._rng.gauss(0, 1.5) if keyed
                        else abs(self._rng.gauss(0, 1.5))), name
        for f, snr, name in SIM_STEADY:
            if abs(f - freq_hz) < 6_000:
                return snr + self._rng.gauss(0, 1.0), name
        return abs(self._rng.gauss(0, 1.5)), ""

    def _sim_step(self) -> None:
        now = self.clock()
        out = {}
        for key, (freq, mode) in self.channels.items():
            receiving = self.in_range(key)
            if receiving:
                snr, name = self.sim_snr(freq, now)
                self._held[key] = (snr, name)
            else:
                snr, name = 0.0, self._held.get(key, (0.0, ""))[1]
            info = sim_rds_for(freq / 1e6) if mode == "fm" else None
            if info is not None and receiving:
                if key not in self._rds or self._rds[key][2] != freq:
                    self._rds[key] = (SimRdsFeeder(*info), RdsBitDecoder(), freq)
                feeder, dec, _f = self._rds[key]
                dec.push_bits(feeder.take(STATUS_INTERVAL_MS / 1000))
                name = dec.state.ps or name
            elif key in self._rds and self._rds[key][2] == freq:
                name = self._rds[key][1].state.ps or name
            out[key] = {"snr": float(snr), "in_range": receiving,
                        "state": "sim" if receiving else "out", "name": name}
        self.status.emit(out)

    # -- live (one shared RTL-SDR) ---------------------------------------------
    def _start_live(self) -> None:
        from modules.audio_out import AudioOutput
        from modules.monitor_worker import MonitorWorker
        from modules.sdr_devices import detect_active_sdr
        if self.library_factory is None:
            found, msg = detect_active_sdr()
            if not found:
                self.message.emit(msg)
                return
        self.audio = self.audio or AudioOutput(self)
        ok = self.audio.start()
        self.worker = MonitorWorker(library_factory=self.library_factory,
                                    audio_write=self._mix_out,
                                    dwell_s=self.dwell_s, dongle=self.dongles[0],
                                    gain=self.gain)
        if self.park is not None:
            self.worker.set_park(self.channels, self.park.muted, self.park.center_hz,
                                 self.am_settings)
        self.worker.status_ready.connect(self.status.emit)
        self.worker.failed.connect(lambda _g, m: self.message.emit(m))
        self.worker.start()
        self.message.emit("Live: one RTL-SDR shared by all rf tiles."
                          + ("" if ok else f" Audio is off: {self.audio.error}"))


# ---------------------------------------------------------------------------
# View
# ---------------------------------------------------------------------------
class MonitorView(QWidget):
    open_tab = Signal(object)        # tab key
    back_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("monitorView")
        self.setStyleSheet("#monitorView { background: #0e1218; } QLabel { color: #c9d1dc; }")
        self.engine = MonitorEngine(self)
        self.engine.status.connect(self.apply_status)
        self.engine.mutes_changed.connect(self.sync_mutes)
        self.engine.message.connect(lambda m: self.status_label.setText(m))
        self.tiles: dict = {}
        self.detectors: dict = {}
        self.squelch_db = DEFAULT_SQUELCH_DB
        self._columns = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        head = QHBoxLayout()
        self.back_button = QPushButton("\u2190 Back to tabs")
        self.back_button.setObjectName("backToTabs")
        self.back_button.setToolTip("Back to the tab view (Ctrl+M)")
        self.back_button.setStyleSheet(
            "QPushButton { background: #1d6a99; color: #ffffff; border: 1px solid #2c8fc9;"
            " border-radius: 6px; padding: 6px 14px; font-weight: 600; }"
            "QPushButton:hover { background: #2380b6; }")
        self.back_button.clicked.connect(self.back_requested)
        head.addWidget(self.back_button)
        head.addSpacing(12)
        title = QLabel("Monitor")
        title.setStyleSheet("font-size: 18px; font-weight: 700; color: #f2f5fa;")
        head.addWidget(title)
        head.addSpacing(16)
        head.addWidget(QLabel("Source"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("Simulated RF (Demo)", "sim")
        self.source_combo.addItem("RTL-SDR (Live, shared)", "rtlsdr")
        self.source_combo.activated.connect(self._on_user_source)
        self.source_combo.currentIndexChanged.connect(self._on_source)
        self._user_source = False
        head.addWidget(self.source_combo)
        head.addSpacing(16)
        head.addWidget(QLabel("Squelch"))
        self.squelch_slider = QSlider(Qt.Orientation.Horizontal)
        self.squelch_slider.setRange(3, 40)
        self.squelch_slider.setValue(DEFAULT_SQUELCH_DB)
        self.squelch_slider.setFixedWidth(160)
        self.squelch_slider.setToolTip("Signal (SNR) needed to light a tile up")
        self.squelch_slider.valueChanged.connect(self.set_squelch)
        head.addWidget(self.squelch_slider)
        self.squelch_label = QLabel(f"{DEFAULT_SQUELCH_DB} dB")
        head.addWidget(self.squelch_label)
        head.addStretch(1)
        self.record_button = QPushButton("\u25cf Record")
        self.record_button.setObjectName("monitorRecord")
        self.record_button.setFixedWidth(120)
        self.record_button.setToolTip("Record what is playing (the mix of unmuted tiles) to a 48 kHz "
                                      "16-bit WAV in the recordings folder")
        self.record_button.clicked.connect(self.toggle_recording)
        head.addWidget(self.record_button)
        self.rec_label = QLabel("")
        self.rec_label.setFixedWidth(230)
        self.rec_label.setStyleSheet("color: #8b94a3;")
        head.addWidget(self.rec_label)
        root.addLayout(head)
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #8b94a3;")
        root.addWidget(self.status_label)
        self.spectrum_panel = SpectrumBarPanel()
        self.spectrum_panel.marker_clicked.connect(self.select_tile)
        root.addWidget(self.spectrum_panel)
        self.selected_key = None

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.grid_host = QWidget()
        self.grid_host.setStyleSheet("background: transparent;")
        self.grid = QGridLayout(self.grid_host)
        self.grid.setSpacing(10)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.scroll.setWidget(self.grid_host)
        root.addWidget(self.scroll, stretch=1)

        self._rec_timer = QTimer(self)
        self._rec_timer.setInterval(500)
        self._rec_timer.timeout.connect(self._update_rec_ui)
        self.engine.recording_changed.connect(self._on_recording_changed)
        self.engine.extra_log_settings = lambda: {"Squelch": f"{self.squelch_db} dB"}
        self._anim = QTimer(self)
        self._anim.setInterval(66)      # ~15 fps, only while something glows or fades
        self._anim.timeout.connect(self._animate)
        self._anim_last = time.monotonic()

    # -- tiles -------------------------------------------------------------------
    def set_tabs(self, entries: list[dict], focus_key=None) -> None:
        """entries: {"key", "kind": "rf"|"web", "info"| "title"/"url"}."""
        for tile in self.tiles.values():
            tile.setParent(None)
            tile.deleteLater()
        self.tiles.clear()
        self.detectors.clear()
        channels, muted, am_settings = {}, {}, {}
        for e in entries:
            if e["kind"] == "rf":
                mute = e["key"] != focus_key
                tile = RfTile(e["key"], e["info"], muted=mute)
                tile.mute_toggled.connect(self.engine.set_muted)
                channels[e["key"]] = (int(e["info"]["freq_hz"]), e["info"].get("mode", "fm"))
                muted[e["key"]] = mute
                if e["info"].get("am_settings"):
                    am_settings[e["key"]] = dict(e["info"]["am_settings"])
                self.detectors[e["key"]] = ActivityDetector(self.squelch_db)
            else:
                tile = WebTile(e["key"], e.get("title", ""), e.get("url", ""))
            tile.open_requested.connect(self.open_tab.emit)
            self.tiles[e["key"]] = tile
        self.engine.set_channels(channels, muted, focus_key=focus_key, am_settings=am_settings)
        self.selected_key = None
        self.sync_mutes(self.engine.muted)
        self.refresh_spectrum()
        self.sync_ranges()
        self.status_label.setText(self.engine.plan_text())
        self._columns = 0
        self._relayout()

    def columns_for_width(self, width: int) -> int:
        return max(1, (width + 10) // (TILE_W + 10))

    def _relayout(self) -> None:
        cols = self.columns_for_width(self.scroll.viewport().width() or self.width())
        if cols == self._columns and self.grid.count() == len(self.tiles):
            return
        self._columns = cols
        while self.grid.count():
            self.grid.takeAt(0)
        for i, tile in enumerate(self.tiles.values()):
            self.grid.addWidget(tile, i // cols, i % cols)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._relayout()

    def set_squelch(self, db: int) -> None:
        self.squelch_db = int(db)
        self.squelch_label.setText(f"{self.squelch_db} dB")
        for det in self.detectors.values():
            det.threshold_db = float(db)
        if hasattr(self, "engine"):
            self.engine._log_changes()

    # -- engine ------------------------------------------------------------------
    def start(self) -> None:
        self.engine.start(self.source_combo.currentData() or "sim")

    def stop(self) -> None:
        self.engine.stop()
        self._anim.stop()

    # -- recording ------------------------------------------------------------------
    def toggle_recording(self) -> None:
        if self.engine.is_recording():
            self.engine.stop_recording()
            return
        problem = self.engine.start_recording()
        if problem:
            self.status_label.setText(problem)
            self.rec_label.setText("")
            self.rec_label.setToolTip(problem)

    def _on_recording_changed(self, summary: str) -> None:
        recording = self.engine.is_recording()
        self.record_button.setText("\u25a0 Stop rec" if recording else "\u25cf Record")
        _set_style(self.record_button, "color: #ff5252; font-weight: 600;" if recording else "")
        if recording:
            self._rec_timer.start()
            self._update_rec_ui()
        else:
            self._rec_timer.stop()
            fm = self.rec_label.fontMetrics()
            self.rec_label.setText(fm.elidedText(summary, Qt.TextElideMode.ElideMiddle, 226))
            self.rec_label.setToolTip(summary)
            _set_style(self.rec_label, "color: #8b94a3;")
            if summary:
                self.status_label.setText(summary)

    def _update_rec_ui(self) -> None:
        rec = self.engine.recorder
        if rec is None:
            return
        if rec.error:
            self.engine.stop_recording()
            return
        text = f"\u25cf REC {fmt_elapsed(rec.elapsed)}   WAV {fmt_size(rec.bytes_written + 44)}"
        if self.rec_label.text() != text:
            self.rec_label.setText(text)
        if self.rec_label.toolTip() != str(rec.path):
            self.rec_label.setToolTip(str(rec.path))
        _set_style(self.rec_label, "color: #ff5252; font-weight: 600;")

    def _on_user_source(self, _i: int) -> None:
        self._user_source = True

    def live_available(self) -> bool:
        """A dongle can be used (call after the radio tabs released it)."""
        if os.environ.get("RADIO_BROWSER_SOURCE", "").lower() == "sim":
            return False
        if self.engine.library_factory is not None:
            return True
        from modules.sdr_devices import detect_active_sdr
        return bool(detect_active_sdr()[0])

    def choose_default_source(self) -> str:
        """Live audio from the dongle whenever one is present, unless the user chose
        the simulator in this session. Returns the source that will be used."""
        if not self._user_source:
            want = "rtlsdr" if self.live_available() else "sim"
            index = self.source_combo.findData(want)
            if index >= 0 and self.source_combo.currentIndex() != index:
                self.source_combo.blockSignals(True)
                self.source_combo.setCurrentIndex(index)
                self.source_combo.blockSignals(False)
        return self.source_combo.currentData() or "sim"

    def _on_source(self, _i: int) -> None:
        if self.isVisible() or self.engine._timer.isActive() or self.engine.worker:
            self.start()

    # -- spectrum bar (display only) ---------------------------------------------
    def refresh_spectrum(self) -> None:
        markers = {}
        for key, tile in self.tiles.items():
            if not isinstance(tile, RfTile):
                continue
            freq = tile.freq_hz
            text = fmt_hz(freq).replace(" MHz", "")
            if tile.name:
                text += " " + tile.name
            markers[key] = {"freq": freq, "label": text, "in_range": tile.in_range,
                            "playing": tile.in_range and not tile.muted,
                            "active": bool(tile.active and tile.in_range)}
        bar = self.spectrum_panel.bar
        bar.set_markers(markers)
        bar.set_window(self.engine.park.window() if self.engine.park is not None else None)

    def select_tile(self, key) -> None:
        """Marker click: highlight the tile and scroll it into view. Never tunes."""
        tile = self.tiles.get(key)
        if not isinstance(tile, RfTile):
            return
        for k, t in self.tiles.items():
            if isinstance(t, RfTile) and t.selected != (k == key):
                t.selected = (k == key)
                t.update()
        self.selected_key = key
        self.spectrum_panel.bar.set_selected(key)
        self.scroll.ensureWidgetVisible(tile)

    def playing_key(self):
        """Tab key of the tile that was playing (most recently unmuted), or None."""
        key = self.engine.last_unmuted_key()
        return key if key in self.tiles else None

    def sync_mutes(self, muted: dict) -> None:
        for key, m in muted.items():
            tile = self.tiles.get(key)
            if isinstance(tile, RfTile) and tile.muted != bool(m):
                tile.set_muted(bool(m))
        self.sync_ranges()
        self.status_label.setText(self.engine.plan_text())
        self.refresh_spectrum()

    def sync_ranges(self) -> None:
        for key, tile in self.tiles.items():
            if isinstance(tile, RfTile):
                tile.set_in_range(self.engine.in_range(key))

    def apply_status(self, status: dict) -> None:
        now = time.monotonic()
        for key, st in status.items():
            tile = self.tiles.get(key)
            det = self.detectors.get(key)
            if not isinstance(tile, RfTile) or det is None:
                continue
            receiving = bool(st.get("in_range", st["state"] in ("live", "sim")))
            tile.set_in_range(receiving)
            if receiving:
                active = det.update(st["snr"], now)
            else:
                det.active = False
                active = False
            tile.set_status(st["snr"], st["state"], active, st.get("name") or None)
            if active and not self._anim.isActive():
                self._anim_last = now
                self._anim.start()
        self.refresh_spectrum()

    def _animate(self) -> None:
        now = time.monotonic()
        dt = now - self._anim_last
        self._anim_last = now
        busy = False
        for tile in self.tiles.values():
            if isinstance(tile, RfTile):
                busy |= tile.step_glow(dt, now)
        if not busy:
            self._anim.stop()
