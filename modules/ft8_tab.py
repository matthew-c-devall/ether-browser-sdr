"""FT8 receive tab (v3.11.0 test), rf.ft8.<MHz>. Receive only, USB, dial frequency."""

from __future__ import annotations

import csv
import datetime as dt
import os
import queue
import statistics
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView)

from modules.am_tab import SimAmWorker
from modules.base import register_module
from modules.ft8_audio import LiveFt8Pipeline, SlotAssembler
from modules.ft8_decode import (decode_slot, distance_km, explain, grid_center, load_library,
                                parse_message, synth_message)
from modules.location import load_default_location
from modules.recorder import recordings_dir
from modules.rtlsdr_worker import RtlSdrWorker
from modules.ssb_dsp import format_mhz, round_10hz
from modules.ssb_tab import SsbRadioTab, device_limit_message, _selected_backend
from modules.wbfm import FS_IN
from rf_router import RfTarget

FT8_MIN_HZ = 1_800_000
FT8_MAX_HZ = 54_000_000

# Usual FT8 dial frequencies (USB). Source: WSJT-X default frequency list / ft8 operating frequencies.
FT8_BANDS = (
    ("160 m", 1_840_000), ("80 m", 3_573_000), ("60 m", 5_357_000), ("40 m", 7_074_000),
    ("30 m", 10_136_000), ("20 m", 14_074_000), ("17 m", 18_100_000), ("15 m", 21_074_000),
    ("12 m", 24_915_000), ("10 m", 28_074_000), ("6 m", 50_313_000),
)

SIM_MESSAGES = (
    ("CQ K1ABC FN42", 620, 0.0),
    ("CQ DX W9XYZ EN52", 1450, 0.3),
    ("K1ABC W9XYZ -08", 620, 0.1),
    ("W9XYZ K1ABC R-12", 1450, 0.2),
)


def ft8_address(hz: int) -> str:
    from rf_router import _format_number
    return f"rf.ft8.{_format_number(int(hz) / 1e6)}"


def nearest_ft8_dial(hz: int) -> int:
    return min(FT8_BANDS, key=lambda b: abs(b[1] - hz))[1]


class DecodeWorker(threading.Thread):
    def __init__(self, jobs: queue.Queue, results: queue.Queue):
        super().__init__(daemon=True)
        self.jobs = jobs
        self.results = results
        self.stop_flag = threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                job = self.jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            if job is None:
                break
            slot, audio = job
            t0 = time.perf_counter()
            try:
                dec = decode_slot(audio)
                err = ""
            except Exception as exc:  # keep the radio running
                dec, err = [], str(exc)
            self.results.put({"slot": slot, "decodes": dec, "seconds": time.perf_counter() - t0,
                              "error": err})


class Ft8Map(QWidget):
    """Small world map of stations that sent a grid square (equirectangular)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stations: list[dict] = []
        self.qth = None
        self.setMinimumHeight(180)
        self.setToolTip("Stations that sent a 4-character grid square, plotted at the centre of that square.")

    def set_stations(self, stations, qth):
        self.stations = list(stations)
        self.qth = qth
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(18, 32, 52))
        p.setPen(QPen(QColor(60, 90, 120), 1))
        for lon in range(-180, 181, 30):
            x = (lon + 180) / 360 * w
            p.drawLine(int(x), 0, int(x), h)
        for lat in range(-90, 91, 30):
            y = (90 - lat) / 180 * h
            p.drawLine(0, int(y), w, int(y))
        if self.qth:
            x = (self.qth["lon"] + 180) / 360 * w
            y = (90 - self.qth["lat"]) / 180 * h
            p.setPen(QPen(QColor(255, 220, 80), 2))
            p.drawEllipse(int(x) - 4, int(y) - 4, 8, 8)
        p.setPen(QPen(QColor(120, 230, 160), 1))
        for s in self.stations:
            x = (s["lon"] + 180) / 360 * w
            y = (90 - s["lat"]) / 180 * h
            p.setBrush(QColor(120, 230, 160))
            p.drawEllipse(int(x) - 3, int(y) - 3, 6, 6)
            dy = -4 if s.get("flip") else 10
            p.drawText(int(x) + 5, int(y) + dy, s["call"])
        p.end()

    def mousePressEvent(self, event):  # noqa: N802
        w, h = self.width(), self.height()
        best = None
        for s in self.stations:
            x = (s["lon"] + 180) / 360 * w
            y = (90 - s["lat"]) / 180 * h
            d = (x - event.position().x()) ** 2 + (y - event.position().y()) ** 2
            if d < 200 and (best is None or d < best[0]):
                best = (d, s)
        if best:
            s = best[1]
            self.setToolTip(s["popup"])
            from PySide6.QtWidgets import QToolTip
            QToolTip.showText(event.globalPosition().toPoint(), s["popup"], self)


class SimFt8Source:
    """Demo IQ: synthetic FT8 signals aligned to UTC slots. Simulated."""

    def __init__(self):
        self.n = 0
        self.center_hz = 0
        self.dial_hz = 14_074_000
        self.rng = np.random.default_rng(5)
        self._slot = None
        self._audio = None

    def _slot_audio(self, slot_index):
        if self._slot == slot_index:
            return self._audio
        audio = np.zeros(15 * 12000, dtype=np.float32)
        pick = SIM_MESSAGES[(slot_index % 2) * 2:(slot_index % 2) * 2 + 2]
        for msg, f, off in pick:
            audio += synth_message(msg, f, 0.5 + off, 0.08)
        self._slot = slot_index
        self._audio = audio
        return audio

    def read_iq(self, count):
        # sample positions relative to UTC using wall clock at block start
        now = time.time()
        t0 = now - count / FS_IN
        idx = np.arange(count)
        t = t0 + idx / FS_IN
        slot = np.floor(t / 15.0)
        pos = t - slot * 15.0
        audio = np.zeros(count)
        for s in np.unique(slot):
            m = slot == s
            a = self._slot_audio(int(s))
            audio[m] = np.interp(pos[m] * 12000, np.arange(len(a)), a)
        off = self.dial_hz - self.center_hz
        phase = 2 * np.pi * off * (self.n + idx) / FS_IN
        # USB: audio analytic approx: use audio as real, make analytic via Hilbert not needed for demo
        # Put audio as USB by using complex? Real audio has negative frequencies too.
        # Use the audio directly as I and 0 Q gives both sidebands. Decoder uses USB tap which rejects LSB,
        # so half amplitude remains. Boost.
        iq = 2.0 * audio * np.exp(1j * phase)
        iq += 0.01 * (self.rng.normal(size=count) + 1j * self.rng.normal(size=count))
        self.n += count
        return iq.astype(np.complex64)


class SimFt8Worker(SimAmWorker):
    def __init__(self, tuned_hz, generation=0, audio_write=None):
        super().__init__(tuned_hz, generation, audio_write)
        self.pipeline = LiveFt8Pipeline()
        self.source = SimFt8Source()
        self.source.dial_hz = int(tuned_hz)

    def set_frequency(self, hz: int) -> None:
        super().set_frequency(hz)
        self.source.dial_hz = int(hz)

    def run(self) -> None:
        chunk = FS_IN // 20
        self.opened.emit(self.generation, "Simulated FT8 (demo, not real signals), 1.92 Msps", [])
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
            result = self.pipeline.demodulate(iq)
            if self.audio_write is not None:
                self.audio_write(result.audio)
            block = self.pipeline.display(iq, freq, result, self.generation)
            block.audio = block.audio[:0]
            self.block_ready.emit(block)
            dt = chunk / FS_IN - (time.perf_counter() - t0)
            if dt > 0:
                self._stop.wait(dt)


class Ft8RadioTab(SsbRadioTab):
    def __init__(self, target: RfTarget, parent=None, preset_store=None, auto_start: bool = True):
        self._ft8_target_hz = int(target.freq_hz)
        super().__init__(target, parent, preset_store=preset_store, auto_start=False)
        self.setObjectName("ft8RadioTab")
        if FT8_MIN_HZ <= self._ft8_target_hz <= FT8_MAX_HZ:
            self._hz = round_10hz(self._ft8_target_hz)
            self._in_range = True
        else:
            self._in_range = False
        self._sideband = "USB"
        self._sb_override = True
        self.settings["demod"] = "USB"
        self._setup_ft8_ui()
        self._refresh_freq_ui()
        self.range_label.setVisible(not self._in_range)
        if not self._in_range:
            self.range_label.setText(
                f"{format_mhz(self._ft8_target_hz)} is outside the FT8 range.\nFT8 receive covers 1.8 to 54 MHz.")
            self.run_button.setEnabled(False)
        self.assembler = SlotAssembler()
        self.jobs: queue.Queue = queue.Queue()
        self.results: queue.Queue = queue.Queue()
        self.decoder = DecodeWorker(self.jobs, self.results)
        self.decoder.start()
        self.rows: list[dict] = []
        self.stations: dict[str, dict] = {}
        self.last_slot_count = 0
        self.decode_seconds = 0.0
        self.log_enabled = False
        self._retune_pending = False
        self.poll = QTimer(self)
        self.poll.setInterval(250)
        self.poll.timeout.connect(self._poll)
        self.poll.start()
        try:
            load_library()
            self.decoder_ok = True
        except OSError as exc:
            self.decoder_ok = False
            self.ft8_status.setText(str(exc))
        if auto_start and self._in_range:
            self.start_stream()

    # ---------------------------------------------------------------- UI
    def _setup_ft8_ui(self):
        self.lsb_button.hide()
        self.usb_button.setChecked(True)
        self.usb_button.setEnabled(False)
        self.usb_button.setToolTip("FT8 is received on upper sideband. The dial frequency is the one shown.")
        for b in self.band_buttons.values():
            b.hide()
        # replace band buttons
        self.ft8_band_buttons = {}
        lay = self.band_layout
        for name, hz in FT8_BANDS:
            b = QPushButton(name)
            b.setToolTip(f"FT8 dial {format_mhz(hz)} USB")
            b.clicked.connect(lambda _c=False, f=hz: self.tune_hz(f))
            lay.insertWidget(lay.count() - 1, b)
            self.ft8_band_buttons[name] = b

        box = QVBoxLayout()
        top = QHBoxLayout()
        self.countdown = QLabel("Next slot in -- s")
        self.countdown.setObjectName("ft8Countdown")
        top.addWidget(self.countdown)
        self.slot_count = QLabel("Decodes in the last slot: 0")
        top.addWidget(self.slot_count)
        self.offset_label = QLabel("Median time offset: --")
        self.offset_label.setToolTip("Median time offset of decoded signals from the expected start, in seconds.")
        top.addWidget(self.offset_label)
        self.local_time = QCheckBox("Local time")
        self.local_time.setToolTip("Show local time instead of UTC in the Time column")
        self.local_time.toggled.connect(lambda _v: self._refresh_table())
        top.addWidget(self.local_time)
        self.cq_only = QCheckBox("CQ only")
        self.cq_only.toggled.connect(lambda _v: self._refresh_table())
        top.addWidget(self.cq_only)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear_messages)
        top.addWidget(self.clear_button)
        self.log_check = QCheckBox("Save decodes to a log")
        self.log_check.setToolTip("Off by default. When on, decodes are appended to a file in the local data folder.")
        self.log_check.toggled.connect(lambda v: setattr(self, "log_enabled", bool(v)))
        top.addWidget(self.log_check)
        top.addStretch(1)
        box.addLayout(top)
        self.clock_warning = QLabel("")
        self.clock_warning.setStyleSheet("color: #e0b050;")
        self.clock_warning.setWordWrap(True)
        box.addWidget(self.clock_warning)
        self.ft8_status = QLabel("Receive only. Decoded messages appear after each 15-second slot.")
        box.addWidget(self.ft8_status)

        self.table = QTableWidget(0, 5)
        self.table.setObjectName("ft8Table")
        self.table.setMinimumHeight(170)
        self.table.setHorizontalHeaderLabels(["Time (UTC)", "Score", "Time offset (s)", "Audio (Hz)", "Message"])
        self.table.horizontalHeaderItem(1).setToolTip(
            "Decoder sync score from ft8_lib. This is not the FT8 SNR in 2500 Hz.")
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._explain_selection)
        box.addWidget(self.table, 3)
        self.explain_label = QLabel("")
        self.explain_label.setWordWrap(True)
        box.addWidget(self.explain_label)
        self.map = Ft8Map()
        box.addWidget(self.map, 1)
        self.layout().addLayout(box)

    def _explain_selection(self):
        items = self.table.selectedItems()
        if not items:
            return
        row = items[0].row()
        msg = self.table.item(row, 4)
        if msg is not None:
            self.explain_label.setText(explain(msg.text()))

    def clear_messages(self):
        self.rows.clear()
        self.stations.clear()
        self._refresh_table()
        self.map.set_stations([], load_default_location())

    # ------------------------------------------------------------- tuning
    def tune_hz(self, hz: float, emit: bool = True, typed: bool = False) -> None:
        hz = int(max(FT8_MIN_HZ, min(FT8_MAX_HZ, round_10hz(hz))))
        self._sideband = "USB"
        self.settings["demod"] = "USB"
        if hz == self._hz:
            self._refresh_freq_ui()
            return
        self._hz = hz
        self._retune_pending = True
        self.assembler.mark_discontinuity()
        self._refresh_freq_ui()
        if self._worker is not None:
            self._worker.set_frequency(hz)
        if emit:
            self.tuned.emit(ft8_address(hz))

    def tune(self, target: RfTarget) -> None:
        self.target = target
        if target.mode != "ft8":
            return
        ok = FT8_MIN_HZ <= int(target.freq_hz) <= FT8_MAX_HZ
        self._in_range = ok
        self.range_label.setVisible(not ok)
        if not ok:
            self.range_label.setText(
                f"{format_mhz(target.freq_hz)} is outside the FT8 range.\nFT8 receive covers 1.8 to 54 MHz.")
            self.stop_stream()
            return
        self.tune_hz(target.freq_hz, emit=False, typed=True)
        if not self._running:
            self.start_stream()

    def set_sideband(self, sb: str, override: bool = False) -> None:
        self._sideband = "USB"
        self.settings["demod"] = "USB"

    def _refresh_freq_ui(self) -> None:
        if not hasattr(self, "usb_button"):
            return
        self.freq_label.setText(f"{format_mhz(self._hz)}  USB  \u00b7  {ft8_address(self._hz)}")
        self.waterfall.set_center(self._hz / 1e6)
        self.title_changed.emit()

    def tab_title(self) -> str:
        return f"FT8 {self._hz / 1e6:.5f}"

    def address(self) -> str:
        return ft8_address(self._hz)

    # ------------------------------------------------------------- worker
    def _pipeline_factory(self):
        snapshot = dict(self.settings)

        def make():
            pipe = LiveFt8Pipeline()
            self._configure(pipe.demod, dict(snapshot, demod="USB"))
            pipe.ft8_sink = self._on_ft8_audio
            return pipe
        return make

    def _on_ft8_audio(self, audio):
        for slot in self.assembler.add(audio):
            if slot["audio"] is None:
                self.results.put({"slot": slot["slot"], "decodes": [], "seconds": 0.0,
                                  "error": "", "skip": slot["skip"]})
            else:
                self.jobs.put((slot["slot"], slot["audio"]))

    def _start_worker(self) -> None:
        self._stop_worker()
        self._generation += 1
        freq = int(self._hz)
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
            kind = "SDR"
        else:
            worker = SimFt8Worker(freq, self._generation, audio_write=self._write_audio)
            worker.pipeline.ft8_sink = self._on_ft8_audio
            kind = "Simulated FT8 (demo, not real signals)"
        worker.block_ready.connect(self._on_block)
        worker.opened.connect(self._on_opened)
        worker.failed.connect(lambda _g, msg: self.status_label.setText(msg))
        self._worker = worker
        self.audio.start()
        self.audio.set_volume(self.volume(), self._muted)
        self._push_settings()
        worker.start()
        self.status_label.setText(f"Starting {kind}...")

    def _on_opened(self, generation: int, desc: str, _gains=None) -> None:
        super()._on_opened(generation, desc, _gains)
        if self._worker is not None and not isinstance(self._worker, RtlSdrWorker):
            self.status_label.setText("Listening: Simulated FT8 (demo, not real signals)")

    def stop(self) -> None:
        self.decoder.stop_flag.set()
        super().stop()

    # ------------------------------------------------------------- results
    def _poll(self):
        now = time.time()
        left = 15.0 - (now % 15.0)
        self.countdown.setText(f"Next slot in {left:.0f} s")
        while True:
            try:
                res = self.results.get_nowait()
            except queue.Empty:
                break
            self._handle_result(res)

    def _handle_result(self, res: dict):
        if res.get("skip"):
            self.ft8_status.setText(f"Skipped a slot: {res['skip']}.")
            return
        if res.get("error"):
            self.ft8_status.setText("FT8 decoder error: " + res["error"])
            return
        slot = res["slot"]
        dec = res["decodes"]
        self.decode_seconds = res["seconds"]
        self.last_slot_count = len(dec)
        self.slot_count.setText(f"Decodes in the last slot: {len(dec)}")
        when = dt.datetime.fromtimestamp(slot * 15.0, dt.timezone.utc)
        for d in dec:
            info = parse_message(d["text"])
            row = dict(d, utc=when, info=info, dial=self._hz)
            self.rows.append(row)
            if info["grid"] and info["sender"] and not info["sender"].startswith("<"):
                lat, lon = grid_center(info["grid"])
                self.stations[info["sender"]] = {
                    "call": info["sender"], "grid": info["grid"], "lat": lat, "lon": lon,
                    "band": format_mhz(self._hz), "heard": when,
                }
            if self.log_enabled:
                self._log(row)
        if dec:
            med = statistics.median(d["dt"] for d in dec)
            self.offset_label.setText(f"Median time offset: {med:+.1f} s")
            if abs(med) > 1.5:
                self.clock_warning.setText(
                    f"The PC clock may be off: decoded signals are {med:+.1f} s from the expected time. "
                    "FT8 needs the clock within about 2.5 s. Turn on automatic clock sync.")
            else:
                self.clock_warning.setText("")
        self.ft8_status.setText(f"Decoded slot in {self.decode_seconds:.1f} s. Receive only.")
        self._refresh_table()
        self._refresh_map()

    def _log(self, row):
        try:
            folder = recordings_dir().parent / "history" / "ft8_logs"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "ft8_decodes.csv"
            new = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["utc", "dial_hz", "score", "dt", "audio_hz", "message"])
                w.writerow([row["utc"].strftime("%Y-%m-%d %H:%M:%S"), row["dial"], f"{row['score']:.0f}",
                            f"{row['dt']:.2f}", f"{row['freq_hz']:.0f}", row["text"]])
        except OSError:
            pass

    def _refresh_table(self):
        rows = [r for r in self.rows if (not self.cq_only.isChecked() or r["info"]["cq"])]
        self.table.setRowCount(len(rows))
        local = self.local_time.isChecked()
        self.table.setHorizontalHeaderLabels(
            ["Time (local)" if local else "Time (UTC)", "Score", "Time offset (s)", "Audio (Hz)", "Message"])
        for i, r in enumerate(rows):
            when = r["utc"].astimezone() if local else r["utc"]
            vals = [when.strftime("%H:%M:%S"), f"{r['score']:.0f}", f"{r['dt']:+.1f}",
                    f"{r['freq_hz']:.0f}", r["text"]]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setToolTip(explain(r["text"]))
                if r["info"]["cq"]:
                    item.setBackground(QColor(40, 80, 50))
                self.table.setItem(i, c, item)
        self.table.scrollToBottom()

    def _refresh_map(self):
        qth = load_default_location()
        items = []
        ordered = sorted(self.stations.values(), key=lambda s: (s["lon"], s["lat"]))
        for i, s in enumerate(ordered):
            heard = s["heard"].strftime("%H:%M:%S UTC")
            dist = ""
            if qth:
                km = distance_km(qth['lat'], qth['lon'], s['lat'], s['lon'])
                dist = f", about {km * 0.621371:.0f} miles ({km:.0f} km) away"
            popup = f"{s['call']}, grid {s['grid']}, {s['band']}, last heard {heard}{dist}"
            flip = i > 0 and abs(ordered[i - 1]["lon"] - s["lon"]) < 12 and abs(ordered[i - 1]["lat"] - s["lat"]) < 8
            items.append(dict(s, popup=popup, flip=flip))
        self.map.set_stations(items, qth)

    def add_test_decodes(self, slot: int, decodes: list[dict]):
        """Used by tests and screenshots: inject decoded messages."""
        self._handle_result({"slot": slot, "decodes": decodes, "seconds": 0.1, "error": ""})


def add_ft8_button(tab: SsbRadioTab) -> None:
    if hasattr(tab, "ft8_button") or not hasattr(tab, "band_layout"):
        return
    b = QPushButton("FT8")
    b.setToolTip("Open FT8 receive on the FT8 dial for this band")
    def go():
        dial = nearest_ft8_dial(tab.current_hz())
        win = tab.window()
        addr = ft8_address(dial)
        if hasattr(win, "navigate_tab") and hasattr(win, "current_tab"):
            win.navigate_tab(win.current_tab(), addr)
    b.clicked.connect(go)
    tab.ft8_button = b
    tab.band_layout.insertWidget(tab.band_layout.count() - 1, b)


_orig_setup = SsbRadioTab._setup_ssb_ui


def _setup_with_ft8(self):
    _orig_setup(self)
    if type(self) is SsbRadioTab:
        add_ft8_button(self)


SsbRadioTab._setup_ssb_ui = _setup_with_ft8

register_module("ft8", Ft8RadioTab)
