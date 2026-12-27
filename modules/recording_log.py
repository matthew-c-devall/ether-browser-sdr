"""Human-readable settings log written beside every recording (v3.8.4).

One ``<recording stem>_settings.txt`` per recording: a start snapshot of every setting,
a timestamped line for each change while recording, and an end summary. All calls come
from the GUI thread. A logging problem never stops the radio or the recorder.
"""

from __future__ import annotations

import datetime as _dt
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

from version import APP_NAME, __version__

POLL_MS = 250
SNR_EVERY_S = 2.0          # v3.8.6: SNR trace interval
SNR_AFTER_S = 3.0          # v3.8.6: "how did that change do" note


def on_off(value) -> str:
    return "On" if value else "Off"


def hz_or_off(value) -> str:
    return f"{int(round(value))} Hz" if value else "Off"


def gain_text(auto: bool, db: float) -> str:
    return "Auto" if auto else f"{float(db):.1f} dB"


def loop_orientation_text() -> str:
    """Saved loop antenna orientation from map_location.json (never the location itself)."""
    from modules import location as loc
    try:
        if "loop_angle" not in loc._read_config():
            return "not saved"
        loop = loc.load_loop_overlay()
    except Exception:
        return "not saved"
    angle = loop["angle"]
    name = {0.0: "N/S, ", 45.0: "NE/SW, ", 90.0: "E/W, ", 135.0: "NW/SE, "}.get(angle, "")
    return f"{name}{angle:g} deg (map overlay {'on' if loop['enabled'] else 'off'})"


def settings_path(recording_path) -> Path:
    p = Path(recording_path)
    path = p.with_name(f"{p.stem}_settings.txt")
    n = 2
    while path.exists():
        path = p.with_name(f"{p.stem}_settings_{n}.txt")
        n += 1
    return path


class RecordingLog(QObject):
    """settings_fn() -> dict of label -> text. Changes are found by comparing snapshots."""

    def __init__(self, path, settings_fn, snr_fn=None, header=(), outputs=(), parent=None,
                 clock=time.monotonic) -> None:
        super().__init__(parent)
        self.path = Path(path)
        self.settings_fn = settings_fn
        self.snr_fn = snr_fn
        self.clock = clock
        self.error = ""
        self._file = None
        self._t0 = clock()
        self._last: dict = {}
        self.samples: list = []          # (elapsed, stamp, snr_db)
        self._pending: list = []         # (due, label)
        self._next_sample = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self.check)
        try:
            self._file = self.path.open("w", encoding="utf-8")
            self._last = dict(settings_fn())
        except Exception as exc:          # disk trouble or a half-built UI
            self.error = str(exc)
            if self._file is None:
                return
        lines = [f"{APP_NAME} recording settings log",
                 f"Started: {self._now_iso()}",
                 f"App version: {__version__}"]
        lines += [f"{k}: {v}" for k, v in header]
        lines.append(f"SNR at start: {self._snr_text()}")
        lines += ["", "[Settings at start]"]
        lines += [f"{k}: {v}" for k, v in self._last.items()]
        lines += ["", "[Linked files]"]
        lines += [str(Path(o).name) for o in outputs]
        lines += ["", "[Changes]  [clock time | elapsed] setting: old -> new"]
        self._write(lines)
        self._sample()
        self._timer.start()

    @staticmethod
    def _now_iso() -> str:
        return _dt.datetime.now().astimezone().isoformat(timespec="seconds")

    def elapsed(self) -> float:
        return max(0.0, self.clock() - self._t0)

    def _stamp(self) -> str:
        tenths = int(round(self.elapsed() * 10))
        minutes, tenths = divmod(tenths, 600)
        return f"[{_dt.datetime.now():%H:%M:%S} | +{minutes:02d}:{tenths / 10:04.1f}]"

    def _snr_text(self) -> str:
        try:
            value = self.snr_fn() if self.snr_fn else None
        except Exception:
            value = None
        return "n/a" if value is None else f"{float(value):.1f} dB"

    def _snr_value(self):
        try:
            value = self.snr_fn() if self.snr_fn else None
            return None if value is None else float(value)
        except Exception:
            return None

    def _sample(self) -> None:
        if self.elapsed() + 1e-6 < self._next_sample:
            return
        value = self._snr_value()
        if value is None:
            return
        self.samples.append((self.elapsed(), self._stamp(), value))
        self._next_sample = self.elapsed() + SNR_EVERY_S

    def _write(self, lines) -> None:
        if self._file is None:
            return
        try:
            self._file.write("".join(line + "\n" for line in lines))
            self._file.flush()
        except OSError as exc:
            self.error = str(exc)

    def note_change(self, label: str, new) -> None:
        """Log one setting now (used just before something that ends the recording)."""
        old = self._last.get(label, "n/a")
        new = str(new)
        if self._file is None or old == new:
            return
        self._last[label] = new
        self._write([f"{self._stamp()} {label}: {old} -> {new}  (SNR {self._snr_text()})"])
        self._pending = [p for p in self._pending if p[1] != label]
        self._pending.append((self.elapsed() + SNR_AFTER_S, label))

    def check(self) -> None:
        if self._file is None:
            return
        try:
            current = dict(self.settings_fn())
        except Exception:
            return
        for label, value in current.items():
            self.note_change(label, value)
        due = [p for p in self._pending if self.elapsed() >= p[0]]
        for item in due:
            self._pending.remove(item)
            self._write([f"{self._stamp()} SNR {SNR_AFTER_S:g} s after {item[1]} change: {self._snr_text()}"])
        self._sample()

    def stop(self, reason: str = "", problems=()) -> None:
        if self._file is None:
            return
        self._timer.stop()
        self.check()
        total = self.elapsed()
        lines = ["", f"[Signal]  SNR every {SNR_EVERY_S:g} s"]
        lines += [f"{stamp} SNR {value:.1f} dB" for _t, stamp, value in self.samples]
        values = [v for _t, _s, v in self.samples]
        lines += ["", "[End]",
                 f"Stopped: {self._now_iso()}",
                 f"Total duration: {int(total // 60):02d}:{total % 60:04.1f} ({total:.1f} s)",
                 f"Final SNR: {self._snr_text()}",
                 f"Stop reason: {reason or 'stopped'}"]
        if values:
            lines.insert(-1, f"SNR min / max / avg: {min(values):.1f} / {max(values):.1f} / "
                             f"{sum(values) / len(values):.1f} dB ({len(values)} samples)")
        lines += [f"Problem: {p}" for p in problems]
        self._write(lines)
        try:
            self._file.close()
        except OSError:
            pass
        self._file = None
