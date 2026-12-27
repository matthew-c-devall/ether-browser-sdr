"""Replay a recorded .cu8 file as if it were a live dongle.

FileIqLibrary / FileIqDevice have the same small interface RtlSdrWorker uses for the real
RTL-SDR (and the test fakes), so a tab demodulates and plays a recording exactly like live
IQ. The file loops at the end. Reads are paced to real time. Tuning inside the recorded
span works: the samples are frequency-shifted so the requested center lands where it
would on the real radio.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modules.rtlsdr_source import RtlSdrError, iq_from_u8
from modules.wbfm import FS_IN, OFFSET_HZ

SUPPORTED_RATE = FS_IN
GAIN_STEPS_DB = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7,
                 22.9, 25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4,
                 43.9, 44.5, 48.0, 49.6]


@dataclass
class IqFileInfo:
    path: Path
    center_hz: int | None
    sample_rate_hz: int
    station_hz: int | None
    samples: int
    has_sidecar: bool
    mode: str = "fm"

    @property
    def duration_s(self) -> float:
        return self.samples / self.sample_rate_hz

    @property
    def name(self) -> str:
        return self.path.name

    def start_station_hz(self) -> int | None:
        """The frequency to tune to when the file is opened."""
        if self.station_hz:
            return int(self.station_hz)
        if self.center_hz:
            return int(self.center_hz) + OFFSET_HZ
        return None


def read_info(path: str | os.PathLike) -> IqFileInfo:
    """Inspect a .cu8 file and its .json sidecar. Raises RtlSdrError with a plain message."""
    path = Path(path)
    if not path.is_file():
        raise RtlSdrError(f"IQ file not found: {path.name}")
    size = path.stat().st_size
    if size < 2 * 4096:
        raise RtlSdrError(f"{path.name} is too short to replay ({size} bytes).")
    side = path.with_suffix(".json")
    meta: dict = {}
    if side.is_file():
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RtlSdrError(f"Could not read {side.name}: {exc}") from exc
    rate = int(meta.get("sample_rate_hz", SUPPORTED_RATE))
    if rate != SUPPORTED_RATE:
        raise RtlSdrError(f"{path.name} was recorded at {rate / 1e6:g} Msps; "
                          f"replay supports {SUPPORTED_RATE / 1e6:.2f} Msps files.")
    if str(meta.get("format", "cu8")).lower() != "cu8":
        raise RtlSdrError(f"{path.name}: unsupported IQ format {meta.get('format')!r}.")
    center = meta.get("center_freq_hz")
    station = meta.get("station_freq_hz")
    return IqFileInfo(path=path,
                      center_hz=int(center) if center else None,
                      sample_rate_hz=rate,
                      station_hz=int(station) if station else None,
                      samples=size // 2,
                      has_sidecar=bool(meta),
                      mode=str(meta.get("mode", "fm")))


class FileIqDevice:
    supports_async = False

    def __init__(self, info: IqFileInfo, realtime: bool = True) -> None:
        self.info = info
        self.realtime = realtime
        self._file = open(info.path, "rb")
        self._lock = threading.Lock()
        self._center = info.center_hz
        self._shift_hz = 0.0
        self._phase = 0.0
        self._next = None
        self.freqs: list[int] = []
        self.loops = 0
        self.closed = False

    # -- the interface RtlSdrWorker uses --------------------------------------------
    def set_sample_rate(self, hz) -> None:
        self.rate = hz

    def tuner_name(self) -> str:
        return "IQ file replay"

    def tuner_gains_db(self) -> list[float]:
        return list(GAIN_STEPS_DB)

    def set_gain(self, auto, db):
        return None if auto else db

    def set_center_freq(self, hz) -> None:
        self.freqs.append(int(hz))
        if self.info.center_hz is None:
            self._shift_hz = 0.0
        else:
            self._shift_hz = float(int(hz) - self.info.center_hz)
        self._phase = 0.0

    def reset_buffer(self) -> None:
        self._next = None

    def cancel_async(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True
        try:
            self._file.close()
        except OSError:
            pass

    def _read_bytes(self, nbytes: int) -> bytes:
        out = bytearray()
        while len(out) < nbytes:
            chunk = self._file.read(nbytes - len(out))
            if not chunk:
                self._file.seek(0)
                self.loops += 1
                continue
            out += chunk
        return bytes(out)

    def read_iq(self, n: int) -> np.ndarray:
        raw = self._read_bytes(2 * n)
        iq = iq_from_u8(raw)
        if self._shift_hz:
            step = -2.0 * np.pi * self._shift_hz / FS_IN
            idx = np.arange(len(iq), dtype=np.float64)
            rot = np.exp(1j * (self._phase + step * idx)).astype(np.complex64)
            self._phase = float((self._phase + step * len(iq)) % (2.0 * np.pi))
            iq = (iq * rot).astype(np.complex64)
        if self.realtime:
            now = time.monotonic()
            if self._next is None:
                self._next = now
            self._next += n / FS_IN
            delay = self._next - now
            if delay > 0:
                time.sleep(delay)
            elif delay < -1.0:
                self._next = now
        return iq


class FileIqLibrary:
    """Looks like RtlSdrLibrary with exactly one 'dongle': the file."""

    def __init__(self, path: str | os.PathLike, realtime: bool = True) -> None:
        self.info = read_info(path)
        self.realtime = realtime

    def device_count(self) -> int:
        return 1

    def device_name(self, index: int = 0) -> str:
        return f"IQ replay: {self.info.name}"

    def open(self, index: int = 0) -> FileIqDevice:
        return FileIqDevice(self.info, self.realtime)
