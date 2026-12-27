"""Audio (WAV) and raw IQ (.cu8) recorders.

Everything that touches the disk happens in a writer thread. The DSP / USB threads only
call write(), which copies a reference into a bounded queue and returns immediately, so a
slow disk can never make the audio stutter. If the disk cannot keep up, chunks are
dropped (and counted) instead of blocking.

Crash safety:
  * WAV: the header is rewritten about once a second, so a crash loses at most about a
    second and the file still opens.
  * IQ: the sidecar JSON is written when recording starts (complete = false) and updated
    while recording, then finalized on stop.
"""

from __future__ import annotations

import atexit
import collections
import datetime as _dt
import json
import os
import shutil
import struct
import threading
import time
from pathlib import Path

import numpy as np

from platform_fixes import installed_data_dir
from version import APP_NAME, __version__

WAV_RATE = 48_000
WAV_CHANNELS = 2
IQ_BYTES_PER_HOUR = 1_920_000 * 2 * 3600          # about 13.8 GB
IQ_WARNING = "IQ recording uses about 14 GB per hour at 1.92 Msps (3.84 MB every second)."
MIN_FREE_START = 1_000_000_000                       # refuse to start an IQ recording below this
MIN_FREE_RUNNING = 300_000_000                       # stop an IQ recording below this
MAX_PENDING_BYTES = 128 * 1024 * 1024                # about 33 s of IQ waiting for the disk
FLUSH_INTERVAL_S = 1.0
SIDECAR_INTERVAL_S = 10.0

ENV_DIR = "RADIO_BROWSER_RECORDINGS"


class RecorderError(RuntimeError):
    pass


def project_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def recordings_dir(create: bool = True) -> Path:
    """<project>/recordings (or the folder named by RADIO_BROWSER_RECORDINGS)."""
    override = os.environ.get(ENV_DIR, "").strip()
    path = Path(override) if override else installed_data_dir(project_dir()) / "recordings"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def freq_token(freq_hz: float) -> str:
    mhz = f"{freq_hz / 1e6:.3f}".rstrip("0").rstrip(".")
    return f"{mhz}MHz"


def make_path(mode: str, freq_hz: float | None = None, ext: str = "wav",
              label: str | None = None, now: _dt.datetime | None = None,
              directory: Path | None = None) -> Path:
    """2026-12-15_1630_fm_98.5MHz.wav (a _2, _3 ... suffix if the name is taken)."""
    now = now or _dt.datetime.now()
    directory = Path(directory) if directory is not None else recordings_dir()
    directory.mkdir(parents=True, exist_ok=True)
    tail = label if label else (freq_token(freq_hz) if freq_hz is not None else "")
    stem = f"{now:%Y-%m-%d_%H%M}_{mode}" + (f"_{tail}" if tail else "")
    path = directory / f"{stem}.{ext}"
    n = 2
    while path.exists() or path.with_suffix(".json").exists() and ext == "cu8":
        path = directory / f"{stem}_{n}.{ext}"
        n += 1
    return path


def fmt_size(n: float) -> str:
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= div:
            return f"{n / div:.1f} {unit}"
    return f"{int(n)} B"


def fmt_elapsed(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else \
        f"{s // 60:02d}:{s % 60:02d}"


_ACTIVE: set = set()
_ACTIVE_LOCK = threading.Lock()


def finalize_all() -> int:
    """Stop every recorder that is still running (app exit). Returns how many."""
    with _ACTIVE_LOCK:
        pending = list(_ACTIVE)
    for rec in pending:
        try:
            rec.stop()
        except Exception:
            pass
    return len(pending)


atexit.register(finalize_all)


class _Writer:
    """Bounded hand-off queue plus a writer thread. Subclasses implement _open/_consume/_close."""

    def __init__(self, path: Path, max_pending: int = MAX_PENDING_BYTES) -> None:
        self.path = Path(path)
        self.max_pending = max_pending
        self._dq: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._pending = 0
        self._closing = False
        self._thread: threading.Thread | None = None
        self._file = None
        self.error = ""
        self.bytes_written = 0       # bytes of payload on disk (not counting WAV header)
        self.dropped_chunks = 0
        self.dropped_bytes = 0
        self.started_at = 0.0
        self.stopped_at = 0.0
        self.active = False

    # -- life cycle ----------------------------------------------------------------
    def start(self):
        self._open()
        self.started_at = time.monotonic()
        self.active = True
        with _ACTIVE_LOCK:
            _ACTIVE.add(self)
        self._thread = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 30.0) -> Path:
        """Drain the queue, finalize the file, close it. Safe to call twice."""
        with self._cv:
            if not self.active and self._thread is None:
                return self.path
            self.active = False
            self._closing = True
            self._cv.notify_all()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)
        self.stopped_at = time.monotonic()
        with _ACTIVE_LOCK:
            _ACTIVE.discard(self)
        return self.path

    @property
    def elapsed(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.stopped_at or time.monotonic()
        return end - self.started_at

    # -- producer side (any thread; never blocks) ---------------------------------------
    def _push(self, item, nbytes: int) -> bool:
        with self._cv:
            if not self.active or self.error:
                return False
            if self._pending + nbytes > self.max_pending:
                self.dropped_chunks += 1
                self.dropped_bytes += nbytes
                return False
            self._dq.append((item, nbytes))
            self._pending += nbytes
            self._cv.notify()
        return True

    # -- writer thread ----------------------------------------------------------------------
    def _run(self) -> None:
        last_flush = time.monotonic()
        try:
            while True:
                with self._cv:
                    while not self._dq and not self._closing:
                        self._cv.wait(0.25)
                        if time.monotonic() - last_flush >= FLUSH_INTERVAL_S:
                            break
                    item = self._dq.popleft() if self._dq else None
                    if item is not None:
                        self._pending -= item[1]
                    closing = self._closing and not self._dq and item is None
                if item is not None:
                    self._consume(item[0])
                now = time.monotonic()
                if now - last_flush >= FLUSH_INTERVAL_S:
                    last_flush = now
                    self._periodic()
                if closing:
                    break
        except Exception as exc:  # disk full, file removed, ...
            self.error = str(exc) or type(exc).__name__
            self.active = False
        finally:
            try:
                self._close()
            except Exception as exc:
                self.error = self.error or str(exc)
            self.active = False
            with _ACTIVE_LOCK:
                _ACTIVE.discard(self)

    def _open(self) -> None: ...
    def _consume(self, item) -> None: ...
    def _periodic(self) -> None: ...
    def _close(self) -> None: ...


class WavRecorder(_Writer):
    """48 kHz, 16-bit, stereo PCM WAV, written incrementally."""

    HEADER_BYTES = 44

    def __init__(self, path: Path, rate: int = WAV_RATE, channels: int = WAV_CHANNELS) -> None:
        super().__init__(path)
        self.rate = rate
        self.channels = channels
        self._samples = 0           # frames accepted by the producer side
        self.frames_written = 0

    @property
    def seconds(self) -> float:
        """Audio duration accepted so far (what the elapsed display shows)."""
        return self._samples / self.rate

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "wb")
        self._write_header()
        self._file.seek(self.HEADER_BYTES)

    def _write_header(self) -> None:
        data = self.frames_written * self.channels * 2
        block = self.channels * 2
        hdr = (b"RIFF" + struct.pack("<I", 36 + data) + b"WAVEfmt " +
               struct.pack("<IHHIIHH", 16, 1, self.channels, self.rate,
                           self.rate * block, block, 16) +
               b"data" + struct.pack("<I", data))
        pos = self._file.tell()
        self._file.seek(0)
        self._file.write(hdr)
        self._file.seek(pos)
        self._file.flush()

    def write(self, audio: np.ndarray) -> bool:
        """audio: float32 (n, 2) in about -1..1. Returns immediately."""
        n = len(audio)
        if n == 0:
            return False
        if self._push(audio, n * self.channels * 2):
            self._samples += n
            return True
        return False

    def _consume(self, audio) -> None:
        a = np.asarray(audio, dtype=np.float32)
        if a.ndim == 1:
            a = a[:, None]
        if a.shape[1] != self.channels:
            a = np.repeat(a[:, :1], self.channels, axis=1) if a.shape[1] == 1 else a[:, :self.channels]
        pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2")
        self._file.write(pcm.tobytes())
        self.frames_written += len(pcm)
        self.bytes_written = self.frames_written * self.channels * 2

    def _periodic(self) -> None:
        self._write_header()

    def _close(self) -> None:
        if self._file is not None:
            self._write_header()
            self._file.close()
            self._file = None


class IqRecorder(_Writer):
    """Raw unsigned 8-bit interleaved I/Q (.cu8, what the RTL-SDR delivers) plus a JSON sidecar."""

    def __init__(self, path: Path, info: dict) -> None:
        super().__init__(path)
        self.info = dict(info)
        self.sidecar_path = Path(path).with_suffix(".json")
        self._start_wall = _dt.datetime.now().astimezone()
        self._last_sidecar = 0.0
        self.disk_full = False

    def _open(self) -> None:
        free = shutil.disk_usage(self.path.parent if self.path.parent.exists()
                                 else project_dir()).free
        if free < MIN_FREE_START:
            raise RecorderError(f"Not enough free disk space for IQ recording "
                                f"({fmt_size(free)} free, 1 GB needed).")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "wb")
        self._write_sidecar(complete=False)

    def sidecar(self, complete: bool) -> dict:
        rate = int(self.info.get("sample_rate_hz", 1_920_000))
        nbytes = self.bytes_written
        data = {
            "format": "cu8",
            "description": "Interleaved unsigned 8-bit I/Q (RTL-SDR native). sample = (byte - 127.5) / 127.5",
            "file": self.path.name,
            "complete": bool(complete),
            "app_name": APP_NAME,
            "app_version": __version__,
            "start_time": self._start_wall.isoformat(timespec="seconds"),
            "end_time": (_dt.datetime.now().astimezone().isoformat(timespec="seconds")
                         if complete else None),
            "bytes": nbytes,
            "samples": nbytes // 2,
            "duration_s": round(nbytes / 2 / rate, 3),
            "dropped_chunks": self.dropped_chunks,
            "dropped_bytes": self.dropped_bytes,
        }
        data.update(self.info)
        data["complete"] = bool(complete)
        if self.error:
            data["error"] = self.error
        return data

    def _write_sidecar(self, complete: bool) -> None:
        tmp = self.sidecar_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.sidecar(complete), indent=2), encoding="utf-8")
        os.replace(tmp, self.sidecar_path)

    def note_gain_change(self, auto: bool, gain_db: float) -> None:
        """The user moved the gain while recording: keep the sidecar honest."""
        changes = list(self.info.get("gain_changes", []))
        changes.append({"at_s": round(self.elapsed, 2), "gain_auto": bool(auto),
                        "gain_db": float(gain_db)})
        self.info["gain_changes"] = changes

    def write(self, chunk) -> bool:
        """chunk: bytes (u8 interleaved) or complex64 samples. Returns immediately."""
        n = len(chunk) * (2 if isinstance(chunk, np.ndarray) else 1)
        return self._push(chunk, n)

    @staticmethod
    def to_u8(chunk) -> bytes:
        if isinstance(chunk, np.ndarray):
            out = np.empty(2 * len(chunk), dtype=np.float32)
            out[0::2] = chunk.real
            out[1::2] = chunk.imag
            return np.clip(np.round(out * 127.5 + 127.5), 0, 255).astype(np.uint8).tobytes()
        return bytes(chunk)

    def _consume(self, chunk) -> None:
        raw = self.to_u8(chunk)
        self._file.write(raw)
        self.bytes_written += len(raw)

    def _periodic(self) -> None:
        self._file.flush()
        now = time.monotonic()
        if now - self._last_sidecar >= SIDECAR_INTERVAL_S:
            self._last_sidecar = now
            self._write_sidecar(complete=False)
            free = shutil.disk_usage(self.path.parent).free
            if free < MIN_FREE_RUNNING:
                self.disk_full = True
                raise RecorderError(f"Disk almost full ({fmt_size(free)} left): IQ recording stopped.")

    def _close(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._write_sidecar(complete=not self.error)
