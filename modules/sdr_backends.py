r"""Direct ctypes backends for non-RTL SDRs (v3.8.8, Part B).

Every backend here is marked **experimental**. SDRplay has been tried with a real RSP1A
and Airspy with a real R2 and a real HF+ Discovery, all on Windows; HackRF is untested on
real hardware.
Each implements the same Library / Device contract that RtlSdrWorker, MonitorWorker,
Scanner, and IqRecorder already expect from modules.rtlsdr_source:

* lib.device_count(), lib.device_name(index), lib.open(index)
* device.set_sample_rate(hz), device.sample_rate()
* device.set_center_freq(hz), device.center_freq()
* device.tuner_name(), device.tuner_gains_db(), device.set_gain(auto, gain_db)
* device.read_iq(num_samples), device.read_async(callback, buf_num, buf_len),
  device.cancel_async(), device.reset_buffer(), device.close()
* Capability flags: supports_async, supports_bias_tee, supports_ppm,
  supports_auto_gain, bias_tee_note, ppm_note, experimental
* Optional: usable_hz (captured bandwidth, when it is less than the output rate suggests),
  fm_offset_hz (how far below an FM station to tune), gain_settle_s and gain_note_at(hz)
  (why manual gain does nothing there, or "")

Every backend delivers np.complex64 chunks normalized to about -1..1 at the
requested output sample rate (1.92 Msps for Ether Browser FM/AM pipelines),
resampling internally when the hardware native sample rate differs (SDRplay
uses the API's own decimation instead).

Nothing here imports Qt.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np

from modules.rtlsdr_source import (
    PROJECT_ROOT,
    RtlSdrError,
    RtlSdrNotFound,
    installed_app_dirs,
    user_driver_dir,
)
from modules.wbfm import FS_IN

# ---------------------------------------------------------------------------
# Sample format conversions -> complex64 in about -1..1
# ---------------------------------------------------------------------------


def iq_from_f32(raw) -> np.ndarray:
    """Interleaved float32 I/Q (Airspy R2/Mini FLOAT32_IQ, Airspy HF+) -> complex64."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = np.frombuffer(raw, dtype=np.float32)
    else:
        data = np.asarray(raw, dtype=np.float32).ravel()
    n = (len(data) // 2) * 2
    if n == 0:
        return np.empty(0, dtype=np.complex64)
    out = np.empty(n // 2, dtype=np.complex64)
    out.view(np.float32)[:] = data[:n]
    return out


def iq_from_i16_interleaved(raw) -> np.ndarray:
    """Interleaved signed int16 I/Q -> complex64 in -1..1."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = np.frombuffer(raw, dtype=np.int16)
    else:
        data = np.asarray(raw, dtype=np.int16).ravel()
    n = (len(data) // 2) * 2
    if n == 0:
        return np.empty(0, dtype=np.complex64)
    out = np.empty(n // 2, dtype=np.complex64)
    flat = out.view(np.float32)
    np.multiply(data[:n], np.float32(1.0 / 32768.0), out=flat, casting="unsafe")
    return out


def iq_from_s8(raw) -> np.ndarray:
    """Interleaved signed int8 I/Q (HackRF One, -128..127) -> complex64 in -1..1."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = np.frombuffer(raw, dtype=np.int8)
    else:
        data = np.asarray(raw, dtype=np.int8).ravel()
    n = (len(data) // 2) * 2
    if n == 0:
        return np.empty(0, dtype=np.complex64)
    out = np.empty(n // 2, dtype=np.complex64)
    flat = out.view(np.float32)
    np.multiply(data[:n], np.float32(1.0 / 128.0), out=flat, casting="unsafe")
    return out


def iq_from_i16_split(xi, xq) -> np.ndarray:
    """Separate signed int16 I and Q buffers (SDRplay API v3) -> complex64 in -1..1."""
    i_arr = np.asarray(xi, dtype=np.int16).ravel()
    q_arr = np.asarray(xq, dtype=np.int16).ravel()
    n = min(len(i_arr), len(q_arr))
    if n == 0:
        return np.empty(0, dtype=np.complex64)
    out = np.empty(n, dtype=np.complex64)
    scale = np.float32(1.0 / 32768.0)
    out.real = i_arr[:n].astype(np.float32) * scale
    out.imag = q_arr[:n].astype(np.float32) * scale
    return out


# ---------------------------------------------------------------------------
# Streaming resampler (native hardware rate -> FS_IN = 1.92 Msps)
# ---------------------------------------------------------------------------


class StreamingResampler:
    """Phase-continuous complex64 resampler from hardware rate to DSP rate.

    Pass-through when fs_in == fs_out. Otherwise a rational (up L, down M) polyphase FIR:
    flat to 0.44 of the lower rate, about 70 dB down from 0.56 of it. Input is taken in
    frames of M samples, each giving L output samples; the remainder waits for the next call.
    """

    STOPBAND_DB = 70.0
    TRANSITION = 0.115              # width of the filter's skirt, as a share of the lower rate

    def __init__(self, fs_in: float, fs_out: float = FS_IN) -> None:
        self.fs_in = float(fs_in)
        self.fs_out = float(fs_out)
        self.passthrough = int(round(self.fs_in)) == int(round(self.fs_out))
        self._buf: np.ndarray | None = None         # filter history + samples not used yet
        if self.passthrough:
            return
        ratio = Fraction(int(round(self.fs_out)), int(round(self.fs_in))).limit_denominator(4096)
        self._up, self._down = ratio.numerator, ratio.denominator
        low = min(self.fs_in, self.fs_out) / self.fs_in         # lower rate, in cycles/sample
        taps = int(np.ceil((self.STOPBAND_DB - 8.0)
                           / (2.285 * 2.0 * np.pi * self.TRANSITION * low)))
        self._history = taps
        # Column m holds the filter for output m of a frame, taken at input time m * M / L.
        t = (np.arange(taps + self._down)[:, None] - taps / 2.0
             - np.arange(self._up)[None, :] * self._down / self._up)
        beta = 0.1102 * (self.STOPBAND_DB - 8.7)
        window = np.i0(beta * np.sqrt(np.clip(1.0 - (2.0 * t / taps) ** 2, 0.0, None)))
        h = np.where(np.abs(t) <= taps / 2.0, np.sinc(low * t) * window, 0.0)
        self._h = (h / h.sum(axis=0)).astype(np.float32)

    def reset(self) -> None:
        self._buf = None

    def process(self, iq: np.ndarray) -> np.ndarray:
        x = np.asarray(iq, dtype=np.complex64)
        if len(x) == 0 or self.passthrough:
            return x
        if self._buf is None:       # start as if the first sample had always been there
            self._buf = np.full(self._history, x[0], dtype=np.complex64)
        buf = np.concatenate((self._buf, x))
        frames = (len(buf) - self._history) // self._down
        if frames <= 0:
            self._buf = buf
            return np.empty(0, dtype=np.complex64)
        self._buf = buf[frames * self._down:].copy()
        width = self._history + self._down
        out = np.empty((frames, self._up), dtype=np.complex64)
        for part, dest in ((buf.real, out.real), (buf.imag, out.imag)):
            rows = np.lib.stride_tricks.sliding_window_view(part, width)[::self._down][:frames]
            dest[:] = np.ascontiguousarray(rows) @ self._h
        return out.ravel()


# ---------------------------------------------------------------------------
# Generic multi-candidate DLL search and fallback loader
# ---------------------------------------------------------------------------


def backend_candidate_paths(
    backend_id: str,
    names: list[str],
    env_var: str,
    extra_dirs: list[Path] | None = None,
    saved_path: str | Path | None = None,
    root: Path | None = None,
    path_env: str | None = None,
    platform: str | None = None,
    environ: dict[str, str] | None = None,
) -> list[Path]:
    """Candidate DLL/SO paths in priority order for a non-RTL backend."""
    root = PROJECT_ROOT if root is None else Path(root)
    environ = os.environ if environ is None else environ
    path_env = environ.get("PATH", "") if path_env is None else path_env
    out: list[Path] = []
    override = environ.get(env_var)
    if override:
        out.append(Path(override))
    if saved_path:
        out.append(Path(saved_path))
    folders: list[Path] = [
        root / "drivers" / backend_id,
        root / "drivers" / backend_id / "x64",
        root / "drivers",
        root / "drivers" / "x64",
        root,
    ]
    if root == PROJECT_ROOT:
        for extra in installed_app_dirs():
            folders += [
                extra / "drivers" / backend_id,
                extra / "drivers",
                extra,
            ]
        user_dir = user_driver_dir(environ, platform)
        if user_dir is not None:
            folders += [
                user_dir / backend_id,
                user_dir / backend_id / "x64",
                user_dir,
                user_dir / "x64",
            ]
    if extra_dirs:
        folders.extend(extra_dirs)
    folders += [Path(p) for p in path_env.split(os.pathsep) if p.strip()]
    for folder in folders:
        for name in names:
            out.append(folder / name)
    return out


def existing_backend_paths(
    candidates: list[Path],
    unix_lib_name: str | None = None,
    platform: str | None = None,
) -> list[Path]:
    platform = sys.platform if platform is None else platform
    out: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        if not path.is_file():
            continue
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    if not platform.startswith("win") and unix_lib_name:
        found = ctypes.util.find_library(unix_lib_name)
        if found:
            p = Path(found)
            if str(p) not in seen:
                seen.add(str(p))
                out.append(p)
    return out


def load_first_working_library(
    cls,
    candidates: list[Path],
    display_name: str,
    dll_label: str,
    loader: Callable[[str], object] | None = None,
    not_found_hint: str = "",
):
    """Try each existing candidate library in order; skip broken ones and report what loaded."""
    if not candidates:
        raise RtlSdrNotFound(
            f"{dll_label} not found for {display_name}. {not_found_hint}".strip())
    skipped: list[tuple[Path, str]] = []
    last_exc: Exception | None = None
    for cand in candidates:
        if sys.platform.startswith("win") and hasattr(os, "add_dll_directory") \
                and cand.parent.is_dir():
            cls._dll_dir_handle = os.add_dll_directory(str(cand.parent))
        try:
            cdll = (loader or ctypes.CDLL)(str(cand))
            return cls(cdll, cand, skipped_paths=skipped)
        except OSError as exc:
            msg = (f"Couldn't load {cand.name} ({exc}). Make sure it's the 64-bit (x64) build "
                   "and its companion DLLs (such as libusb-1.0.dll) are in the same folder.")
            skipped.append((cand, msg))
            last_exc = RtlSdrError(msg)
        except RtlSdrError as exc:
            skipped.append((cand, str(exc)))
            last_exc = exc
    if len(skipped) == 1 and last_exc is not None:
        raise last_exc
    summary = "; ".join(f"{p} ({msg})" for p, msg in skipped)
    raise RtlSdrError(
        f"Found {len(skipped)} copies of {dll_label}, but none could be loaded: {summary}")


def _check_freq_ranges(freq_hz: int, ranges: list[tuple[int, int]], label: str, hint: str = "") -> None:
    hz = int(freq_hz)
    for lo, hi in ranges:
        if lo <= hz <= hi:
            return
    spans = ", ".join(f"{lo / 1e6:g}-{hi / 1e6:g} MHz" for lo, hi in ranges)
    msg = f"{label} cannot tune to {hz / 1e6:.3f} MHz (hardware range: {spans})."
    if hint:
        msg += f" {hint}"
    raise RtlSdrError(msg)


# ---------------------------------------------------------------------------
# 1. Airspy R2 / Mini (airspy.dll / libairspy)
# ---------------------------------------------------------------------------

AIRSPY_ENV_DLL = "ETHER_BROWSER_AIRSPY_DLL"
AIRSPY_SAMPLE_FLOAT32_IQ = 0
AIRSPY_SAMPLE_INT16_IQ = 2
AIRSPY_FREQ_RANGES = [(24_000_000, 1_750_000_000)]
AIRSPY_MAX_LEVEL = 21               # libairspy's linearity gain steps: 0-21, about 4 dB apart
AIRSPY_AUTO_LEVEL = 12              # where automatic gain starts
AIRSPY_AUTO_MAX_LEVEL = 18          # more gain than this adds overload risk but hardly any SNR
AIRSPY_GAIN_STEP = 2.3              # spreads the steps over the UI's 0-49.6 gain scale
# libairspy's I/Q reaches only about 0.36 when an R2 starts to overload (measured on strong and
# weak FM stations). Scaled so that this is full scale, as the overload meter expects.
AIRSPY_IQ_SCALE = 1.0 / 0.36


class AirspyTransfer(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_void_p),
        ("ctx", ctypes.c_void_p),
        ("samples", ctypes.c_void_p),
        ("sample_count", ctypes.c_int),
        ("dropped_samples", ctypes.c_uint64),
        ("sample_type", ctypes.c_int),
    ]


AIRSPY_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(AirspyTransfer))

_AIRSPY_SIGNATURES = {
    "airspy_open": ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
    "airspy_close": ([ctypes.c_void_p], ctypes.c_int),
    "airspy_get_samplerates": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32], ctypes.c_int),
    "airspy_set_samplerate": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "airspy_set_sample_type": ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    "airspy_set_freq": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "airspy_start_rx": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
    "airspy_stop_rx": ([ctypes.c_void_p], ctypes.c_int),
    "airspy_is_streaming": ([ctypes.c_void_p], ctypes.c_int),
}

_AIRSPY_OPTIONAL = {
    "airspy_list_devices": ([ctypes.POINTER(ctypes.c_uint64), ctypes.c_int], ctypes.c_int),
    "airspy_open_sn": ([ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64], ctypes.c_int),
    "airspy_set_linearity_gain": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
    "airspy_set_sensitivity_gain": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
    "airspy_set_rf_bias": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
    "airspy_board_id_read": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)], ctypes.c_int),
    "airspy_board_id_name": ([ctypes.c_int], ctypes.c_char_p),
}


def airspy_library_names(platform: str | None = None) -> list[str]:
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        return ["airspy.dll", "libairspy.dll"]
    if platform == "darwin":
        return ["libairspy.dylib", "libairspy.0.dylib"]
    return ["libairspy.so.0", "libairspy.so"]


def airspy_candidate_paths(saved_path: str | Path | None = None, **kw) -> list[Path]:
    return backend_candidate_paths(
        "airspy", airspy_library_names(kw.get("platform")),
        AIRSPY_ENV_DLL, saved_path=saved_path, **kw)


class AirspyLibrary:
    """Direct ctypes wrapper for libairspy (Airspy R2 / Mini)."""

    backend_id = "airspy"
    experimental = True
    # Serial numbers this process has open. libairspy can't list a radio that is in use, so
    # without this the Airspy would look unplugged while it is playing.
    _in_use: set[int] = set()

    def __init__(self, cdll, path: Path | None = None,
                 skipped_paths: list[tuple[Path, str]] | None = None) -> None:
        self.lib = cdll
        self.path = path
        self.skipped_paths = list(skipped_paths or [])
        missing = []
        for name, (argtypes, restype) in _AIRSPY_SIGNATURES.items():
            fn = getattr(cdll, name, None)
            if fn is None:
                missing.append(name)
                continue
            fn.argtypes = argtypes
            fn.restype = restype
        if missing:
            where = path.name if path else "airspy.dll"
            raise RtlSdrError(f"{where} is missing {', '.join(missing)}. Use the official v1.0.10 release.")
        for name, (argtypes, restype) in _AIRSPY_OPTIONAL.items():
            fn = getattr(cdll, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = restype
        self.has_list = getattr(cdll, "airspy_list_devices", None) is not None
        self.has_open_sn = getattr(cdll, "airspy_open_sn", None) is not None
        self.has_bias_tee = getattr(cdll, "airspy_set_rf_bias", None) is not None
        self.has_linearity = getattr(cdll, "airspy_set_linearity_gain", None) is not None

    @classmethod
    def load(cls, path: str | os.PathLike | None = None,
             loader: Callable[[str], object] | None = None,
             saved_path: str | Path | None = None,
             candidates_finder: Callable[[], list[Path]] | None = None) -> "AirspyLibrary":
        if path is not None:
            candidates = [Path(path)]
        elif candidates_finder is not None:
            candidates = list(candidates_finder())
        else:
            candidates = existing_backend_paths(
                airspy_candidate_paths(saved_path=saved_path), unix_lib_name="airspy")
        return load_first_working_library(
            cls, candidates, "Airspy R2/Mini", "airspy.dll", loader=loader,
            not_found_hint="Open SDR Setup to download the official Airspy v1.0.10 driver.")

    def serials(self) -> list[int]:
        if not self.has_list:
            return []
        buf = (ctypes.c_uint64 * 16)()
        count = int(self.lib.airspy_list_devices(buf, 16))
        listed = [int(buf[i]) for i in range(max(0, min(count, 16)))]
        return listed + [sn for sn in sorted(self._in_use) if sn not in listed]

    def device_count(self) -> int:
        if self.has_list:
            return len(self.serials())
        handle = ctypes.c_void_p()
        if int(self.lib.airspy_open(ctypes.byref(handle))) == 0 and handle.value:
            self.lib.airspy_close(handle)
            return 1
        return 0

    def device_name(self, index: int = 0) -> str:
        sns = self.serials()
        if 0 <= index < len(sns):
            return f"Airspy R2/Mini (SN {sns[index]:016X})"
        return "Airspy R2/Mini"

    def open(self, index: int = 0) -> "AirspyDevice":
        handle = ctypes.c_void_p()
        sns = self.serials()
        serial = sns[index] if 0 <= index < len(sns) else None
        if serial is not None and serial in self._in_use:
            raise RtlSdrError("The Airspy R2/Mini is already in use by Ether Browser.")
        if self.has_open_sn and serial is not None:
            ret = int(self.lib.airspy_open_sn(ctypes.byref(handle), serial))
        else:
            ret = int(self.lib.airspy_open(ctypes.byref(handle)))
        if ret != 0 or not handle.value:
            raise RtlSdrError(
                f"Couldn't open Airspy R2/Mini (error {ret}). Close other SDR apps "
                "(SDR#, SDR++) and check the USB driver.")
        device = AirspyDevice(self, handle, index, serial)
        if serial is not None:
            self._in_use.add(serial)
        return device


class AirspyDevice:
    experimental = True
    supports_async = True
    supports_ppm = False
    supports_auto_gain = True
    ppm_note = "Hardware ppm correction is not supported on Airspy R2/Mini."

    SERVICE_INTERVAL_S = 0.05
    AUTO_INTERVAL_S = 0.2           # time for a gain step to show up in the samples
    AUTO_LESS_ABOVE = 0.92          # peak sample: close to overload, one step down
    AUTO_MORE_BELOW = 0.45          # a step is at most x1.85, so this can't overshoot

    def __init__(self, library: AirspyLibrary, handle: ctypes.c_void_p, index: int,
                 serial: int | None = None) -> None:
        self._library = library
        self._lib = library.lib
        self._dev = handle
        self.index = index
        self._freq_hz = 100_000_000
        self._out_rate = FS_IN
        self._native_rate = 2_500_000
        self._resampler = StreamingResampler(self._native_rate, self._out_rate)
        self._bias_on = False
        self._stop_evt = threading.Event()
        self._streaming = False
        self._serial = serial
        self._lock = threading.RLock()      # gain is set from the DSP and the reader thread
        self._flush = False
        self._auto = True
        self._gain_level = AIRSPY_AUTO_LEVEL
        self._peak = 0.0                    # largest sample since the last automatic step
        self._last_auto = 0.0
        self._sample_type = AIRSPY_SAMPLE_FLOAT32_IQ
        self._lib.airspy_set_sample_type(self._dev, self._sample_type)

    @property
    def supports_bias_tee(self) -> bool:
        return bool(self._library.has_bias_tee)

    @property
    def bias_tee_note(self) -> str:
        if self.supports_bias_tee:
            return "4.5 V RF bias-tee on Airspy R2/Mini."
        return "This airspy.dll has no bias-tee support."

    def _check(self, ret: int, what: str) -> None:
        if ret != 0:
            raise RtlSdrError(f"Airspy {what} failed (error {ret}).")

    def available_sample_rates(self) -> list[int]:
        count = ctypes.c_uint32(0)
        if int(self._lib.airspy_get_samplerates(self._dev, ctypes.byref(count), 0)) != 0 or count.value == 0:
            return [2_500_000]
        arr = (ctypes.c_uint32 * count.value)()
        if int(self._lib.airspy_get_samplerates(self._dev, arr, count.value)) != 0:
            return [2_500_000]
        return sorted(int(r) for r in arr if r > 0)

    def set_sample_rate(self, hz: int) -> None:
        self._out_rate = int(hz)
        rates = self.available_sample_rates()
        above = [r for r in rates if r >= self._out_rate]
        chosen = above[0] if above else rates[-1]
        self._check(int(self._lib.airspy_set_samplerate(self._dev, chosen)), "set sample rate")
        self._native_rate = chosen
        self._resampler = StreamingResampler(self._native_rate, self._out_rate)

    def sample_rate(self) -> int:
        return self._out_rate

    def set_center_freq(self, hz: int) -> None:
        _check_freq_ranges(
            int(hz), AIRSPY_FREQ_RANGES, "Airspy R2/Mini",
            "AM broadcast (530-1700 kHz) needs an HF-capable SDR (such as Airspy HF+ or SDRplay) "
            "or an upconverter like SpyVerter.")
        self._check(int(self._lib.airspy_set_freq(self._dev, int(hz))), "tune")
        self._freq_hz = int(hz)
        self._flush = True

    def center_freq(self) -> int:
        return self._freq_hz

    def set_bias_tee(self, on: bool) -> None:
        if not self.supports_bias_tee:
            raise RtlSdrError("This airspy.dll has no bias-tee support.")
        self._check(int(self._lib.airspy_set_rf_bias(self._dev, 1 if on else 0)), "bias tee")
        self._bias_on = bool(on)

    def tuner_name(self) -> str:
        name = "R820T2"
        fn_read = getattr(self._lib, "airspy_board_id_read", None)
        fn_name = getattr(self._lib, "airspy_board_id_name", None)
        if fn_read is not None and fn_name is not None:
            bid = ctypes.c_uint8(0)
            if int(fn_read(self._dev, ctypes.byref(bid))) == 0:
                raw = fn_name(int(bid.value))
                if raw:
                    name = raw.decode("utf-8", "replace")
        return f"{name}, native {self._native_rate / 1e6:.2f} Msps (experimental)"

    def tuner_gains_db(self) -> list[float]:
        return [round(i * AIRSPY_GAIN_STEP, 1) for i in range(AIRSPY_MAX_LEVEL + 1)]

    def _set_level(self, level: int) -> None:
        if self._library.has_linearity:
            self._check(int(self._lib.airspy_set_linearity_gain(self._dev, level)), "set gain")
        self._gain_level = level
        self._peak = 0.0
        self._last_auto = time.monotonic()

    def set_gain(self, auto: bool, gain_db: float = 28.0) -> float | None:
        with self._lock:
            self._auto = bool(auto)
            level = AIRSPY_AUTO_LEVEL if auto else max(
                0, min(AIRSPY_MAX_LEVEL, int(round(float(gain_db) / AIRSPY_GAIN_STEP))))
            self._set_level(level)
            return None if auto else round(level * AIRSPY_GAIN_STEP, 1)

    def _service_gain(self) -> None:
        """Automatic gain: as much as fits without overload. Never raises."""
        with self._lock:
            if not self._auto or time.monotonic() - self._last_auto < self.AUTO_INTERVAL_S:
                return
            peak, self._peak = self._peak, 0.0
            level = self._gain_level
            if peak > self.AUTO_LESS_ABOVE:
                level -= 1
            elif 0.0 < peak < self.AUTO_MORE_BELOW:
                level += 1
            level = max(0, min(AIRSPY_AUTO_MAX_LEVEL, level))
            try:
                if level != self._gain_level:
                    self._set_level(level)
                self._last_auto = time.monotonic()
            except RtlSdrError:
                pass                # tried again at the next interval

    def reset_buffer(self) -> None:
        self._flush = True          # the callback resets the resampler, which it alone uses

    def _convert_transfer(self, transfer: AirspyTransfer) -> np.ndarray:
        n = int(transfer.sample_count)
        if n <= 0 or not transfer.samples:
            return np.empty(0, dtype=np.complex64)
        if transfer.sample_type == AIRSPY_SAMPLE_INT16_IQ:
            iq = iq_from_i16_interleaved(ctypes.string_at(transfer.samples, n * 4))
        else:
            iq = iq_from_f32(ctypes.string_at(transfer.samples, n * 8))
        flat = iq.view(np.float32)
        flat *= np.float32(AIRSPY_IQ_SCALE)
        self._peak = max(self._peak, float(flat.max()), -float(flat.min()))
        return self._resampler.process(iq)

    def _stream(self, callback: Callable[[np.ndarray], None], service: bool) -> None:
        """Stream until cancel_async(), one callback per transfer (26 ms at 2.5 Msps)."""
        self._stop_evt.clear()
        self._flush = True

        def _cb(transfer_ptr):
            if self._stop_evt.is_set():
                return 1
            try:
                if self._flush:
                    self._flush = False
                    self._resampler.reset()
                iq = self._convert_transfer(transfer_ptr.contents)
                if len(iq):
                    callback(iq)
            except Exception:           # never let an exception cross into C
                pass
            return 0

        self._cb_ref = AIRSPY_CB(_cb)
        ret = int(self._lib.airspy_start_rx(self._dev, self._cb_ref, None))
        if ret != 0:
            raise RtlSdrError(f"Airspy failed to start streaming (error {ret}).")
        self._streaming = True
        try:
            while not self._stop_evt.wait(self.SERVICE_INTERVAL_S):
                if int(self._lib.airspy_is_streaming(self._dev)) <= 0:
                    if self._stop_evt.is_set():
                        break
                    raise RtlSdrError("Airspy stopped streaming (device disconnected or USB error).")
                if service:
                    self._service_gain()
        finally:
            try:
                self._lib.airspy_stop_rx(self._dev)
            except Exception:
                pass
            self._streaming = False

    def read_async(self, callback: Callable[[np.ndarray], None], buf_num: int = 4,
                   buf_len: int = 262_144) -> None:
        """Stream until cancel_async(). libairspy fixes the block size; buf_* are not used."""
        self._stream(callback, service=True)

    def cancel_async(self) -> None:
        # Only a request: airspy_stop_rx() waits for libairspy's threads, so calling it from
        # their callback (read_iq) or from two threads at once is not safe. _stream() does it.
        self._stop_evt.set()

    def read_iq(self, num_samples: int) -> np.ndarray:
        """One-off read. Gain stays put, so the hops of a scan can be compared."""
        chunks: list[np.ndarray] = []
        got = 0

        def _collect(iq: np.ndarray) -> None:
            nonlocal got
            chunks.append(iq)
            got += len(iq)
            if got >= num_samples:
                self.cancel_async()

        self._stream(_collect, service=False)
        if not chunks:
            return np.empty(0, dtype=np.complex64)
        return np.concatenate(chunks)[:num_samples]

    def close(self) -> None:
        self.cancel_async()
        deadline = time.monotonic() + 2.0
        while self._streaming and time.monotonic() < deadline:
            time.sleep(0.01)            # let _stream() stop the radio first
        if self._dev is not None and self._dev.value:
            if self._bias_on:
                try:
                    self._lib.airspy_set_rf_bias(self._dev, 0)
                except Exception:
                    pass
                self._bias_on = False
            self._lib.airspy_close(self._dev)
            self._dev = ctypes.c_void_p()
            self._library._in_use.discard(self._serial)


# ---------------------------------------------------------------------------
# 2. Airspy HF+ Dual Port / Discovery (airspyhf.dll / libairspyhf)
# ---------------------------------------------------------------------------

AIRSPYHF_ENV_DLL = "ETHER_BROWSER_AIRSPYHF_DLL"
AIRSPYHF_FREQ_RANGES = [(9_000, 31_000_000), (60_000_000, 260_000_000)]
AIRSPYHF_VHF_HZ = 60_000_000        # from here up the attenuator and HF AGC are not in use
AIRSPYHF_USABLE = 0.82              # flat share of the native rate (measured on a Discovery)
AIRSPYHF_USABLE_HZ = 748_000        # ... at 912 ksps, the rate used when the radio offers it
# FM tuning offset. The usual 250 kHz would put the upper part of a strong station beyond the
# edge (7-9 dB worse stereo quality on one); the HF+ has no DC spike to keep away from.
AIRSPYHF_FM_OFFSET_HZ = 150_000
# Samples per block at the output rate (34 ms). libairspyhf delivers 4.5 ms at a time, too
# little for the stereo quality measurement (so FM stayed mono) and for the AM zoom.
AIRSPYHF_BLOCK = 65_536
AIRSPYHF_STALL_S = 5.0              # the first samples on HF take almost 2 s to arrive


class AirspyHfTransfer(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_void_p),
        ("ctx", ctypes.c_void_p),
        ("samples", ctypes.c_void_p),
        ("sample_count", ctypes.c_int),
        ("dropped_samples", ctypes.c_uint64),
    ]


AIRSPYHF_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(AirspyHfTransfer))

_AIRSPYHF_SIGNATURES = {
    "airspyhf_list_devices": ([ctypes.POINTER(ctypes.c_uint64), ctypes.c_int], ctypes.c_int),
    "airspyhf_open": ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
    "airspyhf_close": ([ctypes.c_void_p], ctypes.c_int),
    "airspyhf_get_samplerates": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32], ctypes.c_int),
    "airspyhf_set_samplerate": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "airspyhf_set_freq": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "airspyhf_start": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
    "airspyhf_stop": ([ctypes.c_void_p], ctypes.c_int),
    "airspyhf_is_streaming": ([ctypes.c_void_p], ctypes.c_int),
}

_AIRSPYHF_OPTIONAL = {
    "airspyhf_open_sn": ([ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64], ctypes.c_int),
    "airspyhf_set_hf_agc": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
    "airspyhf_set_hf_att": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
    "airspyhf_set_hf_lna": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
}


def airspyhf_library_names(platform: str | None = None) -> list[str]:
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        return ["airspyhf.dll", "libairspyhf.dll"]
    if platform == "darwin":
        return ["libairspyhf.dylib", "libairspyhf.0.dylib"]
    return ["libairspyhf.so.0", "libairspyhf.so"]


def airspyhf_candidate_paths(saved_path: str | Path | None = None, **kw) -> list[Path]:
    return backend_candidate_paths(
        "airspyhf", airspyhf_library_names(kw.get("platform")),
        AIRSPYHF_ENV_DLL, saved_path=saved_path, **kw)


class AirspyHfLibrary:
    """Direct ctypes wrapper for libairspyhf (Airspy HF+ Dual Port / Discovery)."""

    backend_id = "airspyhf"
    experimental = True
    _in_use: set[int] = set()           # as in AirspyLibrary: an open radio is not listed

    def __init__(self, cdll, path: Path | None = None,
                 skipped_paths: list[tuple[Path, str]] | None = None) -> None:
        self.lib = cdll
        self.path = path
        self.skipped_paths = list(skipped_paths or [])
        missing = []
        for name, (argtypes, restype) in _AIRSPYHF_SIGNATURES.items():
            fn = getattr(cdll, name, None)
            if fn is None:
                missing.append(name)
                continue
            fn.argtypes = argtypes
            fn.restype = restype
        if missing:
            where = path.name if path else "airspyhf.dll"
            raise RtlSdrError(f"{where} is missing {', '.join(missing)}.")
        for name, (argtypes, restype) in _AIRSPYHF_OPTIONAL.items():
            fn = getattr(cdll, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = restype
        self.has_open_sn = getattr(cdll, "airspyhf_open_sn", None) is not None
        self.has_agc = getattr(cdll, "airspyhf_set_hf_agc", None) is not None
        self.has_att = getattr(cdll, "airspyhf_set_hf_att", None) is not None

    @classmethod
    def load(cls, path: str | os.PathLike | None = None,
             loader: Callable[[str], object] | None = None,
             saved_path: str | Path | None = None,
             candidates_finder: Callable[[], list[Path]] | None = None) -> "AirspyHfLibrary":
        if path is not None:
            candidates = [Path(path)]
        elif candidates_finder is not None:
            candidates = list(candidates_finder())
        else:
            candidates = existing_backend_paths(
                airspyhf_candidate_paths(saved_path=saved_path), unix_lib_name="airspyhf")
        return load_first_working_library(
            cls, candidates, "Airspy HF+", "airspyhf.dll", loader=loader,
            not_found_hint="Choose an existing airspyhf.dll in SDR Setup (e.g. from SDR#).")

    def serials(self) -> list[int]:
        buf = (ctypes.c_uint64 * 16)()
        count = int(self.lib.airspyhf_list_devices(buf, 16))
        listed = [int(buf[i]) for i in range(max(0, min(count, 16)))]
        return listed + [sn for sn in sorted(self._in_use) if sn not in listed]

    def device_count(self) -> int:
        return len(self.serials())

    def device_name(self, index: int = 0) -> str:
        sns = self.serials()
        if 0 <= index < len(sns):
            return f"Airspy HF+ (SN {sns[index]:016X})"
        return "Airspy HF+"

    def open(self, index: int = 0) -> "AirspyHfDevice":
        handle = ctypes.c_void_p()
        sns = self.serials()
        serial = sns[index] if 0 <= index < len(sns) else None
        if serial is not None and serial in self._in_use:
            raise RtlSdrError("The Airspy HF+ is already in use by Ether Browser.")
        if self.has_open_sn and serial is not None:
            ret = int(self.lib.airspyhf_open_sn(ctypes.byref(handle), serial))
        else:
            ret = int(self.lib.airspyhf_open(ctypes.byref(handle)))
        if ret != 0 or not handle.value:
            raise RtlSdrError(
                f"Couldn't open Airspy HF+ (error {ret}). Close other SDR apps and check USB.")
        device = AirspyHfDevice(self, handle, index, serial)
        if serial is not None:
            self._in_use.add(serial)
        return device


class AirspyHfDevice:
    experimental = True
    supports_async = True
    supports_bias_tee = False
    supports_ppm = False
    supports_auto_gain = True
    bias_tee_note = "Airspy HF+ does not have a software-switched bias-tee."
    ppm_note = "Hardware ppm correction is not used on Airspy HF+ (factory TCXO)."

    SERVICE_INTERVAL_S = 0.05
    fm_offset_hz = AIRSPYHF_FM_OFFSET_HZ
    gain_settle_s = 0.4             # bursts of noise for up to 0.3 s after a gain change on HF

    def __init__(self, library: AirspyHfLibrary, handle: ctypes.c_void_p, index: int,
                 serial: int | None = None) -> None:
        self._library = library
        self._lib = library.lib
        self._dev = handle
        self.index = index
        self._serial = serial
        self._freq_hz = 1_000_000
        self._out_rate = FS_IN
        self._native_rate = 768_000
        self._resampler = StreamingResampler(self._native_rate, self._out_rate)
        self._auto: bool | None = None      # what the radio's AGC was last set to
        self._stop_evt = threading.Event()
        self._streaming = False
        self._lock = threading.RLock()      # start, stop and close come from several threads
        self._flush = False
        self._last_samples = 0.0
        self._blocks: queue.Queue = queue.Queue(maxsize=64)      # read_iq() only
        self._rest = np.empty(0, dtype=np.complex64)

    @property
    def usable_hz(self) -> int:
        """Bandwidth that is really received; the rest of the output rate is empty."""
        return int(AIRSPYHF_USABLE * self._native_rate)

    def _check(self, ret: int, what: str) -> None:
        if ret != 0:
            raise RtlSdrError(f"Airspy HF+ {what} failed (error {ret}).")

    def available_sample_rates(self) -> list[int]:
        count = ctypes.c_uint32(0)
        if int(self._lib.airspyhf_get_samplerates(self._dev, ctypes.byref(count), 0)) != 0 or count.value == 0:
            return [768_000]
        arr = (ctypes.c_uint32 * count.value)()
        if int(self._lib.airspyhf_get_samplerates(self._dev, arr, count.value)) != 0:
            return [768_000]
        return sorted(int(r) for r in arr if r > 0)

    def set_sample_rate(self, hz: int) -> None:
        self._out_rate = int(hz)
        rates = self.available_sample_rates()
        chosen = rates[-1]
        self._check(int(self._lib.airspyhf_set_samplerate(self._dev, chosen)), "set sample rate")
        self._native_rate = chosen
        self._resampler = StreamingResampler(self._native_rate, self._out_rate)

    def sample_rate(self) -> int:
        return self._out_rate

    def set_center_freq(self, hz: int) -> None:
        _check_freq_ranges(int(hz), AIRSPYHF_FREQ_RANGES, "Airspy HF+")
        self._check(int(self._lib.airspyhf_set_freq(self._dev, int(hz))), "tune")
        self._freq_hz = int(hz)
        self.reset_buffer()

    def center_freq(self) -> int:
        return self._freq_hz

    def tuner_name(self) -> str:
        return f"HF+ Discovery/Dual, native {self._native_rate / 1e3:.0f} ksps (experimental)"

    def tuner_gains_db(self) -> list[float]:
        return [float(i * 6) for i in range(9)]

    def gain_note_at(self, hz: int) -> str:
        """Why manual gain does nothing at this frequency ("" where it works)."""
        if int(hz) < AIRSPYHF_VHF_HZ:
            return ""
        return ("The Airspy HF+ sets its own gain above 60 MHz (FM broadcast). "
                "Manual gain works on AM and shortwave only.")

    def set_gain(self, auto: bool, gain_db: float = 48.0) -> float | None:
        # Only on a change: the radio restarts its AGC on every such command, which costs
        # over a second of silence on HF and can leave the level far too low.
        if self._library.has_agc and self._auto != bool(auto):
            self._check(int(self._lib.airspyhf_set_hf_agc(self._dev, 1 if auto else 0)),
                        "auto gain" if auto else "manual gain")
            self._auto = bool(auto)
        if auto:
            return None
        clamped = max(0.0, min(48.0, float(gain_db)))
        att_step = max(0, min(8, int(round((48.0 - clamped) / 6.0))))
        if self._library.has_att:
            self._check(int(self._lib.airspyhf_set_hf_att(self._dev, att_step)), "set attenuation")
        # Sent on VHF too, ready for the next HF station, but it changes nothing there.
        return None if self.gain_note_at(self._freq_hz) else float(48 - att_step * 6)

    # -- streaming -----------------------------------------------------------
    def reset_buffer(self) -> None:
        """Forget samples captured before now (retune, new rate)."""
        self._flush = True              # the callback resets the resampler, which it alone uses
        self._rest = self._rest[:0]
        while True:
            try:
                self._blocks.get_nowait()
            except queue.Empty:
                return

    def _start_stream(self, deliver: Callable[[np.ndarray], None]) -> None:
        need = int(np.ceil(AIRSPYHF_BLOCK * self._native_rate / self._out_rate))
        parts: list[bytes] = []
        have = 0

        def _cb(transfer_ptr):
            nonlocal have
            if self._stop_evt.is_set():
                return 1
            try:
                if self._flush:
                    self._flush = False
                    parts.clear()
                    have = 0
                    self._resampler.reset()
                t = transfer_ptr.contents
                n = int(t.sample_count)
                if n <= 0 or not t.samples:
                    return 0
                self._last_samples = time.monotonic()
                parts.append(ctypes.string_at(t.samples, n * 8))
                have += n
                if have >= need:
                    raw = b"".join(parts)
                    parts.clear()
                    have = 0
                    iq = self._resampler.process(iq_from_f32(raw))
                    if len(iq):
                        deliver(iq)
            except Exception:           # never let an exception cross into C
                pass
            return 0

        self._stop_evt.clear()
        self.reset_buffer()
        with self._lock:
            self._cb_ref = AIRSPYHF_CB(_cb)     # keep alive while streaming
            self._last_samples = time.monotonic()
            ret = int(self._lib.airspyhf_start(self._dev, self._cb_ref, None))
            if ret != 0:
                raise RtlSdrError(f"Airspy HF+ failed to start streaming (error {ret}).")
            self._streaming = True

    def _stop_stream(self) -> None:
        """Never call this from libairspyhf's callback: airspyhf_stop() waits for its threads."""
        self._stop_evt.set()
        with self._lock:
            if self._streaming:
                self._streaming = False
                try:
                    self._lib.airspyhf_stop(self._dev)
                except Exception:
                    pass

    def _check_alive(self) -> None:
        with self._lock:
            if self._stop_evt.is_set():
                return
            if int(self._lib.airspyhf_is_streaming(self._dev)) <= 0:
                raise RtlSdrError("Airspy HF+ stopped streaming (device disconnected or USB error).")
            if time.monotonic() - self._last_samples > AIRSPYHF_STALL_S:
                raise RtlSdrError("Airspy HF+ stopped sending samples. Unplug it and plug it in again.")

    def read_async(self, callback: Callable[[np.ndarray], None], buf_num: int = 4,
                   buf_len: int = 262_144) -> None:
        """Stream until cancel_async(), in blocks of about 34 ms; buf_* are not used."""
        self._stop_stream()             # a read_iq() stream may still be running
        self._start_stream(callback)
        try:
            while not self._stop_evt.wait(self.SERVICE_INTERVAL_S):
                self._check_alive()
        finally:
            self._stop_stream()

    def cancel_async(self) -> None:
        self._stop_evt.set()            # only a request; the reading thread stops the radio

    def _queue_block(self, iq: np.ndarray) -> None:
        while True:
            try:
                self._blocks.put_nowait(iq)
                return
            except queue.Full:          # nobody is reading: keep the newest samples
                try:
                    self._blocks.get_nowait()
                except queue.Empty:
                    pass

    def read_iq(self, num_samples: int) -> np.ndarray:
        """Next num_samples of a continuous stream.

        The stream keeps running between calls (until close()): starting it takes almost
        2 s on HF, far too long for every hop of a scan.
        """
        if not self._streaming or self._stop_evt.is_set():
            self._stop_stream()
            self._start_stream(self._queue_block)
        chunks = [self._rest]
        got = len(self._rest)
        while got < num_samples and not self._stop_evt.is_set():
            try:
                iq = self._blocks.get(timeout=self.SERVICE_INTERVAL_S)
                chunks.append(iq)
                got += len(iq)
            except queue.Empty:
                self._check_alive()
        out = np.concatenate(chunks)
        self._rest = out[num_samples:]
        return out[:num_samples]

    def close(self) -> None:
        self._stop_stream()
        with self._lock:
            if self._dev is not None and self._dev.value:
                self._lib.airspyhf_close(self._dev)
                self._dev = ctypes.c_void_p()
                self._library._in_use.discard(self._serial)


# ---------------------------------------------------------------------------
# 3. HackRF One (hackrf.dll / libhackrf)
# ---------------------------------------------------------------------------

HACKRF_ENV_DLL = "ETHER_BROWSER_HACKRF_DLL"
HACKRF_FREQ_RANGES = [(1_000_000, 6_000_000_000)]
HACKRF_NATIVE_RATE = 2_000_000


class HackRfTransfer(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
        ("buffer_length", ctypes.c_int),
        ("valid_length", ctypes.c_int),
        ("rx_ctx", ctypes.c_void_p),
        ("tx_ctx", ctypes.c_void_p),
    ]


class HackRfDeviceList(ctypes.Structure):
    _fields_ = [
        ("serial_numbers", ctypes.POINTER(ctypes.c_char_p)),
        ("usb_board_ids", ctypes.POINTER(ctypes.c_int)),
        ("usb_device_index", ctypes.POINTER(ctypes.c_int)),
        ("devicecount", ctypes.c_int),
        ("usb_devices", ctypes.c_void_p),
        ("usb_devicecount", ctypes.c_int),
    ]


HACKRF_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(HackRfTransfer))

_HACKRF_SIGNATURES = {
    "hackrf_init": ([], ctypes.c_int),
    "hackrf_exit": ([], ctypes.c_int),
    "hackrf_device_list": ([], ctypes.POINTER(HackRfDeviceList)),
    "hackrf_device_list_free": ([ctypes.POINTER(HackRfDeviceList)], None),
    "hackrf_open": ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
    "hackrf_close": ([ctypes.c_void_p], ctypes.c_int),
    "hackrf_set_sample_rate": ([ctypes.c_void_p, ctypes.c_double], ctypes.c_int),
    "hackrf_set_freq": ([ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int),
    "hackrf_set_lna_gain": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "hackrf_set_vga_gain": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "hackrf_set_amp_enable": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
    "hackrf_start_rx": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
    "hackrf_stop_rx": ([ctypes.c_void_p], ctypes.c_int),
    "hackrf_is_streaming": ([ctypes.c_void_p], ctypes.c_int),
}

_HACKRF_OPTIONAL = {
    "hackrf_device_list_open": ([ctypes.POINTER(HackRfDeviceList), ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
    "hackrf_set_antenna_enable": ([ctypes.c_void_p, ctypes.c_uint8], ctypes.c_int),
}


def hackrf_library_names(platform: str | None = None) -> list[str]:
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        return ["hackrf.dll", "libhackrf.dll"]
    if platform == "darwin":
        return ["libhackrf.dylib", "libhackrf.0.dylib"]
    return ["libhackrf.so.0", "libhackrf.so"]


def hackrf_extra_dirs(platform: str | None = None) -> list[Path]:
    platform = sys.platform if platform is None else platform
    if not platform.startswith("win"):
        return []
    home = Path.home()
    return [
        home / "radioconda" / "Library" / "bin",
        Path("C:/Program Files/PothosSDR/bin"),
    ]


def hackrf_candidate_paths(saved_path: str | Path | None = None, **kw) -> list[Path]:
    return backend_candidate_paths(
        "hackrf", hackrf_library_names(kw.get("platform")),
        HACKRF_ENV_DLL, extra_dirs=hackrf_extra_dirs(kw.get("platform")),
        saved_path=saved_path, **kw)


def hackrf_split_gain(gain_db: float) -> tuple[int, int]:
    """Map an overall gain (0..62 dB) into HackRF LNA (0..40, step 8) + VGA (0..62, step 2)."""
    g = max(0, min(62, int(round(float(gain_db) / 2.0) * 2)))
    lna = min(24, (g // 16) * 8)
    vga = min(62, ((g - lna) // 2) * 2)
    return lna, vga


class HackRfLibrary:
    """Direct ctypes wrapper for libhackrf (HackRF One)."""

    backend_id = "hackrf"
    experimental = True

    def __init__(self, cdll, path: Path | None = None,
                 skipped_paths: list[tuple[Path, str]] | None = None) -> None:
        self.lib = cdll
        self.path = path
        self.skipped_paths = list(skipped_paths or [])
        missing = []
        for name, (argtypes, restype) in _HACKRF_SIGNATURES.items():
            fn = getattr(cdll, name, None)
            if fn is None:
                missing.append(name)
                continue
            fn.argtypes = argtypes
            fn.restype = restype
        if missing:
            where = path.name if path else "hackrf.dll"
            raise RtlSdrError(f"{where} is missing {', '.join(missing)}.")
        for name, (argtypes, restype) in _HACKRF_OPTIONAL.items():
            fn = getattr(cdll, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = restype
        self.has_list_open = getattr(cdll, "hackrf_device_list_open", None) is not None
        self.has_bias_tee = getattr(cdll, "hackrf_set_antenna_enable", None) is not None
        ret = int(self.lib.hackrf_init())
        if ret != 0:
            raise RtlSdrError(f"hackrf_init() failed (error {ret}).")

    @classmethod
    def load(cls, path: str | os.PathLike | None = None,
             loader: Callable[[str], object] | None = None,
             saved_path: str | Path | None = None,
             candidates_finder: Callable[[], list[Path]] | None = None) -> "HackRfLibrary":
        if path is not None:
            candidates = [Path(path)]
        elif candidates_finder is not None:
            candidates = list(candidates_finder())
        else:
            candidates = existing_backend_paths(
                hackrf_candidate_paths(saved_path=saved_path), unix_lib_name="hackrf")
        return load_first_working_library(
            cls, candidates, "HackRF One", "hackrf.dll", loader=loader,
            not_found_hint="Install Radioconda or choose an existing hackrf.dll in SDR Setup.")

    def _list_serials(self) -> list[str]:
        dl = self.lib.hackrf_device_list()
        if not dl:
            return []
        try:
            count = int(dl.contents.devicecount)
            out = []
            for i in range(max(0, count)):
                sn = dl.contents.serial_numbers[i] if dl.contents.serial_numbers else None
                out.append(sn.decode("utf-8", "replace") if sn else f"#{i}")
            return out
        finally:
            self.lib.hackrf_device_list_free(dl)

    def device_count(self) -> int:
        return len(self._list_serials())

    def device_name(self, index: int = 0) -> str:
        sns = self._list_serials()
        if 0 <= index < len(sns):
            return f"HackRF One (SN {sns[index]})"
        return "HackRF One"

    def open(self, index: int = 0) -> "HackRfDevice":
        handle = ctypes.c_void_p()
        if self.has_list_open and index > 0:
            dl = self.lib.hackrf_device_list()
            if not dl:
                raise RtlSdrError("No HackRF One found.")
            try:
                ret = int(self.lib.hackrf_device_list_open(dl, index, ctypes.byref(handle)))
            finally:
                self.lib.hackrf_device_list_free(dl)
        else:
            ret = int(self.lib.hackrf_open(ctypes.byref(handle)))
        if ret != 0 or not handle.value:
            raise RtlSdrError(
                f"Couldn't open HackRF One (error {ret}). Close other SDR apps and check WinUSB in Zadig.")
        return HackRfDevice(self, handle, index)


class HackRfDevice:
    experimental = True
    supports_async = True
    supports_ppm = False
    supports_auto_gain = False
    ppm_note = "Hardware ppm correction is not supported on HackRF One."

    def __init__(self, library: HackRfLibrary, handle: ctypes.c_void_p, index: int) -> None:
        self._library = library
        self._lib = library.lib
        self._dev = handle
        self.index = index
        self._freq_hz = 100_000_000
        self._out_rate = FS_IN
        self._native_rate = HACKRF_NATIVE_RATE
        self._resampler = StreamingResampler(self._native_rate, self._out_rate)
        self._bias_on = False
        self._stop_evt = threading.Event()
        self._streaming = False
        try:
            self._lib.hackrf_set_amp_enable(self._dev, 0)
        except Exception:
            pass

    @property
    def supports_bias_tee(self) -> bool:
        return bool(self._library.has_bias_tee)

    @property
    def bias_tee_note(self) -> str:
        if self.supports_bias_tee:
            return "3.3 V (50 mA max) antenna port power on HackRF One."
        return "This hackrf.dll has no antenna power control."

    def _check(self, ret: int, what: str) -> None:
        if ret != 0:
            raise RtlSdrError(f"HackRF One {what} failed (error {ret}).")

    def set_sample_rate(self, hz: int) -> None:
        self._out_rate = int(hz)
        self._native_rate = max(HACKRF_NATIVE_RATE, self._out_rate)
        self._check(int(self._lib.hackrf_set_sample_rate(self._dev, float(self._native_rate))),
                    "set sample rate")
        self._resampler = StreamingResampler(self._native_rate, self._out_rate)

    def sample_rate(self) -> int:
        return self._out_rate

    def set_center_freq(self, hz: int) -> None:
        _check_freq_ranges(
            int(hz), HACKRF_FREQ_RANGES, "HackRF One",
            "Lower AM broadcast stations below 1000 kHz are below HackRF One's 1 MHz floor.")
        self._check(int(self._lib.hackrf_set_freq(self._dev, int(hz))), "tune")
        self._freq_hz = int(hz)

    def center_freq(self) -> int:
        return self._freq_hz

    def set_bias_tee(self, on: bool) -> None:
        if not self.supports_bias_tee:
            raise RtlSdrError("This hackrf.dll has no antenna power support.")
        self._check(int(self._lib.hackrf_set_antenna_enable(self._dev, 1 if on else 0)), "antenna power")
        self._bias_on = bool(on)

    def tuner_name(self) -> str:
        return f"MAX2837/RFFC5072, native {self._native_rate / 1e6:.2f} Msps (experimental)"

    def tuner_gains_db(self) -> list[float]:
        return [float(g) for g in range(0, 64, 2)]

    def set_gain(self, auto: bool, gain_db: float = 36.0) -> float | None:
        if auto:
            lna, vga = 16, 20
        else:
            lna, vga = hackrf_split_gain(gain_db)
        self._check(int(self._lib.hackrf_set_amp_enable(self._dev, 0)), "amp off")
        self._check(int(self._lib.hackrf_set_lna_gain(self._dev, lna)), "LNA gain")
        self._check(int(self._lib.hackrf_set_vga_gain(self._dev, vga)), "VGA gain")
        return None if auto else float(lna + vga)

    def reset_buffer(self) -> None:
        self._resampler.reset()

    def read_async(self, callback: Callable[[np.ndarray], None], buf_num: int = 4,
                   buf_len: int = 262_144) -> None:
        self._stop_evt.clear()
        self._resampler.reset()

        def _cb(transfer_ptr):
            if self._stop_evt.is_set():
                return -1
            try:
                t = transfer_ptr.contents
                n_bytes = int(t.valid_length)
                if n_bytes > 0 and t.buffer:
                    raw = ctypes.string_at(t.buffer, n_bytes)
                    iq = self._resampler.process(iq_from_s8(raw))
                    if len(iq):
                        callback(iq)
            except Exception:
                pass
            return 0

        self._cb_ref = HACKRF_CB(_cb)
        ret = int(self._lib.hackrf_start_rx(self._dev, self._cb_ref, None))
        if ret != 0:
            raise RtlSdrError(f"HackRF One failed to start streaming (error {ret}).")
        self._streaming = True
        try:
            while not self._stop_evt.is_set():
                if int(self._lib.hackrf_is_streaming(self._dev)) != 1:
                    if not self._stop_evt.is_set():
                        raise RtlSdrError("HackRF One stopped streaming (device disconnected or USB error).")
                    break
                self._stop_evt.wait(0.05)
        finally:
            self._streaming = False
            try:
                self._lib.hackrf_stop_rx(self._dev)
            except Exception:
                pass

    def cancel_async(self) -> None:
        self._stop_evt.set()
        if self._streaming and self._dev and self._dev.value:
            try:
                self._lib.hackrf_stop_rx(self._dev)
            except Exception:
                pass

    def read_iq(self, num_samples: int) -> np.ndarray:
        chunks: list[np.ndarray] = []
        got = 0

        def _collect(iq: np.ndarray) -> None:
            nonlocal got
            chunks.append(iq)
            got += len(iq)
            if got >= num_samples:
                self.cancel_async()

        self.read_async(_collect)
        if not chunks:
            return np.empty(0, dtype=np.complex64)
        return np.concatenate(chunks)[:num_samples]

    def close(self) -> None:
        self.cancel_async()
        if self._dev is not None and self._dev.value:
            if self._bias_on:
                try:
                    self._lib.hackrf_set_antenna_enable(self._dev, 0)
                except Exception:
                    pass
                self._bias_on = False
            self._lib.hackrf_close(self._dev)
            self._dev = ctypes.c_void_p()


# ---------------------------------------------------------------------------
# 4. SDRplay RSP family (sdrplay_api.dll / libsdrplay_api — API v3)
# ---------------------------------------------------------------------------

SDRPLAY_ENV_DLL = "ETHER_BROWSER_SDRPLAY_DLL"
SDRPLAY_FREQ_RANGES = [(1_000, 2_000_000_000)]
SDRPLAY_MIN_FS = 2_000_000          # lowest ADC rate; slower outputs use the API's decimation
SDRPLAY_READ_BLOCK = 16_384         # read_iq() block size in samples (about 8.5 ms)
SDRPLAY_STALL_S = 3.0               # no samples for this long while streaming = failed

# sdrplay_api_EventT
SDRPLAY_EVENT_POWER_OVERLOAD = 1
SDRPLAY_EVENT_DEVICE_REMOVED = 2
SDRPLAY_EVENT_DEVICE_FAILURE = 4
SDRPLAY_OVERLOAD_DETECTED = 0

SDRPLAY_HW_NAMES = {
    1: "RSP1",
    255: "RSP1A",
    6: "RSP1B",
    2: "RSP2",
    3: "RSPduo",
    4: "RSPdx",
    7: "RSPdx-R2",
}

SDRPLAY_UPDATE_DEV_FS = 0x00000001
SDRPLAY_UPDATE_DEV_PPM = 0x00000002
SDRPLAY_UPDATE_TUNER_GR = 0x00008000
SDRPLAY_UPDATE_TUNER_FRF = 0x00020000
SDRPLAY_UPDATE_TUNER_BW = 0x00040000
SDRPLAY_UPDATE_TUNER_IF = 0x00080000
SDRPLAY_UPDATE_CTRL_DECIMATION = 0x00800000
SDRPLAY_UPDATE_CTRL_AGC = 0x01000000
SDRPLAY_UPDATE_CTRL_OVERLOAD_ACK = 0x04000000

SDRPLAY_BANDWIDTHS_KHZ = (200, 300, 600, 1536, 5000, 6000, 7000, 8000)
SDRPLAY_AGC_DISABLE = 0
SDRPLAY_AGC_50HZ = 2
SDRPLAY_AGC_SETPOINT_DBFS = -30

# The hardware has no single "gain": it has an LNA attenuator (LNAstate, a per-model,
# per-band table) plus 20-59 dB of IF gain reduction. The IF AGC only moves the latter.
SDRPLAY_IF_GR_MIN = 20
SDRPLAY_IF_GR_MAX = 59
SDRPLAY_IF_GR_IDEAL = 40            # where the IF stage sits when the LNA can do the rest
SDRPLAY_GAIN_MAX_DB = 48            # the UI's gain scale: 0 dB (least) to 48 dB (most)
SDRPLAY_GR_AT_ZERO_GAIN = SDRPLAY_IF_GR_IDEAL + SDRPLAY_GAIN_MAX_DB

# LNA gain reduction in dB by LNAstate: (upper frequency limit in MHz, table).
# From section 5 of the SDRplay API Specification v3.15 (50 ohm antenna ports).
_LNA_RSP1 = (
    (420, (0, 24, 19, 43)),
    (1000, (0, 7, 19, 26)),
    (2000, (0, 5, 19, 24)),
)
_LNA_RSP1A = (
    (60, (0, 6, 12, 18, 37, 42, 61)),
    (420, (0, 6, 12, 18, 20, 26, 32, 38, 57, 62)),
    (1000, (0, 7, 13, 19, 20, 27, 33, 39, 45, 64)),
    (2000, (0, 6, 12, 20, 26, 32, 38, 43, 62)),
)
_LNA_RSP1B = ((50, _LNA_RSP1A[0][1]),) + _LNA_RSP1A[1:]
_LNA_RSP2 = (
    (420, (0, 10, 15, 21, 24, 34, 39, 45, 64)),
    (1000, (0, 7, 10, 17, 22, 41)),
    (2000, (0, 5, 21, 15, 15, 34)),
)
_LNA_RSPDX = (
    (12, (0, 3, 6, 9, 12, 15) + tuple(range(24, 61, 3))),
    (50, (0, 3, 6, 9, 12, 15, 18) + tuple(range(24, 61, 3))),
    (60, (0, 3, 6, 9, 12, 20, 23, 26, 29, 32, 35, 38, 44) + tuple(range(47, 81, 3))),
    (250, (0, 3, 6, 9, 12, 15) + tuple(range(24, 85, 3))),
    (420, (0, 3, 6, 9, 12, 15, 18) + tuple(range(24, 85, 3))),
    (1000, (0, 7, 10, 13, 16, 19, 22, 25) + tuple(range(31, 68, 3))),
    (2000, (0, 5, 8, 11, 14, 17, 20) + tuple(range(32, 66, 3))),
)
SDRPLAY_LNA_GR = {
    1: _LNA_RSP1, 255: _LNA_RSP1A, 6: _LNA_RSP1B, 2: _LNA_RSP2,
    3: _LNA_RSP1A,                  # RSPduo 50 ohm ports: same table as the RSP1A
    4: _LNA_RSPDX, 7: _LNA_RSPDX,
}


def sdrplay_lna_table(hw_ver: int, freq_hz: float) -> tuple[int, ...]:
    """LNA gain reduction (dB) for each LNAstate the model allows at freq_hz."""
    bands = SDRPLAY_LNA_GR.get(int(hw_ver))
    if not bands:
        return (0,)                 # unknown model: leave the LNA alone
    for upper_mhz, table in bands:
        if freq_hz < upper_mhz * 1e6:
            return table
    return bands[-1][1]


def sdrplay_split_gain(gain_db: float, table: tuple[int, ...]) -> tuple[int, int]:
    """Overall gain (0..48 dB) -> (LNAstate, IF gain reduction in dB).

    Picks the LNA state that leaves the IF stage closest to SDRPLAY_IF_GR_IDEAL.
    """
    gain = max(0, min(SDRPLAY_GAIN_MAX_DB, int(round(float(gain_db)))))
    total = SDRPLAY_GR_AT_ZERO_GAIN - gain
    state = min(range(len(table)), key=lambda i: abs(total - table[i] - SDRPLAY_IF_GR_IDEAL))
    return state, max(SDRPLAY_IF_GR_MIN, min(SDRPLAY_IF_GR_MAX, total - table[state]))


def sdrplay_rate_plan(out_rate: int) -> tuple[int, int, int]:
    """Output rate -> (ADC rate, decimation factor, IF bandwidth in kHz).

    The API decimates by powers of two, so the output rate is exact and nothing has to
    be resampled here (1.92 Msps = 3.84 Msps / 2).
    """
    factor = 1
    while out_rate * factor < SDRPLAY_MIN_FS and factor < 32:
        factor *= 2
    fits = [b for b in SDRPLAY_BANDWIDTHS_KHZ if b * 1000 <= out_rate]
    return out_rate * factor, factor, fits[-1] if fits else SDRPLAY_BANDWIDTHS_KHZ[0]


class SdrPlayDeviceT(ctypes.Structure):
    _fields_ = [
        ("SerNo", ctypes.c_char * 64),
        ("hwVer", ctypes.c_ubyte),
        ("tuner", ctypes.c_int),
        ("rspDuoMode", ctypes.c_int),
        ("valid", ctypes.c_ubyte),
        ("rspDuoSampleFreq", ctypes.c_double),
        ("dev", ctypes.c_void_p),
    ]


class SdrPlayFsFreqT(ctypes.Structure):
    _fields_ = [
        ("fsHz", ctypes.c_double),
        ("syncUpdate", ctypes.c_ubyte),
        ("reCal", ctypes.c_ubyte),
    ]


class SdrPlaySyncUpdateT(ctypes.Structure):
    _fields_ = [("sampleNum", ctypes.c_uint), ("period", ctypes.c_uint)]


class SdrPlayResetFlagsT(ctypes.Structure):
    _fields_ = [
        ("resetGainUpdate", ctypes.c_ubyte),
        ("resetRfUpdate", ctypes.c_ubyte),
        ("resetFsUpdate", ctypes.c_ubyte),
    ]


class SdrPlayDevParamsT(ctypes.Structure):
    _fields_ = [
        ("ppm", ctypes.c_double),
        ("fsFreq", SdrPlayFsFreqT),
        ("syncUpdate", SdrPlaySyncUpdateT),
        ("resetFlags", SdrPlayResetFlagsT),
        ("mode", ctypes.c_int),
        ("samplesPerPkt", ctypes.c_uint),
    ]


class SdrPlayGainT(ctypes.Structure):
    _fields_ = [
        ("gRdB", ctypes.c_int),
        ("LNAstate", ctypes.c_ubyte),
        ("syncUpdate", ctypes.c_ubyte),
        ("minGr", ctypes.c_int),
        ("gainVals_curr", ctypes.c_float),
        ("gainVals_max", ctypes.c_float),
        ("gainVals_min", ctypes.c_float),
    ]


class SdrPlayRfFreqT(ctypes.Structure):
    _fields_ = [("rfHz", ctypes.c_double), ("syncUpdate", ctypes.c_ubyte)]


class SdrPlayDcOffsetTunerT(ctypes.Structure):
    _fields_ = [
        ("dcCal", ctypes.c_ubyte),
        ("speedUp", ctypes.c_ubyte),
        ("trackTime", ctypes.c_int),
        ("refreshRateTime", ctypes.c_int),
    ]


class SdrPlayTunerParamsT(ctypes.Structure):
    _fields_ = [
        ("bwType", ctypes.c_int),
        ("ifType", ctypes.c_int),
        ("loMode", ctypes.c_int),
        ("gain", SdrPlayGainT),
        ("rfFreq", SdrPlayRfFreqT),
        ("dcOffsetTuner", SdrPlayDcOffsetTunerT),
    ]


class SdrPlayDcOffsetCtrlT(ctypes.Structure):
    _fields_ = [("DCenable", ctypes.c_ubyte), ("IQenable", ctypes.c_ubyte)]


class SdrPlayDecimationT(ctypes.Structure):
    _fields_ = [
        ("enable", ctypes.c_ubyte),
        ("decimationFactor", ctypes.c_ubyte),
        ("wideBandSignal", ctypes.c_ubyte),
    ]


class SdrPlayAgcT(ctypes.Structure):
    _fields_ = [
        ("enable", ctypes.c_int),
        ("setPoint_dBfs", ctypes.c_int),
        ("attack_ms", ctypes.c_ushort),
        ("decay_ms", ctypes.c_ushort),
        ("decay_delay_ms", ctypes.c_ushort),
        ("decay_threshold_dB", ctypes.c_ushort),
        ("syncUpdate", ctypes.c_int),
    ]


class SdrPlayCtrlParamsT(ctypes.Structure):
    _fields_ = [
        ("dcOffset", SdrPlayDcOffsetCtrlT),
        ("decimation", SdrPlayDecimationT),
        ("agc", SdrPlayAgcT),
        ("adsbMode", ctypes.c_int),
    ]


class SdrPlayRxChannelParamsT(ctypes.Structure):
    _fields_ = [
        ("tunerParams", SdrPlayTunerParamsT),
        ("ctrlParams", SdrPlayCtrlParamsT),
    ]


class SdrPlayDeviceParamsT(ctypes.Structure):
    _fields_ = [
        ("devParams", ctypes.POINTER(SdrPlayDevParamsT)),
        ("rxChannelA", ctypes.POINTER(SdrPlayRxChannelParamsT)),
        ("rxChannelB", ctypes.POINTER(SdrPlayRxChannelParamsT)),
    ]


# The sample pointers are c_void_p (plain ints in Python): this callback runs thousands of
# times a second, and building POINTER objects for each call is measurably slower.
SDRPLAY_STREAM_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_void_p,
)
SDRPLAY_EVENT_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
)


class SdrPlayCallbackFnsT(ctypes.Structure):
    _fields_ = [
        ("StreamACbFn", SDRPLAY_STREAM_CB),
        ("StreamBCbFn", SDRPLAY_STREAM_CB),
        ("EventCbFn", SDRPLAY_EVENT_CB),
    ]


_SDRPLAY_SIGNATURES = {
    "sdrplay_api_Open": ([], ctypes.c_int),
    "sdrplay_api_Close": ([], ctypes.c_int),
    "sdrplay_api_ApiVersion": ([ctypes.POINTER(ctypes.c_float)], ctypes.c_int),
    "sdrplay_api_LockDeviceApi": ([], ctypes.c_int),
    "sdrplay_api_UnlockDeviceApi": ([], ctypes.c_int),
    "sdrplay_api_GetDevices": ([ctypes.POINTER(SdrPlayDeviceT), ctypes.POINTER(ctypes.c_uint), ctypes.c_uint], ctypes.c_int),
    "sdrplay_api_SelectDevice": ([ctypes.POINTER(SdrPlayDeviceT)], ctypes.c_int),
    "sdrplay_api_ReleaseDevice": ([ctypes.POINTER(SdrPlayDeviceT)], ctypes.c_int),
    "sdrplay_api_GetDeviceParams": ([ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(SdrPlayDeviceParamsT))], ctypes.c_int),
    "sdrplay_api_Init": ([ctypes.c_void_p, ctypes.POINTER(SdrPlayCallbackFnsT), ctypes.c_void_p], ctypes.c_int),
    "sdrplay_api_Uninit": ([ctypes.c_void_p], ctypes.c_int),
    "sdrplay_api_Update": ([ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int),
}


def sdrplay_library_names(platform: str | None = None) -> list[str]:
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        return ["sdrplay_api.dll"]
    if platform == "darwin":
        return ["libsdrplay_api.dylib"]
    return ["libsdrplay_api.so.3", "libsdrplay_api.so"]


def sdrplay_extra_dirs(platform: str | None = None) -> list[Path]:
    platform = sys.platform if platform is None else platform
    if not platform.startswith("win"):
        return [Path("/usr/local/lib")]
    return [
        Path("C:/Program Files/SDRplay/API/x64"),
        Path("C:/Program Files (x86)/SDRplay/API/x64"),
    ]


def sdrplay_candidate_paths(saved_path: str | Path | None = None, **kw) -> list[Path]:
    return backend_candidate_paths(
        "sdrplay", sdrplay_library_names(kw.get("platform")),
        SDRPLAY_ENV_DLL, extra_dirs=sdrplay_extra_dirs(kw.get("platform")),
        saved_path=saved_path, **kw)


class SdrPlayLibrary:
    """Direct ctypes wrapper for SDRplay Hardware API v3 (sdrplay_api.dll)."""

    backend_id = "sdrplay"
    experimental = True
    # Radios this process has open, by serial number. The API leaves a selected device out
    # of GetDevices, so without this the RSP would look unplugged while it is playing.
    _in_use: dict[bytes, SdrPlayDeviceT] = {}

    def __init__(self, cdll, path: Path | None = None,
                 skipped_paths: list[tuple[Path, str]] | None = None) -> None:
        self.lib = cdll
        self.path = path
        self.skipped_paths = list(skipped_paths or [])
        missing = []
        for name, (argtypes, restype) in _SDRPLAY_SIGNATURES.items():
            fn = getattr(cdll, name, None)
            if fn is None:
                missing.append(name)
                continue
            fn.argtypes = argtypes
            fn.restype = restype
        if missing:
            where = path.name if path else "sdrplay_api.dll"
            raise RtlSdrError(f"{where} is missing {', '.join(missing)}. Install SDRplay API v3.")
        ret = int(self.lib.sdrplay_api_Open())
        if ret != 0:
            raise RtlSdrError(
                f"Couldn't open SDRplay API service (error {ret}). Make sure the SDRplay API "
                "v3 service is installed and running.")
        ver = ctypes.c_float(0.0)
        if int(self.lib.sdrplay_api_ApiVersion(ctypes.byref(ver))) == 0:
            self.api_version = float(ver.value)
            if self.api_version < 3.0 or self.api_version >= 4.0:
                self.lib.sdrplay_api_Close()
                raise RtlSdrError(
                    f"Unsupported SDRplay API version {self.api_version:.2f} (API v3.x required).")
        else:
            self.api_version = 3.0

    @classmethod
    def load(cls, path: str | os.PathLike | None = None,
             loader: Callable[[str], object] | None = None,
             saved_path: str | Path | None = None,
             candidates_finder: Callable[[], list[Path]] | None = None) -> "SdrPlayLibrary":
        if path is not None:
            candidates = [Path(path)]
        elif candidates_finder is not None:
            candidates = list(candidates_finder())
        else:
            candidates = existing_backend_paths(
                sdrplay_candidate_paths(saved_path=saved_path), unix_lib_name="sdrplay_api")
        return load_first_working_library(
            cls, candidates, "SDRplay RSP", "sdrplay_api.dll", loader=loader,
            not_found_hint="Install SDRplay Hardware API v3 from https://www.sdrplay.com/api/ .")

    def _enumerate(self) -> list[SdrPlayDeviceT]:
        arr = (SdrPlayDeviceT * 8)()
        count = ctypes.c_uint(0)
        self.lib.sdrplay_api_LockDeviceApi()
        try:
            ret = int(self.lib.sdrplay_api_GetDevices(arr, ctypes.byref(count), 8))
        finally:
            self.lib.sdrplay_api_UnlockDeviceApi()
        devs = [arr[i] for i in range(min(int(count.value), 8))] if ret == 0 else []
        listed = {d.SerNo for d in devs}
        return devs + [d for sn, d in list(self._in_use.items()) if sn not in listed]

    def device_count(self) -> int:
        return len(self._enumerate())

    def device_name(self, index: int = 0) -> str:
        devs = self._enumerate()
        if 0 <= index < len(devs):
            d = devs[index]
            model = SDRPLAY_HW_NAMES.get(int(d.hwVer), f"RSP (hw {int(d.hwVer)})")
            sn = d.SerNo.decode("utf-8", "replace").strip("\x00")
            return f"SDRplay {model} (SN {sn})" if sn else f"SDRplay {model}"
        return "SDRplay RSP"

    def open(self, index: int = 0) -> "SdrPlayDevice":
        devs = self._enumerate()
        if index < 0 or index >= len(devs):
            raise RtlSdrError("No SDRplay RSP device found.")
        dev_struct = devs[index]
        if dev_struct.SerNo in self._in_use:
            raise RtlSdrError("The SDRplay RSP is already in use by Ether Browser.")
        self.lib.sdrplay_api_LockDeviceApi()
        try:
            ret = int(self.lib.sdrplay_api_SelectDevice(ctypes.byref(dev_struct)))
        finally:
            self.lib.sdrplay_api_UnlockDeviceApi()
        if ret != 0 or not dev_struct.dev:
            raise RtlSdrError(
                f"Couldn't select SDRplay device (error {ret}). Close SDRconnect/SDRuno and retry.")
        device = SdrPlayDevice(self, dev_struct, index)
        self._in_use[dev_struct.SerNo] = dev_struct
        return device


class SdrPlayDevice:
    """One RSP.

    The API delivers about 0.5 ms of samples per callback. They are collected into blocks of
    the size the caller asked for: running the DSP on every packet costs more than the packet
    lasts, so samples were lost and the audio dropped out about once a second.
    """

    experimental = True
    supports_async = True
    supports_bias_tee = False
    supports_ppm = True
    supports_auto_gain = True
    bias_tee_note = "SDRplay bias-tee control is model-specific and not enabled in Ether Browser yet."

    SERVICE_INTERVAL_S = 0.05       # how often overloads and the LNA are looked after
    LNA_INTERVAL_S = 0.3            # let the IF AGC settle between LNA steps
    LNA_MORE_AT_GR = 55             # IF AGC nearly out of range: attenuate at the LNA
    LNA_LESS_AT_GR = 28             # weak signals: give the LNA its gain back

    def __init__(self, library: SdrPlayLibrary, dev_struct: SdrPlayDeviceT, index: int) -> None:
        self._library = library
        self._lib = library.lib
        self._dev_struct = dev_struct
        self._dev = dev_struct.dev
        self.index = index
        self._hw_ver = int(dev_struct.hwVer)
        self._freq_hz = 100_000_000
        self._out_rate = FS_IN
        self._auto = True
        self._gain_db = 24.0
        self._lock = threading.RLock()      # parameter changes come from several threads
        self._stop_evt = threading.Event()
        self._removed_evt = threading.Event()
        self._overload_evt = threading.Event()      # an overload message to acknowledge
        self._overloaded = False                    # ... which said "detected"
        self._flush = False
        self._last_samples = 0.0
        self._last_lna = 0.0
        self._initialized = False
        self._blocks: queue.Queue = queue.Queue(maxsize=128)     # read_iq() only
        self._rest = np.empty(0, dtype=np.complex64)
        self._params_ptr = ctypes.POINTER(SdrPlayDeviceParamsT)()
        ret = int(self._lib.sdrplay_api_GetDeviceParams(self._dev, ctypes.byref(self._params_ptr)))
        if ret != 0 or not self._params_ptr or not self._params_ptr.contents.rxChannelA:
            self._lib.sdrplay_api_ReleaseDevice(ctypes.byref(self._dev_struct))
            raise RtlSdrError(f"Couldn't read SDRplay device parameters (error {ret}).")
        self._chan = self._params_ptr.contents.rxChannelA.contents

    def _check(self, ret: int, what: str) -> None:
        if ret != 0:
            raise RtlSdrError(f"SDRplay {what} failed (error {ret}).")

    def _update(self, reason: int, what: str) -> None:
        if self._initialized:
            self._check(int(self._lib.sdrplay_api_Update(self._dev, 1, reason, 0)), what)

    # -- settings ------------------------------------------------------------
    def set_sample_rate(self, hz: int) -> None:
        fs, factor, bw_khz = sdrplay_rate_plan(int(hz))
        with self._lock:
            dev_params = self._params_ptr.contents.devParams
            if dev_params:              # NULL for an RSPduo slave
                dev_params.contents.fsFreq.fsHz = float(fs)
            dec = self._chan.ctrlParams.decimation
            dec.enable = 1 if factor > 1 else 0
            dec.decimationFactor = factor
            self._chan.tunerParams.bwType = bw_khz
            self._chan.tunerParams.ifType = 0
            self._update(SDRPLAY_UPDATE_DEV_FS | SDRPLAY_UPDATE_CTRL_DECIMATION
                         | SDRPLAY_UPDATE_TUNER_BW | SDRPLAY_UPDATE_TUNER_IF, "set sample rate")
            self._out_rate = int(hz)
            self.reset_buffer()

    def sample_rate(self) -> int:
        return self._out_rate

    def set_center_freq(self, hz: int) -> None:
        _check_freq_ranges(int(hz), SDRPLAY_FREQ_RANGES, "SDRplay RSP")
        with self._lock:
            old_table = self._lna_table()
            self._freq_hz = int(hz)
            self._chan.tunerParams.rfFreq.rfHz = float(int(hz))
            reason = SDRPLAY_UPDATE_TUNER_FRF
            if self._lna_table() != old_table:      # other band: LNAstate means something else
                self._apply_gain_params()
                reason |= SDRPLAY_UPDATE_TUNER_GR
            self._update(reason, "tune")
            self.reset_buffer()

    def center_freq(self) -> int:
        return self._freq_hz

    def set_freq_correction(self, ppm: int) -> None:
        with self._lock:
            dev_params = self._params_ptr.contents.devParams
            if dev_params:
                dev_params.contents.ppm = float(int(ppm))
            self._update(SDRPLAY_UPDATE_DEV_PPM, "set ppm")

    def tuner_name(self) -> str:
        model = SDRPLAY_HW_NAMES.get(self._hw_ver, "RSP")
        return f"SDRplay {model}, API v{self._library.api_version:.2f} (experimental)"

    # -- gain ----------------------------------------------------------------
    def _lna_table(self) -> tuple[int, ...]:
        return sdrplay_lna_table(self._hw_ver, self._freq_hz)

    def _apply_gain_params(self) -> None:
        """Write the current gain setting for the current band into the parameter block."""
        # Auto starts in the middle; _service() then moves the LNA as the AGC needs it.
        gain = SDRPLAY_GAIN_MAX_DB / 2 if self._auto else self._gain_db
        state, gr = sdrplay_split_gain(gain, self._lna_table())
        self._chan.tunerParams.gain.LNAstate = state
        self._chan.tunerParams.gain.gRdB = gr
        agc = self._chan.ctrlParams.agc
        agc.enable = SDRPLAY_AGC_50HZ if self._auto else SDRPLAY_AGC_DISABLE
        agc.setPoint_dBfs = SDRPLAY_AGC_SETPOINT_DBFS

    def tuner_gains_db(self) -> list[float]:
        return [float(g) for g in range(0, SDRPLAY_GAIN_MAX_DB + 1, 3)]

    def set_gain(self, auto: bool, gain_db: float = 24.0) -> float | None:
        with self._lock:
            self._auto = bool(auto)
            if not auto:
                self._gain_db = float(max(0, min(SDRPLAY_GAIN_MAX_DB, int(round(float(gain_db))))))
            self._apply_gain_params()
            self._update(SDRPLAY_UPDATE_CTRL_AGC | SDRPLAY_UPDATE_TUNER_GR,
                         "auto gain" if auto else "manual gain")
            return None if auto else self._gain_db

    def _service(self) -> None:
        """Housekeeping while streaming: acknowledge overloads, keep the IF AGC in range.

        Never raises: a gain step the API turns down is simply tried again later.
        """
        now = time.monotonic()
        with self._lock:
            if not self._initialized:
                return
            if self._overload_evt.is_set():
                self._overload_evt.clear()
                self._lib.sdrplay_api_Update(self._dev, 1, SDRPLAY_UPDATE_CTRL_OVERLOAD_ACK, 0)
            if not self._auto or now - self._last_lna < self.LNA_INTERVAL_S:
                return
            overload, self._overloaded = self._overloaded, False
            gain = self._chan.tunerParams.gain      # the API keeps gRdB current under AGC
            table = self._lna_table()
            by_loss = sorted(range(len(table)), key=lambda i: table[i])     # RSP1/2: not in order
            at = by_loss.index(gain.LNAstate) if gain.LNAstate in by_loss else 0
            if overload or gain.gRdB >= self.LNA_MORE_AT_GR:
                at += 1
            elif gain.gRdB <= self.LNA_LESS_AT_GR:
                at -= 1
            else:
                return
            if 0 <= at < len(by_loss):
                self._last_lna = now
                gain.LNAstate = by_loss[at]
                self._lib.sdrplay_api_Update(self._dev, 1, SDRPLAY_UPDATE_TUNER_GR, 0)

    # -- streaming -----------------------------------------------------------
    def reset_buffer(self) -> None:
        """Forget samples captured before now (retune, new rate)."""
        self._flush = True              # the callback drops its partly filled block
        self._rest = self._rest[:0]
        while True:
            try:
                self._blocks.get_nowait()
            except queue.Empty:
                return

    def _start_stream(self, deliver: Callable[[np.ndarray], None], block: int) -> None:
        buf_i = np.empty(block, dtype=np.int16)
        buf_q = np.empty(block, dtype=np.int16)
        addr_i, addr_q = buf_i.ctypes.data, buf_q.ctypes.data
        copy = ctypes.memmove
        fill = 0

        def _stream_a(xi, xq, _params, num_samples, reset, _ctx):
            nonlocal fill
            if self._stop_evt.is_set():
                return
            try:
                if reset or self._flush:
                    self._flush = False
                    fill = 0
                self._last_samples = time.monotonic()
                done = 0
                while done < num_samples:
                    n = min(num_samples - done, block - fill)
                    copy(addr_i + 2 * fill, xi + 2 * done, 2 * n)
                    copy(addr_q + 2 * fill, xq + 2 * done, 2 * n)
                    done += n
                    fill += n
                    if fill == block:
                        fill = 0
                        deliver(iq_from_i16_split(buf_i, buf_q))
            except Exception:           # never let an exception cross into C
                pass

        def _stream_b(_xi, _xq, _params, _num_samples, _reset, _ctx):
            return

        def _event(event_id, _tuner, params, _ctx):
            if event_id == SDRPLAY_EVENT_POWER_OVERLOAD:
                # params starts with sdrplay_api_PowerOverloadCbEventIdT (detected/corrected).
                if params and ctypes.c_int.from_address(params).value == SDRPLAY_OVERLOAD_DETECTED:
                    self._overloaded = True
                self._overload_evt.set()        # _service() acknowledges both kinds
            elif event_id in (SDRPLAY_EVENT_DEVICE_REMOVED, SDRPLAY_EVENT_DEVICE_FAILURE):
                self._removed_evt.set()
                self._stop_evt.set()

        self._stop_evt.clear()
        self._removed_evt.clear()
        self._overload_evt.clear()
        self._overloaded = False
        self.reset_buffer()
        self._cb_struct = SdrPlayCallbackFnsT(      # keep alive while streaming
            SDRPLAY_STREAM_CB(_stream_a),
            SDRPLAY_STREAM_CB(_stream_b),
            SDRPLAY_EVENT_CB(_event),
        )
        with self._lock:
            self._last_samples = self._last_lna = time.monotonic()
            ret = int(self._lib.sdrplay_api_Init(self._dev, ctypes.byref(self._cb_struct), None))
            if ret != 0:
                raise RtlSdrError(f"SDRplay failed to start streaming (error {ret}).")
            self._initialized = True

    def _stop_stream(self) -> None:
        self._stop_evt.set()
        with self._lock:
            if self._initialized:
                self._initialized = False
                try:
                    self._lib.sdrplay_api_Uninit(self._dev)
                except Exception:
                    pass

    def _check_alive(self) -> None:
        if self._removed_evt.is_set():
            raise RtlSdrError("SDRplay device was disconnected.")
        if time.monotonic() - self._last_samples > SDRPLAY_STALL_S:
            raise RtlSdrError("SDRplay stopped sending samples. Unplug the RSP and plug it in "
                              "again, or restart the SDRplay API service.")

    def read_async(self, callback: Callable[[np.ndarray], None], buf_num: int = 4,
                   buf_len: int = 262_144) -> None:
        """Stream until cancel_async(). buf_len is in bytes of 8-bit I/Q, as for the RTL-SDR."""
        self._stop_stream()             # a read_iq() stream may still be running
        self._start_stream(callback, max(1, int(buf_len) // 2))
        try:
            while not self._stop_evt.wait(self.SERVICE_INTERVAL_S):
                self._check_alive()
                self._service()
            if self._removed_evt.is_set():
                self._check_alive()
        finally:
            self._stop_stream()

    def cancel_async(self) -> None:
        self._stop_evt.set()

    def _queue_block(self, iq: np.ndarray) -> None:
        while True:
            try:
                self._blocks.put_nowait(iq)
                return
            except queue.Full:          # nobody is reading: keep the newest samples
                try:
                    self._blocks.get_nowait()
                except queue.Empty:
                    pass

    def read_iq(self, num_samples: int) -> np.ndarray:
        """Next num_samples of a continuous stream.

        The stream keeps running between calls (until close()), so consecutive reads join
        up and a scan does not restart the radio for every hop.
        """
        if not self._initialized or self._stop_evt.is_set():
            self._stop_stream()
            self._start_stream(self._queue_block, SDRPLAY_READ_BLOCK)
        chunks = [self._rest]
        got = len(self._rest)
        while got < num_samples and not self._stop_evt.is_set():
            try:
                iq = self._blocks.get(timeout=self.SERVICE_INTERVAL_S)
                chunks.append(iq)
                got += len(iq)
            except queue.Empty:
                self._check_alive()
            self._service()
        if self._removed_evt.is_set():
            self._check_alive()
        out = np.concatenate(chunks)
        self._rest = out[num_samples:]
        return out[:num_samples]

    def close(self) -> None:
        self._stop_stream()
        if self._dev:
            try:
                self._lib.sdrplay_api_ReleaseDevice(ctypes.byref(self._dev_struct))
            except Exception:
                pass
            self._dev = None
            self._library._in_use.pop(self._dev_struct.SerNo, None)
