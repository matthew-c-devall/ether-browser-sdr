r"""Thin ctypes wrapper around librtlsdr (rtlsdr.dll) - our own, not pyrtlsdr.

Use the RTL-SDR Blog build of the library on Windows: it supports both the
V3 (R820T2) and V4 (R828D) dongles. The library is searched for in this order:

  1. RADIO_BROWSER_RTLSDR_DLL (full path to the file), if set
  2. next to main.py (the project folder)
  3. the project's drivers/ folder (then drivers/x64/, where the release zip keeps it)
  3b. (installed build) next to EtherBrowser.exe and its drivers/ folder
  3c. the per-user driver folder written by SDR Setup:
      %LOCALAPPDATA%\Ether Browser\drivers (Windows), or
      ~/.local/share/Ether Browser/drivers elsewhere
  4. every folder on PATH
  5. (Linux/macOS only) the system library search path

Nothing here imports Qt, and nothing raises out of detect_rtlsdr().
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

ENV_DLL = "RADIO_BROWSER_RTLSDR_DLL"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
README_HINT = "See README: 'Getting rtlsdr.dll (Windows)'."

TUNER_NAMES = {
    0: "unknown tuner",
    1: "E4000",
    2: "FC0012",
    3: "FC0013",
    4: "FC2580",
    5: "R820T/R820T2 (RTL-SDR Blog V3 and most dongles)",
    6: "R828D (RTL-SDR Blog V4)",
}


class RtlSdrError(Exception):
    """Any problem talking to the RTL-SDR, with a user-friendly message."""


class RtlSdrNotFound(RtlSdrError):
    """The librtlsdr library file could not be found."""


def library_names(platform: str | None = None) -> list[str]:
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        return ["rtlsdr.dll", "librtlsdr.dll"]
    if platform == "darwin":
        return ["librtlsdr.dylib", "librtlsdr.0.dylib"]
    return ["librtlsdr.so.0", "librtlsdr.so", "librtlsdr.so.2"]


def user_data_dir(environ: dict[str, str] | None = None,
                 platform: str | None = None) -> Path:
    """Per-user Ether Browser data folder (same place the installed app keeps recordings)."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        base = environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "Ether Browser"


def user_driver_dir(environ: dict[str, str] | None = None,
                    platform: str | None = None) -> Path | None:
    """Folder where SDR Setup saves the downloaded rtlsdr.dll.

    ETHER_BROWSER_DRIVER_DIR overrides it (used by the tests so they never touch
    the real folder). Returns None if the location can't be worked out.
    """
    environ = os.environ if environ is None else environ
    override = environ.get("ETHER_BROWSER_DRIVER_DIR")
    if override:
        return Path(override)
    try:
        return user_data_dir(environ, platform) / "drivers"
    except Exception:
        return None


def installed_app_dirs() -> list[Path]:
    """Folders of a frozen (PyInstaller) install: next to the .exe and the bundle dir."""
    if not getattr(sys, "frozen", False):
        return []
    dirs = [Path(sys.executable).resolve().parent]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass).resolve())
    out: list[Path] = []
    for d in dirs:
        if d not in out:
            out.append(d)
    return out


def candidate_paths(root: Path | None = None, path_env: str | None = None,
                    platform: str | None = None,
                    environ: dict[str, str] | None = None) -> list[Path]:
    """Every place we look for the library, in priority order."""
    root = PROJECT_ROOT if root is None else Path(root)
    environ = os.environ if environ is None else environ
    path_env = environ.get("PATH", "") if path_env is None else path_env
    names = library_names(platform)
    found: list[Path] = []
    override = environ.get(ENV_DLL)
    if override:
        found.append(Path(override))
    folders: list[Path] = [root, root / "drivers", root / "drivers" / "x64"]
    if root is None or root == PROJECT_ROOT:
        # Installed (PyInstaller) build: also look next to EtherBrowser.exe and in
        # a drivers folder beside it, where the user copies rtlsdr.dll.
        for extra in installed_app_dirs():
            folders += [extra, extra / "drivers", extra / "drivers" / "x64"]
        # v3.8.7: per-user folder that SDR Setup downloads the driver into. It is
        # writable for a normal user and shared by the installed app and the
        # project copy, so the driver only has to be fetched once.
        user_dir = user_driver_dir(environ, platform)
        if user_dir is not None:
            folders += [user_dir, user_dir / "x64"]
    folders += [Path(p) for p in path_env.split(os.pathsep) if p.strip()]
    for folder in folders:
        for name in names:
            found.append(folder / name)
    return found


def existing_candidate_paths(root: Path | None = None, path_env: str | None = None,
                             platform: str | None = None,
                             environ: dict[str, str] | None = None) -> list[Path]:
    """All existing rtlsdr library files in priority order, deduplicated."""
    out: list[Path] = []
    seen: set[str] = set()
    for path in candidate_paths(root, path_env, platform, environ):
        if not path.is_file():
            continue
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    platform = sys.platform if platform is None else platform
    if not platform.startswith("win"):
        name = ctypes.util.find_library("rtlsdr")
        if name:
            p = Path(name)
            key = str(p)
            if key not in seen:
                seen.add(key)
                out.append(p)
    return out


def find_rtlsdr_library(root: Path | None = None, path_env: str | None = None,
                        platform: str | None = None,
                        environ: dict[str, str] | None = None) -> Path | None:
    found = existing_candidate_paths(root, path_env, platform, environ)
    return found[0] if found else None


# name: (argtypes, restype)
_SIGNATURES = {
    "rtlsdr_get_device_count": ([], ctypes.c_uint32),
    "rtlsdr_get_device_name": ([ctypes.c_uint32], ctypes.c_char_p),
    "rtlsdr_get_device_usb_strings": (
        [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p], ctypes.c_int),
    "rtlsdr_open": ([ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32], ctypes.c_int),
    "rtlsdr_close": ([ctypes.c_void_p], ctypes.c_int),
    "rtlsdr_set_sample_rate": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "rtlsdr_get_sample_rate": ([ctypes.c_void_p], ctypes.c_uint32),
    "rtlsdr_set_center_freq": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "rtlsdr_get_center_freq": ([ctypes.c_void_p], ctypes.c_uint32),
    "rtlsdr_set_freq_correction": ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    "rtlsdr_get_tuner_type": ([ctypes.c_void_p], ctypes.c_int),
    "rtlsdr_get_tuner_gains": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
    "rtlsdr_set_tuner_gain_mode": ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    "rtlsdr_set_tuner_gain": ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    "rtlsdr_get_tuner_gain": ([ctypes.c_void_p], ctypes.c_int),
    "rtlsdr_set_agc_mode": ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    "rtlsdr_reset_buffer": ([ctypes.c_void_p], ctypes.c_int),
    "rtlsdr_read_sync": (
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)],
        ctypes.c_int),
}

# Optional (older/odd builds may lack them; we then fall back to read_sync in a thread).
_OPTIONAL_SIGNATURES = {
    "rtlsdr_read_async": (
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int),
    "rtlsdr_cancel_async": ([ctypes.c_void_p], ctypes.c_int),
}

# 0 = the tuner is in use, 1 / 2 = HF goes straight to the ADC. The RTL-SDR Blog release
# switches a V3 to 2 by itself below 24 MHz (and when it is opened).
_DIRECT_SAMPLING_SIGNATURE = ([ctypes.c_void_p], ctypes.c_int)

# void (*rtlsdr_read_async_cb_t)(unsigned char *buf, uint32_t len, void *ctx)
READ_ASYNC_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)


# Only in some builds (the RTL-SDR Blog release has it): checked at load, never required.
_BIAS_TEE_SIGNATURE = ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int)


def iq_from_u8(raw) -> np.ndarray:
    """Interleaved unsigned 8-bit I/Q -> complex64 in about -1..1.

    complex64 is two float32 in memory, so the conversion writes straight
    into the output's float view: two passes and a single allocation.
    """
    data = np.frombuffer(raw, dtype=np.uint8) if isinstance(
        raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8)
    n = len(data) // 2 * 2
    out = np.empty(n // 2, dtype=np.complex64)
    flat = out.view(np.float32)
    np.subtract(data[:n], np.float32(127.5), out=flat)
    flat *= np.float32(1.0 / 127.5)
    return out


def nearest_gain(gains_tenth_db: Iterable[int], gain_db: float) -> int:
    """Closest supported tuner gain (tenths of a dB) to gain_db."""
    gains = list(gains_tenth_db)
    if not gains:
        return int(round(gain_db * 10))
    return min(gains, key=lambda g: abs(g - gain_db * 10))


class RtlSdrLibrary:
    """The loaded librtlsdr with argtypes/restypes bound."""

    def __init__(self, cdll, path: Path | None = None,
                 skipped_paths: list[tuple[Path, str]] | None = None) -> None:
        self.lib = cdll
        self.path = path
        self.skipped_paths: list[tuple[Path, str]] = list(skipped_paths or [])
        missing = []
        for name, (argtypes, restype) in _SIGNATURES.items():
            fn = getattr(cdll, name, None)
            if fn is None:
                missing.append(name)
                continue
            fn.argtypes = argtypes
            fn.restype = restype
        self.has_async = True
        for name, (argtypes, restype) in _OPTIONAL_SIGNATURES.items():
            fn = getattr(cdll, name, None)
            if fn is None:
                self.has_async = False
                continue
            fn.argtypes = argtypes
            fn.restype = restype
        bias = getattr(cdll, "rtlsdr_set_bias_tee", None)
        self.has_bias_tee = bias is not None
        if bias is not None:
            bias.argtypes, bias.restype = _BIAS_TEE_SIGNATURE
        direct = getattr(cdll, "rtlsdr_get_direct_sampling", None)
        self.has_direct_sampling = direct is not None
        if direct is not None:
            direct.argtypes, direct.restype = _DIRECT_SAMPLING_SIGNATURE
        if missing:
            where = path.name if path else "the RTL-SDR library"
            raise RtlSdrError(f"{where} is missing {', '.join(missing)}. "
                              f"Use the RTL-SDR Blog release. {README_HINT}")

    @classmethod
    def _load_one(cls, found: Path, loader: Callable[[str], object] | None = None,
                  skipped_paths: list[tuple[Path, str]] | None = None) -> "RtlSdrLibrary":
        if sys.platform.startswith("win") and hasattr(os, "add_dll_directory") \
                and found.parent.is_dir():
            # Lets older releases find libusb-1.0.dll sitting next to rtlsdr.dll.
            cls._dll_dir_handle = os.add_dll_directory(str(found.parent))
        try:
            cdll = (loader or ctypes.CDLL)(str(found))
        except OSError as exc:
            raise RtlSdrError(
                f"Couldn't load {found.name} ({exc}). Make sure it's the 64-bit "
                f"(x64) build and that 64-bit Python is running. {README_HINT}") from exc
        return cls(cdll, found, skipped_paths=skipped_paths)

    @classmethod
    def load(cls, path: str | os.PathLike | None = None,
             loader: Callable[[str], object] | None = None,
             finder: Callable[[], Path | None] = find_rtlsdr_library,
             *,
             candidates_finder: Callable[[], list[Path]] | None = None) -> "RtlSdrLibrary":
        if path is not None:
            return cls._load_one(Path(path), loader=loader)
        if candidates_finder is not None:
            candidates = list(candidates_finder())
        elif finder is find_rtlsdr_library:
            candidates = existing_candidate_paths()
        else:
            one = finder()
            candidates = [one] if one is not None else []
        if not candidates:
            raise RtlSdrNotFound(
                "rtlsdr.dll not found. Put it in the project's drivers folder "
                f"(or next to main.py). {README_HINT}")
        skipped: list[tuple[Path, str]] = []
        last_exc: Exception | None = None
        for cand in candidates:
            try:
                return cls._load_one(cand, loader=loader, skipped_paths=skipped)
            except RtlSdrError as exc:
                skipped.append((cand, str(exc)))
                last_exc = exc
        if len(skipped) == 1 and last_exc is not None:
            raise last_exc
        summary = "; ".join(f"{p} ({msg})" for p, msg in skipped)
        raise RtlSdrError(
            f"Found {len(skipped)} copies of rtlsdr.dll, but none could be loaded: {summary}")

    def device_count(self) -> int:
        return int(self.lib.rtlsdr_get_device_count())

    def device_name(self, index: int = 0) -> str:
        name = self.lib.rtlsdr_get_device_name(index)
        return name.decode("utf-8", "replace") if name else "RTL-SDR"

    def usb_strings(self, index: int = 0) -> tuple[str, str, str]:
        bufs = [ctypes.create_string_buffer(256) for _ in range(3)]
        if self.lib.rtlsdr_get_device_usb_strings(index, *bufs) != 0:
            return ("", "", "")
        return tuple(b.value.decode("utf-8", "replace") for b in bufs)  # type: ignore[return-value]

    def open(self, index: int = 0) -> "RtlSdrDevice":
        handle = ctypes.c_void_p()
        ret = self.lib.rtlsdr_open(ctypes.byref(handle), index)
        if ret != 0 or not handle.value:
            raise RtlSdrError(
                f"Couldn't open the RTL-SDR (error {ret}). Close other SDR apps "
                "(SDR#, SDR++, rtl_fm) and check the WinUSB driver in Zadig.")
        return RtlSdrDevice(self, handle, index)


def u8_peak(raw) -> tuple[float, float]:
    """(level that 99.9% of the 8-bit samples stay within, share at the limits), both 0..1."""
    hist = np.bincount(np.frombuffer(raw, dtype=np.uint8), minlength=256)
    total = int(hist.sum())
    if total == 0:
        return 0.0, 0.0
    by_level = np.cumsum(hist[128:] + hist[127::-1])     # 0.5, 1.5 ... 127.5 from the center
    level = int(np.searchsorted(by_level, 0.999 * total))
    return (min(level, 127) + 0.5) / 127.5, float(hist[0] + hist[255]) / total


_CONTRAST_FFT = 1024
_CONTRAST_WINDOW = np.hanning(_CONTRAST_FFT).astype(np.float32)


def band_contrast_db(iq: np.ndarray) -> float:
    """Strongest station in the captured band vs its noise floor.

    When the tuner overloads the floor rises faster than the stations, so this drops even
    if nothing clips. It follows the SNR closely and repeats to about 0.3 dB.
    """
    n = len(iq) // _CONTRAST_FFT
    if n == 0:
        return 0.0
    x = iq[: n * _CONTRAST_FFT].reshape(n, _CONTRAST_FFT)[::2] * _CONTRAST_WINDOW
    psd = np.fft.fftshift(np.mean(np.abs(np.fft.fft(x, axis=1)) ** 2, axis=0))
    middle = _CONTRAST_FFT // 2                         # leave out the band edges and DC
    psd = np.concatenate((psd[60:middle - 3], psd[middle + 4:-60])) + 1e-12
    station = np.convolve(psd, np.ones(80) / 80, "valid").max()     # 150 kHz wide
    return float(10 * np.log10(station / np.percentile(psd, 10)))


class RtlSdrDevice:
    # Auto gain while streaming. The tuner's own AGC only looks at its own output and drives
    # the 8-bit ADC into clipping near strong stations, so the gain is set here instead.
    AUTO_MIN_HZ = 28_800_000        # below this only a V4 (R828D) gets here, with its upconverter
    AUTO_START_DB = 29.7
    AUTO_HF_START_DB = 14.4         # a big AM antenna can need almost no gain
    R828D = 6
    AUTO_MAX_DB = 36.4              # above this the tuner itself overloads (measured on a V4)
    AUTO_LESS_ABOVE = 0.92          # 99.9% peak: close to clipping
    AUTO_MORE_BELOW = 0.45          # one gain step is at most about x1.9
    # The V3 has no filters before the tuner, so in a strong signal area it overloads long
    # before the ADC does. There, gain is only added when the reception gets better.
    R820T = 5
    R820T_START_DB = 19.7
    R820T_BETTER_DB = 0.7
    R820T_SCAN_BETTER_DB = 1.5      # a scan keeps the gain of its first hop: be surer
    DIRECT_MAX_HZ = 24_000_000

    def __init__(self, library: RtlSdrLibrary, handle: ctypes.c_void_p, index: int) -> None:
        self._library = library
        self._lib = library.lib
        self._dev = handle
        self.index = index
        self._buf: ctypes.Array | None = None
        self._gains: list[int] | None = None
        self._lock = threading.RLock()      # tuner commands come from two threads
        self._freq_hz = 0
        self._auto = False
        self._streaming = False
        self._auto_gain: int | None = None  # tenths of a dB while the gain is set here
        self._hold = 0                      # USB buffers to skip: captured before the change
        self._hold_buffers = 5
        self._sample: bytes | None = None   # the buffer to measure next
        self._sample_ready = threading.Event()
        self._tuner: int | None = None
        self._tried: set[int] = set()       # directions (+1 / -1) that did not help here
        self._trial: tuple | None = None    # (gain, contrast, direction) before the last try
        self._gain_set = False
        self._manual_gain = 0
        self._scan_gain: int | None = None  # what fit_gain() found at the first hop
        self._gain_direct = False           # direct sampling was on when the gain was set

    def _check(self, ret: int, what: str) -> None:
        if ret < 0:
            raise RtlSdrError(f"RTL-SDR {what} failed (error {ret}).")

    def set_sample_rate(self, hz: int) -> None:
        self._check(self._lib.rtlsdr_set_sample_rate(self._dev, int(hz)), "set sample rate")

    def sample_rate(self) -> int:
        return int(self._lib.rtlsdr_get_sample_rate(self._dev))

    def set_center_freq(self, hz: int) -> None:
        with self._lock:
            was_hf = self._freq_hz < self.AUTO_MIN_HZ
            self._check(self._lib.rtlsdr_set_center_freq(self._dev, int(hz)), "tune")
            self._freq_hz = int(hz)
            if self._gain_set and self._direct_sampling() != self._gain_direct:
                self._apply_gain()          # the driver resets the tuner when it switches
            elif self._streaming and self._auto and (
                    self._auto_gain is None or was_hf != (self._freq_hz < self.AUTO_MIN_HZ)):
                self._start_auto()
            self._tried, self._trial = set(), None
            self._skip_buffers()

    def center_freq(self) -> int:
        return int(self._lib.rtlsdr_get_center_freq(self._dev))

    def set_freq_correction(self, ppm: int) -> None:
        """Crystal error correction in ppm. librtlsdr returns -2 when the value is unchanged."""
        with self._lock:
            ret = self._lib.rtlsdr_set_freq_correction(self._dev, int(ppm))
        if ret not in (0, -2) and ret is not None and ret < 0:
            raise RtlSdrError(f"Couldn't set the ppm correction (error {ret}).")

    @property
    def supports_bias_tee(self) -> bool:
        return bool(getattr(self._library, "has_bias_tee", False))

    def set_bias_tee(self, on: bool) -> None:
        """5 V on the antenna connector (RTL-SDR Blog dongles). Only for powered LNAs/antennas."""
        if not self.supports_bias_tee:
            raise RtlSdrError("This rtlsdr.dll has no bias-tee support (rtlsdr_set_bias_tee).")
        with self._lock:
            self._check(self._lib.rtlsdr_set_bias_tee(self._dev, 1 if on else 0), "bias tee")
        self._bias_on = bool(on)

    def tuner_type(self) -> int:
        if self._tuner is None:
            self._tuner = int(self._lib.rtlsdr_get_tuner_type(self._dev))
        return self._tuner

    def tuner_name(self) -> str:
        return TUNER_NAMES.get(self.tuner_type(), "unknown tuner")

    def tuner_gains(self) -> list[int]:
        """Supported tuner gains in tenths of a dB (e.g. 0, 9, 14, ... 496)."""
        if self._gains is None:
            count = self._lib.rtlsdr_get_tuner_gains(self._dev, None)
            if count <= 0:
                self._gains = []
            else:
                arr = (ctypes.c_int * count)()
                self._lib.rtlsdr_get_tuner_gains(self._dev, arr)
                self._gains = [int(g) for g in arr]
        return list(self._gains)

    def tuner_gains_db(self) -> list[float]:
        return [g / 10 for g in self.tuner_gains()]

    def set_gain(self, auto: bool, gain_db: float = 0.0) -> float | None:
        """Auto or the nearest manual gain. Returns the manual gain in dB.

        Auto is set by _service_gain() while streaming and by fit_gain() for one-off reads
        (scans). Where _sets_own_gain() is False it is the tuner's AGC.
        """
        with self._lock:
            self._auto = bool(auto)
            if not auto:
                self._manual_gain = nearest_gain(self.tuner_gains(), gain_db)
            self._apply_gain()
            self._gain_set = True
            return None if auto else self._manual_gain / 10

    def _direct_sampling(self) -> bool:
        return (self._library.has_direct_sampling
                and int(self._lib.rtlsdr_get_direct_sampling(self._dev)) > 0)

    def _apply_gain(self) -> None:
        self._auto_gain = self._scan_gain = None
        self._gain_direct = self._direct_sampling()
        # The RTL2832's digital AGC is off, except with direct sampling: AM then arrives at
        # about one ADC step, and this is the only gain there is.
        self._lib.rtlsdr_set_agc_mode(self._dev, 1 if self._gain_direct else 0)
        if self._auto:
            self._start_auto()
            return
        self._check(self._lib.rtlsdr_set_tuner_gain_mode(self._dev, 1), "manual gain")
        self._check(self._lib.rtlsdr_set_tuner_gain(self._dev, self._manual_gain), "set gain")

    def gain_note_at(self, hz: int) -> str:
        """Why RF gain does nothing at this frequency ("" where it works)."""
        if (int(hz) < self.DIRECT_MAX_HZ and self._library.has_direct_sampling
                and self.tuner_type() == self.R820T):
            return ("On AM this dongle bypasses its tuner (direct sampling), so RF gain does "
                    "nothing here. The level is set automatically.")
        return ""

    # -- automatic gain -------------------------------------------------------
    def _skip_buffers(self) -> None:
        self._hold = self._hold_buffers
        self._sample = None

    def _sets_own_gain(self) -> bool:
        return bool(self.tuner_gains()) and (
            self._freq_hz >= self.AUTO_MIN_HZ or self.tuner_type() == self.R828D)

    def _start_auto(self) -> None:
        if self._streaming and self._sets_own_gain():
            self._check(self._lib.rtlsdr_set_tuner_gain_mode(self._dev, 1), "auto gain")
            self._tried, self._trial = set(), None
            self._set_auto_gain(self._start_gain())
        else:
            self._auto_gain = None
            self._check(self._lib.rtlsdr_set_tuner_gain_mode(self._dev, 0), "auto gain")

    def _set_auto_gain(self, gain: int) -> None:
        self._check(self._lib.rtlsdr_set_tuner_gain(self._dev, gain), "set gain")
        self._auto_gain = gain
        self._skip_buffers()

    def _service_gain(self) -> None:
        """Measure one buffer: as much gain as fits without overload. Never raises."""
        with self._lock:
            raw, self._sample = self._sample, None
            if raw is not None and self._auto_gain is not None and self._streaming:
                self._adjust_gain(raw)

    def fit_gain(self) -> None:
        """Auto gain for one-off reads (scans): fit it to the frequency just tuned."""
        with self._lock:
            if not self._auto or self._streaming or not self._sets_own_gain():
                return
            r820t = self.tuner_type() == self.R820T
            if self._auto_gain is None:
                self._check(self._lib.rtlsdr_set_tuner_gain_mode(self._dev, 1), "auto gain")
                self._set_auto_gain(self._start_gain())
            elif r820t and self._scan_gain is not None:
                self._tried = {1, -1}           # tried at the first hop; only avoid clipping here
                self._move_auto_gain(self._scan_gain)
            for _ in range(8):
                gain = self._auto_gain
                self.reset_buffer()
                self.read_bytes(32_768)         # captured while the gain changed
                self._adjust_gain(self.read_bytes(131_072))
                if self._auto_gain == gain:
                    break
            if self._scan_gain is None:
                self._scan_gain = self._auto_gain

    def _start_gain(self) -> int:
        start = (self.AUTO_HF_START_DB if self._freq_hz < self.AUTO_MIN_HZ
                 else self.R820T_START_DB if self.tuner_type() == self.R820T else self.AUTO_START_DB)
        return nearest_gain(self.tuner_gains(), start)

    def _adjust_gain(self, raw: bytes) -> None:
        peak, clipped = u8_peak(raw)
        steps = 0
        if peak > self.AUTO_LESS_ABOVE:
            steps = -3 if clipped > 0.1 else -2 if clipped > 0.03 else -1
            self._trial = None
            self._tried.add(1)                  # it clips: no use trying more
        elif self.tuner_type() == self.R820T:
            self._try_gain(iq_from_u8(raw), peak)
            return
        elif peak < self.AUTO_MORE_BELOW:
            steps = 3 if peak < 0.15 else 1
        self._move_auto_gain(self._gain_steps_away(steps))

    def _gain_steps_away(self, steps: int) -> int:
        gains = sorted(self.tuner_gains())
        usable = [g for g in gains if g <= self.AUTO_MAX_DB * 10] or gains[:1]
        now = min(range(len(usable)), key=lambda i: abs(usable[i] - self._auto_gain))
        return usable[max(0, min(len(usable) - 1, now + steps))]

    def _move_auto_gain(self, gain: int) -> None:
        try:
            if gain != self._auto_gain:
                self._set_auto_gain(gain)
        except RtlSdrError:
            pass                        # tried again with the next buffer

    def _try_gain(self, iq: np.ndarray, peak: float) -> None:
        """Try more gain, then less; keep a step only if the reception gets better."""
        if self._trial is None and {1, -1} <= self._tried:
            return                      # settled until the next retune
        contrast = band_contrast_db(iq)
        if self._trial is not None:
            (gain, before, direction), self._trial = self._trial, None
            if contrast < before + (self.R820T_BETTER_DB if self._streaming
                                    else self.R820T_SCAN_BETTER_DB):
                self._tried.add(direction)
                self._move_auto_gain(gain)
                return
            self._tried.add(-direction)         # that's where we came from
        direction = 1 if peak < self.AUTO_MORE_BELOW and 1 not in self._tried else -1
        if direction in self._tried:
            return
        gain = self._gain_steps_away(2 * direction)
        if gain == self._auto_gain:
            self._tried.add(direction)
            return
        self._trial = (self._auto_gain, contrast, direction)
        self._move_auto_gain(gain)

    def _gain_loop(self) -> None:
        while self._streaming:
            if self._sample_ready.wait(0.25):
                self._sample_ready.clear()
                self._service_gain()

    def reset_buffer(self) -> None:
        self._lib.rtlsdr_reset_buffer(self._dev)

    def read_bytes(self, num_bytes: int) -> bytes:
        num_bytes = max(512, num_bytes // 512 * 512)  # USB transfers are 512-byte multiples
        if self._buf is None or len(self._buf) != num_bytes:
            self._buf = (ctypes.c_ubyte * num_bytes)()
        n_read = ctypes.c_int(0)
        ret = self._lib.rtlsdr_read_sync(self._dev, self._buf, num_bytes, ctypes.byref(n_read))
        self._check(ret, "read")
        return bytes(memoryview(self._buf)[: n_read.value])

    def read_iq(self, num_samples: int) -> np.ndarray:
        num_bytes = max(512, 2 * num_samples // 512 * 512)
        if self._buf is None or len(self._buf) != num_bytes:
            self._buf = (ctypes.c_ubyte * num_bytes)()
        n_read = ctypes.c_int(0)
        ret = self._lib.rtlsdr_read_sync(self._dev, self._buf, num_bytes, ctypes.byref(n_read))
        self._check(ret, "read")
        return iq_from_u8(np.frombuffer(self._buf, dtype=np.uint8, count=n_read.value))

    @property
    def supports_async(self) -> bool:
        return bool(getattr(self._library, "has_async", False))

    def read_async(self, callback: Callable[[bytes], None], buf_num: int = 4,
                   buf_len: int = 262_144) -> None:
        """Stream until cancel_async() is called (from another thread).

        librtlsdr keeps buf_num USB transfers in flight, so no samples are lost
        while we process the previous chunk (read_sync loses them). The callback
        runs on a library thread and must be quick; it gets a bytes copy.
        """
        if not self.supports_async:
            raise RtlSdrError("This rtlsdr.dll has no asynchronous read support.")
        buf_len = max(512, buf_len // 512 * 512)

        def _on_buffer(buf, length, _ctx):
            try:
                data = ctypes.string_at(buf, length)
                if self._auto_gain is not None:
                    if self._hold > 0:
                        self._hold -= 1
                    elif self._sample is None:
                        self._sample = data
                        self._sample_ready.set()
                callback(data)
            except Exception:  # never let an exception cross into C
                pass

        self._async_cb = READ_ASYNC_CALLBACK(_on_buffer)  # keep alive while streaming
        # The gain has its own thread: librtlsdr can't take tuner commands inside its callback.
        gain_thread = threading.Thread(target=self._gain_loop, name="rtlsdr-gain", daemon=True)
        with self._lock:
            self._streaming = True
            self._hold_buffers = int(buf_num) + 1
            if self._auto:
                self._start_auto()
        gain_thread.start()
        try:
            ret = self._lib.rtlsdr_read_async(self._dev, self._async_cb, None, int(buf_num), buf_len)
        finally:
            self._streaming = False
            self._sample_ready.set()
            gain_thread.join(2.0)
        if ret < 0:
            raise RtlSdrError(f"RTL-SDR streaming failed (error {ret}).")

    def cancel_async(self) -> None:
        if self.supports_async and self._dev is not None and self._dev.value:
            self._lib.rtlsdr_cancel_async(self._dev)

    def close(self) -> None:
        if self._dev is not None and self._dev.value:
            if getattr(self, "_bias_on", False):      # never leave 5 V on the antenna
                try:
                    self._lib.rtlsdr_set_bias_tee(self._dev, 0)
                except Exception:
                    pass
                self._bias_on = False
            self._lib.rtlsdr_close(self._dev)
        self._dev = ctypes.c_void_p()


def detect_rtlsdr(loader: Callable[[], RtlSdrLibrary] | None = None) -> tuple[bool, str]:
    """Return (dongle_found, human_readable_message). Never raises."""
    try:
        lib = (loader or RtlSdrLibrary.load)()
        count = lib.device_count()
    except RtlSdrError as exc:
        return False, str(exc)
    except Exception as exc:  # defensive: odd DLLs, ctypes surprises
        return False, f"RTL-SDR library problem: {exc}"
    if count <= 0:
        name = lib.path.name if lib.path else "rtlsdr.dll"
        return False, (f"{name} loaded, but no RTL-SDR dongle was found. Plug it in, "
                       "and close other SDR apps.")
    return True, f"Found {lib.device_name(0)} ({count} device{'s' if count > 1 else ''})."
