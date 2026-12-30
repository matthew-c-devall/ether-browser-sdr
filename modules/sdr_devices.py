r"""SDR device layer (v3.8.8): probe results, backend registry, and active SDR selection.

Each kind of radio is an SdrBackend. Part A shipped RTL-SDR; Part B adds
Airspy R2/Mini, Airspy HF+, HackRF One, and SDRplay (all direct ctypes, marked
experimental / untested on real hardware), plus honest "not supported yet"
listings for other common SDRs.

States (ProbeResult.state):

* driver_missing      the driver library file was not found anywhere
* driver_load_failed  the file was found but could not be loaded
* no_device           the driver loaded, but no SDR of this kind was detected
* open_failed         an SDR was detected but could not be opened
* ready               the SDR opened and closed again cleanly
* not_supported       listed for awareness with an official maker link

Nothing here imports Qt, and SdrBackend.probe() never raises.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


def dll_bitness(path: str | os.PathLike) -> str | None:
    """'x64', 'x86', 'arm64' or None: read the PE header without loading the file."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
            if len(head) < 64 or head[:2] != b"MZ":
                return None
            pe_off = int.from_bytes(head[0x3C:0x40], "little")
            fh.seek(pe_off)
            sig = fh.read(6)
        if sig[:4] != b"PE\0\0":
            return None
        machine = int.from_bytes(sig[4:6], "little")
        return {0x8664: "x64", 0x14C: "x86", 0xAA64: "arm64"}.get(machine, hex(machine))
    except OSError:
        return None


def python_is_64bit() -> bool:
    return sys.maxsize > 2**32


from modules import rtlsdr_source  # noqa: E402
from modules import sdr_backends as sb  # noqa: E402
from modules.rtlsdr_source import (  # noqa: E402
    RtlSdrError,
    RtlSdrLibrary,
    RtlSdrNotFound,
    candidate_paths,
)
from modules.wbfm import OFFSET_HZ
from modules.settings import Settings  # noqa: E402

DRIVER_MISSING = "driver_missing"
DRIVER_LOAD_FAILED = "driver_load_failed"
NO_DEVICE = "no_device"
OPEN_FAILED = "open_failed"
READY = "ready"
NOT_SUPPORTED = "not_supported"

STATES = (DRIVER_MISSING, DRIVER_LOAD_FAILED, NO_DEVICE, OPEN_FAILED, READY, NOT_SUPPORTED)

STATE_TITLES = {
    DRIVER_MISSING: "Driver file missing",
    DRIVER_LOAD_FAILED: "Driver file found but won't load",
    NO_DEVICE: "No SDR detected",
    OPEN_FAILED: "SDR detected but can't be opened",
    READY: "Ready",
    NOT_SUPPORTED: "Not supported yet",
}

SELECTED_BACKEND_KEY = "selected_sdr_backend"
SAVED_DLL_PATHS_KEY = "sdr_dll_paths"


@dataclass
class ProbeResult:
    backend_id: str
    backend_name: str
    state: str
    message: str
    library_path: Path | None = None
    devices: list[str] = field(default_factory=list)
    searched: list[Path] = field(default_factory=list)
    detail: str = ""
    experimental: bool = False
    skipped_paths: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def title(self) -> str:
        return STATE_TITLES.get(self.state, self.state)

    @property
    def ready(self) -> bool:
        return self.state == READY


class SdrBackend:
    """Base class for one kind of SDR. Subclasses implement probe()."""

    id = "base"
    name = "SDR"
    experimental = False
    supported = True
    can_download = False
    can_choose_dll = False
    show_zadig = False
    dll_label = ""
    official_url = ""
    official_label = ""
    license_text = ""
    capabilities_note = ""
    usable_hz = 1_600_000       # captured bandwidth without the edges (Monitor's window)
    fm_offset_hz = OFFSET_HZ    # preferred distance between an FM station and the center

    def probe(self, try_open: bool = True, saved_path: str | None = None) -> ProbeResult:  # pragma: no cover
        raise NotImplementedError

    def make_library_factory(self, saved_path: str | None = None) -> Callable[[], object]:
        raise NotImplementedError(f"{self.name} is not supported yet.")


def _dedup_paths(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p not in out:
            out.append(p)
    return out


def _searched_paths() -> list[Path]:
    try:
        return _dedup_paths(list(candidate_paths()))
    except Exception:
        return []


def _format_skipped(skipped: list[tuple[Path, str]]) -> str:
    if not skipped:
        return ""
    parts = [f"{p} ({msg})" for p, msg in skipped]
    return "Skipped earlier copies that couldn't load: " + "; ".join(parts)


class RtlSdrBackend(SdrBackend):
    """RTL-SDR dongles through rtlsdr.dll (RTL-SDR Blog build on Windows)."""

    id = "rtlsdr"
    name = "RTL-SDR (RTL-SDR Blog V3/V4 and other RTL2832U dongles)"
    experimental = False
    supported = True
    can_download = True
    can_choose_dll = True
    show_zadig = True
    dll_label = "rtlsdr.dll"
    official_url = "https://github.com/rtlsdrblog/rtl-sdr-blog/releases/tag/V1.4.1"
    official_label = "RTL-SDR Blog V1.4.1"
    license_text = "GPL-2.0"
    capabilities_note = "Covers FM (88-108 MHz) and AM (RTL-SDR Blog V4 / direct sampling). Supports ppm and bias-tee."

    def __init__(self, finder: Callable[[], Path | None] | None = None,
                 loader: Callable[[str], object] | None = None,
                 library_factory: Callable[[], RtlSdrLibrary] | None = None,
                 candidates_finder: Callable[[], list[Path]] | None = None) -> None:
        self.finder = finder
        self.loader = loader
        self.library_factory = library_factory
        self.candidates_finder = candidates_finder

    def _find(self) -> Path | None:
        return (self.finder or rtlsdr_source.find_rtlsdr_library)()

    def _load(self) -> RtlSdrLibrary:
        if self.library_factory is not None:
            return self.library_factory()
        if self.candidates_finder is not None:
            return RtlSdrLibrary.load(loader=self.loader, candidates_finder=self.candidates_finder)
        if self.finder is not None:
            return RtlSdrLibrary.load(loader=self.loader, finder=self.finder)
        return RtlSdrLibrary.load(loader=self.loader)

    def make_library_factory(self, saved_path: str | None = None) -> Callable[[], RtlSdrLibrary]:
        return self._load

    def probe(self, try_open: bool = True, saved_path: str | None = None) -> ProbeResult:
        searched = _searched_paths()

        def result(state: str, message: str, **kw) -> ProbeResult:
            return ProbeResult(self.id, self.name, state, message,
                               searched=searched, experimental=self.experimental, **kw)

        try:
            lib = self._load()
        except RtlSdrNotFound as exc:
            return result(
                DRIVER_MISSING,
                "rtlsdr.dll was not found. Download the official RTL-SDR Blog driver below, "
                "or choose an existing rtlsdr.dll file.",
                detail=str(exc))
        except RtlSdrError as exc:
            found = self._find() if self.library_factory is None else None
            bits = dll_bitness(found) if found is not None else None
            hint = ""
            if bits == "x86" and python_is_64bit():
                hint = (" That file is 32-bit (x86), while Ether Browser is 64-bit. "
                        "Use the x64/rtlsdr.dll file instead.")
            return result(
                DRIVER_LOAD_FAILED,
                "An rtlsdr.dll file was found, but Windows could not load it." + hint,
                library_path=found, detail=str(exc))
        except Exception as exc:
            return result(
                DRIVER_LOAD_FAILED,
                "The RTL-SDR driver could not be loaded.",
                detail=f"{type(exc).__name__}: {exc}")

        path = getattr(lib, "path", None)
        skipped = list(getattr(lib, "skipped_paths", []) or [])
        skip_note = _format_skipped(skipped)

        try:
            count = int(lib.device_count())
        except Exception as exc:
            return result(
                DRIVER_LOAD_FAILED,
                "rtlsdr.dll loaded, but asking it for devices failed.",
                library_path=path, detail=f"{type(exc).__name__}: {exc}",
                skipped_paths=skipped)

        if count <= 0:
            msg = ("No RTL-SDR dongle is detected. Plug it in, wait a couple of seconds, "
                   "and click Retry. If it is already plugged in, install the WinUSB driver "
                   "with Zadig (steps below).")
            if path is not None:
                msg += f" (Using {path})"
            return result(NO_DEVICE, msg, library_path=path, detail=skip_note, skipped_paths=skipped)

        names = []
        for i in range(count):
            try:
                names.append(lib.device_name(i))
            except Exception:
                names.append(f"RTL-SDR #{i}")

        if not try_open:
            detail = f"Driver file: {path}" if path else ""
            if skip_note:
                detail = (detail + " | " + skip_note).strip(" |")
            return result(READY, f"Found {names[0]}.", library_path=path, devices=names,
                          detail=detail, skipped_paths=skipped)

        try:
            dev = lib.open(0)
        except RtlSdrError as exc:
            return result(
                OPEN_FAILED,
                f"Found {names[0]}, but it couldn't be opened. Close other SDR programs "
                "(SDR#, SDR++, rtl_fm) and check that the WinUSB driver is installed with Zadig.",
                library_path=path, devices=names, detail=str(exc), skipped_paths=skipped)
        except Exception as exc:
            return result(
                OPEN_FAILED,
                f"Found {names[0]}, but opening it failed.",
                library_path=path, devices=names, detail=f"{type(exc).__name__}: {exc}",
                skipped_paths=skipped)

        try:
            tuner = dev.tuner_name()
        except Exception:
            tuner = ""
        finally:
            try:
                dev.close()
            except Exception:
                pass

        label = f"{names[0]} ({tuner})" if tuner else names[0]
        detail = f"Driver file: {path}" if path else ""
        if skip_note:
            detail = (detail + " | " + skip_note).strip(" |")
        return result(READY, f"Ready: {label}.", library_path=path, devices=names,
                      detail=detail, skipped_paths=skipped)


class _GenericCtypesBackend(SdrBackend):
    """Shared probe/load flow for Airspy R2/Mini, Airspy HF+, HackRF One, and SDRplay."""

    experimental = True
    supported = True
    lib_cls: type = object
    candidates_fn: Callable[..., list[Path]] = staticmethod(lambda saved_path=None: [])
    missing_hint: str = ""
    no_device_hint: str = ""
    open_failed_hint: str = ""

    def __init__(self, loader: Callable[[str], object] | None = None,
                 library_factory: Callable[[], object] | None = None,
                 candidates_finder: Callable[[], list[Path]] | None = None) -> None:
        self.loader = loader
        self.library_factory = library_factory
        self.candidates_finder = candidates_finder

    def _load(self, saved_path: str | None = None):
        if self.library_factory is not None:
            return self.library_factory()
        if self.candidates_finder is not None:
            return self.lib_cls.load(loader=self.loader, candidates_finder=self.candidates_finder)
        return self.lib_cls.load(loader=self.loader, saved_path=saved_path)

    def make_library_factory(self, saved_path: str | None = None) -> Callable[[], object]:
        return lambda: self._load(saved_path=saved_path)

    def probe(self, try_open: bool = True, saved_path: str | None = None) -> ProbeResult:
        try:
            searched = _dedup_paths(list(self.candidates_fn(saved_path=saved_path)))
        except Exception:
            searched = []

        def result(state: str, message: str, **kw) -> ProbeResult:
            return ProbeResult(self.id, self.name, state, message,
                               searched=searched, experimental=self.experimental, **kw)

        try:
            lib = self._load(saved_path=saved_path)
        except RtlSdrNotFound as exc:
            return result(DRIVER_MISSING, self.missing_hint, detail=str(exc))
        except RtlSdrError as exc:
            return result(
                DRIVER_LOAD_FAILED,
                f"{self.dll_label} was found, but could not be loaded.",
                detail=str(exc))
        except Exception as exc:
            return result(
                DRIVER_LOAD_FAILED,
                f"{self.name} driver could not be loaded.",
                detail=f"{type(exc).__name__}: {exc}")

        path = getattr(lib, "path", None)
        skipped = list(getattr(lib, "skipped_paths", []) or [])
        skip_note = _format_skipped(skipped)

        try:
            count = int(lib.device_count())
        except Exception as exc:
            return result(
                DRIVER_LOAD_FAILED,
                f"{self.dll_label} loaded, but asking it for devices failed.",
                library_path=path, detail=f"{type(exc).__name__}: {exc}",
                skipped_paths=skipped)

        if count <= 0:
            msg = self.no_device_hint
            if path is not None:
                msg += f" (Using {path})"
            return result(NO_DEVICE, msg, library_path=path, detail=skip_note, skipped_paths=skipped)

        names = []
        for i in range(count):
            try:
                names.append(lib.device_name(i))
            except Exception:
                names.append(f"{self.name} #{i}")

        if not try_open:
            detail = f"Driver file: {path}" if path else ""
            if skip_note:
                detail = (detail + " | " + skip_note).strip(" |")
            return result(READY, f"Found {names[0]} (experimental).", library_path=path,
                          devices=names, detail=detail, skipped_paths=skipped)

        try:
            dev = lib.open(0)
        except RtlSdrError as exc:
            return result(
                OPEN_FAILED,
                f"Found {names[0]}, but it couldn't be opened. {self.open_failed_hint}",
                library_path=path, devices=names, detail=str(exc), skipped_paths=skipped)
        except Exception as exc:
            return result(
                OPEN_FAILED,
                f"Found {names[0]}, but opening it failed.",
                library_path=path, devices=names, detail=f"{type(exc).__name__}: {exc}",
                skipped_paths=skipped)

        try:
            tuner = dev.tuner_name()
        except Exception:
            tuner = ""
        finally:
            try:
                dev.close()
            except Exception:
                pass

        label = f"{names[0]} ({tuner})" if tuner else names[0]
        detail = f"Driver file: {path}" if path else ""
        if skip_note:
            detail = (detail + " | " + skip_note).strip(" |")
        return result(READY, f"Ready (experimental): {label}.", library_path=path,
                      devices=names, detail=detail, skipped_paths=skipped)


class AirspyBackend(_GenericCtypesBackend):
    id = "airspy"
    name = "Airspy R2 / Mini"
    can_download = True
    can_choose_dll = True
    show_zadig = False
    dll_label = "airspy.dll"
    official_url = "https://github.com/airspy/airspyone_host/releases/tag/v1.0.10"
    official_label = "airspyone_host v1.0.10"
    license_text = "BSD-3-Clause (libairspy); bundles LGPL-2.1 libusb-1.0.dll and pthreadVC2.dll"
    capabilities_note = (
        "Tunes 24-1750 MHz (FM broadcast works; AM broadcast needs an upconverter such as SpyVerter). "
        "Resamples 2.5/3.0 Msps to 1.92 Msps. Automatic or manual gain (22 linearity steps) and "
        "4.5 V bias-tee; no ppm control."
    )
    lib_cls = sb.AirspyLibrary
    candidates_fn = staticmethod(sb.airspy_candidate_paths)
    missing_hint = (
        "airspy.dll was not found. Download the official Airspy v1.0.10 Windows driver below, "
        "or choose an existing airspy.dll file."
    )
    no_device_hint = (
        "No Airspy R2/Mini is detected. Plug it in, wait a couple of seconds, and click Retry."
    )
    open_failed_hint = "Close other SDR programs (SDR#, SDR++) and check the USB driver."


class AirspyHfBackend(_GenericCtypesBackend):
    id = "airspyhf"
    name = "Airspy HF+ (Dual Port / Discovery)"
    can_download = False
    can_choose_dll = True
    show_zadig = False
    dll_label = "airspyhf.dll"
    official_url = "https://github.com/airspy/airspyhf"
    official_label = "airspy/airspyhf (and SDR# package)"
    license_text = "BSD-3-Clause (libairspyhf)"
    capabilities_note = (
        "Tunes 9 kHz-31 MHz and 60-260 MHz (covers both AM and FM broadcast). "
        "Receives about 0.75 MHz at a time, so the RF waterfall is empty beyond that. "
        "Automatic or manual gain (0-48 dB) on AM and shortwave; on FM the radio always sets "
        "its own gain. No bias-tee or ppm control."
    )
    usable_hz = sb.AIRSPYHF_USABLE_HZ
    fm_offset_hz = sb.AIRSPYHF_FM_OFFSET_HZ
    lib_cls = sb.AirspyHfLibrary
    candidates_fn = staticmethod(sb.airspyhf_candidate_paths)
    missing_hint = (
        "airspyhf.dll was not found. Airspy HF+ has no standalone Windows DLL zip on GitHub; "
        "get airspyhf.dll from the official SDR# package or build from airspy/airspyhf, "
        "then choose the file below."
    )
    no_device_hint = "No Airspy HF+ is detected. Plug it in and click Retry."
    open_failed_hint = "Close other SDR programs (SDR#, SDR++) and check USB."


class HackRfBackend(_GenericCtypesBackend):
    id = "hackrf"
    name = "HackRF One"
    can_download = False
    can_choose_dll = True
    show_zadig = True
    dll_label = "hackrf.dll"
    official_url = "https://github.com/greatscottgadgets/hackrf/releases"
    official_label = "Great Scott Gadgets HackRF"
    license_text = "GPL-2.0 (HackRF host software)"
    capabilities_note = (
        "Tunes 1 MHz-6 GHz (covers FM broadcast and upper AM 1000-1700 kHz; below 1 MHz is out of range). "
        "Signed 8-bit IQ at 2.0 Msps resampled to 1.92 Msps. Manual LNA/VGA gain and 3.3 V antenna power; no ppm."
    )
    lib_cls = sb.HackRfLibrary
    candidates_fn = staticmethod(sb.hackrf_candidate_paths)
    missing_hint = (
        "hackrf.dll was not found. Great Scott Gadgets does not publish a standalone Windows DLL zip; "
        "install Radioconda (per HackRF docs) or choose an existing 64-bit hackrf.dll below."
    )
    no_device_hint = (
        "No HackRF One is detected. Plug it in and click Retry. If plugged in, check WinUSB in Zadig."
    )
    open_failed_hint = "Close other SDR programs and check the WinUSB driver in Zadig."


class SdrPlayBackend(_GenericCtypesBackend):
    id = "sdrplay"
    name = "SDRplay (RSP1 / RSP1A / RSP1B / RSP2 / RSPduo / RSPdx)"
    can_download = False
    can_choose_dll = True
    show_zadig = False
    dll_label = "sdrplay_api.dll"
    official_url = "https://www.sdrplay.com/api/"
    official_label = "SDRplay Hardware API v3"
    license_text = "Proprietary (SDRplay Hardware API v3)"
    capabilities_note = (
        "Tunes 1 kHz-2 GHz (covers both AM and FM broadcast). 14-bit IQ at 3.84 Msps decimated to 1.92 Msps. "
        "Supports AGC, manual gain (LNA and IF together), and ppm; bias-tee is not enabled."
    )
    lib_cls = sb.SdrPlayLibrary
    candidates_fn = staticmethod(sb.sdrplay_candidate_paths)
    missing_hint = (
        "sdrplay_api.dll was not found. SDRplay's driver is proprietary: download and run the official "
        "SDRplay Hardware API v3 installer from sdrplay.com/api, then click Retry (or choose sdrplay_api.dll)."
    )
    no_device_hint = (
        "SDRplay API v3 loaded, but no RSP device was detected. Plug it in, verify the SDRplay API "
        "service is running, and click Retry."
    )
    open_failed_hint = "Close SDRconnect / SDRuno and verify the SDRplay API service is running."


class UnsupportedSdrBackend(SdrBackend):
    """Common SDR listed honestly as not supported yet, with an official maker link."""

    experimental = False
    supported = False
    can_download = False
    can_choose_dll = False
    show_zadig = False

    def __init__(self, backend_id: str, name: str, maker: str, url: str, note: str = "") -> None:
        self.id = backend_id
        self.name = name
        self.maker = maker
        self.official_url = url
        self.official_label = maker
        self.capabilities_note = note

    def probe(self, try_open: bool = True, saved_path: str | None = None) -> ProbeResult:
        msg = (f"{self.name} is not supported in Ether Browser yet. "
               f"Official maker page: {self.official_url}")
        return ProbeResult(
            self.id, self.name, NOT_SUPPORTED, msg,
            detail=self.capabilities_note, experimental=False)


UNSUPPORTED_SDRS: tuple[tuple[str, str, str, str, str], ...] = (
    ("plutosdr", "PlutoSDR (ADALM-PLUTO)", "Analog Devices",
     "https://wiki.analog.com/university/tools/pluto",
     "Requires libiio / PlutoSDR backend (planned for a later release)."),
    ("limesdr", "LimeSDR (Mini / USB)", "Lime Microsystems",
     "https://limemicro.com/products/boards/limesdr/",
     "Requires LimeSuite backend (planned for a later release)."),
    ("usrp", "USRP (Ettus Research)", "NI / Ettus Research",
     "https://www.ettus.com/products/",
     "Requires UHD backend (planned for a later release)."),
    ("bladerf", "BladeRF (Nuand)", "Nuand",
     "https://www.nuand.com/bladerf-2-0-micro/",
     "Requires libbladeRF backend (planned for a later release)."),
    ("funcube", "FUNcube Dongle (Pro / Pro+)", "FUNcube",
     "https://www.funcubedongle.com/",
     "Uses USB audio + HID control (planned for a later release)."),
)


_BACKENDS: list[SdrBackend] = []


def _default_backends() -> list[SdrBackend]:
    items: list[SdrBackend] = [
        RtlSdrBackend(),
        AirspyBackend(),
        AirspyHfBackend(),
        HackRfBackend(),
        SdrPlayBackend(),
    ]
    for bid, name, maker, url, note in UNSUPPORTED_SDRS:
        items.append(UnsupportedSdrBackend(bid, name, maker, url, note))
    return items


def register_backend(backend: SdrBackend) -> None:
    """Add a radio type to SDR Setup (replaces one with the same id)."""
    backends()
    for i, b in enumerate(_BACKENDS):
        if b.id == backend.id:
            _BACKENDS[i] = backend
            return
    _BACKENDS.append(backend)


def backends() -> list[SdrBackend]:
    if not _BACKENDS:
        _BACKENDS.extend(_default_backends())
    return list(_BACKENDS)


def backend_by_id(backend_id: str) -> SdrBackend | None:
    for b in backends():
        if b.id == backend_id:
            return b
    return None


def saved_dll_path(backend_id: str, settings: Settings | None = None) -> str | None:
    st = settings if settings is not None else Settings()
    paths = st.get(SAVED_DLL_PATHS_KEY, {})
    if isinstance(paths, dict):
        val = paths.get(backend_id)
        return str(val) if val else None
    return None


def set_saved_dll_path(backend_id: str, path: str | Path, settings: Settings | None = None) -> bool:
    st = settings if settings is not None else Settings()
    paths = dict(st.get(SAVED_DLL_PATHS_KEY, {}) or {})
    paths[backend_id] = str(path)
    return st.set(SAVED_DLL_PATHS_KEY, paths)


def selected_backend_id(settings: Settings | None = None) -> str:
    st = settings if settings is not None else Settings()
    val = st.get(SELECTED_BACKEND_KEY, "")
    return str(val) if val else ""


def set_selected_backend_id(backend_id: str, settings: Settings | None = None) -> bool:
    st = settings if settings is not None else Settings()
    return st.set(SELECTED_BACKEND_KEY, str(backend_id))


def probe_all(try_open: bool = True, settings: Settings | None = None) -> list[ProbeResult]:
    st = settings if settings is not None else Settings()
    results = []
    for b in backends():
        try:
            if isinstance(b, _GenericCtypesBackend):
                results.append(b.probe(try_open=try_open, saved_path=saved_dll_path(b.id, st)))
            else:
                results.append(b.probe(try_open=try_open))
        except Exception as exc:  # a backend must never break setup
            results.append(ProbeResult(b.id, b.name, DRIVER_LOAD_FAILED,
                                       "This device type couldn't be checked.",
                                       detail=f"{type(exc).__name__}: {exc}",
                                       experimental=b.experimental))
    return results


def any_ready(results: list[ProbeResult]) -> bool:
    return any(r.ready for r in results)


def choose_active_backend(results: list[ProbeResult], preferred_id: str = "") -> ProbeResult | None:
    """Pick the active ready SDR: user's explicit choice if ready, else RTL-SDR, else first ready."""
    ready = [r for r in results if r.ready]
    if not ready:
        return None
    if preferred_id:
        for r in ready:
            if r.backend_id == preferred_id:
                return r
    for r in ready:
        if r.backend_id == "rtlsdr":
            return r
    return ready[0]


def active_library_factory(settings: Settings | None = None) -> Callable[[], object]:
    """Return the Library loader for the user's selected SDR (defaults to RTL-SDR)."""
    st = settings if settings is not None else Settings()
    pref = selected_backend_id(st)
    if pref and pref != "rtlsdr":
        b = backend_by_id(pref)
        if b is not None and b.supported:
            return b.make_library_factory(saved_path=saved_dll_path(pref, st))
    return RtlSdrLibrary.load


def active_window(settings: Settings | None = None) -> tuple[int, int]:
    """(captured bandwidth, preferred station offset) in Hz of the user's selected SDR."""
    b = backend_by_id(selected_backend_id(settings) or "rtlsdr") or SdrBackend
    return int(b.usable_hz), int(b.fm_offset_hz)


def detect_active_sdr(settings: Settings | None = None) -> tuple[bool, str]:
    """Check whether the active SDR (selected backend, or RTL-SDR default) is connected."""
    st = settings if settings is not None else Settings()
    pref = selected_backend_id(st)
    if pref and pref != "rtlsdr":
        b = backend_by_id(pref)
        if b is not None and b.supported:
            res = b.probe(try_open=False, saved_path=saved_dll_path(pref, st))
            if res.ready:
                label = res.devices[0] if res.devices else b.name
                return True, f"{label} (experimental)" if b.experimental else label
            return False, res.message
    return rtlsdr_source.detect_rtlsdr()
