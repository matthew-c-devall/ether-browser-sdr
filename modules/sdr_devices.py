r"""SDR device layer (v3.8.7): one probe result per radio type, for SDR Setup.

The rest of the app keeps using ``modules.rtlsdr_source`` directly. This module
sits beside it and answers one question for the setup screen: *what state is
this kind of SDR in right now?* Each kind of radio is an :class:`SdrBackend`.
Part A ships the RTL-SDR backend; Part B can register more (Airspy, HackRF,
SDRplay, network radios) with :func:`register_backend` and they show up in the
same device list with the same states.

States (``ProbeResult.state``):

* ``driver_missing``      the driver library file was not found anywhere
* ``driver_load_failed``  the file was found but could not be loaded
* ``no_device``           the driver loaded, but no SDR of this kind was detected
* ``open_failed``         an SDR was detected but could not be opened
                          (WinUSB not installed, or another program is using it)
* ``ready``               the SDR opened and closed again cleanly

Nothing here imports Qt, and :meth:`SdrBackend.probe` never raises.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from modules import rtlsdr_source
from modules.rtlsdr_source import (
    RtlSdrError,
    RtlSdrLibrary,
    RtlSdrNotFound,
    candidate_paths,
)

DRIVER_MISSING = "driver_missing"
DRIVER_LOAD_FAILED = "driver_load_failed"
NO_DEVICE = "no_device"
OPEN_FAILED = "open_failed"
READY = "ready"

STATES = (DRIVER_MISSING, DRIVER_LOAD_FAILED, NO_DEVICE, OPEN_FAILED, READY)

STATE_TITLES = {
    DRIVER_MISSING: "Driver file missing",
    DRIVER_LOAD_FAILED: "Driver file found but won't load",
    NO_DEVICE: "No SDR detected",
    OPEN_FAILED: "SDR detected but can't be opened",
    READY: "Ready",
}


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

    @property
    def title(self) -> str:
        return STATE_TITLES.get(self.state, self.state)

    @property
    def ready(self) -> bool:
        return self.state == READY


class SdrBackend:
    """Base class for one kind of SDR. Subclasses implement :meth:`probe`."""

    id = "base"
    name = "SDR"
    experimental = False

    def probe(self, try_open: bool = True) -> ProbeResult:  # pragma: no cover - interface
        raise NotImplementedError


def _searched_paths() -> list[Path]:
    try:
        out: list[Path] = []
        for p in candidate_paths():
            if p not in out:
                out.append(p)
        return out
    except Exception:
        return []


class RtlSdrBackend(SdrBackend):
    """RTL-SDR dongles through rtlsdr.dll (RTL-SDR Blog build on Windows)."""

    id = "rtlsdr"
    name = "RTL-SDR (RTL-SDR Blog V3/V4 and other RTL2832U dongles)"

    def __init__(self, finder: Callable[[], Path | None] | None = None,
                 loader: Callable[[str], object] | None = None,
                 library_factory: Callable[[], RtlSdrLibrary] | None = None) -> None:
        self.finder = finder
        self.loader = loader
        self.library_factory = library_factory

    def _find(self) -> Path | None:
        return (self.finder or rtlsdr_source.find_rtlsdr_library)()

    def _load(self) -> RtlSdrLibrary:
        if self.library_factory is not None:
            return self.library_factory()
        return RtlSdrLibrary.load(loader=self.loader, finder=self._find)

    def probe(self, try_open: bool = True) -> ProbeResult:
        searched = _searched_paths()

        def result(state: str, message: str, **kw) -> ProbeResult:
            return ProbeResult(self.id, self.name, state, message, searched=searched, **kw)

        try:
            lib = self._load()
        except RtlSdrNotFound as exc:
            return result(DRIVER_MISSING,
                          "rtlsdr.dll was not found. Download it below, or choose a copy you "
                          "already have.", detail=str(exc))
        except RtlSdrError as exc:
            path = None
            try:
                path = self._find()
            except Exception:
                pass
            return result(DRIVER_LOAD_FAILED,
                          "rtlsdr.dll was found, but it couldn't be loaded. It may be the "
                          "32-bit (x86) file, damaged, or blocked. Downloading the official "
                          "64-bit driver again usually fixes this.",
                          library_path=path, detail=str(exc))
        except Exception as exc:  # odd DLLs, ctypes surprises
            return result(DRIVER_LOAD_FAILED,
                          "rtlsdr.dll was found, but it couldn't be loaded.",
                          detail=f"{type(exc).__name__}: {exc}")

        path = lib.path
        try:
            count = lib.device_count()
        except Exception as exc:
            return result(DRIVER_LOAD_FAILED,
                          "rtlsdr.dll loaded, but it didn't answer like an RTL-SDR driver.",
                          library_path=path, detail=f"{type(exc).__name__}: {exc}")
        if count <= 0:
            return result(NO_DEVICE,
                          "The RTL-SDR driver loaded, but no RTL-SDR was detected. Plug the "
                          "dongle in (directly, not through a hub if you can), unplug and "
                          "replug it, then click Retry. If it is plugged in and still not "
                          "detected, check the WinUSB steps below.", library_path=path)

        names = []
        for i in range(count):
            try:
                names.append(lib.device_name(i))
            except Exception:
                names.append(f"RTL-SDR #{i}")
        plural = "s" if count > 1 else ""

        if not try_open:
            return result(READY, f"Detected {names[0]} ({count} device{plural}). "
                          "Ether Browser is using it right now.",
                          library_path=path, devices=names)

        try:
            dev = lib.open(0)
        except RtlSdrError as exc:
            return result(OPEN_FAILED,
                          f"{names[0]} was detected, but it couldn't be opened. Either the "
                          "WinUSB driver isn't installed for it yet (see the Zadig steps below), "
                          "or another program such as SDR#, SDR++ or another copy of Ether "
                          "Browser is using it. Close other SDR programs, then click Retry.",
                          library_path=path, devices=names, detail=str(exc))
        except Exception as exc:
            return result(OPEN_FAILED, f"{names[0]} was detected, but it couldn't be opened.",
                          library_path=path, devices=names, detail=f"{type(exc).__name__}: {exc}")
        try:
            dev.close()
        except Exception:
            pass
        return result(READY, f"Ready: {names[0]} ({count} device{plural}).",
                      library_path=path, devices=names)


_BACKENDS: list[SdrBackend] = []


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
        _BACKENDS.append(RtlSdrBackend())
    return list(_BACKENDS)


def backend_by_id(backend_id: str) -> SdrBackend | None:
    for b in backends():
        if b.id == backend_id:
            return b
    return None


def probe_all(try_open: bool = True) -> list[ProbeResult]:
    results = []
    for b in backends():
        try:
            results.append(b.probe(try_open=try_open))
        except Exception as exc:  # a backend must never break setup
            results.append(ProbeResult(b.id, b.name, DRIVER_LOAD_FAILED,
                                       "This device type couldn't be checked.",
                                       detail=f"{type(exc).__name__}: {exc}"))
    return results


def any_ready(results: list[ProbeResult]) -> bool:
    return any(r.ready for r in results)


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
