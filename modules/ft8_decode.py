"""FT8 decoder binding (v3.11.0 test). Receive only.

Loads the ft8_lib-based library (MIT, see third_party/ft8_lib/LICENSE):
ebft8.dll on Windows, libebft8.so on Linux. No new Python packages.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path

import numpy as np

FT8_FS = 12_000
SLOT_S = 15.0
# ft8_lib reports the candidate time about this much after the signal start.
DT_BIAS_S = 0.0   # ft8_lib candidate time ~= signal start, seconds after slot start

_lib = None
_lock = threading.Lock()
_call_lock = threading.Lock()


class _Result(ctypes.Structure):
    _fields_ = [("freq_hz", ctypes.c_float), ("dt_sec", ctypes.c_float), ("score", ctypes.c_float),
                ("snr_db", ctypes.c_float), ("pass_", ctypes.c_int), ("text", ctypes.c_char * 64),
                ("payload", ctypes.c_ubyte * 10)]


def library_names() -> list[str]:
    if sys.platform.startswith("win"):
        return ["ebft8.dll"]
    return ["libebft8.so"]


def library_dirs() -> list[Path]:
    here = Path(__file__).resolve().parent
    dirs = [here / "ft8", here.parent / "third_party" / "ft8_lib" / "build"]
    base = getattr(sys, "_MEIPASS", None)
    if base:
        dirs.insert(0, Path(base) / "modules" / "ft8")
    return dirs


def load_library():
    global _lib
    with _lock:
        if _lib is not None:
            return _lib
        errors = []
        for d in library_dirs():
            for name in library_names():
                p = d / name
                if not p.exists():
                    continue
                try:
                    lib = ctypes.CDLL(str(p))
                except OSError as exc:
                    errors.append(f"{p}: {exc}")
                    continue
                lib.eb_ft8_decode.restype = ctypes.c_int
                lib.eb_ft8_decode.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                                              ctypes.c_int, ctypes.c_int, ctypes.POINTER(_Result), ctypes.c_int]
                lib.eb_ft8_synth.restype = ctypes.c_int
                _lib = lib
                return lib
        raise OSError("FT8 decoder library not found. " + "; ".join(errors))


def decode_slot(audio12k: np.ndarray, passes: int = 3, max_candidates: int = 300,
                min_score: int = 5) -> list[dict]:
    """Decode one slot of 12 kHz mono audio (up to 15 s). Returns dicts."""
    lib = load_library()
    x = np.ascontiguousarray(audio12k, dtype=np.float32)
    n = FT8_FS * 15
    if len(x) < n:
        x = np.concatenate([x, np.zeros(n - len(x), dtype=np.float32)])
    out = (_Result * 100)()
    with _call_lock:   # the C library keeps no global decode state, but stay safe
        count = lib.eb_ft8_decode(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(x),
                                  int(passes), int(max_candidates), int(min_score), out, 100)
    res = []
    for i in range(max(0, count)):
        r = out[i]
        res.append({
            "text": r.text.decode("utf-8", "replace").strip(),
            "freq_hz": float(r.freq_hz),
            "dt": float(r.dt_sec) - DT_BIAS_S - 0.5,   # relative to the nominal 0.5 s start
            "score": float(r.score),
            "pass": int(r.pass_),
        })
    return res


def synth_message(text: str, freq_hz: float, start_s: float, amp: float = 0.1,
                  n: int = FT8_FS * 15) -> np.ndarray:
    """Synthetic FT8 signal (for tests and demo mode)."""
    lib = load_library()
    out = np.zeros(n, dtype=np.float32)
    rc = lib.eb_ft8_synth(text.encode(), ctypes.c_float(freq_hz), ctypes.c_float(start_s),
                          ctypes.c_float(amp), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n)
    if rc != 0:
        raise ValueError(f"cannot encode {text!r}")
    return out


# ---------------------------------------------------------------- messages
import re

_GRID_RE = re.compile(r"^[A-R]{2}[0-9]{2}$")
_NOT_GRID = {"RR73"}


def is_grid(token: str) -> bool:
    t = token.strip().upper()
    return bool(_GRID_RE.match(t)) and t not in _NOT_GRID


def grid_center(grid: str) -> tuple[float, float]:
    g = grid.strip().upper()
    lon = (ord(g[0]) - 65) * 20 + int(g[2]) * 2 - 180 + 1.0
    lat = (ord(g[1]) - 65) * 10 + int(g[3]) - 90 + 0.5
    return lat, lon


def parse_message(text: str) -> dict:
    """Sender call, grid (only a real 4-character grid at the end), CQ flag."""
    t = text.strip()
    parts = t.split()
    info = {"cq": False, "sender": "", "grid": "", "to": ""}
    if not parts:
        return info
    if parts[0] == "CQ":
        info["cq"] = True
        rest = parts[1:]
        # CQ [modifier] CALL [GRID]
        if rest and is_grid(rest[-1]) and len(rest) >= 2:
            info["grid"] = rest[-1].upper()
            rest = rest[:-1]
        if rest:
            info["sender"] = rest[-1]
        return info
    if len(parts) >= 2:
        info["to"] = parts[0]
        info["sender"] = parts[1]
        if len(parts) >= 3 and is_grid(parts[-1]):
            info["grid"] = parts[-1].upper()
    return info


def explain(text: str) -> str:
    info = parse_message(text)
    parts = text.split()
    if info["cq"]:
        s = f"{info['sender'] or 'A station'} is calling CQ"
        if info["grid"]:
            s += f" from grid {info['grid']}"
        return s + "."
    if len(parts) >= 3:
        last = parts[-1]
        who = f"{parts[1]} to {parts[0]}"
        if is_grid(last):
            return f"{who}: sending grid {last.upper()}."
        if last in ("RR73", "RRR"):
            return f"{who}: received, confirmation ({last})."
        if last == "73":
            return f"{who}: best regards, end of contact."
        if re.match(r"^R?[+-][0-9]{2}$", last):
            kind = "signal report" if not last.startswith("R") else "roger, signal report"
            return f"{who}: {kind} {last} dB."
        return f"{who}: {last}."
    return text


def distance_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))
