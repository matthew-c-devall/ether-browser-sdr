"""Scan-to-scan comparison, the "\u0394 dB" column (v3.8.6)."""

from __future__ import annotations

NEW = "NEW"
NONE = "--"
COLUMN_TITLE = "\u0394 dB"
PREVIOUS = "__previous__"


def _is_am(rec: dict) -> bool:
    return rec.get("band") == "am" or rec.get("mode") == "am"


def _tol(rec: dict) -> float:
    return 0.0005 if _is_am(rec) else 0.05


def previous_scan(current: dict | None, current_path, scans: list[dict]) -> dict | None:
    """The next older saved scan of the same band (scans are {path, record}, any order)."""
    if not current:
        return None
    when = str(current.get("timestamp_iso", ""))
    older = [s["record"] for s in scans
             if str(s["path"]) != str(current_path) and _is_am(s["record"]) == _is_am(current)
             and str(s["record"].get("timestamp_iso", "")) <= when]
    return max(older, key=lambda r: str(r.get("timestamp_iso", ""))) if older else None


def delta(current: dict | None, other: dict | None, freq_mhz: float, snr_db) -> object:
    """float dB change, NEW (not in the other scan) or NONE (not comparable)."""
    if not current or not other or snr_db is None or _is_am(current) != _is_am(other):
        return NONE
    tol = _tol(current)
    for s in other.get("stations", []) or []:
        if abs(float(s.get("freq_mhz", 0)) - float(freq_mhz)) < tol:
            old = s.get("snr_db")
            return NONE if old is None else round(float(snr_db) - float(old), 1)
    lo, hi = other.get("start_mhz"), other.get("end_mhz")
    if lo is not None and hi is not None and not float(lo) - tol <= float(freq_mhz) <= float(hi) + tol:
        return NONE           # the other scan never covered this frequency
    return NEW


def delta_text(value) -> str:
    return value if isinstance(value, str) else f"{value:+.1f}"


def sort_value(value, snr_db=None) -> float:
    """Biggest improvement first when descending; NEW counts as the biggest."""
    if value == NEW:
        return 1000.0 + float(snr_db or 0.0)
    return -1000.0 if value == NONE else float(value)
