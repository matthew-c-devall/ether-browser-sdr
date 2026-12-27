"""Small pure-Python helpers for the FM tab (no Qt needed, easy to test)."""

from __future__ import annotations

import math

# Real US FM channels are the odd tenths 88.1 ... 107.9 MHz (200 kHz apart).
FM_MIN_MHZ = 88.1
FM_MAX_MHZ = 107.9
FM_STEP_MHZ = 0.2
FM_GRID_MHZ = 0.1


def clamp_fm_mhz(mhz: float) -> float:
    """Clamp a frequency to the commercial FM channel range."""
    return round(min(FM_MAX_MHZ, max(FM_MIN_MHZ, mhz)), 3)


def snap_fm_mhz(mhz: float) -> float:
    """Snap to the nearest 0.1 MHz and clamp to the FM channel range."""
    snapped = math.floor(mhz * 10 + 0.5) / 10
    return clamp_fm_mhz(round(snapped, 1))


def step_fm_mhz(current: float, delta: float) -> float:
    """Step by delta MHz, clamped to the FM range.

    Never moves in the opposite direction of the step (for example stepping
    down from a typed 88.0 stays at 88.0 instead of jumping up to 88.1).
    """
    new = clamp_fm_mhz(round(current + delta, 3))
    if (delta < 0 and new > current) or (delta > 0 and new < current):
        return current
    return new


def fmt_mhz(mhz: float) -> str:
    """Format a frequency without trailing zeros: 97.9, 102.3, 88.15."""
    return f"{mhz:.3f}".rstrip("0").rstrip(".")


def s_meter_text(snr_db: float) -> str:
    """Rough S-meter reading for an SNR value (6 dB per S-unit, S9 at 54 dB)."""
    if snr_db <= 0:
        return "S0"
    s_units = min(9, int(snr_db // 6))
    if s_units < 9:
        return f"S{s_units}"
    over = int((snr_db - 54) // 10) * 10
    return f"S9+{over}" if over > 0 else "S9"
