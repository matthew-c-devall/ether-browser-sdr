"""Shortwave SSB helpers (v3.10.0): band defaults, tuning steps, SSB demodulator.

Receive-only. The demodulator is the AM tab's AmDemodulator in its USB / LSB
modes; this subclass only changes the automatic gain control so it suits speech
with no carrier: fast attack, slow decay, and a hang so the gain does not rise
between words and pump the noise up.
"""

from __future__ import annotations

import math

import numpy as np

from modules.am_dsp import AGC_TARGET, AmDemodulator, CarrierAgc

SSB_MIN_HZ = 1_800_000
SSB_MAX_HZ = 30_000_000
TUNE_STEP_HZ = 10                      # end-to-end tuning resolution
STEP_CHOICES_HZ = ((10, "10 Hz"), (100, "100 Hz"), (1_000, "1 kHz"), (5_000, "5 kHz"))
SSB_BANDWIDTHS_KHZ = (1.8, 2.1, 2.4, 2.7, 3.0)
SSB_DEFAULT_BW_KHZ = 2.7
SSB_LOW_CUT_HZ = 250

# Speech AGC (seconds): attack, hang, decay.
SSB_AGC_ATTACK_S = 0.005
SSB_AGC_HANG_S = 0.6
SSB_AGC_DECAY_S = 1.5

# US ham bands with voice: (name, band low Hz, band high Hz, button frequency Hz, sideband).
# Voice segments from the ARRL US frequency allocations (arrl.org/frequency-allocations).
# 60 m: ARRL lists channel centers; USB dial = center - 1.5 kHz, so the 5351.5-5366.5 kHz
# segment (center 5359.0) is dialed at 5357.5 kHz. 30 m is left out (no voice there).
HAM_BANDS = (
    ("160 m", 1_800_000, 2_000_000, 1_900_000, "LSB"),
    ("80 m", 3_500_000, 4_000_000, 3_900_000, "LSB"),
    ("60 m", 5_330_500, 5_405_000, 5_357_500, "USB"),
    ("40 m", 7_000_000, 7_300_000, 7_200_000, "LSB"),
    ("20 m", 14_000_000, 14_350_000, 14_250_000, "USB"),
    ("17 m", 18_068_000, 18_168_000, 18_130_000, "USB"),
    ("15 m", 21_000_000, 21_450_000, 21_300_000, "USB"),
    ("12 m", 24_890_000, 24_990_000, 24_950_000, "USB"),
    ("10 m", 28_000_000, 29_700_000, 28_400_000, "USB"),
)


def round_10hz(hz: float) -> int:
    return int(round(float(hz) / TUNE_STEP_HZ)) * TUNE_STEP_HZ


def clamp_hz(hz: float) -> int:
    return int(max(SSB_MIN_HZ, min(SSB_MAX_HZ, round_10hz(hz))))


def band_for(hz: float) -> tuple:
    """The ham band containing hz, or the nearest one ("in or near")."""
    hz = float(hz)
    for band in HAM_BANDS:
        if band[1] <= hz <= band[2]:
            return band
    return min(HAM_BANDS, key=lambda b: b[1] - hz if hz < b[1] else hz - b[2])


def default_sideband(hz: float) -> str:
    return band_for(hz)[4]


def format_mhz(hz: float) -> str:
    """14250000 -> '14.25000 MHz' (10 Hz shown)."""
    return f"{int(hz) / 1e6:.5f} MHz"


def ssb_address(hz: float) -> str:
    from rf_router import _format_number
    return f"rf.ssb.{_format_number(int(hz) / 1e6)}"


class SpeechAgc(CarrierAgc):
    """Fast attack, hang, slow decay. Level is a smoothed peak of the envelope."""

    def __init__(self, fs: float) -> None:
        super().__init__(fs, "Slow")
        self._hang = 0

    def reset(self) -> None:
        super().reset()
        self._hang = 0

    def gains(self, envelope: np.ndarray) -> np.ndarray:
        fs = self.fs
        a_fast = math.exp(-1.0 / (0.002 * fs))
        a_atk = math.exp(-1.0 / (SSB_AGC_ATTACK_S * fs))
        a_dec = math.exp(-1.0 / (SSB_AGC_DECAY_S * fs))
        hang_n = int(SSB_AGC_HANG_S * fs)
        if self.carrier is None:
            self._smooth = self.carrier = float(np.mean(envelope)) if len(envelope) else 1e-3
            self._hang = hang_n
        sm, c, hang = self._smooth, self.carrier, self._hang
        out = np.empty(len(envelope))
        for i, v in enumerate(envelope.tolist()):
            sm = a_fast * sm + (1.0 - a_fast) * v
            if sm > 4.0 * c:                              # much stronger signal (retune): jump
                c = sm
                hang = hang_n
            elif sm > c:                              # louder: attack
                c = a_atk * c + (1.0 - a_atk) * sm
                hang = hang_n
            elif hang > 0:                            # pause between words: hold the gain
                hang -= 1
            else:                                     # quiet for a while: decay slowly
                c = a_dec * c + (1.0 - a_dec) * sm
            out[i] = c
        self._smooth, self.carrier, self._hang = sm, c, hang
        return AGC_TARGET / np.maximum(out, 1e-5)


class SsbDemodulator(AmDemodulator):
    """AmDemodulator fixed to USB / LSB with the speech AGC."""

    def __init__(self, fs_in: float = 48_000) -> None:
        super().__init__(fs_in)
        self.agc = SpeechAgc(self.fs)
        self.mode = "USB"
        self.set_bandwidth(SSB_DEFAULT_BW_KHZ)
        self.set_tone(0, 0, 0, SSB_LOW_CUT_HZ)

    def set_mode(self, mode: str) -> None:
        mode = str(mode).upper()
        if mode in ("USB", "LSB"):
            super().set_mode(mode)

    def set_agc(self, speed: str) -> None:
        """The speech AGC has one behaviour; the AM speed names map to it."""
        self.agc_speed = "Speech"
