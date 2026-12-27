"""Adaptive Anti-Fade for AM (v3.8.6). Pure numpy.

Works on the carrier-locked I/Q from the synchronous detector:

* Sideband blending: each sideband gets a weight of sqrt(signal) / (noise + splash), a
  maximal-ratio style combine. Equal, clean sidebands give an ordinary DSB sum (+3 dB over
  one sideband); a faded or splashed sideband is turned down smoothly.
* Deep-fade smoothing: when the carrier drops well below its recent peak, a gentle 2 kHz
  low-pass is faded in (and the DNR is pushed a little harder), with hysteresis.

Audio = DSB + (w_usb - w_lsb) * (USB - LSB) / 2, so equal weights are exactly DSB.
"""

from __future__ import annotations

import math

import numpy as np

FRAME = 2048
HISTORY = 40               # frames (~1.7 s) for the minimum-statistics noise floor
DEADBAND_DB = 2.0          # sidebands this close count as equal
BLEND_TAU_S = 0.35
ENGAGE_DB, RELEASE_DB = -8.0, -4.0
REF_DECAY_S = 20.0
SMOOTH_HZ = 2000.0
LP_TAPS = 65
LEAN_EDGE = 0.62


class AntiFade:
    def __init__(self, fs: float) -> None:
        self.fs = float(fs)
        t = np.arange(LP_TAPS) - (LP_TAPS - 1) / 2
        h = 2 * SMOOTH_HZ / fs * np.sinc(2 * SMOOTH_HZ / fs * t) * np.blackman(LP_TAPS)
        self._h = h / h.sum()
        self.reset()

    def reset(self) -> None:
        self.w_usb = 0.5           # applied weight; w_lsb = 1 - w_usb
        self.target = 0.5
        self.amount = 0.0          # deep-fade smoothing, 0..1
        self.fade_db = 0.0
        self.engaged = False
        self._ref = 0.0
        self._buf = np.zeros(0, dtype=np.complex128)
        self._psd = None
        self._hist: list = []
        self._zi = np.zeros(LP_TAPS - 1)

    @property
    def w_lsb(self) -> float:
        return 1.0 - self.w_usb

    @property
    def lean(self) -> str:
        if self.w_usb > LEAN_EDGE:
            return "USB"
        if self.w_usb < 1.0 - LEAN_EDGE:
            return "LSB"
        return "DSB"

    # -- estimation --------------------------------------------------------
    def _analyse(self, frame: np.ndarray, half_hz: float) -> None:
        spec = np.abs(np.fft.fft(frame * np.hanning(FRAME))) ** 2
        lo = max(2, int(100.0 * FRAME / self.fs))
        hi = max(lo + 12, min(FRAME // 2 - 1, int(half_hz * FRAME / self.fs)))
        sides = np.stack((spec[lo:hi], spec[FRAME - lo:FRAME - hi:-1]))     # USB, LSB
        self._psd = sides if self._psd is None or self._psd.shape != sides.shape else \
            0.6 * self._psd + 0.4 * sides
        if self._hist and self._hist[0].shape != sides.shape:
            self._hist = []
        self._hist = (self._hist + [self._psd])[-HISTORY:]
        noise = 1.5 * np.median(np.minimum.reduce(self._hist), axis=1)      # per side
        p = self._psd
        core = max(4, int((hi - lo) * 0.55))
        core_power = p[:, :core].mean(axis=1) + 1e-30
        ratio = core_power[0] / core_power[1]
        # Splash: power high up in one sideband that the voice range does not explain.
        splash = np.array([
            np.maximum(p[0, core:] - ratio * p[1, core:], 0.0).sum(),
            np.maximum(p[1, core:] - p[0, core:] / ratio, 0.0).sum()]) / p.shape[1]
        signal = np.maximum(core_power - noise, 0.05 * core_power)
        error = np.maximum(noise + splash, 1e-3 * signal.max()) + 1e-30
        weight = np.sqrt(signal) / error
        diff_db = 20 * math.log10(weight[0] / weight[1])
        self.target = 0.5 if abs(diff_db) < DEADBAND_DB else float(weight[0] / weight.sum())

    def blend(self, z: np.ndarray, half_hz: float) -> np.ndarray:
        """Feed carrier-locked I+jQ; returns the per-sample USB weight (a smooth ramp)."""
        self._buf = np.concatenate((self._buf, z))
        while len(self._buf) >= FRAME:
            self._analyse(self._buf[:FRAME], half_hz)
            self._buf = self._buf[FRAME:]
        start = self.w_usb
        self.w_usb += (self.target - start) * (1.0 - math.exp(-len(z) / (BLEND_TAU_S * self.fs)))
        return np.linspace(start, self.w_usb, len(z))

    def smooth(self, audio: np.ndarray, carrier: float) -> np.ndarray:
        """Deep-fade smoothing. The output is always delayed LP_TAPS//2 samples."""
        n = len(audio)
        dt = n / self.fs
        self._ref = max(carrier, self._ref * math.exp(-dt / REF_DECAY_S))
        self.fade_db = 20 * math.log10(max(carrier, 1e-9) / max(self._ref, 1e-9))
        if self.fade_db < ENGAGE_DB:
            self.engaged = True
        elif self.fade_db > RELEASE_DB:
            self.engaged = False
        goal = min(1.0, max(0.0, (-self.fade_db - 4.0) / 10.0)) if self.engaged else 0.0
        start = self.amount
        tau = 0.3 if goal > start else 1.0
        self.amount += (goal - start) * (1.0 - math.exp(-dt / tau))
        buf = np.concatenate((self._zi, audio))
        low = np.convolve(buf, self._h, mode="valid")
        dry = buf[LP_TAPS // 2:LP_TAPS // 2 + n]
        self._zi = buf[n:]
        mix = np.linspace(start, self.amount, n)
        return dry + mix * (low - dry)
