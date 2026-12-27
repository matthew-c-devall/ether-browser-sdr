"""Manual notch and audio high-cut filters (v3.8.4). numpy only, 48 kHz.

The GUI thread only swaps immutable coefficient objects; all filter state belongs to the
DSP thread that calls process().
"""

from __future__ import annotations

import math

import numpy as np

FS = 48_000
NOTCH_Q = 20.0
HIGHCUT_TAPS = 191


def _notch_coeffs(freq_hz: float, q: float):
    w = 2 * math.pi * freq_hz / FS
    alpha = math.sin(w) / (2 * q)
    a0 = 1 + alpha
    b1 = -2 * math.cos(w) / a0
    return (1 / a0, b1, 1 / a0, b1, (1 - alpha) / a0)


def _highcut_taps(freq_hz: float) -> np.ndarray:
    n = np.arange(HIGHCUT_TAPS) - (HIGHCUT_TAPS - 1) / 2
    h = 2 * freq_hz / FS * np.sinc(2 * freq_hz / FS * n) * np.hamming(HIGHCUT_TAPS)
    return h / h.sum()


class ToneShaper:
    def __init__(self, q: float = NOTCH_Q) -> None:
        self.q = float(q)
        self.notch_hz: float | None = None
        self.high_cut_hz: float | None = None
        self._notch = None
        self._taps = None
        self.reset()

    def set_manual_notch(self, freq_hz: float | None) -> None:
        if freq_hz is None or not 20 <= float(freq_hz) <= FS * 0.45:
            self.notch_hz, self._notch = None, None
            return
        self.notch_hz = float(freq_hz)
        self._notch = _notch_coeffs(self.notch_hz, self.q)

    def set_high_cut(self, freq_hz: float | None) -> None:
        if freq_hz is None or not 100 <= float(freq_hz) <= FS * 0.45:
            self.high_cut_hz, self._taps = None, None
            return
        self.high_cut_hz = float(freq_hz)
        self._taps = _highcut_taps(self.high_cut_hz)

    def reset(self) -> None:
        self._z: dict = {}
        self._tail: dict = {}

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Mono (n,) or stereo (n, channels). Returns the same shape and dtype."""
        notch, taps = self._notch, self._taps
        x = np.asarray(audio)
        if len(x) == 0 or (notch is None and taps is None):
            if notch is None and self._z:
                self._z = {}
            if taps is None and self._tail:
                self._tail = {}
            return audio
        cols = x[:, None] if x.ndim == 1 else x
        out = np.empty(cols.shape, dtype=np.float64)
        for c in range(cols.shape[1]):
            y = cols[:, c].astype(np.float64)
            if c and np.array_equal(cols[:, c], cols[:, 0]):   # mono carried as stereo
                out[:, c] = out[:, 0]
                self._z[c], self._tail[c] = self._z.get(0, (0.0, 0.0)), self._tail.get(0)
                continue
            if notch is not None:
                y = self._biquad(y, notch, c)
            if taps is not None:
                tail = self._tail.get(c)
                if tail is None:
                    tail = np.full(len(taps) - 1, y[0])
                buf = np.concatenate((tail, y))
                self._tail[c] = buf[-(len(taps) - 1):]
                y = np.convolve(buf, taps, mode="valid")
            out[:, c] = y
        if x.ndim == 1:
            out = out[:, 0]
        return out.astype(x.dtype)

    def _biquad(self, x: np.ndarray, coeffs, channel: int) -> np.ndarray:
        b0, b1, b2, a1, a2 = coeffs
        z1, z2 = self._z.get(channel, (0.0, 0.0))
        out = x.tolist()
        for i, v in enumerate(out):
            y = b0 * v + z1
            z1 = b1 * v - a1 * y + z2
            z2 = b2 * v - a2 * y
            out[i] = y
        self._z[channel] = (z1, z2)
        return np.asarray(out)
