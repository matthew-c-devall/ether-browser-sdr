"""Small, stateful numpy DSP building blocks (no scipy).

Every block keeps its own history so audio and spectra stay continuous
across the blocks read from the SDR.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

TWO_PI = 2 * math.pi


def lowpass_taps(num_taps: int, cutoff_hz: float, fs_hz: float) -> np.ndarray:
    """Windowed-sinc (Hamming) lowpass FIR taps with unity DC gain."""
    n = np.arange(num_taps) - (num_taps - 1) / 2
    fc = cutoff_hz / fs_hz
    h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(num_taps)
    return (h / h.sum()).astype(np.float32)


class Mixer:
    """Frequency shifter: multiplies by exp(j*2*pi*shift*t), phase-continuous.

    When shift/fs is a small rational (it is for -250 kHz at 1.92 Msps: a
    192-sample period) the local oscillator is a precomputed table, which is
    several times cheaper than evaluating exp() for every sample.
    """

    MAX_TABLE = 4096

    def __init__(self, shift_hz: float, fs_hz: float) -> None:
        self._w = TWO_PI * shift_hz / fs_hz
        self._phase = 0.0
        self._period = 0
        self._table = None
        self._pos = 0
        ratio = Fraction(shift_hz / fs_hz).limit_denominator(self.MAX_TABLE)
        if abs(float(ratio) - shift_hz / fs_hz) < 1e-12:
            self._period = ratio.denominator
            k = np.arange(self._period)
            self._table = np.exp(1j * TWO_PI * float(ratio) * k).astype(np.complex64)

    def reset(self) -> None:
        self._phase = 0.0
        self._pos = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        if self._table is not None:
            reps = (self._pos + n) // self._period + 1
            lo = np.tile(self._table, reps)[self._pos:self._pos + n]
            self._pos = (self._pos + n) % self._period
            return np.multiply(x, lo, dtype=np.complex64)
        phase = self._phase + self._w * np.arange(n)
        self._phase = float((self._phase + self._w * n) % TWO_PI)
        return (x * np.exp(1j * phase)).astype(np.complex64)


class DecimatingFir:
    """FIR filter that only computes every Nth output (polyphase-style).

    The input is viewed as rows of 'decimation' samples (no copy) and
    multiplied by a small (decimation x M) tap matrix with one BLAS call; the
    M partial products of each output are then summed with M shifted adds.
    That does the same multiply-adds as a plain sliding window, without ever
    materializing the (outputs x taps) window matrix.
    """

    def __init__(self, taps: np.ndarray, decimation: int, dtype=np.float32) -> None:
        self.taps = self._as_taps(taps)
        self.decimation = int(decimation)
        self.dtype = np.dtype(dtype)
        if np.iscomplexobj(self.taps) and self.dtype.kind != "c":
            self.dtype = np.dtype(np.complex64)     # complex taps need complex data
        self._build(self.taps)
        self.reset()

    @staticmethod
    def _as_taps(taps) -> np.ndarray:
        """Real taps stay float32; complex (band-pass, asymmetric) taps become complex64."""
        return np.asarray(taps, dtype=np.complex64 if np.iscomplexobj(taps) else np.float32)

    def _build(self, taps: np.ndarray) -> None:
        d = self.decimation
        m = -(-len(taps) // d)                          # taps per polyphase branch
        padded = np.zeros(m * d, dtype=taps.dtype)
        padded[m * d - len(taps):] = taps[::-1]         # oldest sample first
        self._m = m
        self._hmat = np.ascontiguousarray(padded.reshape(m, d).T.astype(self.dtype))  # (d, m)
        self._hmat_t = np.ascontiguousarray(self._hmat.T)                              # (m, d)
        self._hlen = m * d - 1

    def set_taps(self, taps: np.ndarray) -> None:
        """Swap the filter without disturbing history or decimation phase."""
        taps = self._as_taps(taps)
        old = self._hlen
        self.taps = taps
        self._build(taps)
        if self._hlen != old:  # different length: keep the newest samples
            hist = np.zeros(self._hlen, dtype=self.dtype)
            keep = min(old, self._hlen)
            if keep:
                hist[self._hlen - keep:] = self._hist[old - keep:]
            self._hist = hist

    def reset(self) -> None:
        self._hist = np.zeros(self._hlen, dtype=self.dtype)
        self._next = 0  # index in the next input block of the next output

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        if self._hlen and not np.all(np.isfinite(self._hist)):   # v3.5.2
            self._hist = np.zeros(self._hlen, dtype=self.dtype)
        d, m = self.decimation, self._m
        n = len(x)
        buf = np.concatenate((self._hist, x))
        self._hist = buf[len(buf) - self._hlen:].copy() if self._hlen else self._hist
        start = self._next
        if start >= n:
            self._next = start - n
            return np.zeros(0, dtype=self.dtype)
        n_out = (n - start + d - 1) // d
        rows = buf[start:start + (n_out + m - 1) * d].reshape(n_out + m - 1, d)
        # (m, n_out + m - 1): each branch's partial products in one contiguous row, so the
        # m shifted adds below run over contiguous memory (about 2x faster than columns).
        parts = self._hmat_t @ rows.T
        y = parts[0, 0:n_out].copy()
        for j in range(1, m):
            y += parts[j, j:j + n_out]
        self._next = start + n_out * d - n
        return y


class OnePoleLowpass:
    """y[n] = a*y[n-1] + (1-a)*x[n], vectorized in chunks (exact)."""

    CHUNK = 64

    def __init__(self, a: float) -> None:
        self.a = float(a)
        idx = np.arange(self.CHUNK)
        diff = idx[:, None] - idx[None, :]
        self._t = np.where(diff >= 0, (1 - self.a) * self.a ** np.maximum(diff, 0), 0.0)
        self._pw = self.a ** np.arange(1, self.CHUNK + 1)
        self.state = 0.0

    @classmethod
    def deemphasis(cls, tau_s: float, fs_hz: float) -> "OnePoleLowpass":
        return cls(math.exp(-1.0 / (fs_hz * tau_s)))

    def reset(self) -> None:
        self.state = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if not np.isfinite(self.state):                          # v3.5.2: NaN state = silence forever
            self.state = 0.0
        n = len(x)
        out = np.empty(n, dtype=np.float64)
        L = self.CHUNK
        full = (n // L) * L
        y_prev = self.state
        if full:
            parts = x[:full].reshape(-1, L) @ self._t.T
            for row in range(parts.shape[0]):
                seg = parts[row] + self._pw * y_prev
                out[row * L:(row + 1) * L] = seg
                y_prev = seg[-1]
        r = n - full
        if r:
            seg = self._t[:r, :r] @ x[full:] + self._pw[:r] * y_prev
            out[full:] = seg
            y_prev = seg[-1]
        self.state = float(y_prev) if np.isfinite(y_prev) else 0.0
        return out


class MovingAverage:
    """Boxcar average with history (works for complex or real input)."""

    def __init__(self, length: int, dtype=np.complex128) -> None:
        self.length = int(length)
        self.dtype = dtype
        self.reset()

    def reset(self) -> None:
        self._hist = np.zeros(self.length - 1, dtype=self.dtype)

    def process(self, x: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(self._hist)):                  # v3.5.2
            self._hist = np.zeros(self.length - 1, dtype=self.dtype)
        buf = np.concatenate((self._hist, np.asarray(x, dtype=self.dtype)))
        c = np.concatenate(([0], np.cumsum(buf)))
        self._hist = buf[len(buf) - (self.length - 1):]
        return (c[self.length:] - c[:-self.length]) / self.length


class QuadratureDemod:
    """Polar discriminator: angle(x[n] * conj(x[n-1])) in radians/sample."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last = np.complex64(0)

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)
        x = np.asarray(x)
        if not np.all(np.isfinite(x)):          # v3.5.2: never let inf/NaN into the phase
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(x.dtype)
        if not np.isfinite(self._last):
            self._last = np.complex64(0)
        prev = np.concatenate(([self._last], x[:-1]))
        self._last = x[-1]
        with np.errstate(over="ignore", invalid="ignore"):
            out = np.angle(x * np.conj(prev)).astype(np.float32)
        if not np.all(np.isfinite(out)):
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return out
