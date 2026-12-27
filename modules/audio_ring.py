"""Thread-safe jitter buffer for 48 kHz stereo int16 audio (pure numpy, no Qt).

The DSP thread writes demodulated audio; the sound card's thread pulls it.
Behaviour:
  * Playback starts only once prebuffer_ms of audio is queued.
  * If the ring runs dry mid-stream it counts one underrun and goes back to
    prebuffering (instead of stuttering on every tiny block).
  * Clock drift between the dongle and the sound card is handled by nudging the
    write side by a fraction of a percent, based on how far the fill level is
    from the target (a few samples dropped or duplicated per block, via linear
    interpolation). If the ring overfills anyway, the oldest audio is dropped.
"""

from __future__ import annotations

import threading

import numpy as np

SAMPLE_RATE = 48_000
CHANNELS = 2


class AudioRing:
    MAX_TRIM = 0.003      # largest rate correction: 0.3 %
    TRIM_GAIN = 0.02      # correction per second of fill error
    DEADBAND_S = 0.02     # ignore fill errors smaller than this

    def __init__(self, capacity_ms: int = 500, prebuffer_ms: int = 250,
                 target_ms: int = 300, rate: int = SAMPLE_RATE) -> None:
        self.rate = rate
        self.capacity = int(rate * capacity_ms / 1000)
        self.prebuffer = int(rate * prebuffer_ms / 1000)
        self.target = int(rate * target_ms / 1000)
        if not (0 < self.prebuffer <= self.target < self.capacity):
            raise ValueError("need 0 < prebuffer <= target < capacity")
        self._buf = np.zeros((self.capacity, CHANNELS), dtype=np.int16)
        self._lock = threading.Lock()
        self._read = 0
        self._count = 0
        self._prebuffering = True
        self._carry = 0.0
        self._smoothed_err = 0.0
        self.gain = 1.0                 # linear, applied by the reader
        self.underruns = 0
        self.overrun_frames = 0
        self.silence_frames = 0         # silence handed out while waiting
        self.written_frames = 0
        self.read_frames_total = 0
        self.trim_ppm = 0.0

    # -- state ------------------------------------------------------------
    @property
    def frames(self) -> int:
        return self._count

    @property
    def fill_ms(self) -> float:
        return self._count * 1000.0 / self.rate

    @property
    def prebuffering(self) -> bool:
        return self._prebuffering

    def clear(self) -> None:
        with self._lock:
            self._read = 0
            self._count = 0
            self._prebuffering = True
            self._carry = 0.0
            self._smoothed_err = 0.0

    def reset_stats(self) -> None:
        self.underruns = self.overrun_frames = self.silence_frames = 0
        self.written_frames = self.read_frames_total = 0

    # -- writer (DSP thread) ----------------------------------------------
    @staticmethod
    def to_int16(audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, np.float32)
        if not np.all(np.isfinite(arr)):        # v3.5.2: NaN/inf -> silence, no warning
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = np.clip(arr, -1.0, 1.0) * 32767.0
        return scaled.astype(np.int16)

    def write(self, audio: np.ndarray, level: float = 1.0) -> None:
        """Queue float audio of shape (n, 2) in about -1..1."""
        if len(audio) == 0:
            return
        arr = np.asarray(audio, np.float32)
        if level != 1.0:
            arr = arr * np.float32(level)
        with self._lock:
            arr = self._drift_correct(arr)
            self._push(self.to_int16(arr))

    def write_int16(self, data: np.ndarray) -> None:
        if len(data):
            with self._lock:
                self._push(np.asarray(data, np.int16))

    def _drift_correct(self, arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        if self._prebuffering:
            self._smoothed_err = 0.0
            self.trim_ppm = 0.0
            return arr
        err = self._count / self.rate - self.target / self.rate
        self._smoothed_err = 0.9 * self._smoothed_err + 0.1 * err
        e = self._smoothed_err
        if abs(e) <= self.DEADBAND_S:
            eps = 0.0
        else:
            eps = float(np.clip((e - np.sign(e) * self.DEADBAND_S) * self.TRIM_GAIN,
                                -self.MAX_TRIM, self.MAX_TRIM))
        self.trim_ppm = eps * 1e6
        self._carry += n * eps
        k = int(self._carry)          # frames to remove (positive) or add (negative)
        self._carry -= k
        if k == 0 or n < 64:
            return arr
        n_out = n - k
        pos = np.linspace(0.0, n - 1, n_out)
        idx = np.arange(n, dtype=np.float32)
        return np.stack([np.interp(pos, idx, arr[:, c]) for c in range(CHANNELS)],
                        axis=1).astype(np.float32)

    def _push(self, data: np.ndarray) -> None:
        n = len(data)
        if n >= self.capacity:  # absurdly large: keep the newest
            drop_in = n - self.target
            data = data[drop_in:]
            self.overrun_frames += drop_in
            n = len(data)
        overflow = self._count + n - self.capacity
        if overflow > 0:
            # Overfull (clock drift beyond what trimming handled): drop the oldest
            # audio down to the target level rather than let latency grow.
            drop = min(self._count, max(overflow, self._count + n - self.target))
            self._read = (self._read + drop) % self.capacity
            self._count -= drop
            self.overrun_frames += drop
        end = (self._read + self._count) % self.capacity
        first = min(n, self.capacity - end)
        self._buf[end:end + first] = data[:first]
        if first < n:
            self._buf[:n - first] = data[first:]
        self._count += n
        self.written_frames += n
        if self._prebuffering and self._count >= self.prebuffer:
            self._prebuffering = False

    # -- reader (sound card thread) ----------------------------------------
    def read(self, max_frames: int) -> np.ndarray:
        """Up to max_frames of int16 (m, 2) audio; empty while (re)prebuffering."""
        with self._lock:
            if self._prebuffering:
                if self._count < self.prebuffer:
                    return self._buf[:0]
                self._prebuffering = False
            if self._count == 0:
                self.underruns += 1
                self._prebuffering = True
                return self._buf[:0]
            n = min(max_frames, self._count)
            first = min(n, self.capacity - self._read)
            if first == n:
                out = self._buf[self._read:self._read + n].copy()
            else:
                out = np.concatenate((self._buf[self._read:], self._buf[:n - first]))
            self._read = (self._read + n) % self.capacity
            self._count -= n
            self.read_frames_total += n
            return out

    def stats(self) -> dict:
        return {
            "fill_ms": self.fill_ms,
            "underruns": self.underruns,
            "overrun_ms": self.overrun_frames * 1000.0 / self.rate,
            "silence_ms": self.silence_frames * 1000.0 / self.rate,
            "trim_ppm": self.trim_ppm,
            "prebuffering": self._prebuffering,
        }
