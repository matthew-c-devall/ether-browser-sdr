"""Rolling audio buffer for "Replay 5s" (v3.8.6)."""

from __future__ import annotations

import threading

import numpy as np

FS = 48_000
KEEP_S = 8.0
REPLAY_S = 5.0
RAMP = 240          # 5 ms fade at each end so looping does not click


class ReplayBuffer:
    """push() is called from the DSP thread for every live block; it returns what to play."""

    def __init__(self, fs: int = FS, keep_s: float = KEEP_S) -> None:
        self.fs = int(fs)
        self._keep = int(fs * keep_s)
        self._lock = threading.Lock()
        self.loop = False
        self.clear()

    def clear(self) -> None:
        with self._lock:
            self._ring = np.zeros((0, 2), dtype=np.float32)
            self._clip = None
            self._pos = 0

    @property
    def playing(self) -> bool:
        return self._clip is not None

    def seconds(self) -> float:
        return len(self._ring) / self.fs

    def start(self, seconds: float = REPLAY_S) -> bool:
        with self._lock:
            n = min(len(self._ring), int(seconds * self.fs))
            if n < self.fs // 4:
                return False
            clip = self._ring[-n:].copy()
            ramp = np.linspace(0.0, 1.0, min(RAMP, n // 2), dtype=np.float32)[:, None]
            clip[:len(ramp)] *= ramp
            clip[-len(ramp):] *= ramp[::-1]
            self._clip, self._pos = clip, 0
            return True

    def stop(self) -> None:
        with self._lock:
            self._clip = None

    def push(self, audio: np.ndarray) -> np.ndarray:
        a = np.asarray(audio, dtype=np.float32)
        with self._lock:
            self._ring = np.concatenate((self._ring, a))[-self._keep:]
            clip = self._clip
            if clip is None:
                return audio
            out = np.zeros_like(a)
            done = 0
            while done < len(a):
                take = min(len(a) - done, len(clip) - self._pos)
                out[done:done + take] = clip[self._pos:self._pos + take]
                done += take
                self._pos += take
                if self._pos >= len(clip):
                    self._pos = 0
                    if not self.loop:
                        self._clip = None
                        break
            return out
