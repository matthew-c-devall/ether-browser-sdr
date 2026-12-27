"""Rolling audio delay / timeshift for live FM (v3.5.4).

A numpy ring of 48 kHz stereo int16 audio holding up to max_delay_s seconds
(600 s = 115.2 MB). The ring is allocated lazily, on the first audio block, so
tabs and tests that never play audio don't allocate it.

Everything runs on the DSP thread: process() stores each new block and returns
the block to play, which the caller then hands to AudioOutput. The GUI thread only
changes settings (delay, pause, live, reset) under a short lock, so the Qt audio
thread and the AudioRing jitter buffer are untouched.

Positions are absolute frame counters; the next frame to play is "read" and the
delay is written - read. History is kept even while listening live, so asking
for a delay jumps back immediately if enough audio has been buffered.
"""

from __future__ import annotations

import threading

import numpy as np

SAMPLE_RATE = 48_000
CHANNELS = 2
DEFAULT_MAX_DELAY_S = 600.0
FADE_S = 0.008                 # 8 ms fade out / in around jumps, pause and resume


def to_int16(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio)
    if a.dtype == np.int16:
        return np.ascontiguousarray(a.reshape(-1, CHANNELS))
    a = np.asarray(a, np.float32).reshape(-1, CHANNELS)
    if not np.all(np.isfinite(a)):
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)


class AudioDelay:
    def __init__(self, max_delay_s: float = DEFAULT_MAX_DELAY_S, fs: int = SAMPLE_RATE) -> None:
        self.fs = int(fs)
        self.max_delay_s = float(max_delay_s)
        self.capacity = max(1, int(round(self.max_delay_s * self.fs)))
        self.fade_frames = max(1, int(FADE_S * self.fs))
        self._lock = threading.Lock()
        self._buf: np.ndarray | None = None
        self._reset_state()

    def _reset_state(self) -> None:
        self.written = 0          # absolute frames written
        self.read = 0             # absolute index of next frame to play
        self.target = 0           # requested delay, frames
        self.paused = False
        self.buffering = False
        self._fade_in_left = 0
        self._fade_out: np.ndarray | None = None
        self._last_out = np.zeros((0, CHANNELS), np.int16)

    def reset(self) -> None:
        """Clear history, delay and pause (retune / stop). Keeps the allocation."""
        with self._lock:
            self._reset_state()

    # -- helpers (lock held) ------------------------------------------------
    def _available(self) -> int:
        return min(self.written, self.capacity)

    def _oldest(self) -> int:
        return self.written - self._available()

    def _delay(self) -> int:
        return int(max(0, self.written - self.read))

    def _clamp(self, frames: float) -> int:
        return int(max(0, min(self.capacity, round(frames))))

    def _start_fade_out(self) -> None:
        if len(self._last_out):
            self._fade_out = self._last_out[-self.fade_frames:].astype(np.float32)
        self._last_out = np.zeros((0, CHANNELS), np.int16)

    def _retarget(self, frames: int) -> None:
        self._start_fade_out()
        self.target = frames
        if frames == 0:
            self.buffering = False
            self.read = self.written
        elif frames <= self._available():
            self.buffering = False
            self.read = self.written - frames
            self._fade_in_left = self.fade_frames
        else:
            self.buffering = True
            self.read = self.written

    # -- controls (any thread) ----------------------------------------------
    def set_delay_s(self, seconds: float) -> None:
        with self._lock:
            self.paused = False
            self._retarget(self._clamp(float(seconds) * self.fs))

    def nudge_s(self, delta_s: float) -> None:
        """Positive = more delay (further behind live), negative = closer to live."""
        with self._lock:
            base = self.target if self.buffering else self._delay()
            self.paused = False
            self._retarget(self._clamp(base + float(delta_s) * self.fs))

    def go_live(self) -> None:
        with self._lock:
            self.paused = False
            self._retarget(0)

    def pause(self) -> None:
        with self._lock:
            if self.paused:
                return
            if self.buffering:          # pause cancels waiting; hold where we are
                self.buffering = False
                self.target = self._delay()
            self.paused = True
            self._start_fade_out()

    def resume(self) -> None:
        with self._lock:
            if not self.paused:
                return
            self.paused = False
            self.read = max(self.read, self._oldest())
            self.target = self._delay()
            if self.target > 0:
                self._fade_in_left = self.fade_frames

    def toggle_pause(self) -> bool:
        if self.paused:
            self.resume()
        else:
            self.pause()
        return self.paused

    # -- status ---------------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            if self.paused:
                state = "paused"
                delay = self._delay()
            elif self.buffering:
                state = "buffering"
                delay = self.target
            else:
                delay = self._delay()
                state = "live" if delay <= 0 else "delayed"
            delay = min(delay, self.capacity)
            return {
                "state": state,
                "delay_s": delay / self.fs,
                "target_s": self.target / self.fs,
                "buffered_s": self._available() / self.fs,
                "paused": self.paused,
                "max_delay_s": self.max_delay_s,
                "at_max": self.paused and delay >= self.capacity,
                "allocated_bytes": 0 if self._buf is None else int(self._buf.nbytes),
            }

    # -- ring access ----------------------------------------------------------
    def _read_abs(self, start: int, end: int) -> np.ndarray:
        n = end - start
        if n <= 0:
            return np.zeros((0, CHANNELS), np.int16)
        s = start % self.capacity
        if s + n <= self.capacity:
            return self._buf[s:s + n].copy()
        first = self.capacity - s
        return np.concatenate((self._buf[s:], self._buf[:n - first]))

    def _write_abs(self, data: np.ndarray) -> None:
        n = len(data)
        if n >= self.capacity:
            self._buf[:] = data[-self.capacity:]
            return
        s = self.written % self.capacity
        if s + n <= self.capacity:
            self._buf[s:s + n] = data
        else:
            first = self.capacity - s
            self._buf[s:] = data[:first]
            self._buf[:n - first] = data[first:]

    # -- audio (DSP thread) -----------------------------------------------------
    def process(self, audio: np.ndarray) -> np.ndarray:
        """Store a block and return the block to play (same length, int16 stereo)."""
        data = to_int16(audio)
        n = len(data)
        if n == 0:
            return data
        with self._lock:
            if self._buf is None:
                self._buf = np.zeros((self.capacity, CHANNELS), np.int16)
            self._write_abs(data)
            self.written += n
            out = self._render(n)
            out = self._apply_fades(out)
            self._last_out = out
            return out

    def _take(self, n: int) -> np.ndarray:
        oldest = self._oldest()
        start = max(self.read, oldest)
        end = min(start + n, self.written)
        chunk = self._read_abs(start, end)
        self.read = end
        if len(chunk) < n:
            chunk = np.concatenate((np.zeros((n - len(chunk), CHANNELS), np.int16), chunk))
        return chunk

    def _render(self, n: int) -> np.ndarray:
        if self.paused:
            if self.read < self._oldest():
                self.read = self._oldest()      # clamped at max delay
            return np.zeros((n, CHANNELS), np.int16)
        if self.buffering:
            # wait for one extra block so a whole block ending exactly target behind exists
            if self._available() >= min(self.capacity, self.target + n):
                self.buffering = False
                # the block to play ends target frames behind the newest sample
                self.read = max(self._oldest(), self.written - self.target - n)
                self._fade_in_left = self.fade_frames
            else:
                return np.zeros((n, CHANNELS), np.int16)
        if self.target == 0 and self.read >= self.written - n:
            self.read = self.written
            if n <= self._available():
                return self._read_abs(self.written - n, self.written)
            return self._take_live_short(n)
        return self._take(n)

    def _take_live_short(self, n: int) -> np.ndarray:
        chunk = self._read_abs(self._oldest(), self.written)
        return np.concatenate((np.zeros((n - len(chunk), CHANNELS), np.int16), chunk))

    def _apply_fades(self, out: np.ndarray) -> np.ndarray:
        y = out.astype(np.float32)
        n = len(y)
        if self._fade_in_left > 0 and np.any(out):
            m = min(self._fade_in_left, n)
            done = self.fade_frames - self._fade_in_left
            ramp = (np.arange(done, done + m, dtype=np.float32) / self.fade_frames)[:, None]
            y[:m] *= ramp
            self._fade_in_left -= m
        if self._fade_out is not None:
            tail = self._fade_out
            m = min(len(tail), n)
            ramp = np.linspace(1.0, 0.0, m, endpoint=False, dtype=np.float32)[:, None]
            y[:m] += tail[-m:] * ramp
            self._fade_out = None
        return np.clip(np.rint(y), -32768, 32767).astype(np.int16)
