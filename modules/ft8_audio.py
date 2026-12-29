"""FT8 receive audio tap and UTC slot assembly (v3.11.0 test).

The tap takes the 48 kHz complex baseband from the SSB pipeline BEFORE the
demodulator (so AGC, DNR, notch, noise blanker, EQ and cuts never touch it),
keeps USB audio from about 100 to 3200 Hz with a fixed filter, and resamples
to 12 kHz for the decoder.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from modules.ssb_live import LiveSsbPipeline

FT8_FS = 12_000


def _lowpass(cutoff, fs, n):
    t = np.arange(n) - (n - 1) / 2
    h = 2 * cutoff / fs * np.sinc(2 * cutoff / fs * t) * np.blackman(n)
    return h / h.sum()


class Ft8Tap:
    """Streaming USB filter 100-3200 Hz and decimation 48 kHz -> 12 kHz."""

    def __init__(self, fs_in=48_000):
        self.fs = fs_in
        self.shift = 1800.0
        self.h = _lowpass(1750.0, fs_in, 241)
        self.zi = np.zeros(len(self.h) - 1, dtype=np.complex128)
        self.n = 0          # samples seen at fs_in
        self.phase = 0      # decimation phase
        self.factor = int(round(fs_in / FT8_FS))

    def reset(self):
        self.zi[:] = 0
        self.n = 0
        self.phase = 0

    def process(self, bb: np.ndarray) -> np.ndarray:
        bb = np.asarray(bb, dtype=np.complex128)
        t = (np.arange(len(bb)) + self.n) / self.fs
        self.n += len(bb)
        x = bb * np.exp(-1j * 2 * np.pi * self.shift * t)
        buf = np.concatenate((self.zi, x))
        y = np.convolve(buf, self.h, mode="valid")
        self.zi = buf[len(buf) - len(self.zi):]
        # shift back: audio is the real part of the USB content
        tt = t  # same time base
        y = y * np.exp(1j * 2 * np.pi * self.shift * tt)
        start = (-self.phase) % self.factor
        out = y[start::self.factor]
        self.phase = (self.phase + len(y)) % self.factor
        return (2.0 * out.real).astype(np.float32)


class LiveFt8Pipeline(LiveSsbPipeline):
    """SSB pipeline that also feeds a flat USB tap for FT8."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ft8_tap = Ft8Tap(48_000)
        self.ft8_sink = None     # callable(audio12k) set by the tab
        self.ft8_lock = threading.Lock()

    def demodulate(self, iq):
        bb = self.baseband(np.asarray(iq))
        sink = self.ft8_sink
        if sink is not None:
            try:
                sink(self.ft8_tap.process(bb))
            except Exception:
                self.ft8_sink = None
        audio = self.demod.process(bb)
        from modules.am_dsp import am_audio_to_stereo
        from modules.am_live import _Result
        return _Result(am_audio_to_stereo(audio), bb)


class SlotAssembler:
    """Collects 12 kHz audio into UTC 15 s slots using the PC clock and sample counts.

    Each chunk is stamped with the clock time at which its last sample arrived.
    Sample counts give the position inside the stream; the clock maps the stream
    onto UTC. A slot is emitted when audio past its end has arrived.
    """

    def __init__(self, clock=time.time, fs=FT8_FS):
        self.clock = clock
        self.fs = fs
        self.lock = threading.Lock()
        self.chunks: list[tuple[float, np.ndarray]] = []   # (utc of last sample, samples)
        self.total = 0
        self.next_slot: int | None = None
        self.skip_until: float | None = None
        self.dropped = False
        self.offset_est = 0.0   # stream-to-clock offset smoothing

    def mark_discontinuity(self):
        with self.lock:
            self.dropped = True

    def add(self, audio: np.ndarray, arrival: float | None = None) -> list[dict]:
        arrival = self.clock() if arrival is None else arrival
        audio = np.asarray(audio, dtype=np.float32)
        done = []
        with self.lock:
            self.chunks.append((arrival, audio))
            self.total += len(audio)
            # keep about 40 s
            while self.chunks and sum(len(c[1]) for c in self.chunks) > 40 * self.fs:
                self.chunks.pop(0)
            done = self._collect(arrival)
        return done

    def _stream(self):
        if not self.chunks:
            return None
        audio = np.concatenate([c[1] for c in self.chunks])
        end_utc = self.chunks[-1][0]
        start_utc = end_utc - len(audio) / self.fs
        return audio, start_utc

    def _collect(self, now):
        st = self._stream()
        if st is None:
            return []
        audio, start_utc = st
        end_utc = start_utc + len(audio) / self.fs
        if self.next_slot is None:
            self.next_slot = int(np.ceil(start_utc / 15.0))
        out = []
        while (self.next_slot + 1) * 15.0 + 0.3 <= end_utc:
            s = self.next_slot
            self.next_slot += 1
            i0 = int(round((s * 15.0 - start_utc) * self.fs))
            i1 = i0 + 15 * self.fs
            if self.dropped:
                self.dropped = False
                out.append({"slot": s, "audio": None, "skip": "samples dropped or retuned"})
                continue
            if i0 < 0:
                out.append({"slot": s, "audio": None, "skip": "slot started before reception"})
                continue
            seg = audio[i0:i1]
            if len(seg) < 15 * self.fs:
                out.append({"slot": s, "audio": None, "skip": "incomplete slot"})
                continue
            out.append({"slot": s, "audio": seg.copy(), "skip": ""})
        return out
