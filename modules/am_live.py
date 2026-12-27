"""Live AM pipeline (v3.8.0): 1.92 Msps I/Q -> 48 kHz baseband -> AM demodulator.

The SDR is tuned AM_OFFSET_HZ above the station so the DC spike never sits on the
AM carrier; the station is mixed down digitally. Interface matches LiveFmPipeline
so RtlSdrWorker can drive it.
"""

from __future__ import annotations

import numpy as np

from modules.am_dsp import AUDIO_FS, AmDemodulator, am_audio_to_stereo
from modules.live_fm import LiveBlock
from modules.spectrum import DEFAULT_BINS, NOISE_FLOOR_DB
from modules.wbfm import FS_IN

AM_OFFSET_HZ = 100_000
DECIM = FS_IN // AUDIO_FS          # 40
FFT_SIZE = 4096
FINE_FFT = 16384          # v3.8.4: 117 Hz bins so RF zoom shows real sideband detail
FINE_BINS = 2048
LIVE_SPAN_HZ = 240_000


class _Decimator:
    def __init__(self, factor: int, fs: float, cutoff: float, ntaps: int = 241) -> None:
        self.factor = factor
        t = np.arange(ntaps) - (ntaps - 1) / 2
        h = 2 * cutoff / fs * np.sinc(2 * cutoff / fs * t) * np.blackman(ntaps)
        self.h = h / h.sum()
        self.zi = np.zeros(ntaps - 1, dtype=np.complex128)
        self.phase = 0

    def reset(self):
        self.zi[:] = 0
        self.phase = 0

    def __call__(self, x):
        buf = np.concatenate((self.zi, x))
        y = np.convolve(buf, self.h, mode="valid")
        self.zi = buf[len(buf) - len(self.zi):]
        start = (-self.phase) % self.factor
        out = y[start::self.factor]
        self.phase = (self.phase + len(y)) % self.factor
        return out


class LiveAmPipeline:
    def __init__(self, fs: int = FS_IN, offset_hz: int = AM_OFFSET_HZ, bins: int = DEFAULT_BINS) -> None:
        self.fs = fs
        self.offset_hz = offset_hz
        self.bins = bins
        self.span_hz = LIVE_SPAN_HZ
        self.demod = AmDemodulator(AUDIO_FS)
        self.decim = _Decimator(DECIM, fs, 20_000)
        self._n = 0
        self._window = np.hanning(FFT_SIZE)
        self._floor = None
        self._fine_window = np.hanning(FINE_FFT)
        self._fine_floor = None
        self.bandwidth_hz = 10_000

    def hardware_center(self, tuned_hz: int) -> int:
        return int(tuned_hz + self.offset_hz)

    def reset(self) -> None:
        self.demod.reset()
        self.decim.reset()
        self._n = 0

    def set_bandwidth(self, hz: float) -> int:
        self.bandwidth_hz = int(hz)
        return self.bandwidth_hz

    def set_edges(self, lo_hz, hi_hz):
        return (lo_hz, hi_hz)

    def baseband(self, iq: np.ndarray) -> np.ndarray:
        n = len(iq)
        t = (np.arange(n) + self._n) / self.fs
        self._n += n
        mixed = iq * np.exp(-1j * 2 * np.pi * (-self.offset_hz) * t)
        return self.decim(mixed)

    def spectrum(self, iq: np.ndarray) -> np.ndarray:
        n = min(len(iq), FFT_SIZE * 8)
        segs = max(1, n // FFT_SIZE)
        if len(iq) < FFT_SIZE:
            return np.full(self.bins, NOISE_FLOOR_DB, dtype=np.float32)
        x = iq[: segs * FFT_SIZE].reshape(segs, FFT_SIZE) * self._window
        power = np.mean(np.abs(np.fft.fft(x, axis=1)) ** 2, axis=0)
        db = 10 * np.log10(np.fft.fftshift(power) + 1e-12)
        rel = (np.arange(FFT_SIZE) - FFT_SIZE / 2) * self.fs / FFT_SIZE
        disp = -self.offset_hz + (np.arange(self.bins) + 0.5) / self.bins * self.span_hz - self.span_hz / 2
        frame = np.interp(disp, rel, db)
        floor = float(np.percentile(frame, 20))
        self._floor = floor if self._floor is None else 0.9 * self._floor + 0.1 * floor
        return (frame + (NOISE_FLOOR_DB - self._floor)).astype(np.float32)

    def fine_spectrum(self, iq: np.ndarray):
        segs = min(4, len(iq) // FINE_FFT)
        if segs < 1:
            return None
        x = iq[: segs * FINE_FFT].reshape(segs, FINE_FFT) * self._fine_window
        power = np.mean(np.abs(np.fft.fft(x, axis=1)) ** 2, axis=0)
        db = 10 * np.log10(np.fft.fftshift(power) + 1e-12)
        rel = (np.arange(FINE_FFT) - FINE_FFT / 2) * self.fs / FINE_FFT
        disp = -self.offset_hz + (np.arange(FINE_BINS) + 0.5) / FINE_BINS * self.span_hz - self.span_hz / 2
        frame = np.interp(disp, rel, db)
        floor = float(np.percentile(frame, 20))
        self._fine_floor = floor if self._fine_floor is None else 0.9 * self._fine_floor + 0.1 * floor
        return (frame + (NOISE_FLOOR_DB - self._fine_floor)).astype(np.float32)

    def demodulate(self, iq: np.ndarray):
        bb = self.baseband(np.asarray(iq))
        audio = self.demod.process(bb)
        return _Result(am_audio_to_stereo(audio), bb)

    @staticmethod
    def snr_of(frame: np.ndarray) -> float:
        """SNR: carrier bin near the station (frame centre) vs the floor."""
        c = len(frame) // 2
        sig = float(np.max(frame[c - 3:c + 4])) if len(frame) > 8 else 0.0
        return round(sig - float(np.percentile(frame, 25)), 1)

    def display(self, iq, tuned_hz, result=None, generation=0) -> LiveBlock:
        frame = self.spectrum(iq)
        audio = result.audio if result is not None else np.zeros((0, 2), np.float32)
        blk = LiveBlock(frame, self.snr_of(frame), audio, 0.0, False, int(tuned_hz), generation, None)
        blk.fine_db = self.fine_spectrum(iq)
        # v3.8.6: share of ADC samples at the rails (u8 <= 1 or >= 254), for the CLIP badge.
        x = np.asarray(iq)
        blk.adc_clip = float((np.count_nonzero(np.abs(x.real) >= 0.984) +
                              np.count_nonzero(np.abs(x.imag) >= 0.984)) / max(1, 2 * len(x)))
        return blk

    def process(self, iq, tuned_hz) -> LiveBlock:
        return self.display(iq, tuned_hz, self.demodulate(iq))


class _Result:
    def __init__(self, audio, bb):
        self.audio = audio
        self.pilot_level = 0.0
        self.stereo = False
        self.rds = None
        self.blend = 1.0
        self.stereo_quality_db = 0.0
        self.freq_offset_hz = 0.0
        self.eq_quality = None
        self.eq_improvement_db = 0.0
        self.eq_state = "off"
        self.recovered = False
