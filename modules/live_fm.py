"""Live FM processing: I/Q block -> spectrum frame, SNR, and demodulated audio.

Pure numpy (no Qt), so it is unit-testable with synthesized I/Q.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from modules.spectrum import DEFAULT_BINS, NOISE_FLOOR_DB, estimate_snr
from modules.wbfm import FS_IN, OFFSET_HZ, WbfmDemodulator

LIVE_SPAN_HZ = 1_400_000   # display +/-0.7 MHz (the SDR sees about -1.21..+0.71 MHz)
FFT_SIZE = 2048
FFT_SEGMENTS = 8


@dataclass
class LiveBlock:
    spectrum_db: np.ndarray
    snr_db: float
    audio: np.ndarray       # (n, 2) float32 at 48 kHz
    pilot_level: float
    stereo: bool
    tuned_hz: int
    generation: int = 0
    rds: object = None       # RdsState snapshot (or None)
    blend: float = 1.0
    stereo_quality_db: float = 0.0
    freq_offset_hz: float = 0.0
    eq_quality: float | None = None
    eq_improvement_db: float = 0.0
    eq_state: str = "off"
    clip: float = 0.0          # share of 8-bit samples at the rails in this block
    recovered: bool = False    # v3.5.2: EQ divergence / non-finite samples cleaned up


class LiveFmPipeline:
    def __init__(self, fs: int = FS_IN, offset_hz: int = OFFSET_HZ,
                 bins: int = DEFAULT_BINS, span_hz: int = LIVE_SPAN_HZ) -> None:
        self.fs = fs
        self.offset_hz = offset_hz
        self.bins = bins
        self.span_hz = span_hz
        self.demod = WbfmDemodulator(fs, offset_hz)
        self._window = np.hanning(FFT_SIZE).astype(np.float32)
        self._fft_rel = (np.arange(FFT_SIZE) - FFT_SIZE / 2) * fs / FFT_SIZE
        self._display_rel = (offset_hz + (np.arange(bins) + 0.5) / bins * span_hz
                             - span_hz / 2)
        self._floor: float | None = None
        self._received = None       # display bins the SDR really receives (None: all)

    def set_usable(self, usable_hz: float | None) -> None:
        """For an SDR that captures less than fs: ignore the empty spectrum beyond it, which
        would otherwise pass for the noise floor (and give an SNR of over 100 dB)."""
        inside = np.abs(self._display_rel) <= (usable_hz or np.inf) / 2
        self._received = None if inside.all() or not inside.any() else inside

    def hardware_center(self, tuned_hz: int) -> int:
        """Tune the SDR below the station so its DC spike misses the channel."""
        return int(tuned_hz - self.offset_hz)

    def reset(self) -> None:
        self.demod.reset()

    def spectrum(self, iq: np.ndarray) -> np.ndarray:
        segments = min(FFT_SEGMENTS, len(iq) // FFT_SIZE)
        if segments == 0:
            return np.full(self.bins, NOISE_FLOOR_DB, dtype=np.float32)
        x = iq[: segments * FFT_SIZE].reshape(segments, FFT_SIZE) * self._window
        power = np.mean(np.abs(np.fft.fft(x, axis=1)) ** 2, axis=0)
        db = 10 * np.log10(np.fft.fftshift(power) + 1e-12)
        c = FFT_SIZE // 2  # hide the DC spike
        db[c - 2:c + 3] = np.mean(np.concatenate((db[c - 8:c - 2], db[c + 3:c + 9])))
        frame = np.interp(self._display_rel, self._fft_rel, db)
        if self._received is None:
            floor = float(np.percentile(frame, 20))
        else:
            floor = float(np.percentile(frame[self._received], 20))
            frame[~self._received] = floor
        self._floor = floor if self._floor is None else 0.9 * self._floor + 0.1 * floor
        return (frame + (NOISE_FLOOR_DB - self._floor)).astype(np.float32)

    def set_bandwidth(self, hz: float) -> int:
        return self.demod.set_bandwidth(hz)

    def set_edges(self, lo_hz: float, hi_hz: float) -> tuple[int, int]:
        return self.demod.set_edges(lo_hz, hi_hz)

    @property
    def bandwidth_hz(self) -> int:
        return self.demod.bandwidth_hz

    def demodulate(self, iq: np.ndarray):
        """Audio path only (every block). Returns a DemodResult."""
        return self.demod.process(iq)

    def display(self, iq: np.ndarray, tuned_hz: int, result=None,
                generation: int = 0) -> LiveBlock:
        """Spectrum + SNR for the screen (only when a frame is due)."""
        frame = self.spectrum(iq)
        snr = estimate_snr(frame, tuned_hz / 1e6, self.span_hz / 1e6,
                           self.demod.bandwidth_hz / 1e6)
        audio = result.audio if result is not None else np.zeros((0, 2), np.float32)
        rds = result.rds.snapshot() if result is not None and result.rds is not None else None
        block = LiveBlock(frame, snr, audio,
                          result.pilot_level if result is not None else 0.0,
                          bool(result.stereo) if result is not None else False,
                          int(tuned_hz), generation, rds)
        if result is not None:
            block.blend = result.blend
            block.stereo_quality_db = result.stereo_quality_db
            block.freq_offset_hz = result.freq_offset_hz
            block.eq_quality = result.eq_quality
            block.eq_improvement_db = result.eq_improvement_db
            block.eq_state = result.eq_state
            block.recovered = bool(getattr(result, "recovered", False))
        return block

    def process(self, iq: np.ndarray, tuned_hz: int) -> LiveBlock:
        """Everything for one block (tests and simple callers)."""
        return self.display(iq, tuned_hz, self.demodulate(iq))
