"""Pure numpy spectrum helpers and the simulated FM band (no Qt needed)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_SPAN_MHZ = 2.0
DEFAULT_BINS = 512
DB_MIN = -105.0
DB_MAX = -35.0
CHANNEL_BW_MHZ = 0.2
NOISE_FLOOR_DB = -95.0


# ---------------------------------------------------------------------------
# Pure helpers (tested without a GUI)
# ---------------------------------------------------------------------------
def freq_from_x(x: float, width: float, center_mhz: float,
                span_mhz: float = DEFAULT_SPAN_MHZ) -> float:
    """Frequency (MHz) at horizontal pixel x of a widget width pixels wide."""
    if width <= 0:
        return center_mhz
    fraction = min(1.0, max(0.0, x / width))
    return center_mhz - span_mhz / 2 + fraction * span_mhz


def build_colormap() -> np.ndarray:
    """256-entry 0xFFRRGGBB colormap: navy, blue, cyan, yellow, orange, red."""
    stops = [
        (0.00, (3, 5, 36)),
        (0.22, (8, 38, 150)),
        (0.45, (0, 170, 230)),
        (0.62, (40, 225, 220)),
        (0.74, (255, 240, 40)),
        (0.88, (255, 140, 20)),
        (1.00, (230, 30, 30)),
    ]
    pos = np.array([s[0] for s in stops])
    xs = np.linspace(0.0, 1.0, 256)
    channels = [np.interp(xs, pos, [s[1][c] for s in stops]) for c in range(3)]
    r, g, b = (np.round(c).astype(np.uint32) for c in channels)
    return (np.uint32(0xFF000000) | (r << 16) | (g << 8) | b).astype(np.uint32)


def estimate_snr(frame_db: np.ndarray, center_mhz: float,
                 span_mhz: float = DEFAULT_SPAN_MHZ,
                 bandwidth_mhz: float = CHANNEL_BW_MHZ) -> float:
    """Estimate SNR (dB) of the channel at the center of a spectrum frame."""
    bins = len(frame_db)
    half = bandwidth_mhz / 2 / span_mhz * bins
    lo = max(0, int(round(bins / 2 - half)))
    hi = min(bins, int(round(bins / 2 + half)))
    channel = frame_db[lo:hi]
    if channel.size == 0:
        return 0.0
    channel_db = 10 * np.log10(np.mean(10 ** (channel / 10)))
    noise_db = np.percentile(frame_db, 25)
    return float(max(0.0, channel_db - noise_db))


# ---------------------------------------------------------------------------
# Simulated RF source
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimStation:
    freq_mhz: float
    snr_db: float  # peak strength above the noise floor
    name: str


DEFAULT_SIM_STATIONS: tuple[SimStation, ...] = (
    SimStation(97.9, 52.0, "97.9"),
    SimStation(98.9, 44.0, "98.9"),
    SimStation(102.3, 49.0, "102.3"),
    SimStation(95.7, 22.0, "95.7"),
    SimStation(100.5, 36.0, "100.5"),
    SimStation(93.9, 13.0, "93.9"),
    SimStation(104.9, 10.0, "104.9"),
)


# v3.8.0: simulated AM broadcast stations (kHz, SNR dB) used by AM auto-scan.
SIM_AM_SCAN_STATIONS = (
    (540, 24.0), (670, 34.0), (720, 28.0), (780, 38.0), (890, 31.0), (1000, 22.0),
    (1090, 42.0), (1120, 33.0), (1200, 21.0), (1380, 18.0), (1500, 23.0), (1680, 15.0),
)


class SimulatedFmSource:
    """Generates realistic-looking FM band spectrum frames (dB)."""

    def __init__(self, bins: int = DEFAULT_BINS, span_mhz: float = DEFAULT_SPAN_MHZ,
                 stations: tuple[SimStation, ...] = DEFAULT_SIM_STATIONS,
                 seed: int | None = None) -> None:
        self.bins = bins
        self.span_mhz = span_mhz
        self.stations = stations
        self.noise_floor_db = NOISE_FLOOR_DB
        self.gain_offset_db = 0.0
        self._rng = np.random.default_rng(seed)
        self._t = 0.0

    def set_gain(self, auto: bool, gain_db: float) -> None:
        """Manual gain shifts the whole display level (signal and noise)."""
        self.gain_offset_db = 0.0 if auto else (gain_db - 28.0) * 0.35

    def read_frame(self, center_mhz: float) -> np.ndarray:
        n = self.bins
        self._t += 1.0
        offsets = (np.arange(n) + 0.5) / n - 0.5
        freqs = center_mhz + offsets * self.span_mhz
        noise_lin = 10 ** (self.noise_floor_db / 10)
        # Averaged-FFT style noise: gamma(8)/8 gives about +-1.5 dB of grass.
        power = noise_lin * self._rng.gamma(8.0, 1.0 / 8.0, n)

        # v3.8.0: simulated AM broadcast carriers (narrow, ~10 kHz) for AM scans.
        if center_mhz < 3.0:
            bin_mhz = self.span_mhz / n
            for j, (khz, snr) in enumerate(SIM_AM_SCAN_STATIONS):
                f = khz / 1000.0
                if abs(f - center_mhz) > self.span_mhz / 2 + 0.02:
                    continue
                df = freqs - f
                peak = noise_lin * 10 ** (snr / 10)
                width = max(0.0012, bin_mhz * 0.8)
                power += peak * np.exp(-(df / width) ** 2)
                power += 0.15 * peak * (np.exp(-((df - 0.001) / width) ** 2)
                                        + np.exp(-((df + 0.001) / width) ** 2))

        for i, st in enumerate(self.stations):
            if abs(st.freq_mhz - center_mhz) > self.span_mhz / 2 + 0.3:
                continue
            df = freqs - st.freq_mhz
            adf = np.abs(df)
            peak = noise_lin * 10 ** (st.snr_db / 10)
            # Flat-topped wideband-FM pedestal (about 170 kHz wide) with skirts.
            shape = 1.0 / (1.0 + (adf / 0.09) ** 16)
            skirt = 0.0004 * np.exp(-adf / 0.09)
            # Program audio makes the pedestal bumpy and moving.
            wobble = 1.0 + 0.45 * np.sin(2 * np.pi * (df * 16.0) + self._t * 0.35 + i)
            wobble += 0.25 * np.sin(2 * np.pi * (df * 41.0) - self._t * 0.6 + 2 * i)
            grass = self._rng.gamma(6.0, 1.0 / 6.0, n)
            carrier = 1.4 * np.exp(-(df / 0.012) ** 2) * (
                0.6 + 0.4 * np.sin(self._t * 0.21 + i)
            )
            power += peak * (shape * np.clip(wobble, 0.25, 1.9) * grass * 0.75
                             + skirt + carrier * 0.5)

        frame = 10 * np.log10(power) + self.gain_offset_db
        return frame.astype(np.float32)


# Simulated RDS: (PI, PS, RadioText, PTY). PS names follow the seeded preset labels
# (PS is limited to 8 characters, so long labels are shortened; RadioText has the full name).
SIM_RDS = {
    97.9: (0x54A8, "979 XFM", "979 XFM - Rock that rocks. Now playing: Simulated Song by The Demo Band", 5),
    98.9: (0x4B2E, "THE GAME", "98.9 The Game - Sports talk all day", 3),
    102.3: (0x5C11, "KJ CNTRY", "KJ Country - Today's country hits", 10),
    100.5: (0x4F3A, "MIX1005", "Mix 100.5 - Simulated adult hits", 7),
}


def sim_rds_for(mhz: float):
    for freq, info in SIM_RDS.items():
        if abs(freq - mhz) < 0.05:
            return info
    return None
