"""FM reception helpers (v3.5): pure numpy, no Qt.

  * IF filter edges (asymmetric channel filter) helpers
  * StereoBlend: smooth stereo -> mono blend with hysteresis
  * CmaEqualizer: adaptive constant-modulus equalizer for multipath
  * GainSweep / choose_best_gain / clip_fraction: the gain optimizer
  * ppm helpers: estimate the dongle's frequency error from an FM carrier
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# ---------------------------------------------------------------------------
# Channel filter edges
# ---------------------------------------------------------------------------
EDGE_MIN_HZ = 25_000
EDGE_MAX_HZ = 150_000
EDGE_STEP_HZ = 100
DEFAULT_EDGE_HZ = 125_000


def clamp_edge(hz: float) -> int:
    """One side of the channel filter, measured from the station: 25..150 kHz, 0.1 kHz steps."""
    snapped = int(round(float(hz) / EDGE_STEP_HZ)) * EDGE_STEP_HZ
    return max(EDGE_MIN_HZ, min(EDGE_MAX_HZ, snapped))


def edges_from_bandwidth(bw_hz: float) -> tuple[int, int]:
    half = int(bw_hz) // 2
    half = max(EDGE_MIN_HZ, min(EDGE_MAX_HZ, half))
    return half, half


def edges_text(lo_hz: int, hi_hz: int) -> str:
    if lo_hz == hi_hz:
        return f"{(lo_hz + hi_hz) / 1000:g} kHz"
    return f"-{lo_hz / 1000:g}/+{hi_hz / 1000:g} kHz"


# ---------------------------------------------------------------------------
# Stereo blend
# ---------------------------------------------------------------------------
# Calibrated on a real capture (v3.5): a strong local station (CNR about 39 dB, pilot 11.7 %)
# scores about 21.5 dB with the wide filter, and should be full stereo.
BLEND_LO_DB = 7.0        # stereo-band quality at or below this: mono
BLEND_HI_DB = 17.0       # at or above this (plus hysteresis while rising): full stereo
BLEND_HYST_DB = 3.0      # rising needs this much more than falling
BLEND_FALL = 0.35        # per update: drop toward mono quickly (noise is annoying)
BLEND_RISE = 0.06        # come back slowly (about 1-2 s), so it doesn't pump


class StereoBlend:
    """Blend amount 0 (mono) .. 1 (full stereo) from stereo-band quality in dB.

    Hysteresis: the thresholds move up by BLEND_HYST_DB while the target is rising, so a
    signal hovering at a threshold does not flap. The amount moves smoothly (fast toward mono,
    slow back to stereo).
    """

    def __init__(self, lo_db: float = BLEND_LO_DB, hi_db: float = BLEND_HI_DB) -> None:
        self.lo_db = lo_db
        self.hi_db = hi_db
        self.amount = 0.0
        self.target = 0.0
        self.quality_db = 0.0

    def reset(self) -> None:
        self.amount = 0.0
        self.target = 0.0

    def update(self, quality_db: float, pilot: bool) -> float:
        self.quality_db = float(quality_db)
        if not pilot:
            # No pilot means no 38 kHz reference: L-R is garbage, so go mono at once.
            self.target = self.amount = 0.0
            return 0.0
        else:
            up = (quality_db - self.lo_db - BLEND_HYST_DB) / (self.hi_db - self.lo_db)
            down = (quality_db - self.lo_db) / (self.hi_db - self.lo_db)
            up, down = float(np.clip(up, 0, 1)), float(np.clip(down, 0, 1))
            if up > self.target:
                want = up                # clearly better: rise
            elif down < self.target:
                want = down              # clearly worse: fall
            else:
                want = self.target       # inside the hysteresis band: hold
        self.target = want
        rate = BLEND_FALL if want < self.amount else BLEND_RISE
        self.amount += (want - self.amount) * rate
        if abs(self.amount - want) < 1e-3:
            self.amount = want
        return self.amount


def stereo_quality_db(mpx: np.ndarray, pilot_level: float, fs: int = 240_000) -> float:
    """Pilot-to-noise in dB, with the noise measured where the MPX has no program content
    (62-94 kHz, above RDS), scaled to the 15 kHz L-R band at 38 kHz (FM noise rises as f^2)."""
    n = len(mpx)
    if n < 2048 or pilot_level <= 0:
        return 0.0
    spec = np.abs(np.fft.rfft(mpx * np.hanning(n))) ** 2
    hz = fs / n
    band = spec[int(62_000 / hz):int(94_000 / hz)]
    if not len(band):
        return 0.0
    density = float(np.mean(band)) * (38.0 / 78.0) ** 2
    noise = density * (2 * 15_000 / hz)                     # 23..53 kHz
    # Same scaling for the pilot: the hann window's coherent gain is 0.5
    pilot = (pilot_level * n * 0.5 / 2) ** 2 * 2            # both FFT bins of a real tone
    return float(10 * math.log10(max(pilot, 1e-20) / max(noise, 1e-20)))


# ---------------------------------------------------------------------------
# CMA equalizer
# ---------------------------------------------------------------------------
EQ_NLMS_EPS = 1e-3          # v3.5.2 normalized step
EQ_ERR_CLIP = 4.0           # v3.5.2 CMA error clip
EQ_MAX_WEIGHT_NORM = 8.0


class CmaEqualizer:
    """Adaptive FIR that restores FM's constant envelope (multipath makes it ripple).

    Block-LMS form of the constant modulus algorithm: the taps are updated once per
    sub-block of 'block' samples with the averaged gradient, which vectorizes in numpy.
    Runs on the decimated channel (240 kS/s), before the FM discriminator.
    """

    def __init__(self, taps: int = 15, mu: float = 0.004, block: int = 128) -> None:
        self.ntaps = int(taps)
        self.mu = float(mu)
        self.block = int(block)
        self.reset()

    def reset(self) -> None:
        self.w = np.zeros(self.ntaps, np.complex64)
        self.w[self.ntaps // 2] = 1.0
        self._hist = np.zeros(self.ntaps - 1, np.complex64)
        self._power = None
        self.ripple_in = 0.0
        self.ripple_out = 0.0
        self.resets = 0
        self.blocks = 0
        self.diverged = False

    @property
    def quality(self) -> float:
        """0..1: how flat the output envelope is (1 = perfect constant envelope)."""
        return float(np.clip(1.0 - 2.0 * self.ripple_out, 0.0, 1.0))

    @property
    def improvement_db(self) -> float:
        if self.ripple_out <= 0 or self.ripple_in <= 0:
            return 0.0
        return float(20 * math.log10(self.ripple_in / self.ripple_out))

    def _identity(self) -> np.ndarray:
        w = np.zeros(self.ntaps, np.complex64)
        w[self.ntaps // 2] = 1.0
        return w

    def _sanitize_state(self) -> bool:
        """v3.5.2: never carry inf/NaN over from an earlier block. True if something was bad."""
        bad = False
        if self._power is not None and not math.isfinite(self._power):
            self._power = None
            bad = True
        if not (math.isfinite(self.ripple_in) and math.isfinite(self.ripple_out)):
            self.ripple_in = self.ripple_out = 0.0
            bad = True
        if not np.all(np.isfinite(self.w)):
            self.w = self._identity()
            bad = True
        if not np.all(np.isfinite(self._hist)):
            self._hist = np.zeros(self.ntaps - 1, np.complex64)
            bad = True
        return bad

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.complex64)
        n = len(x)
        if n == 0:
            return x
        self.diverged = False
        stale_bad = self._sanitize_state()
        bad_input = stale_bad or not np.all(np.isfinite(x))
        if bad_input:
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.complex64)
        with np.errstate(over="ignore", invalid="ignore"):
            # Power in float64: squaring float32 samples above ~1e19 overflowed to inf,
            # and a smoothed inf power made the gain 0 forever (silence until restart).
            p = float(np.mean(np.abs(x.astype(np.complex128)) ** 2))
            self._power = p if self._power is None else 0.8 * self._power + 0.2 * p
            # A level jump (e.g. one huge block) must not leave the smoothed power far off
            # for many blocks: the normalized signal would underflow toward zero.
            if p > 0 and (self._power > 16.0 * p or self._power < p / 16.0):
                self._power = p
            if not math.isfinite(self._power) or self._power <= 0:
                self._power = p if math.isfinite(p) and p > 0 else 1.0
            g = np.float32(1.0 / math.sqrt(self._power + 1e-20))
            xn = (x * g).astype(np.complex64)
            if not np.all(np.isfinite(xn)):
                xn = np.nan_to_num(xn, nan=0.0, posinf=0.0, neginf=0.0).astype(np.complex64)
                bad_input = True
            buf = np.concatenate((self._hist, xn))
            self._hist = buf[-(self.ntaps - 1):].copy()
            win = sliding_window_view(buf, self.ntaps)[:, ::-1]   # row k: x[k], x[k-1], ...
            out = np.empty(n, np.complex64)
            w = self.w
            b = self.block
            diverged = bad_input
            for s in range(0, n, b):
                xb = win[s:s + b]
                y = xb @ w
                out[s:s + b] = y
                # Normalized (NLMS-style) CMA step: mu / (eps + mean |x|^2 * taps), so the
                # step no longer depends on the input level; error and taps are clipped.
                e = y * (np.abs(y) ** 2 - 1.0).astype(np.float32)
                np.clip(e.real, -EQ_ERR_CLIP, EQ_ERR_CLIP, out=e.real)
                np.clip(e.imag, -EQ_ERR_CLIP, EQ_ERR_CLIP, out=e.imag)
                px = float(np.mean(np.abs(xb) ** 2))
                if not math.isfinite(px):
                    diverged = True
                    break
                mu = np.float32(self.mu / (EQ_NLMS_EPS + px * self.ntaps) * self.ntaps)
                w = w - mu * (xb.conj().T @ e) / np.float32(len(y))
                if not np.all(np.isfinite(w)) or not np.all(np.isfinite(y)):
                    diverged = True
                    break
                nw = float(np.linalg.norm(w))
                if nw > EQ_MAX_WEIGHT_NORM:
                    w = w * np.float32(EQ_MAX_WEIGHT_NORM / nw)
            if not diverged and (not np.all(np.isfinite(w)) or not np.all(np.isfinite(out))
                                 or float(np.linalg.norm(w)) > 8.0):
                diverged = True
        self.blocks += 1
        if diverged:
            self.w = self._identity()                          # diverged: start again
            self._hist = np.zeros(self.ntaps - 1, np.complex64)
            self._power = None
            self.resets += 1
            self.diverged = True
            self.ripple_in = self.ripple_out = 0.0
            # Hand back the un-equalized (sanitized, level-matched) block, never inf/NaN.
            lvl_in = float(np.sqrt(np.mean(np.abs(x.astype(np.complex128)) ** 2)))
            return x.copy() if lvl_in > 0 else np.zeros(n, np.complex64)
        self.w = w.astype(np.complex64)
        ain, aout = np.abs(xn), np.abs(out)
        rin = float(np.std(ain) / (np.mean(ain) + 1e-12))
        rout = float(np.std(aout) / (np.mean(aout) + 1e-12))
        a = 0.3 if self.blocks > 1 else 1.0
        self.ripple_in += (rin - self.ripple_in) * a
        self.ripple_out += (rout - self.ripple_out) * a
        if not (math.isfinite(self.ripple_in) and math.isfinite(self.ripple_out)):
            self.ripple_in = self.ripple_out = 0.0
        return out


def envelope_ripple(x: np.ndarray) -> float:
    a = np.abs(np.asarray(x))
    return float(np.std(a) / (np.mean(a) + 1e-12))


# ---------------------------------------------------------------------------
# Gain optimizer
# ---------------------------------------------------------------------------
CLIP_LIMIT = 0.001        # more than 0.1% of 8-bit samples at 0 or 255: overloaded
PREFER_LOWER_DB = 1.0     # a lower gain within this much SNR of the best wins (headroom)


def clip_fraction(raw) -> float:
    """Share of 8-bit samples stuck at the rails (0 or 255). Works on bytes or complex IQ."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        a = np.frombuffer(raw, np.uint8)
        if not len(a):
            return 0.0
        return float(np.count_nonzero((a == 0) | (a == 255)) / len(a))
    iq = np.asarray(raw)
    if not len(iq):
        return 0.0
    lim = 0.995
    hits = np.count_nonzero(np.abs(iq.real) >= lim) + np.count_nonzero(np.abs(iq.imag) >= lim)
    return float(hits / (2 * len(iq)))


RMS_TARGET = 80.0         # ADC counts (of 127.5) to aim for when several gains are as good
RMS_MAX = 100.0


def rms_counts(raw) -> float:
    """RMS of the 8-bit samples in ADC counts (127.5 = full scale), bytes or complex IQ."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        a = np.frombuffer(raw, np.uint8)
        if not len(a):
            return 0.0
        return float(np.sqrt(np.mean((a.astype(np.float32) - 127.5) ** 2)))
    iq = np.asarray(raw)
    if not len(iq):
        return 0.0
    return float(np.sqrt(np.mean(np.abs(iq) ** 2) / 2) * 127.5)


@dataclass
class GainPoint:
    gain_db: float
    snr_db: float
    clip: float
    rms: float = 0.0          # ADC counts per channel (0 = not measured)

    @property
    def overloaded(self) -> bool:
        return self.clip > CLIP_LIMIT


def choose_best_gain(points: list[GainPoint]) -> GainPoint | None:
    """Highest SNR without overload; a lower gain within PREFER_LOWER_DB of it wins."""
    ok = [p for p in points if not p.overloaded]          # clipping is a hard limit
    if not ok:
        return min(points, key=lambda p: (p.clip, p.gain_db)) if points else None
    best = max(p.snr_db for p in ok)
    near = [p for p in ok if p.snr_db >= best - PREFER_LOWER_DB]
    measured = [p for p in near if 0 < p.rms <= RMS_MAX]
    if measured:          # as good as each other: the level closest to ~80 counts
        return min(measured, key=lambda p: (abs(p.rms - RMS_TARGET), p.gain_db))
    return min(near, key=lambda p: p.gain_db)


def sweep_steps(gains: list[float], max_steps: int = 15) -> list[float]:
    """Spread at most max_steps over the tuner's gain table (always includes both ends)."""
    g = sorted(set(float(x) for x in gains))
    if len(g) <= max_steps:
        return g
    idx = np.unique(np.round(np.linspace(0, len(g) - 1, max_steps)).astype(int))
    return [g[i] for i in idx]


@dataclass
class GainSweep:
    """Step-by-step state machine (used by the worker thread and by the simulator)."""
    gains: list[float]
    settle: int = 1           # blocks thrown away after each gain change
    measure: int = 3          # blocks averaged per gain
    points: list[GainPoint] = field(default_factory=list)
    index: int = 0
    _seen: int = 0
    _snr: list = field(default_factory=list)
    _clip: list = field(default_factory=list)
    _rms: list = field(default_factory=list)
    cancelled: bool = False

    @property
    def done(self) -> bool:
        return self.cancelled or self.index >= len(self.gains)

    @property
    def current_gain(self) -> float | None:
        return None if self.done else self.gains[self.index]

    @property
    def progress(self) -> float:
        return min(1.0, self.index / max(1, len(self.gains)))

    def feed(self, snr_db: float, clip: float, rms: float = 0.0) -> bool:
        """One block measured at current_gain. Returns True when the gain should change."""
        if self.done:
            return False
        self._seen += 1
        if self._seen <= self.settle:
            return False
        self._snr.append(float(snr_db))
        self._clip.append(float(clip))
        self._rms.append(float(rms))
        if len(self._snr) < self.measure:
            return False
        self.points.append(GainPoint(self.gains[self.index], float(np.median(self._snr)),
                                     float(np.max(self._clip)), float(np.median(self._rms))))
        self.index += 1
        self._seen = 0
        self._snr, self._clip, self._rms = [], [], []
        return True

    def hold(self, blocks: int) -> None:
        """Also skip this many blocks that were already captured (queued) at the old gain."""
        self._seen = -max(0, int(blocks))

    def best(self) -> GainPoint | None:
        return choose_best_gain(self.points)


def simulated_gain_point(gain_db: float, station_snr_db: float) -> GainPoint:
    """Toy RTL-SDR model for the simulator: low gain is limited by the 8-bit ADC noise,
    high gain by tuner noise and then overload (sooner on strong stations)."""
    adc_limited = station_snr_db - max(0.0, 30.0 - gain_db) * 0.8
    overload_at = 46.0 - max(0.0, station_snr_db - 25.0) * 0.6
    over = max(0.0, gain_db - overload_at)
    snr = adc_limited - over * 1.5
    clip = 0.0 if over <= 0 else min(0.2, 0.0005 * (2.0 ** over))
    return GainPoint(gain_db, round(snr, 2), clip)


# ---------------------------------------------------------------------------
# PPM correction
# ---------------------------------------------------------------------------
PPM_LIMIT = 200


def ppm_from_offset(offset_hz: float, station_hz: float, current_ppm: int = 0) -> int:
    """The FM discriminator's DC is the station's offset from where we think it is.
    A dongle crystal that runs e ppm fast puts the station at -e * f below, so the
    residual error is -offset / f; add it to the correction already applied."""
    if station_hz <= 0:
        return int(current_ppm)
    resid = -offset_hz / station_hz * 1e6
    return int(max(-PPM_LIMIT, min(PPM_LIMIT, round(current_ppm + resid))))


class PpmEstimator:
    """Collect carrier-offset readings over a few seconds and turn them into a ppm value."""

    def __init__(self, station_hz: int, current_ppm: int = 0, seconds: float = 4.0) -> None:
        self.station_hz = int(station_hz)
        self.current_ppm = int(current_ppm)
        self.seconds = seconds
        self.readings: list[float] = []
        self.elapsed = 0.0

    def feed(self, offset_hz: float, dt: float) -> None:
        self.readings.append(float(offset_hz))
        self.elapsed += dt

    @property
    def done(self) -> bool:
        return self.elapsed >= self.seconds and len(self.readings) >= 5

    def offset_hz(self) -> float:
        r = np.asarray(self.readings[len(self.readings) // 3:] or [0.0])   # skip settling
        return float(np.median(r))

    def spread_hz(self) -> float:
        r = np.asarray(self.readings[len(self.readings) // 3:] or [0.0])
        return float(np.percentile(r, 90) - np.percentile(r, 10)) if len(r) > 2 else 0.0

    def result(self) -> int:
        return ppm_from_offset(self.offset_hz(), self.station_hz, self.current_ppm)



# ---------------------------------------------------------------------------
# Smart EQ (v3.5.1): Off / Auto / On
# ---------------------------------------------------------------------------
EQ_MODES = ("off", "auto", "on")
AUTO_ENGAGE_DB = 1.5        # equalized envelope ripple at least this much lower: engage
AUTO_RELEASE_DB = 0.7       # ...and stay engaged until the improvement drops below this
AUTO_CLEAN_RIPPLE = 0.05    # input envelope ripple below this: clean signal, nothing to fix
AUTO_HOLD_BLOCKS = 6        # decisions need this many blocks in a row (about 0.4 s)
AUTO_RETRY_BLOCKS = 45      # after instability, try again after about 3 s
AUTO_SETTLE_BLOCKS = 12
AUTO_TAP_JUMP = 0.08        # tap change per block (relative) that counts as unsettled


class SmartEqualizer:
    """Wraps the CMA equalizer with an Off / Auto / On mode.

    Auto runs the equalizer in the background (so its effect can be measured) but only
    passes its output on when it clearly flattens the envelope. It bypasses on clean
    signals and when the equalizer is unstable (diverged, or taps still moving a lot,
    which would warble or pump). Hysteresis and hold times stop it flapping.
    """

    def __init__(self, wide_if: bool = True, mode: str = "auto") -> None:
        self.wide_if = bool(wide_if)
        self.eq = (CmaEqualizer(taps=31, mu=0.002) if self.wide_if
                   else CmaEqualizer(taps=15, mu=0.004))
        self.mode = "auto"
        self.state = "bypassed"       # off | on | active | clean | unstable
        self.active = False
        self._good = 0
        self._bad = 0
        self._unstable_left = 0
        self._prev_w = self.eq.w.copy()
        self._mix = 0.0               # 0 = raw, 1 = equalized (crossfades over a block)
        self.reset_event = False      # v3.5.2: set for the block in which the EQ diverged
        self.set_mode(mode)

    def reset(self) -> None:
        self.eq.reset()
        self._prev_w = self.eq.w.copy()
        self._good = self._bad = 0
        self._unstable_left = 0
        if self.mode == "auto":
            self.active = False
            self.state = "clean"
            self._mix = 0.0

    def set_mode(self, mode: str) -> None:
        mode = str(mode).lower()
        if mode not in EQ_MODES:
            mode = "auto"
        self.mode = mode
        self._good = self._bad = 0
        self._unstable_left = 0
        if mode == "off":
            self.state, self.active, self._mix = "off", False, 0.0
        elif mode == "on":
            self.state, self.active, self._mix = "on", True, 1.0
        else:
            self.state, self.active, self._mix = "clean", False, 0.0

    @property
    def quality(self) -> float:
        return self.eq.quality

    @property
    def improvement_db(self) -> float:
        return self.eq.improvement_db

    def label(self) -> tuple[str, str]:
        """(text, colour state) for the badge."""
        if self.mode == "off":
            return "EQ: Off", "off"
        if self.mode == "on":
            return "EQ: On", "on"
        if self.state == "active":
            return "EQ: Auto, active", "active"
        if self.state == "unstable":
            return "EQ: Auto, bypassed (unstable)", "unstable"
        if self.state == "live/IQ only":
            return "EQ: Auto (live/IQ only)", "idle"
        return "EQ: Auto, bypassed (clean)", "clean"

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "off" or len(x) == 0:
            return x
        self.reset_event = False
        bad_in = not np.all(np.isfinite(x))
        if bad_in:
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.complex64)
        resets = self.eq.resets
        y = self.eq.process(x)
        with np.errstate(over="ignore", invalid="ignore"):
            jump = float(np.linalg.norm(self.eq.w - self._prev_w) / (np.linalg.norm(self.eq.w) + 1e-12))
        if not math.isfinite(jump):
            jump = 0.0
        self._prev_w = self.eq.w.copy()
        diverged = (bad_in or self.eq.resets != resets or getattr(self.eq, "diverged", False)
                    or not np.all(np.isfinite(y))
                    or not (math.isfinite(self.eq.ripple_in) and math.isfinite(self.eq.ripple_out)))
        if diverged:
            self.reset_event = True
            print("EQ diverged, reset", flush=True)
            y = x                      # un-equalized block
            self.active = False
            self._mix = 0.0
            self._unstable_left = AUTO_RETRY_BLOCKS
            self.state = "unstable"
            self._good = self._bad = 0
            if self.mode == "on":
                self.active = False
            return x
        if self.mode == "on":
            self.active, self._mix = True, 1.0
            return y
        worse = self.eq.ripple_out > self.eq.ripple_in * 1.05
        unsettled = jump > AUTO_TAP_JUMP and self.eq.blocks > 8
        # Startup: the CMA begins at a unit centre tap and takes a few blocks to settle,
        # so its output is briefly rougher than its input. That is not instability.
        settling = self.eq.blocks <= AUTO_SETTLE_BLOCKS
        # On a clean signal a tiny ripple increase is meaningless; only call it unstable
        # when there is real ripple to begin with.
        worse = worse and self.eq.ripple_in >= AUTO_CLEAN_RIPPLE
        if diverged or (worse and not settling):
            self._unstable_left = AUTO_RETRY_BLOCKS
        if self._unstable_left > 0:
            self._unstable_left -= 1
            self.active = False
            self.state = "unstable"
            self._good = self._bad = 0
        else:
            rin, imp = self.eq.ripple_in, self.eq.improvement_db
            if not self.active:
                want = rin >= AUTO_CLEAN_RIPPLE and imp >= AUTO_ENGAGE_DB and not unsettled
                self._good = self._good + 1 if want else 0
                if self._good >= AUTO_HOLD_BLOCKS:
                    self.active = True
                    self._good = 0
            else:
                drop = imp < AUTO_RELEASE_DB or rin < AUTO_CLEAN_RIPPLE * 0.6
                self._bad = self._bad + 1 if drop else 0
                if self._bad >= AUTO_HOLD_BLOCKS * 2:     # slower to let go: no pumping
                    self.active = False
                    self._bad = 0
            self.state = "active" if self.active else "clean"
        # crossfade to avoid clicks when engaging or bypassing
        target = 1.0 if self.active else 0.0
        if self._mix == target:
            return y if target == 1.0 else x
        ramp = np.linspace(self._mix, target, len(x), dtype=np.float32)
        self._mix = target
        # match levels: CMA normalizes power, so rescale the equalized output to the input
        with np.errstate(over="ignore", invalid="ignore"):
            g = math.sqrt((float(np.mean(np.abs(x.astype(np.complex128)) ** 2)) + 1e-20)
                          / (float(np.mean(np.abs(y.astype(np.complex128)) ** 2)) + 1e-20))
            out = ((1 - ramp) * x + ramp * y * np.float32(g if math.isfinite(g) else 1.0)).astype(np.complex64)
        if not np.all(np.isfinite(out)):
            out = x
        return out
