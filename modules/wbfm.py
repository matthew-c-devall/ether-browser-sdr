"""From-scratch wideband FM broadcast receiver in numpy.

Chain (1.92 Msps in):
  shift station to 0 Hz -> lowpass + decimate by 8 (240 kHz MPX)
  -> polar discriminator -> stereo decode (19 kHz pilot, 38 kHz L-R)
  -> 15 kHz lowpass + decimate by 5 (48 kHz) -> 75 us de-emphasis (US).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from modules.rds import RdsDecoder, RdsState, biphase_baseband, differential_encode
from modules.fm_reception import SmartEqualizer,  CmaEqualizer, StereoBlend, clamp_edge, stereo_quality_db
from modules.dsp import (
    TWO_PI,
    DecimatingFir,
    Mixer,
    MovingAverage,
    OnePoleLowpass,
    QuadratureDemod,
    lowpass_taps,
)

FS_IN = 1_920_000
DECIM_IF = 8                        # narrow path (monitor channels): straight to 240 kHz
DECIM_IF_WIDE = 4                   # FM tab (v3.5): 480 kHz IF so the filter can pass the
FS_IF_WIDE = FS_IN // DECIM_IF_WIDE  # whole FM signal (about 260 kHz); MPX then /2 to 240 kHz
IF_CAP_NARROW = 120_000.0           # filter cutoff caps (Nyquist of each IF rate, with margin)
IF_CAP_WIDE = 190_000.0
AUDIO_LIMIT_KNEE = 0.9              # soft limiter: untouched below, never above 1.0
DECIM_AUDIO = 5
FS_MPX = FS_IN // DECIM_IF          # 240 kHz
FS_AUDIO = FS_MPX // DECIM_AUDIO    # 48 kHz
OFFSET_HZ = 250_000                 # station sits this far above the SDR center
MAX_DEVIATION_HZ = 75_000
PILOT_HZ = 19_000
DEEMPHASIS_US = 75.0                # US / Korea; Europe uses 50
STEREO_SCALE = 0.9                  # sum/diff are 0.45*(L+R), 0.45*(L-R)
PILOT_ON = 0.04                     # pilot amplitude (fraction of 75 kHz deviation)
PILOT_OFF = 0.025
DEFAULT_BANDWIDTH_HZ = 250_000      # channel filter width (the highlighted passband); v3.5 wider
LEGACY_BANDWIDTH_HZ = 200_000       # the v3.4 default
MIN_BANDWIDTH_HZ = 50_000
MAX_BANDWIDTH_HZ = 300_000
BANDWIDTH_STEP_HZ = 100       # v3.8.5: free-form dragging (was 5 kHz)
STEREO_MIN_BANDWIDTH_HZ = 120_000   # narrower than this and stereo is switched off


def clamp_bandwidth(hz: float) -> int:
    """Round to 0.1 kHz and clamp to 50..300 kHz."""
    snapped = int(round(float(hz) / BANDWIDTH_STEP_HZ)) * BANDWIDTH_STEP_HZ
    return max(MIN_BANDWIDTH_HZ, min(MAX_BANDWIDTH_HZ, snapped))


def channel_taps(lo_hz: float, hi_hz: float, num_taps: int = 129,
                 cap: float = IF_CAP_WIDE) -> np.ndarray:
    """Channel filter from the station's left/right edges. Symmetric edges give the same
    real low-pass as before; asymmetric edges give a complex band-pass (its centre moved
    by (hi - lo) / 2) that keeps the station at 0 Hz for the discriminator."""
    bw = float(lo_hz) + float(hi_hz)
    shift = (float(hi_hz) - float(lo_hz)) / 2
    cutoff = min(0.6 * bw, cap - abs(shift))
    lp = lowpass_taps(num_taps, cutoff, FS_IN)
    if abs(shift) < 1.0:
        return lp
    n = np.arange(num_taps) - (num_taps - 1) / 2
    return (lp * np.exp(2j * np.pi * shift * n / FS_IN)).astype(np.complex64)


def if_cutoff_hz(bandwidth_hz: int, wide: bool = True) -> float:
    """Lowpass cutoff for a channel width: 60 % of it (200 kHz -> 120 kHz, 250 kHz -> 150 kHz).
    The wide 480 kHz IF caps it at 190 kHz; the narrow 240 kHz IF (monitor) at 120 kHz."""
    return min(0.6 * bandwidth_hz, IF_CAP_WIDE if wide else IF_CAP_NARROW)


def soft_limit(x: np.ndarray, knee: float = AUDIO_LIMIT_KNEE) -> np.ndarray:
    """Leaves |x| <= knee alone and bends louder peaks smoothly so they never pass 1.0."""
    a = np.abs(x)
    over = a > knee
    if not np.any(over):
        return x
    room = 1.0 - knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + room * np.tanh((a[over] - knee) / room))
    return y


@dataclass
class DemodResult:
    audio: np.ndarray        # shape (n, 2) float32, about -1..1
    pilot_level: float       # nominal 0.08-0.10 when a stereo pilot is present
    stereo: bool
    rds: RdsState | None = None
    blend: float = 1.0           # 0 mono .. 1 full stereo (smooth blend)
    stereo_quality_db: float = 0.0
    freq_offset_hz: float = 0.0  # station carrier offset (for ppm estimation)
    eq_quality: float | None = None
    eq_improvement_db: float = 0.0
    eq_state: str = "off"        # off | on | active | clean | unstable (Smart EQ)
    eq_reset: bool = False       # v3.5.2: the equalizer diverged and was reset in this block
    recovered: bool = False      # v3.5.2: non-finite samples were caught and cleaned up
    eq_mode: str = "off"


class WbfmDemodulator:
    def __init__(self, fs_in: int = FS_IN, offset_hz: float = OFFSET_HZ,
                 stereo: bool = True, deemphasis_us: float | None = DEEMPHASIS_US,
                 bandwidth_hz: int = DEFAULT_BANDWIDTH_HZ, rds: bool = True,
                 wide_if: bool = True) -> None:
        if fs_in != FS_IN:
            raise ValueError(f"WbfmDemodulator expects {FS_IN} samples/s, got {fs_in}")
        self.fs_in = fs_in
        self.offset_hz = offset_hz
        self.stereo_enabled = stereo
        self.deemphasis_us = deemphasis_us
        self.rds_enabled = rds
        self.rds: RdsDecoder | None = None
        self.wide_if = bool(wide_if)
        self.decim_if = DECIM_IF_WIDE if self.wide_if else DECIM_IF
        self.fs_if = FS_IN // self.decim_if
        self.audio_limiter = True
        self.bandwidth_hz = clamp_bandwidth(bandwidth_hz)
        self.edges_hz = (self.bandwidth_hz / 2, self.bandwidth_hz / 2)
        self._if_taps = lowpass_taps(129, if_cutoff_hz(self.bandwidth_hz, self.wide_if), FS_IN)
        self.blend_enabled = True           # smooth stereo blend (False: hard switch)
        self.blender = StereoBlend()
        self.eq_enabled = False
        self.eq_mode = "off"
        self._recovered = False
        self._bad_input = False
        self.equalizer = None
        self.smart_eq = None
        self.eq_ms = 0.0
        self._quality_every = 2             # stereo-quality FFT every 2nd block
        self._audio_taps = lowpass_taps(201, 17_000, FS_MPX)
        self._w19 = TWO_PI * PILOT_HZ / FS_MPX
        self.reset()

    @property
    def stereo_allowed(self) -> bool:
        return self.stereo_enabled and self.bandwidth_hz >= STEREO_MIN_BANDWIDTH_HZ

    def set_bandwidth(self, hz: float) -> int:
        """Change the channel filter. Same tap count, so filter history carries
        over and there is at most a tiny transient. Call from the DSP thread."""
        self.bandwidth_hz = clamp_bandwidth(hz)
        self.edges_hz = (self.bandwidth_hz / 2, self.bandwidth_hz / 2)
        self._if_taps = lowpass_taps(129, if_cutoff_hz(self.bandwidth_hz, self.wide_if), FS_IN)
        self._if.set_taps(self._if_taps)
        return self.bandwidth_hz

    def set_edges(self, lo_hz: float, hi_hz: float) -> tuple[int, int]:
        """Asymmetric channel filter: lo_hz below and hi_hz above the station."""
        lo, hi = clamp_edge(lo_hz), clamp_edge(hi_hz)
        self.edges_hz = (lo, hi)
        self.bandwidth_hz = lo + hi
        self._if_taps = channel_taps(lo, hi, cap=IF_CAP_WIDE if self.wide_if else IF_CAP_NARROW)
        self._if.set_taps(self._if_taps)
        return lo, hi

    def set_equalizer(self, on) -> None:
        """True / False, or a Smart EQ mode: "off", "auto" or "on"."""
        mode = on if isinstance(on, str) else ("on" if on else "off")
        self.set_eq_mode(mode)

    def set_eq_mode(self, mode: str) -> None:
        mode = mode if mode in ("off", "auto", "on") else "off"
        self.eq_mode = mode
        self.eq_enabled = mode != "off"
        if self.eq_enabled and self.smart_eq is None:
            # Same ~31 us time span either way: 31 taps at 480 kHz (wide IF), 15 at 240 kHz.
            self.smart_eq = SmartEqualizer(self.wide_if, mode)
        if self.smart_eq is not None:
            self.smart_eq.set_mode(mode)
        self.equalizer = self.smart_eq.eq if self.smart_eq is not None else None
        if not self.eq_enabled:
            self.smart_eq = None
            self.equalizer = None

    def reset(self) -> None:
        self._mixer = Mixer(-self.offset_hz, self.fs_in)
        self._if = DecimatingFir(self._if_taps, self.decim_if, np.complex64)
        # Wide path: MPX 480 -> 240 kHz. Passes pilot, stereo, RDS and the 62-94 kHz noise band.
        self._mpx_dec = (DecimatingFir(lowpass_taps(95, 105_000, self.fs_if), 2,
                                       np.float32) if self.wide_if else None)
        self._disc = QuadratureDemod()
        self._pilot_phase = 0.0
        window = int(0.005 * FS_MPX)
        self._ma1 = MovingAverage(window)
        self._ma2 = MovingAverage(window)
        self._sum = DecimatingFir(self._audio_taps, DECIM_AUDIO, np.float32)
        self._diff = DecimatingFir(self._audio_taps, DECIM_AUDIO, np.float32)
        if self.deemphasis_us:
            tau = self.deemphasis_us * 1e-6
            self._de_l = OnePoleLowpass.deemphasis(tau, FS_AUDIO)
            self._de_r = OnePoleLowpass.deemphasis(tau, FS_AUDIO)
        else:
            self._de_l = self._de_r = None
        self.stereo_detected = False
        self.pilot_level = 0.0
        self.rds = RdsDecoder(FS_MPX) if self.rds_enabled else None
        self.blender.reset()
        self._blend_primed = False
        self.stereo_quality = 0.0
        self.freq_offset_hz = 0.0
        self._dc_primed = False
        self._blocks = 0
        if self.smart_eq is not None:
            self.smart_eq.reset()
        elif self.equalizer is not None:
            self.equalizer.reset()

    def process(self, iq: np.ndarray) -> DemodResult:
        iq = np.asarray(iq, np.complex64)
        if len(iq) and not np.all(np.isfinite(iq)):          # v3.5.2
            iq = np.nan_to_num(iq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.complex64)
            self._recovered = True
            self._bad_input = True
        baseband = self._if.process(self._mixer.process(iq))
        if len(baseband) and not np.all(np.isfinite(baseband)):
            baseband = np.nan_to_num(baseband, nan=0.0, posinf=0.0, neginf=0.0).astype(np.complex64)
            self._recovered = True
        if self.eq_enabled and self.smart_eq is not None and len(baseband):
            t0 = time.perf_counter()
            if self._bad_input:                 # v3.5.2: let the EQ see and report the bad block
                baseband = baseband.copy()
                baseband[0] = np.complex64(np.nan)
            baseband = self.smart_eq.process(baseband)
            ms = (time.perf_counter() - t0) * 1000
            self.eq_ms = ms if self.eq_ms == 0 else 0.9 * self.eq_ms + 0.1 * ms
        mpx = self._disc.process(baseband) * np.float32(self.fs_if / (TWO_PI * MAX_DEVIATION_HZ))
        n = len(mpx)
        self._blocks += 1
        if n:
            # Program audio has no DC, so the discriminator's average is the tuning error.
            dc = float(np.mean(mpx)) * MAX_DEVIATION_HZ
            self.freq_offset_hz = dc if not self._dc_primed else 0.9 * self.freq_offset_hz + 0.1 * dc
            self._dc_primed = True
        if self._mpx_dec is not None:
            mpx = self._mpx_dec.process(mpx)
            n = len(mpx)

        # Pilot: mix 19 kHz down to 0 Hz and smooth -> (A/2)*exp(j*phi).
        theta = self._pilot_phase + self._w19 * np.arange(n)
        self._pilot_phase = float((self._pilot_phase + self._w19 * n) % TWO_PI)
        z = self._ma2.process(self._ma1.process(mpx * np.exp(-1j * theta)))
        # Coherent average: a real pilot is a steady phasor here; noise averages away
        # (|mean| rather than mean |.|, which noise alone pushes over the threshold).
        level = float(2 * np.abs(np.mean(z))) if n else 0.0
        self.pilot_level = level
        if self.stereo_detected:
            self.stereo_detected = level >= PILOT_OFF
        else:
            self.stereo_detected = level >= PILOT_ON

        # Broadcast pilot is sin(psi), subcarrier sin(2*psi); our phasor is
        # cos-referenced (psi = theta + phi + pi/2), so the carrier is -sin(2(theta+phi)).
        pilot_angle = theta + np.angle(z)
        carrier = -np.sin(2 * pilot_angle)
        rds_state = None
        if self.rds is not None:
            # 57 kHz is phase-locked to 3x the pilot; without a pilot use a free oscillator.
            ref = np.exp(-3j * pilot_angle).astype(np.complex64) if self.stereo_detected else None
            rds_state = self.rds.process(mpx, ref)
        summ = self._sum.process(mpx)
        diff = self._diff.process(mpx * 2 * carrier)

        stereo_now = self.stereo_allowed and self.stereo_detected
        if self.blend_enabled:
            if n and (self._blocks % self._quality_every == 1 or not self._blend_primed):
                self.stereo_quality = stereo_quality_db(mpx, level, FS_MPX)
            amount = self.blender.update(self.stereo_quality, stereo_now)
            if not self._blend_primed and stereo_now:     # first look: no slow fade-in
                self.blender.amount = amount = self.blender.target
                self._blend_primed = True
        else:
            amount = 1.0 if stereo_now else 0.0
        self.blend = amount
        if amount > 0.0:
            d = diff * np.float32(amount)
            left = (summ + d) / STEREO_SCALE
            right = (summ - d) / STEREO_SCALE
        else:
            left = right = summ / STEREO_SCALE
        if self._de_l is not None:
            left = self._de_l.process(left)
            right = self._de_r.process(right)
        audio = np.stack([left, right], axis=1).astype(np.float32)
        if self.audio_limiter:
            audio = soft_limit(audio)          # headroom: full volume can't clip
        if len(audio) and not np.all(np.isfinite(audio)):
            # v3.5.2: something upstream went non-finite; clear every state so the next
            # block starts clean instead of staying silent until restart.
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            mode = self.eq_mode
            self.reset()
            if mode != "off":
                self.set_eq_mode(mode)
            self._recovered = True
        if not np.isfinite(level):
            level = 0.0
        if not np.isfinite(amount):
            amount = 0.0
        eq = self.smart_eq if self.eq_enabled else None
        result = DemodResult(audio, level, stereo_now, rds_state, float(amount),
                           float(self.stereo_quality), float(self.freq_offset_hz),
                           eq.quality if eq is not None else None,
                           eq.improvement_db if eq is not None else 0.0,
                           eq.state if eq is not None else "off", self.eq_mode)
        result.eq_reset = bool(eq is not None and getattr(eq, "reset_event", False))
        result.recovered = bool(self._recovered or result.eq_reset)
        self._recovered = False
        self._bad_input = False
        return result


class WbfmTestSignal:
    """Synthesizes an FM broadcast as RTL-SDR style I/Q (tests and demos).

    left / right are (tone_hz, amplitude) or None for silence.
    """

    def __init__(self, fs: int = FS_IN, offset_hz: float = OFFSET_HZ,
                 left: tuple[float, float] | None = (1000.0, 0.8),
                 right: tuple[float, float] | None = (1000.0, 0.8),
                 pilot: bool = True, amplitude: float = 0.7,
                 noise: float = 0.0, seed: int = 0, rds_bits=None,
                 rds_level: float = 0.05) -> None:
        self.fs = fs
        self.rds_symbols = differential_encode(rds_bits) if rds_bits is not None else None
        self.rds_level = rds_level
        self.offset_hz = offset_hz
        self.left = left
        self.right = right
        self.pilot = pilot
        self.amplitude = amplitude
        self.noise = noise
        self._rng = np.random.default_rng(seed)
        self._n = 0
        self._phase = 0.0

    @staticmethod
    def _tone(spec, t):
        if spec is None:
            return np.zeros_like(t)
        freq, amp = spec
        return amp * np.sin(TWO_PI * freq * t)

    def block(self, n: int) -> np.ndarray:
        t = (self._n + np.arange(n)) / self.fs
        left = self._tone(self.left, t)
        right = self._tone(self.right, t)
        if self.pilot:
            m = (0.45 * (left + right) + 0.1 * np.sin(TWO_PI * PILOT_HZ * t)
                 + 0.45 * (left - right) * np.sin(TWO_PI * 2 * PILOT_HZ * t))
        else:
            m = 0.45 * (left + right)
        if self.rds_symbols is not None:
            m = m + self.rds_level * biphase_baseband(self.rds_symbols, t) * np.sin(
                TWO_PI * 3 * PILOT_HZ * t)
        inst = self.offset_hz + MAX_DEVIATION_HZ * m
        phase = self._phase + TWO_PI * np.cumsum(inst) / self.fs
        self._phase = float(phase[-1] % TWO_PI)
        self._n += n
        iq = self.amplitude * np.exp(1j * phase)
        if self.noise:
            iq = iq + self.noise * (self._rng.standard_normal(n)
                                    + 1j * self._rng.standard_normal(n)) / math.sqrt(2)
        return iq.astype(np.complex64)

    def block_u8(self, n: int) -> bytes:
        """Same signal quantized the way the RTL2832U delivers it (interleaved u8 I/Q)."""
        iq = self.block(n)
        out = np.empty(2 * n, dtype=np.float64)
        out[0::2] = iq.real
        out[1::2] = iq.imag
        return np.clip(np.round(out * 127.5 + 127.5), 0, 255).astype(np.uint8).tobytes()
