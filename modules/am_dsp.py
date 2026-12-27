"""Commercial AM DSP chain (v3.8.3). Pure numpy, unit-testable.

Chain (per block of complex baseband IQ at ``fs`` Hz, station at 0 Hz):
  noise blanker -> channel filter (IF bandwidth) -> demodulator (AM / SAM / SAM-USB /
  SAM-LSB / USB / LSB) -> carrier-referenced RF AGC -> 80 Hz high-pass -> auto-notch
  -> audio noise reduction (DNR) -> audio EQ preset -> soft limiter.

The AGC gain comes only from the slow carrier level, never from the audio, so the
modulation depth is preserved and the noise does not pump up between words.
"""

from __future__ import annotations

import math

import numpy as np

from modules.antifade import AntiFade
from modules.audio_tone import ToneShaper

AUDIO_FS = 48_000
DEMOD_MODES = ("AM", "SAM", "SAM-USB", "SAM-LSB", "USB", "LSB")
DNR_LEVELS = ("Off", "Low", "Medium", "High")
IF_BANDWIDTHS_KHZ = (3, 4.5, 5, 8, 10)
NB_LEVELS = ("Off", "Low", "Medium", "High")
IF_MIN_KHZ, IF_MAX_KHZ = 1.0, 12.0
EQ_RANGE_DB = 12
EQ_BANDS = {"bass": ("low", 250.0), "mid": ("peak", 1200.0), "treble": ("high", 2500.0)}
LOW_CUT_RANGE_HZ = (50, 500)
AGC_SPEEDS = ("Fast", "Medium", "Slow")

# Carrier tracking (attack, release) in seconds.
AGC_TIMES = {"Fast": (0.010, 0.08), "Medium": (0.030, 0.35), "Slow": (0.080, 1.5)}
AGC_TARGET = 0.5        # audio peak for 100 % modulation (-6 dBFS)
CARRIER_SMOOTH_S = 0.02  # keeps voice modulation out of the carrier estimate
LIMIT_KNEE = 0.8
HPF_HZ = 80.0
# (maximum attenuation dB, noise over-subtraction)
DNR_PARAMS = {"Low": (8.0, 1.2), "Medium": (14.0, 1.8), "High": (20.0, 2.5)}
NB_THRESH = {"Low": 8.0, "Medium": 5.0, "High": 3.0}

AM_PRESETS = {
    "AM Talk / News": {"demod": "AM", "bandwidth_khz": 5, "agc": "Medium", "nb": "Low",
                       "notch": True, "eq": "speech", "dnr": "Medium",
                       "bass": 0, "mid": 2, "treble": 0, "low_cut": 200, "high_cut": None},
    "AM Music / Local": {"demod": "AM", "bandwidth_khz": 10, "agc": "Slow", "nb": "Off",
                         "notch": False, "eq": "warm", "dnr": "Off",
                         "bass": 0, "mid": 0, "treble": -2, "low_cut": None, "high_cut": None},
    "AM Night DX": {"demod": "SAM", "bandwidth_khz": 3, "agc": "Fast", "nb": "Medium",
                    "notch": True, "eq": "speech", "dnr": "High",
                    "bass": 0, "mid": 2, "treble": 0, "low_cut": 200, "high_cut": None},
}
# v3.8.6 one-click presets.
AM_PRESETS["Local Hi-Fi"] = {"demod": "AM", "bandwidth_khz": 10, "agc": "Medium", "nb": "Off",
                             "notch": False, "eq": "flat", "dnr": "Off", "bass": 0, "mid": 0,
                             "treble": 0, "low_cut": None, "high_cut": None}
AM_PRESETS["AM DX Voice"] = {"demod": "SAM", "bandwidth_khz": 4.5, "agc": "Slow", "nb": "Off",
                             "notch": False, "eq": "flat", "dnr": "High", "bass": -6, "mid": 8,
                             "treble": -4, "low_cut": 300, "high_cut": 2400}
PRESET_NAMES = list(AM_PRESETS) + ["Custom"]


def norm_bandwidth(khz: float):
    """IF bandwidth in kHz: 1.0 to 12.0 in 0.1 steps (int when whole, so 5 stays 5)."""
    v = round(max(IF_MIN_KHZ, min(IF_MAX_KHZ, float(khz))), 1)
    return int(v) if v == int(v) else v


def shelf_coeffs(kind: str, f0: float, gain_db: float, fs: float):
    """RBJ biquad (b0, b1, b2, a1, a2): low shelf, high shelf or peaking (Q 0.8)."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * f0 / fs
    c, s = math.cos(w), math.sin(w)
    if kind == "peak":
        al = s / (2 * 0.8)
        b = (1 + al * a, -2 * c, 1 - al * a)
        den = (1 + al / a, -2 * c, 1 - al / a)
    else:
        al = s / 2 * math.sqrt(2.0)
        k = 2 * math.sqrt(a) * al
        sg = 1 if kind == "low" else -1
        b = (a * ((a + 1) - sg * (a - 1) * c + k), sg * 2 * a * ((a - 1) - sg * (a + 1) * c),
             a * ((a + 1) - sg * (a - 1) * c - k))
        den = ((a + 1) + sg * (a - 1) * c + k, -sg * 2 * ((a - 1) + sg * (a + 1) * c),
               (a + 1) + sg * (a - 1) * c - k)
    return (b[0] / den[0], b[1] / den[0], b[2] / den[0], den[1] / den[0], den[2] / den[0])


class ManualTone:
    """Bass / mid / treble EQ and low-cut. The GUI thread only swaps the coefficient
    tuple; filter state belongs to the DSP thread."""

    def __init__(self, fs: float) -> None:
        self.fs = float(fs)
        self.gains = {k: 0.0 for k in EQ_BANDS}
        self.low_cut_hz: float | None = None
        self._stages: tuple = ()
        self._z: dict = {}

    def set_eq(self, bass: float, mid: float, treble: float) -> None:
        for k, v in zip(EQ_BANDS, (bass, mid, treble)):
            self.gains[k] = float(max(-EQ_RANGE_DB, min(EQ_RANGE_DB, v)))
        self._build()

    def set_low_cut(self, hz: float | None) -> None:
        lo, hi = LOW_CUT_RANGE_HZ
        self.low_cut_hz = None if not hz else float(max(lo, min(hi, hz)))
        self._build()

    def _build(self) -> None:
        stages = [(k, shelf_coeffs(kind, f0, self.gains[k], self.fs))
                  for k, (kind, f0) in EQ_BANDS.items() if self.gains[k]]
        if self.low_cut_hz:
            h = HighPass(self.fs, self.low_cut_hz)
            stages.append(("low_cut", (*h.b, *h.a)))
        self._stages = tuple(stages)

    def reset(self) -> None:
        self._z = {}

    def process(self, x: np.ndarray) -> np.ndarray:
        stages = self._stages
        if not stages:
            self._z = {}
            return x
        out = np.asarray(x, dtype=np.float64).tolist()
        state = {}
        for name, (b0, b1, b2, a1, a2) in stages:
            z1, z2 = self._z.get(name, (0.0, 0.0))
            for i, v in enumerate(out):
                y = b0 * v + z1
                z1 = b1 * v - a1 * y + z2
                z2 = b2 * v - a2 * y
                out[i] = y
            state[name] = (z1, z2)
        self._z = state
        return np.asarray(out)


def preset_settings(name: str) -> dict:
    return dict(AM_PRESETS[name])


def match_preset(settings: dict) -> str:
    for name, p in AM_PRESETS.items():
        if all(settings.get(k) == v for k, v in p.items()):
            return name
    return "Custom"


class _Fir:
    def __init__(self, taps: np.ndarray) -> None:
        self.set_taps(taps)

    def set_taps(self, taps) -> None:
        old = getattr(self, "taps", None)
        self.taps = np.asarray(taps, dtype=np.float64)
        if old is None or len(old) != len(self.taps):     # same length: keep history (no click)
            self.zi = np.zeros(max(0, len(self.taps) - 1), dtype=np.complex128)

    def reset(self) -> None:
        self.zi = np.zeros(max(0, len(self.taps) - 1), dtype=np.complex128)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(self.taps) <= 1:
            return x
        buf = np.concatenate((self.zi, x))
        y = np.convolve(buf, self.taps, mode="valid")
        self.zi = buf[len(buf) - (len(self.taps) - 1):]
        return y


def lowpass_taps(cutoff_hz: float, fs: float, n: int = 129) -> np.ndarray:
    n = int(n) | 1
    cutoff_hz = min(cutoff_hz, fs / 2 * 0.95)
    t = np.arange(n) - (n - 1) / 2
    h = 2 * cutoff_hz / fs * np.sinc(2 * cutoff_hz / fs * t) * np.blackman(n)
    return h / np.sum(h)


class NoiseBlanker:
    """Clips impulse spikes whose magnitude exceeds a multiple of the running median."""

    def __init__(self) -> None:
        self.level = "Off"
        self._avg = 0.0
        self.blanked = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.level == "Off" or len(x) == 0:
            return x
        mag = np.abs(x)
        blk = float(np.median(mag))
        self._avg = blk if self._avg <= 0 else 0.9 * self._avg + 0.1 * blk
        thr = NB_THRESH.get(self.level, 5.0) * max(self._avg, 1e-9)
        over = mag > thr
        self.blanked = int(np.count_nonzero(over))
        if not self.blanked:
            return x
        y = x.copy()
        y[over] = x[over] * (thr / mag[over]) * 0.5
        return y


class SamDemod:
    """Synchronous AM: carrier-tracking PLL (Costas-style phase detector)."""

    def __init__(self, fs: float, bw_hz: float = 40.0) -> None:
        self.fs = fs
        self.phase = 0.0
        self.freq = 0.0
        zeta = 0.707
        wn = bw_hz / (zeta + 1 / (4 * zeta)) * 2 * math.pi / fs
        self.alpha = 2 * zeta * wn
        self.beta = wn * wn
        self.lock = 0.0

    def reset(self) -> None:
        self.phase = 0.0
        self.freq = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        out = np.empty(n)
        quad = np.empty(n)
        ph, fr = self.phase, self.freq
        alpha, beta = self.alpha, self.beta
        xr = x.real.tolist()
        xi = x.imag.tolist()
        lim = 2 * math.pi * 300 / self.fs
        err_acc = 0.0
        cos, sin, atan2 = math.cos, math.sin, math.atan2
        for i in range(n):
            c, s = cos(ph), sin(ph)
            i_c = xr[i] * c + xi[i] * s
            q_c = xi[i] * c - xr[i] * s
            err = atan2(q_c, i_c) if i_c >= 0 else atan2(-q_c, -i_c)
            fr += beta * err
            if fr > lim:
                fr = lim
            elif fr < -lim:
                fr = -lim
            ph += fr + alpha * err
            if ph > math.pi:
                ph -= 2 * math.pi
            elif ph < -math.pi:
                ph += 2 * math.pi
            out[i] = i_c
            quad[i] = q_c
            err_acc += abs(err)
        self.phase, self.freq = ph, fr
        self.lock = 1.0 - min(1.0, err_acc / max(1, n) / (math.pi / 2))
        return out, quad

    @property
    def offset_hz(self) -> float:
        return self.freq * self.fs / (2 * math.pi)


class AutoNotch:
    """FFT-guided automatic notch (heterodyne / whistle killer).

    Each analysis frame looks for persistent narrow tonal peaks 300-4500 Hz that
    stand well above the local spectral median (speech formants are broader and
    move). A confirmed peak gets a narrow biquad notch; peaks that disappear are
    released, so speech is left alone.
    """

    def __init__(self, fs: float = AUDIO_FS, taps: int = 48, delay: int = 32, mu: float = 0.05,
                 frame: int = 2048, ratio_db: float = 18.0, width_hz: float = 60.0):
        self.fs = float(fs)
        self.enabled = False
        self.frame = frame
        self.ratio_db = ratio_db
        self.width_hz = width_hz
        self.buf = np.zeros(0)
        self.cand: dict[int, int] = {}
        self.active: dict[int, dict] = {}

    def reset(self) -> None:
        self.buf = np.zeros(0)
        self.cand = {}
        self.active = {}

    def _analyze(self, seg: np.ndarray) -> None:
        win = seg * np.hanning(len(seg))
        mag = 20 * np.log10(np.abs(np.fft.rfft(win)) + 1e-12)
        freqs = np.fft.rfftfreq(len(seg), 1 / self.fs)
        df = self.fs / len(seg)
        found = set()
        lo = int(1500 / df)   # steady tones below 1.5 kHz are treated as program audio
        hi = min(len(mag) - 3, int(4500 / df))
        span = max(3, int(250 / df))
        for k in range(lo, hi):
            if mag[k] < mag[k - 1] or mag[k] < mag[k + 1]:
                continue
            a, b = max(0, k - span), min(len(mag), k + span + 1)
            neigh = np.concatenate((mag[a:max(a, k - 3)], mag[min(b, k + 4):b]))
            if len(neigh) < 4:
                continue
            if mag[k] - float(np.median(neigh)) < self.ratio_db:
                continue
            # narrow: bins a little away from the peak must drop clearly
            side = min(mag[max(0, k - 4)], mag[min(len(mag) - 1, k + 4)])
            if mag[k] - side < 10.0:
                continue
            found.add(k)
        for k in found:
            self.cand[k] = self.cand.get(k, 0) + 1
            if self.cand[k] >= 2 and k not in self.active:
                self.active[k] = {"f": k * df, "miss": 0}
        for k in list(self.cand):
            if k not in found:
                self.cand[k] -= 1
                if self.cand[k] <= 0:
                    del self.cand[k]
        for k in list(self.active):
            if any(abs(k - f) <= 1 for f in found):
                self.active[k]["miss"] = 0
            else:
                self.active[k]["miss"] += 1
                if self.active[k]["miss"] > 6:
                    del self.active[k]

    def _notch(self, x: np.ndarray, f0: float, state: dict) -> np.ndarray:
        w0 = 2 * math.pi * f0 / self.fs
        bw = 2 * math.pi * self.width_hz / self.fs
        r = 1 - bw / 2
        b = np.array([1.0, -2 * math.cos(w0), 1.0]) * ((1 + r * r - 2 * r * math.cos(w0)) /
                                                     (2 - 2 * math.cos(w0)) if abs(math.cos(w0)) < 0.999999 else 1.0)
        # normalize passband gain to ~1
        g = (1 + r) / 2
        b = np.array([g, -2 * g * math.cos(w0), g])
        a1 = -2 * r * math.cos(w0)
        a2 = r * r
        zi = state.setdefault("zi", [0.0, 0.0])
        y = np.empty_like(x)
        z1, z2 = zi
        for i in range(len(x)):
            xi = x[i]
            yi = b[0] * xi + z1
            z1 = b[1] * xi - a1 * yi + z2
            z2 = b[2] * xi - a2 * yi
            y[i] = yi
        zi[0], zi[1] = z1, z2
        return y

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if not self.enabled or len(x) == 0:
            return x
        self.buf = np.concatenate((self.buf, x))
        while len(self.buf) >= self.frame:
            self._analyze(self.buf[:self.frame])
            self.buf = self.buf[self.frame // 2:]
        y = x
        for st in self.active.values():
            y = self._notch(y, st["f"], st)
        return y


def soft_limit(x: np.ndarray, knee: float = LIMIT_KNEE) -> np.ndarray:
    """Transparent below the knee, then rounds off smoothly; never reaches 1.0."""
    mag = np.abs(x)
    over = mag > knee
    if not np.any(over):
        return x
    y = np.array(x, dtype=np.float64)
    room = 0.99 - knee
    y[over] = np.sign(x[over]) * (knee + room * np.tanh((mag[over] - knee) / room))
    return y


class CarrierAgc:
    """RF AGC referenced to the carrier envelope (like a car radio's AGC)."""

    def __init__(self, fs: float, speed: str = "Medium") -> None:
        self.fs = float(fs)
        self.speed = speed
        self.reset()

    def reset(self) -> None:
        self._smooth = None
        self.carrier = None

    def gains(self, envelope: np.ndarray) -> np.ndarray:
        atk, rel = AGC_TIMES[self.speed]
        aa = math.exp(-1.0 / (atk * self.fs))
        ar = math.exp(-1.0 / (rel * self.fs))
        a0 = math.exp(-1.0 / (CARRIER_SMOOTH_S * self.fs))
        if self.carrier is None:
            self._smooth = self.carrier = float(np.mean(envelope))
        sm, c = self._smooth, self.carrier
        out = [0.0] * len(envelope)
        for i, v in enumerate(envelope.tolist()):
            sm = a0 * sm + (1.0 - a0) * v
            if sm > 3.0 * c or 3.0 * sm < c:      # retune / gain change: jump straight there
                c = sm
            else:
                k = aa if sm > c else ar
                c = k * c + (1.0 - k) * sm
            out[i] = c
        self._smooth, self.carrier = sm, c
        return AGC_TARGET / np.maximum(np.asarray(out), 1e-5)


class HighPass:
    """2nd-order Butterworth high-pass biquad."""

    def __init__(self, fs: float, fc: float = HPF_HZ) -> None:
        w0 = 2 * math.pi * fc / fs
        alpha = math.sin(w0) / math.sqrt(2.0)
        c = math.cos(w0)
        a0 = 1 + alpha
        self.b = ((1 + c) / 2 / a0, -(1 + c) / a0, (1 + c) / 2 / a0)
        self.a = (-2 * c / a0, (1 - alpha) / a0)
        self.reset()

    def reset(self) -> None:
        self._z = None

    def process(self, x: np.ndarray) -> np.ndarray:
        b0, b1, b2 = self.b
        a1, a2 = self.a
        if self._z is None:          # start settled on the first value: no thump
            x0 = float(x[0])
            self._z = (-b0 * x0, b2 * x0)
        z1, z2 = self._z
        out = [0.0] * len(x)
        for i, v in enumerate(x.tolist()):
            y = b0 * v + z1
            z1 = b1 * v - a1 * y + z2
            z2 = b2 * v - a2 * y
            out[i] = y
        self._z = (z1, z2)
        return np.asarray(out)


class SidebandSelector:
    """Keeps one sideband of carrier-locked I/Q: USB = I - H(Q), LSB = I + H(Q)."""

    def __init__(self, ntaps: int = 511) -> None:
        self.delay = (ntaps - 1) // 2
        n = np.arange(ntaps) - self.delay
        h = np.zeros(ntaps)
        odd = n % 2 != 0
        h[odd] = 2.0 / (np.pi * n[odd])
        self.h = h * np.blackman(ntaps)
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros(len(self.h) - 1)
        self._zq = np.zeros(len(self.h) - 1)

    def process(self, i: np.ndarray, q: np.ndarray, upper: bool) -> np.ndarray:
        di, hq = self.split(i, q)
        return di - hq if upper else di + hq

    def split(self, i: np.ndarray, q: np.ndarray):
        """(delayed I, Hilbert of Q): USB = I - H, LSB = I + H."""
        bq = np.concatenate((self._zq, q))
        bi = np.concatenate((self._zi, i))
        hq = np.convolve(bq, self.h, mode="valid")
        start = len(self.h) - 1 - self.delay
        di = bi[start:start + len(i)]
        self._zq = bq[len(bq) - len(self._zq):]
        self._zi = bi[len(bi) - len(self._zi):]
        return di, hq


class SpectralDenoiser:
    """Audio DNR: STFT Wiener gain with minimum-statistics noise tracking.

    Decision-directed SNR smoothing and a per-level gain floor avoid "musical"
    artefacts. Adds N samples (21 ms) of delay; block size may vary freely.
    """

    N = 1024
    HOP = 256
    SUB_FRAMES = 40      # ~0.2 s per minimum sub-window
    SUB_WINDOWS = 8      # ~1.7 s of history

    def __init__(self) -> None:
        self.level = "Off"
        self.window = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.N) / self.N))
        self.reset()

    def set_level(self, level: str) -> None:
        # Only the name changes here (GUI thread); state is reset by the DSP thread.
        if level in DNR_LEVELS:
            self.level = level

    boost = 0.0          # v3.8.6: extra reduction (0..1) asked for by Anti-Fade in a deep fade

    def reset(self) -> None:
        bins = self.N // 2 + 1
        self._in = np.zeros(self.N - self.HOP)
        self._ola = np.zeros(self.N)
        self._out = np.zeros(self.N)
        self._active = "Off"
        self._frames = 0
        self._psd = None
        self._sub = np.full(bins, np.inf)
        self._mins: list = []
        self._noise = None
        self._clean = np.zeros(bins)

    def _frame(self, seg: np.ndarray) -> np.ndarray:
        floor_db, over = DNR_PARAMS[self._active]
        floor_db, over = floor_db + 6.0 * self.boost, over * (1.0 + 0.4 * self.boost)
        spec = np.fft.rfft(seg * self.window)
        power = np.abs(spec) ** 2
        self._frames += 1
        if self._frames >= self.N // self.HOP:       # skip the start-up padding
            self._psd = power.copy() if self._psd is None else 0.85 * self._psd + 0.15 * power
            self._sub = np.minimum(self._sub, self._psd)
            history = self._mins + [self._sub]
            self._noise = 1.7 * np.minimum.reduce(history)
            if self._frames % self.SUB_FRAMES == 0:
                self._mins = history[-(self.SUB_WINDOWS - 1):]
                self._sub = np.full(len(power), np.inf)
        if self._noise is None:
            gain = np.ones(len(power))
        else:
            noise = over * self._noise + 1e-20
            xi = 0.96 * self._clean / noise + 0.04 * np.maximum(power / noise - 1.0, 0.0)
            gain = np.maximum(xi / (1.0 + xi), 10 ** (-floor_db / 20))
            gain[1:-1] = 0.25 * gain[:-2] + 0.5 * gain[1:-1] + 0.25 * gain[2:]
        self._clean = power * gain ** 2
        return np.fft.irfft(spec * gain, self.N)

    def process(self, x: np.ndarray) -> np.ndarray:
        level = self.level
        if len(x) == 0:
            return x
        if level == "Off":
            if self._active != "Off":
                self.reset()
            return x
        if self._active == "Off":
            self.reset()
        self._active = level
        buf = np.concatenate((self._in, x))
        done = [self._out]
        pos = 0
        while pos + self.N <= len(buf):
            self._ola += self._frame(buf[pos:pos + self.N]) * self.window / 2.0
            done.append(self._ola[:self.HOP].copy())
            self._ola = np.concatenate((self._ola[self.HOP:], np.zeros(self.HOP)))
            pos += self.HOP
        self._in = buf[pos:]
        out = np.concatenate(done)
        self._out = out[len(x):]
        return out[:len(x)]


class AmDemodulator:
    def __init__(self, fs_in: float = AUDIO_FS) -> None:
        self.fs = float(fs_in)
        self.mode = "AM"
        self.bandwidth_khz = 10
        self.agc_speed = "Medium"
        self.eq = "flat"
        self.nb = NoiseBlanker()
        self.notch = AutoNotch(self.fs)
        self.sam = SamDemod(self.fs)
        self._chan = _Fir([1.0])
        self._ssb_lp = _Fir([1.0])
        self.agc = CarrierAgc(self.fs)
        self.hpf = HighPass(self.fs)
        self.sideband = SidebandSelector()
        self.antifade = AntiFade(self.fs)
        self.antifade_on = False
        self._antifade_active = False
        self.dnr = SpectralDenoiser()
        self.tone = ToneShaper()
        self.manual = ManualTone(self.fs)
        self.manual_tone = False      # True once set_tone() replaces the fixed "eq" voicing
        self._gain_delay = None
        self._eq_state: dict = {}
        self._n = 0
        self.carrier_level = 0.0
        self.set_bandwidth(10)

    def set_mode(self, mode: str) -> None:
        mode = str(mode).upper()
        if mode in DEMOD_MODES and mode != self.mode:
            self.mode = mode
            self.sideband.reset()

    def set_bandwidth(self, khz: float) -> None:
        khz = norm_bandwidth(khz)
        self.bandwidth_khz = khz
        self._chan.set_taps(lowpass_taps(khz * 500.0, self.fs, 129))
        self._ssb_lp.set_taps(lowpass_taps(khz * 500.0, self.fs, 129))

    def set_agc(self, speed: str) -> None:
        if speed in AGC_SPEEDS:
            self.agc_speed = speed
            self.agc.speed = speed

    def set_noise_blanker(self, level: str) -> None:
        if level in NB_LEVELS:
            self.nb.level = level

    def set_auto_notch(self, on: bool) -> None:
        self.notch.enabled = bool(on)

    def set_dnr(self, level: str) -> None:
        self.dnr.set_level(level)

    def set_antifade(self, on: bool) -> None:
        # Only the flag changes here (GUI thread); the DSP thread resets the state.
        self.antifade_on = bool(on)

    def set_manual_notch(self, freq_hz: float | None) -> None:
        self.tone.set_manual_notch(freq_hz)

    def set_high_cut(self, freq_hz: float | None) -> None:
        self.tone.set_high_cut(freq_hz)

    blend_enabled = False

    def set_equalizer(self, _mode) -> None:
        """FM pipeline hook used by RtlSdrWorker; AM uses set_eq instead."""

    def set_eq(self, eq: str) -> None:
        self.eq = eq

    def set_tone(self, bass: float = 0, mid: float = 0, treble: float = 0,
                 low_cut: float | None = None) -> None:
        self.manual_tone = True
        self.manual.set_eq(bass, mid, treble)
        self.manual.set_low_cut(low_cut)

    def settings(self) -> dict:
        return {"demod": self.mode, "bandwidth_khz": self.bandwidth_khz, "agc": self.agc_speed,
                "nb": self.nb.level, "notch": self.notch.enabled, "eq": self.eq, "dnr": self.dnr.level}

    def reset(self) -> None:
        self._chan.reset()
        self._ssb_lp.reset()
        self.sam.reset()
        self.notch.reset()
        self.agc.reset()
        self.hpf.reset()
        self.sideband.reset()
        self.antifade.reset()
        self.dnr.boost = 0.0
        self.dnr.reset()
        self.tone.reset()
        self._gain_delay = None
        self._eq_state = {}

    def process(self, iq: np.ndarray) -> np.ndarray:
        x = np.asarray(iq, dtype=np.complex128)
        if len(x) == 0:
            return np.zeros(0)
        x = self.nb.process(x)
        mode = self.mode                    # the GUI may change it mid-block
        # Anti-Fade needs the synchronous detector; it replaces the sideband choice.
        fade = self.antifade_on and mode not in ("USB", "LSB")
        if fade != self._antifade_active:
            self._antifade_active = fade
            self.antifade.reset()
            self.sideband.reset()
            self._gain_delay = None
            self.dnr.boost = 0.0
        if mode in ("USB", "LSB"):
            shift = self.bandwidth_khz * 500.0
            t = (np.arange(len(x)) + self._n) / self.fs
            self._n += len(x)
            sgn = -1.0 if mode == "USB" else 1.0
            y = self._ssb_lp(x * np.exp(1j * sgn * 2 * np.pi * shift * t))
            # shift back so the carrier returns to 0 Hz (audio keeps its natural pitch)
            y = y * np.exp(-1j * sgn * 2 * np.pi * shift * t)
            envelope = np.abs(y)
            audio = y.real * 2.0
        else:
            y = self._chan(x)
            envelope = np.abs(y)
            if fade:
                i, q = self.sam.process(y)
                w_usb = self.antifade.blend(i + 1j * q, self.bandwidth_khz * 500.0)
                di, hq = self.sideband.split(i, q)
                audio = di - (2.0 * w_usb - 1.0) * hq
            elif mode == "AM":
                audio = envelope
            else:
                i, q = self.sam.process(y)
                if mode == "SAM":
                    audio = i
                else:
                    audio = self.sideband.process(i, q, upper=mode == "SAM-USB")
        self.carrier_level = float(np.mean(envelope))
        gain = self.agc.gains(envelope)
        if fade or mode in ("SAM-USB", "SAM-LSB"):    # match the Hilbert filter delay
            buf = np.concatenate((self._gain_delay, gain)) if self._gain_delay is not None \
                else np.concatenate((np.full(self.sideband.delay, gain[0]), gain))
            gain, self._gain_delay = buf[:len(x)], buf[len(x):]
        else:
            self._gain_delay = None
        audio = self.hpf.process(audio * gain)
        if fade:
            audio = self.antifade.smooth(audio, self.carrier_level)
            self.dnr.boost = self.antifade.amount
        audio = self.notch.process(audio)
        audio = self.dnr.process(audio)
        audio = self.manual.process(audio) if self.manual_tone else self._apply_eq(audio)
        audio = self.tone.process(audio)
        return soft_limit(audio)

    def _one_pole(self, x, fc, key, high=False):
        a = math.exp(-2 * math.pi * fc / self.fs)
        y = self._eq_state.get(key, 0.0)
        out = np.empty_like(x)
        for i in range(len(x)):
            y = (1 - a) * x[i] + a * y
            out[i] = x[i] - y if high else y
        self._eq_state[key] = y
        return out

    def _apply_eq(self, x: np.ndarray) -> np.ndarray:
        if self.eq == "speech":
            y = self._one_pole(x, 200.0, "hp", high=True)
            low = self._one_pole(y, 1500.0, "p1")
            high = self._one_pole(y, 3000.0, "p2")
            return y + 0.6 * (high - low)
        if self.eq == "warm":
            return self._one_pole(x, 5000.0, "warm")
        return x


def am_audio_to_stereo(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    return np.column_stack((a, a))
