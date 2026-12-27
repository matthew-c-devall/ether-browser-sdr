"""Post-demod audio DSP chain at 48 kHz (numpy only, mode-agnostic).

Order:  noise blanker -> STFT stage [static filter response (10-band EQ, bass /
treble shelves, loudness, voice bandpass, CW peak) x spectral noise reduction x
auto-notch] -> stereo blend / width / balance -> AGC -> compressor + soft
limiter -> squelch gate.

The EQ, shelves and filters are RBJ biquads; their combined magnitude response
is applied in one STFT (2048-point, 75 % overlap) instead of running ten
recursive filters per sample in Python. That keeps the whole chain at a couple
of milliseconds per 68 ms block. Latency added: about 32 ms.
"""

from __future__ import annotations

import copy
import math
import threading

import numpy as np

from modules.audio_tone import ToneShaper

FS = 48_000
N_FFT = 2048
HOP = 512
NOISE_BIAS = 3.0
EQ_BANDS = (31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)

EQ_PRESETS = {
    "Flat": [0] * 10,
    "Bass Boost": [7, 6, 5, 3, 1, 0, 0, 0, 0, 0],
    "Vocal": [-3, -3, -2, 0, 2, 4, 4, 3, 1, 0],
    "Rock": [5, 4, 3, 1, -1, -1, 1, 3, 4, 5],
    "Classical": [4, 3, 2, 1, 0, 0, 0, 1, 2, 3],
}

AGC_PRESETS = {  # attack s, decay s, hang s
    "fast": (0.002, 0.10, 0.0),
    "medium": (0.005, 0.30, 0.25),
    "slow": (0.010, 1.00, 0.50),
}

DEFAULTS = {
    "bypass": False,
    "eq_enabled": False, "eq_gains": [0] * 10, "eq_preset": "Flat",
    "bass_db": 0.0, "treble_db": 0.0, "balance": 0.0, "width": 1.0,
    "loudness": False,
    "limiter": False, "limiter_threshold_db": -6.0,
    "nr": False, "nr_strength": 0.5,
    "blanker": False, "blanker_threshold": 8.0,
    "voice_bp": False, "voice_lo": 300.0, "voice_hi": 2700.0,
    "notch": False,
    "agc": "off",
    "squelch": False, "squelch_db": 12.0,
    "cw": False, "cw_center": 700.0, "cw_width": 200.0,
    "stereo_blend": False, "blend_lo_db": 15.0, "blend_hi_db": 30.0,
}

PROFILES = {
    "Flat/Off": {},
    "Music": {"eq_enabled": True, "eq_preset": "Rock", "eq_gains": EQ_PRESETS["Rock"],
              "loudness": True, "limiter": True, "stereo_blend": True},
    "Weak-signal voice": {"nr": True, "nr_strength": 0.6, "blanker": True, "voice_bp": True,
                          "notch": True, "agc": "medium", "stereo_blend": True},
    "CW": {"cw": True, "cw_center": 700.0, "cw_width": 200.0, "nr": True, "nr_strength": 0.4,
           "agc": "fast", "blanker": True},
}


def make_params(**overrides) -> dict:
    p = copy.deepcopy(DEFAULTS)
    p.update(copy.deepcopy(overrides))
    return p


def profile_params(name: str) -> dict:
    return make_params(**PROFILES.get(name, {}))


# ---------------------------------------------------------------------------
# Biquad magnitude responses (RBJ Audio EQ Cookbook)
# ---------------------------------------------------------------------------
def _resp(b, a, freqs: np.ndarray) -> np.ndarray:
    z = np.exp(-1j * 2 * np.pi * freqs / FS)
    num = b[0] + b[1] * z + b[2] * z * z
    den = a[0] + a[1] * z + a[2] * z * z
    return np.abs(num / den)


def peaking(f0, gain_db, q, freqs):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / FS
    al = math.sin(w) / (2 * q)
    b = (1 + al * A, -2 * math.cos(w), 1 - al * A)
    a = (1 + al / A, -2 * math.cos(w), 1 - al / A)
    return _resp(b, a, freqs)


def shelf(f0, gain_db, freqs, high: bool):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / FS
    cw, al = math.cos(w), math.sin(w) / 2 * math.sqrt(2)
    s = 2 * math.sqrt(A) * al
    if not high:
        b = (A * ((A + 1) - (A - 1) * cw + s), 2 * A * ((A - 1) - (A + 1) * cw),
             A * ((A + 1) - (A - 1) * cw - s))
        a = ((A + 1) + (A - 1) * cw + s, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - s)
    else:
        b = (A * ((A + 1) + (A - 1) * cw + s), -2 * A * ((A - 1) + (A + 1) * cw),
             A * ((A + 1) + (A - 1) * cw - s))
        a = ((A + 1) - (A - 1) * cw + s, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - s)
    return _resp(b, a, freqs)


def pass_filter(f0, freqs, high: bool, q=0.7071):
    w = 2 * np.pi * f0 / FS
    cw, al = math.cos(w), math.sin(w) / (2 * q)
    if high:
        b = ((1 + cw) / 2, -(1 + cw), (1 + cw) / 2)
    else:
        b = ((1 - cw) / 2, 1 - cw, (1 - cw) / 2)
    a = (1 + al, -2 * cw, 1 - al)
    return _resp(b, a, freqs)


def bandpass(f0, width, freqs):
    q = f0 / max(width, 1.0)
    w = 2 * np.pi * f0 / FS
    al = math.sin(w) / (2 * q)
    b = (al, 0.0, -al)
    a = (1 + al, -2 * math.cos(w), 1 - al)
    return _resp(b, a, freqs)


def static_response(p: dict, volume: float, freqs: np.ndarray) -> np.ndarray:
    h = np.ones_like(freqs)
    if p["eq_enabled"]:
        for f0, g in zip(EQ_BANDS, p["eq_gains"]):
            if g:
                h *= peaking(min(f0, FS * 0.45), float(np.clip(g, -12, 12)), 1.41, freqs)
    bass, treble = float(p["bass_db"]), float(p["treble_db"])
    if p["loudness"]:
        quiet = 1.0 - max(0.0, min(1.0, volume))
        bass += 10.0 * quiet
        treble += 5.0 * quiet
    if bass:
        h *= shelf(120.0, bass, freqs, high=False)
    if treble:
        h *= shelf(6000.0, treble, freqs, high=True)
    if p["voice_bp"]:
        lo, hi = float(p["voice_lo"]), float(p["voice_hi"])
        h *= pass_filter(lo, freqs, high=True) ** 2 * pass_filter(hi, freqs, high=False) ** 2
    if p["cw"]:
        h *= bandpass(float(p["cw_center"]), float(p["cw_width"]), freqs) ** 2
    return h


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------
class AudioChain:
    """Thread-safe: set_params()/snr_db/volume from the GUI; process() in the DSP thread."""

    def __init__(self, params: dict | None = None) -> None:
        self._lock = threading.Lock()
        self._pending = make_params(**(params or {}))
        self.params = self._pending
        self.snr_db: float | None = None
        self.volume = 0.7
        self.last_ms = 0.0
        self._freqs = np.fft.rfftfreq(N_FFT, 1 / FS)
        self._win = np.sqrt(np.hanning(N_FFT + 1)[:-1]).astype(np.float32)
        self._resp_key = None
        self._h = np.ones_like(self._freqs)
        self.tone = ToneShaper()
        self.reset()

    def set_manual_notch(self, freq_hz: float | None) -> None:
        self.tone.set_manual_notch(freq_hz)

    def set_high_cut(self, freq_hz: float | None) -> None:
        self.tone.set_high_cut(freq_hz)

    def reset(self) -> None:
        self.tone.reset()
        self._inbuf = np.zeros((N_FFT - HOP, 2), np.float32)
        self._outbuf = np.zeros((N_FFT, 2), np.float32)
        self._noise = None
        self._ps = None
        self._g = None
        self._plong = None
        self._agc_env = 0.0
        self._agc_hang = 0.0
        self._agc_gain = 1.0
        self._comp_gain = 1.0
        self._sq_open = True
        self._sq_hold = 0.0
        self._sq_gain = 1.0
        self._blend = 1.0
        self._primed = False

    def set_params(self, params: dict) -> None:
        with self._lock:
            self._pending = make_params(**params)

    # -- blocks (also used directly by the tests) ----------------------------------
    @staticmethod
    def blank_impulses(x: np.ndarray, threshold: float) -> np.ndarray:
        out = x.copy()
        idx = np.arange(len(x))
        for c in range(x.shape[1]):
            col = x[:, c]
            rms = float(np.median(np.abs(col))) * 1.4826 + 1e-6
            bad = np.abs(col) > threshold * rms
            if not np.any(bad) or np.all(bad):
                continue
            bad = bad | np.roll(bad, 1) | np.roll(bad, -1) | np.roll(bad, 2) | np.roll(bad, -2)
            good = ~bad
            out[bad, c] = np.interp(idx[bad], idx[good], col[good])
        return out

    def _stft_stage(self, x: np.ndarray, p: dict) -> np.ndarray:
        nr, notch = p["nr"], p["notch"]
        buf = np.concatenate((self._inbuf, x))
        n_frames = (len(buf) - N_FFT) // HOP + 1
        if n_frames <= 0:
            self._inbuf = buf
            return np.zeros((0, 2), np.float32)
        out = []
        h = self._h
        notch_mask = None
        if notch and self._plong is not None:
            pl = self._plong
            k = 16
            pad = np.pad(pl, k, mode="edge")
            win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
            local = np.median(win, axis=1)
            peaks = (pl > 40 * local) & (self._freqs > 100) & (pl > 1e-9)
            if np.any(peaks):
                mask = peaks | np.roll(peaks, 1) | np.roll(peaks, -1)
                notch_mask = np.where(mask, 0.03, 1.0)
        for i in range(n_frames):
            frame = buf[i * HOP:i * HOP + N_FFT] * self._win[:, None]
            spec = np.fft.rfft(frame, axis=0)                     # (bins, 2)
            gain = h
            if nr or notch:
                power = np.mean(np.abs(spec) ** 2, axis=1)
                if self._ps is None:
                    self._ps = power.copy()
                    self._noise = power.copy()
                    self._plong = power.copy()
                    self._g = np.ones_like(power)
                    self._pn = power.copy()
                    self._nframes = 0
                self._nframes += 1
                self._ps = 0.7 * self._ps + 0.3 * power
                # noise floor: minimum of a heavily smoothed power, rising ~0.8 dB/s,
                # times a bias factor (minimum statistics under-estimate the mean)
                self._pn = 0.6 * self._pn + 0.4 * power
                if self._nframes <= 20:           # learn the floor for ~0.2 s first
                    self._noise = self._pn.copy()
                else:
                    self._noise = np.where(self._pn < self._noise, self._pn, self._noise * 1.004)
                g = np.ones_like(power)
                if nr:
                    s = float(p["nr_strength"])
                    raw = np.maximum(1.0 - 2.2 * s * NOISE_BIAS * self._noise / (self._ps + 1e-12),
                                     1.0 - 0.9 * s)
                    self._g = 0.6 * self._g + 0.4 * raw
                    g = g * self._g
                if notch:
                    self._plong = 0.97 * self._plong + 0.03 * power
                    if notch_mask is not None:
                        g = g * notch_mask
                gain = gain * g
            y = np.fft.irfft(spec * gain[:, None], n=N_FFT, axis=0) * self._win[:, None]
            self._outbuf += y
            out.append(self._outbuf[:HOP].copy())
            self._outbuf = np.concatenate((self._outbuf[HOP:], np.zeros((HOP, 2), np.float32)))
        self._inbuf = buf[n_frames * HOP:]
        return np.concatenate(out).astype(np.float32) / 2.0   # periodic sqrt-hann^2 sums to 2 at 75 %

    def _subblock_gains(self, env_in: np.ndarray, kind: str, p: dict) -> np.ndarray:
        sub = 48
        n = len(env_in)
        nb = max(1, n // sub)
        peaks = np.array([np.max(env_in[i * sub:(i + 1) * sub]) if i * sub < n else 0.0
                          for i in range(nb)])
        dt = sub / FS
        gains = np.empty(nb)
        if kind == "agc":
            att, dec, hang = AGC_PRESETS[p["agc"]]
            a_att, a_dec = 1 - math.exp(-dt / att), 1 - math.exp(-dt / dec)
            env, hold = self._agc_env, self._agc_hang
            for i, pk in enumerate(peaks):
                if pk > env:
                    env += (pk - env) * a_att
                    hold = hang
                elif hold > 0:
                    hold -= dt
                else:
                    env += (pk - env) * a_dec
                gains[i] = 0.3 / max(env, 0.3 / 31.6, 1e-9)
            self._agc_env, self._agc_hang = env, hold
            gains = np.minimum(gains, 31.6)
        else:  # compressor: 4:1 above the threshold
            thr = 10 ** (float(p["limiter_threshold_db"]) / 20)
            a_att, a_rel = 1 - math.exp(-dt / 0.001), 1 - math.exp(-dt / 0.2)
            g = self._comp_gain
            for i, pk in enumerate(peaks):
                target = 1.0 if pk <= thr else (thr * (pk / thr) ** 0.25) / pk
                g += (target - g) * (a_att if target < g else a_rel)
                gains[i] = g
            self._comp_gain = g
        centers = (np.arange(nb) + 0.5) * sub
        return np.interp(np.arange(n), centers, gains).astype(np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Preset chain, then the manual notch / high-cut set on the audio waterfall."""
        return self.tone.process(self._process_chain(audio))

    def _process_chain(self, audio: np.ndarray) -> np.ndarray:
        import time as _t
        t0 = _t.perf_counter()
        with self._lock:
            if self._pending is not self.params:
                old = self.params
                self.params = self._pending
                if old.get("nr") != self.params["nr"] or old.get("notch") != self.params["notch"]:
                    self._ps = None
        p = self.params
        x = np.asarray(audio, np.float32)
        if len(x) and not np.all(np.isfinite(x)):   # v3.5.2: drop bad samples and stale state
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            self.reset()
        if p["bypass"] or len(x) == 0:
            self.last_ms = (_t.perf_counter() - t0) * 1000
            return x
        if p["blanker"]:
            x = self.blank_impulses(x, float(p["blanker_threshold"]))
        key = (tuple(p["eq_gains"]), p["eq_enabled"], p["bass_db"], p["treble_db"],
               p["loudness"], round(self.volume, 2) if p["loudness"] else 0, p["voice_bp"],
               p["voice_lo"], p["voice_hi"], p["cw"], p["cw_center"], p["cw_width"])
        if key != self._resp_key:
            self._resp_key = key
            self._h = static_response(p, self.volume, self._freqs)
        uses_stft = (p["nr"] or p["notch"] or np.any(np.abs(self._h - 1) > 1e-3))
        if uses_stft:
            x = self._stft_stage(x, p)
            self._primed = True
        elif self._primed:  # keep timing continuous after the STFT stage is switched off
            x = self._stft_stage(x, p)
        if len(x) == 0:
            return x
        snr = self.snr_db
        if p["stereo_blend"] and snr is not None:
            lo, hi = float(p["blend_lo_db"]), float(p["blend_hi_db"])
            target = float(np.clip((snr - lo) / max(hi - lo, 1e-6), 0, 1))
            self._blend += (target - self._blend) * 0.3
        else:
            self._blend = 1.0
        width = float(p["width"]) * self._blend
        bal = float(np.clip(p["balance"], -1, 1))
        if width != 1.0 or bal != 0.0:
            mid = (x[:, 0] + x[:, 1]) / 2
            side = (x[:, 0] - x[:, 1]) / 2 * width
            x = np.stack([(mid + side) * min(1.0, 1 - bal), (mid - side) * min(1.0, 1 + bal)],
                         axis=1).astype(np.float32)
        if p["agc"] in AGC_PRESETS:
            env = np.max(np.abs(x), axis=1)
            x = x * self._subblock_gains(env, "agc", p)[:, None]
        if p["limiter"]:
            env = np.max(np.abs(x), axis=1)
            x = x * self._subblock_gains(env, "comp", p)[:, None]
            a = np.abs(x)
            over = a > 0.8
            if np.any(over):
                x = np.where(over, np.sign(x) * (0.8 + 0.2 * np.tanh((a - 0.8) / 0.2)), x)
        if p["squelch"]:
            thr = float(p["squelch_db"])
            s = snr if snr is not None else 99.0
            dt = len(x) / FS
            if s >= thr:
                self._sq_open, self._sq_hold = True, 0.3
            elif s < thr - 3:
                self._sq_hold -= dt
                if self._sq_hold <= 0:
                    self._sq_open = False
            target = 1.0 if self._sq_open else 0.0
            ramp = np.linspace(self._sq_gain, target, len(x), dtype=np.float32)
            self._sq_gain = target
            x = x * ramp[:, None]
        self.last_ms = (_t.perf_counter() - t0) * 1000
        return np.clip(x, -1.0, 1.0).astype(np.float32)
