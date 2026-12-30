"""Shared-dongle multi-channel receiver building blocks (pure numpy, no Qt).

  * plan_groups(): which monitored frequencies fit in one dongle's span, and
    where to tune it (keeping every channel away from the DC spike).
  * ScanScheduler: if they don't all fit, hop between groups with a dwell time.
    It takes a list of dongles, so a second dongle can later cover a second
    group at the same time.
  * Channelizer: one I/Q stream -> per-channel mixer + decimating filter + FM
    demod (WbfmDemodulator with an offset), plus per-channel SNR.
  * ActivityDetector: squelch with hysteresis and hold time (drives the glow).
  * AudioMixer: sums unmuted channels with clip protection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from modules.am_dsp import preset_settings
from modules.am_live import AUDIO_FS, LiveAmPipeline, am_audio_to_stereo
from modules.wbfm import FS_IN, WbfmDemodulator

AM_FADE = int(0.010 * AUDIO_FS)        # 10 ms fade when a channel starts or stops playing
AM_MIN_CENTER_HZ = 500_000             # lowest tuning used for an AM capture window


PREFERRED_OFFSET_HZ = 250_000     # the live tab's offset trick: station 250 kHz above center


@dataclass(frozen=True)
class DongleSpec:
    name: str = "RTL-SDR #0"
    sample_rate: int = FS_IN
    usable_hz: int = 1_600_000      # leave the band edges (anti-alias rolloff) alone
    dc_guard_hz: int = 60_000       # keep channels this far from the center (DC spike)
    channel_hz: int = 200_000
    offset_hz: int = PREFERRED_OFFSET_HZ

    @property
    def max_offset(self) -> float:
        return self.usable_hz / 2 - self.channel_hz / 2


@dataclass
class Group:
    center_hz: int
    freqs: list[int] = field(default_factory=list)


def _pick_center(freqs: list[int], dongle: DongleSpec) -> int | None:
    lo, hi = min(freqs), max(freqs)
    mid = (lo + hi) / 2
    for k in range(0, 41):
        for sign in ((1,) if k == 0 else (1, -1)):
            c = int(round(mid + sign * k * 25_000))
            if all(abs(f - c) <= dongle.max_offset and abs(f - c) >= dongle.dc_guard_hz
                   for f in freqs):
                return c
    return None


def plan_groups(freqs_hz, dongle: DongleSpec = DongleSpec()) -> list[Group]:
    """Greedy: sorted frequencies packed into as few dongle-wide groups as possible."""
    freqs = sorted(set(int(f) for f in freqs_hz))
    groups: list[Group] = []
    current: list[int] = []
    for f in freqs:
        trial = current + [f]
        if current and _pick_center(trial, dongle) is None:
            groups.append(Group(_pick_center(current, dongle), current))
            current = [f]
        else:
            current = trial
    if current:
        groups.append(Group(_pick_center(current, dongle), current))
    return groups



def in_window(freq_hz: int, center_hz: int, dongle: DongleSpec = DongleSpec()) -> bool:
    """True if freq is inside the usable capture window around center (and off the DC spike)."""
    off = abs(int(freq_hz) - int(center_hz))
    return dongle.dc_guard_hz <= off <= dongle.max_offset


def park_center(anchor_hz: int, freqs_hz, dongle: DongleSpec = DongleSpec(),
                must_hz=()) -> int:
    """Where to park the dongle so anchor_hz (and every must_hz) is inside the window,
    taking in as many of freqs_hz as possible. Ties prefer the dongle's offset."""
    must = [int(anchor_hz)] + [int(f) for f in must_hz]
    am = int(anchor_hz) < 2_000_000        # AM broadcast: tune above the station, never near 0 Hz
    freqs = sorted(set(int(f) for f in freqs_hz) | set(must))
    preferred = int(anchor_hz) + (dongle.offset_hz if am else -dongle.offset_hz)
    best, best_score = None, None
    for c in range(int(min(must) - dongle.max_offset), int(max(must) + dongle.max_offset) + 1,
                   25_000):
        if (am and c < AM_MIN_CENTER_HZ) or not all(in_window(f, c, dongle) for f in must):
            continue
        covered = sum(1 for f in freqs if in_window(f, c, dongle))
        score = (covered, -abs(c - preferred))
        if best_score is None or score > best_score:
            best, best_score = c, score
    if best is None:
        best = preferred if in_window(anchor_hz, preferred, dongle) else int(anchor_hz) - 100_000
    return int(best)


class ParkState:
    """The parked capture window of a monitor engine (no scanning).

    Keys are tile keys; channels maps key -> (freq_hz, mode); muted maps key -> bool.
    The window follows the most recently unmuted tile; tiles outside it are muted.
    """

    def __init__(self, channels: dict, muted: dict, dongle: DongleSpec = DongleSpec(),
                 focus=None) -> None:
        self.dongle = dongle
        self.channels = dict(channels)
        self.muted = {k: bool(muted.get(k, True)) for k in self.channels}
        self.anchor = None
        unmuted = [k for k in self.channels if not self.muted[k]]
        if focus in unmuted:
            self.anchor = focus
        elif unmuted:
            self.anchor = unmuted[0]
        elif focus in self.channels:
            self.anchor = focus
        elif self.channels:
            self.anchor = next(iter(self.channels))
        self.center_hz = None
        self._repark()

    def _repark(self, must_extra=()) -> None:
        if self.anchor is None:
            self.center_hz = None
            return
        must = [f for k, (f, _m) in self.channels.items()
                if (not self.muted.get(k, True) and k != self.anchor)] + list(must_extra)
        anchor_f = self.channels[self.anchor][0]
        self.center_hz = park_center(anchor_f, [f for f, _m in self.channels.values()],
                                     self.dongle, must_hz=must)
        for k, (f, _m) in self.channels.items():
            if not in_window(f, self.center_hz, self.dongle):
                self.muted[k] = True

    def in_range(self, key) -> bool:
        if key not in self.channels or self.center_hz is None:
            return False
        return in_window(self.channels[key][0], self.center_hz, self.dongle)

    def set_muted(self, key, muted: bool) -> bool:
        """Apply a tile mute change. Returns True if the dongle has to re-park."""
        if key not in self.channels:
            return False
        muted = bool(muted)
        self.muted[key] = muted
        if muted or self.in_range(key):
            return False                      # muting never retunes; in-range just joins
        self.anchor = key
        self._repark()
        return True

    def window(self) -> tuple[int, int] | None:
        if self.center_hz is None:
            return None
        half = self.dongle.max_offset
        return int(self.center_hz - half), int(self.center_hz + half)


class ScanScheduler:
    """Assigns groups to dongles; hops when there are more groups than dongles."""

    def __init__(self, groups: list[Group], dongles: int = 1, dwell_s: float = 2.0) -> None:
        self.groups = groups
        self.dongles = max(1, dongles)
        self.dwell_s = dwell_s
        self._start = 0
        self._since = None

    @property
    def scanning(self) -> bool:
        return len(self.groups) > self.dongles

    def active(self, now: float) -> list[int]:
        """Indices of the groups being received right now (one per dongle)."""
        if not self.groups:
            return []
        if self._since is None:
            self._since = now
        if self.scanning and now - self._since >= self.dwell_s:
            steps = int((now - self._since) // self.dwell_s)
            self._start = (self._start + steps * self.dongles) % len(self.groups)
            self._since += steps * self.dwell_s
        n = min(self.dongles, len(self.groups))
        return [(self._start + i) % len(self.groups) for i in range(n)]

    def channel_states(self, now: float) -> dict[int, str]:
        """freq -> "live" (all fit), "scan-on" (scanning, received now) or "scanning"."""
        act = set(self.active(now))
        out = {}
        for i, g in enumerate(self.groups):
            for f in g.freqs:
                if not self.scanning:
                    out[f] = "live"
                else:
                    out[f] = "scan-on" if i in act else "scanning"
        return out


class ActivityDetector:
    """SNR squelch with hysteresis and a hold time, so the glow doesn't flicker."""

    def __init__(self, threshold_db: float = 12.0, hysteresis_db: float = 3.0,
                 hold_s: float = 1.2) -> None:
        self.threshold_db = threshold_db
        self.hysteresis_db = hysteresis_db
        self.hold_s = hold_s
        self.active = False
        self._last_above: float | None = None

    def update(self, snr_db: float, now: float) -> bool:
        if snr_db >= self.threshold_db:
            self.active = True
            self._last_above = now
        elif self.active:
            if snr_db >= self.threshold_db - self.hysteresis_db:
                self._last_above = now
            elif self._last_above is not None and now - self._last_above >= self.hold_s:
                self.active = False
        return self.active


class AudioMixer:
    """Sum of unmuted channels with a fast-attack, slow-release limiter (no clipping)."""

    def __init__(self, ceiling: float = 0.95) -> None:
        self.ceiling = ceiling
        self.gain = 1.0

    def mix(self, chunks: list[np.ndarray]) -> np.ndarray:
        chunks = [c for c in chunks if c is not None and len(c)]
        if not chunks:
            return np.zeros((0, 2), np.float32)
        n = min(len(c) for c in chunks)
        out = np.zeros((n, 2), np.float32)
        for c in chunks:
            out += c[:n]
        peak = float(np.max(np.abs(out))) if n else 0.0
        target = min(1.0, self.ceiling / peak) if peak > 0 else 1.0
        start = self.gain
        self.gain = target if target < self.gain else min(1.0, self.gain + 0.05)
        ramp = np.linspace(start, self.gain if target >= start else target, n,
                           dtype=np.float32)[:, None]
        out *= ramp
        return np.clip(out, -self.ceiling, self.ceiling)


class Channelizer:
    """Several channels demodulated in parallel from one I/Q stream.

    FM channels use the wideband FM demodulator. AM channels use the AM tab's own
    pipeline and settings; their audio is only computed while they are playing."""

    def __init__(self, center_hz: int, channels: dict, fs: int = FS_IN,
                 nfft: int = 2048, bandwidth_hz: int = 200_000, am_settings: dict | None = None,
                 muted: dict | None = None, previous: "Channelizer | None" = None,
                 usable_hz: float | None = None) -> None:
        """channels: key -> (freq_hz, mode), mode "fm" or "am". muted: key -> bool (default: all
        playing). previous: the channelizer being replaced; unchanged channels keep their state.
        usable_hz: captured bandwidth, for an SDR that receives less than fs."""
        self.center_hz = int(center_hz)
        self.fs = fs
        self.nfft = nfft
        self.bandwidth_hz = bandwidth_hz
        self.channels = dict(channels)
        self.demods: dict = {}
        for key, (freq, mode) in self.channels.items():
            if mode == "fm":
                # Narrow 240 kHz IF: keeps the monitor's per-channel CPU as in v3.4.
                self.demods[key] = WbfmDemodulator(fs, offset_hz=freq - self.center_hz,
                                                   bandwidth_hz=bandwidth_hz, wide_if=False)
        self.am: dict = {}
        self.am_settings: dict = {}
        for key, (freq, mode) in self.channels.items():
            if mode == "am":
                self.am_settings[key] = dict((am_settings or {}).get(key)
                                             or preset_settings("AM Talk / News"))
                self.am[key] = self._am_pipeline(key, freq)
        self.muted: dict = {}
        self._playing: set = set()
        if previous is not None and previous.center_hz == self.center_hz:
            for key, ch in self.channels.items():
                if previous.channels.get(key) != ch:
                    continue
                if key in self.demods and key in previous.demods:
                    self.demods[key] = previous.demods[key]
                if key in previous._playing and previous.am_settings.get(key) == self.am_settings.get(key):
                    self.am[key] = previous.am[key]
                if key in previous._playing:
                    self._playing.add(key)
        self.set_muted(muted or {})
        self._window = np.hanning(nfft).astype(np.float32)
        self._freqs = (np.arange(nfft) - nfft / 2) * fs / nfft
        self._received = np.abs(self._freqs) <= (usable_hz or np.inf) / 2

    def _am_pipeline(self, key, freq: int) -> LiveAmPipeline:
        pipe = LiveAmPipeline(offset_hz=self.center_hz - int(freq))
        s, d = self.am_settings[key], pipe.demod
        d.set_mode(s["demod"])
        d.set_bandwidth(s["bandwidth_khz"])
        d.set_agc(s["agc"])
        d.set_noise_blanker(s["nb"])
        d.set_auto_notch(s["notch"])
        d.set_eq(s["eq"])
        d.set_tone(s.get("bass", 0), s.get("mid", 0), s.get("treble", 0), s.get("low_cut"))
        d.set_dnr(s.get("dnr", "Off"))
        d.set_manual_notch(s.get("manual_notch"))
        d.set_high_cut(s.get("high_cut"))
        return pipe

    def set_muted(self, muted: dict) -> None:
        self.muted = {k: bool(muted.get(k, False)) for k in self.channels}

    def _am_audio(self, key, iq: np.ndarray):
        """Stereo audio for a playing AM channel, faded in on start and out on stop."""
        on, was = not self.muted.get(key, False), key in self._playing
        if not on and not was:
            return None
        if on and not was:                      # fresh start: no stale filter / AGC state
            self.am[key] = self._am_pipeline(key, self.channels[key][0])
        audio = np.array(self.am[key].demodulate(iq).audio, dtype=np.float32)
        n = min(AM_FADE, len(audio))
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        if on and not was:
            audio[:n] *= ramp
            self._playing.add(key)
        elif was and not on:
            audio[-n:] *= ramp[::-1]
            self._playing.discard(key)
        return audio

    def channel_snr(self, iq: np.ndarray) -> dict:
        segs = min(8, len(iq) // self.nfft)
        if segs == 0:
            return {k: 0.0 for k in self.channels}
        x = iq[:segs * self.nfft].reshape(segs, self.nfft) * self._window
        psd = np.fft.fftshift(np.mean(np.abs(np.fft.fft(x, axis=1)) ** 2, axis=0))
        c = self.nfft // 2
        psd[c - 3:c + 4] = np.median(psd[self._received])      # hide DC
        noise = float(np.percentile(psd[self._received], 20)) + 1e-20
        out = {}
        half = self.bandwidth_hz / 2 * 0.8
        for key, (freq, mode) in self.channels.items():
            if mode == "am":                   # carrier over floor, same measure as the AM tab
                pipe = self.am[key]
                out[key] = max(0.0, pipe.snr_of(pipe.spectrum(iq)))
                continue
            off = freq - self.center_hz
            sel = np.abs(self._freqs - off) <= half
            p = float(np.mean(psd[sel])) if np.any(sel) else noise
            out[key] = max(0.0, 10 * np.log10(p / noise))
        return out

    def process(self, iq: np.ndarray) -> dict:
        """key -> {"snr": dB, "audio": (n,2) or None, "rds": RdsState or None, "stereo": bool}"""
        snr = self.channel_snr(iq)
        out = {}
        for key, (_freq, mode) in self.channels.items():
            if mode == "am":
                out[key] = {"snr": snr[key], "audio": self._am_audio(key, iq), "rds": None,
                            "stereo": False}
                continue
            res = self.demods[key].process(iq) if key in self.demods else None
            out[key] = {"snr": snr[key], "audio": res.audio if res else None,
                        "rds": res.rds if res else None,
                        "stereo": bool(res.stereo) if res else False}
        return out
