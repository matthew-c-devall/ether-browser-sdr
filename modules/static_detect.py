"""Static detection: find probable causes of static near the tuned FM station (pure numpy).

Works on the same spectrum frames the waterfall shows (dB per bin, centred on the station):

  neighbor  strong signal next door (adjacent / alternate channel)
  splatter  a neighbour's skirt spilling toward our channel
  spur      narrow, steady carrier (birdie: USB noise, chargers, clock harmonics)
  impulse   broadband bursts (ignition, motors, electric fences, lightning): whole frames jump
  floor     a stretch of raised noise floor (switching supplies, LED drivers, plasma TVs)

fit_edges() then moves the channel filter's edges in, away from flagged areas, but never into
the station's own occupied bandwidth. If the station is simply weak, the noise is in-band and
no filter helps: the report says so.
"""

from __future__ import annotations

import math

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from modules.fm_reception import EDGE_MAX_HZ, EDGE_MIN_HZ, EDGE_STEP_HZ, clamp_edge

KIND_LABELS = {
    "neighbor": "Strong neighbor",
    "splatter": "Adjacent splatter",
    "spur": "Spur / birdie",
    "impulse": "Impulse noise",
    "floor": "Raised noise floor",
}
EDGE_KINDS = ("neighbor", "splatter", "spur", "floor")   # things a filter edge can avoid
NEIGHBOR_DB = 10.0      # above the floor: a signal
SKIRT_DB = 4.0          # above the floor: skirt / splatter
SPUR_DB = 10.0          # above the local median: a spur
FLOOR_DB = 5.0          # local floor above the overall floor
IMPULSE_DB = 4.0        # frame median above the running median: a burst
WEAK_SNR_DB = 20.0      # below this the station itself is the problem
LOOK_HZ = 450_000       # how far from the station to look
PROTECT_HZ = 100_000    # Fit edges never cuts closer than the station's core (up to this)


@dataclass
class Flag:
    kind: str
    lo_hz: float          # relative to the station (negative = below)
    hi_hz: float
    severity: float       # 0..1
    detail: str = ""

    @property
    def label(self) -> str:
        return KIND_LABELS.get(self.kind, self.kind)

    @property
    def side(self) -> str:
        if self.hi_hz <= 0:
            return "left"
        if self.lo_hz >= 0:
            return "right"
        return "both"


@dataclass
class StaticReport:
    flags: list[Flag] = field(default_factory=list)
    occupied_hz: tuple[float, float] = (0.0, 0.0)   # station's own width below / above centre
    floor_db: float = 0.0
    station_db: float = 0.0
    snr_db: float = 0.0
    impulse_rate: float = 0.0
    in_band: str = ""          # plain-language note when the noise is in-band
    has_station: bool = True
    spectrum_db: object = None     # median spectrum the report came from (for Fit edges)
    freqs_hz: object = None        # its frequency axis, relative to the station
    center_offset_hz: float = 0.0  # where the station's carrier really sits (ppm / mistune)

    def kinds(self) -> list[str]:
        seen = []
        for f in self.flags:
            if f.kind not in seen:
                seen.append(f.kind)
        return seen

    def summary(self) -> str:
        if not self.flags and not self.in_band:
            return "Static detection: nothing suspicious near this station."
        parts = []
        for kind in self.kinds():
            fl = [f for f in self.flags if f.kind == kind]
            sides = sorted({f.side for f in fl})
            where = "" if kind == "impulse" else " (" + ", ".join(sides) + ")"
            parts.append(f"{KIND_LABELS[kind]}{where}")
        text = "Static detection: " + ("; ".join(parts) if parts else "no outside interference")
        if self.in_band:
            text += ". " + self.in_band
        return text


def _runs(mask: np.ndarray, max_gap: int = 1) -> list[tuple[int, int]]:
    """Contiguous True runs [start, end] (inclusive), bridging gaps of up to max_gap bins."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev > max_gap + 1:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    return runs


class StaticDetector:
    def __init__(self, span_hz: float, bins: int, history: int = 16) -> None:
        self.history = history
        self.configure(span_hz, bins)

    def configure(self, span_hz: float, bins: int) -> None:
        self.span_hz = float(span_hz)
        self.bins = int(bins)
        self.freqs = (np.arange(self.bins) + 0.5) / self.bins * self.span_hz - self.span_hz / 2
        self.bin_hz = self.span_hz / self.bins
        self.reset()

    def reset(self) -> None:
        self.frames: deque = deque(maxlen=self.history)
        self.medians: deque = deque(maxlen=64)
        self.impulses: deque = deque(maxlen=self.history)

    def feed(self, frame_db: np.ndarray) -> bool:
        """Add one spectrum frame (centred on the station). Returns True for an impulse frame."""
        frame = np.asarray(frame_db, np.float32)
        if len(frame) != self.bins:
            frame = np.interp(np.linspace(0, 1, self.bins), np.linspace(0, 1, len(frame)),
                              frame).astype(np.float32)
        med = float(np.median(frame))
        impulse = False
        if len(self.medians) >= 4:
            impulse = med > float(np.median(self.medians)) + IMPULSE_DB
        if not impulse:
            self.medians.append(med)
            self.frames.append(frame)       # bursts don't pollute the average
        self.impulses.append(impulse)
        return impulse

    def _walk(self, avg: np.ndarray, c: int, step: int, floor: float, station: float) -> int:
        """Walk out from the centre while the station's spectrum lasts: stop where it drops
        into the noise, or at the valley before the level climbs into a neighbour."""
        i = min_i = c
        min_v = float(avg[c])
        last = self.bins - 1
        while 0 < i < last and abs(self.freqs[i]) < LOOK_HZ:
            j = i + step
            if avg[j] < floor + NEIGHBOR_DB:
                k = j + step
                if not (0 <= k <= last) or avg[k] < floor + NEIGHBOR_DB:
                    return i
            if avg[j] > min_v + 8.0 and min_v < station - 12.0:
                return min_i          # climbed out of a real valley: that's a neighbour
            if avg[j] < min_v:
                min_v, min_i = float(avg[j]), j
            i = j
        return i

    # ------------------------------------------------------------------
    def analyze(self) -> StaticReport:
        if not self.frames:
            return StaticReport(has_station=False)
        avg = np.median(np.stack(self.frames), axis=0)
        f = self.freqs
        look = np.abs(f) <= LOOK_HZ
        floor = float(np.percentile(avg[look], 20))
        center = np.abs(f) <= 40_000
        station = float(np.median(avg[center])) if np.any(center) else floor
        snr = station - floor
        rep = StaticReport(floor_db=floor, station_db=station, snr_db=snr)
        rep.impulse_rate = float(np.mean(self.impulses)) if self.impulses else 0.0

        # Station's own occupied bandwidth: walk out from the centre while it stays up.
        if snr >= 6.0:
            c = self.bins // 2
            k = max(3, int(round(25_000 / self.bin_hz)) | 1)      # smooth out modulation lumps
            smooth = np.convolve(np.pad(avg, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
            lo_i = self._walk(smooth, c, -1, floor, station)
            hi_i = self._walk(smooth, c, +1, floor, station)
            ext_lo = float(max(15_000, -f[lo_i] + self.bin_hz / 2))   # full extent (skirts too)
            ext_hi = float(max(15_000, f[hi_i] + self.bin_hz / 2))
            occ_lo, occ_hi = min(ext_lo, EDGE_MAX_HZ), min(ext_hi, EDGE_MAX_HZ)
        else:
            rep.has_station = False
            occ_lo = occ_hi = ext_lo = ext_hi = 0.0
        rep.occupied_hz = (occ_lo, occ_hi)
        own = (f >= -ext_lo) & (f <= ext_hi)

        flags: list[Flag] = []
        # Neighbours (wide, strong) and their skirts.
        sig_mask = look & ~own & (avg > floor + NEIGHBOR_DB)
        neighbor_mask = np.zeros(self.bins, bool)
        for a, b in _runs(sig_mask, 2):
            width = (b - a + 1) * self.bin_hz
            if width < 15_000:
                continue
            neighbor_mask[a:b + 1] = True
            peak = float(np.max(avg[a:b + 1]))
            sev = float(np.clip((peak - floor) / max(snr, 15.0), 0.1, 1.0))
            lo, hi = f[a] - self.bin_hz / 2, f[b] + self.bin_hz / 2
            flags.append(Flag("neighbor", lo, hi, sev,
                              f"{peak - station:+.0f} dB vs. this station"))
        skirt_mask = look & ~own & (avg > floor + SKIRT_DB)
        for a, b in _runs(skirt_mask, 1):
            if not neighbor_mask[a:b + 1].any():
                continue
            seg = np.arange(a, b + 1)
            spill = seg[~neighbor_mask[seg]]
            if not len(spill):
                continue
            for sa, sb in _runs(np.isin(np.arange(self.bins), spill), 0):
                if (sb - sa + 1) * self.bin_hz < 4_000:
                    continue
                lo, hi = f[sa] - self.bin_hz / 2, f[sb] + self.bin_hz / 2
                # only the part between us and the neighbour matters
                near = min(abs(lo), abs(hi))
                if near > 250_000:
                    continue
                flags.append(Flag("splatter", lo, hi, 0.4))

        # Narrow spurs (steady, because avg is a median over frames).
        # A birdie is narrow, so it stands out against both a wide (15-bin) and a short
        # (7-bin) neighbourhood. A station's modulation lump is wide: it stands out against
        # the wide window only. Require both.
        prom_all = None
        for w, thr in ((15, SPUR_DB), (7, SPUR_DB - 2.0)):
            pad = np.pad(avg, w // 2, mode="edge")
            local = np.median(sliding_window_view(pad, w), axis=1)
            prom = avg - local
            hit = prom > thr
            spur_mask = hit if prom_all is None else (spur_mask & hit)
            prom_all = prom if prom_all is None else np.maximum(prom_all, prom)
        # A neighbour's own peak is wide; only skip bins well inside a neighbour.
        spur_mask &= look & ~neighbor_mask
        max_w = max(2, int(round(6_000 / self.bin_hz)))
        hop_w = max(3, int(round(9_000 / self.bin_hz)))     # single-frame peaks may smear more
        spur_in_band = False
        spur_centres = []
        for a, b in _runs(spur_mask, 0):
            if b - a + 1 > max_w:
                continue
            seg = prom_all[a:b + 1]
            fc = float(np.sum(f[a:b + 1] * seg) / max(seg.sum(), 1e-9))   # centre of the spike
            prom = float(np.max(seg))
            half = max(self.bin_hz, 2_000.0)
            spur_centres.append(fc)
            flags.append(Flag("spur", fc - half, fc + half, float(np.clip(prom / 30, 0.2, 1)),
                              f"{fc / 1000:+.0f} kHz, {prom:.0f} dB above its surroundings"))
            if -occ_lo <= fc <= occ_hi:
                spur_in_band = True

        # Raised floor stretches (rolling 20th percentile).
        wf = max(5, int(round(60_000 / self.bin_hz)) | 1)
        padf = np.pad(avg, wf // 2, mode="edge")
        local_floor = np.percentile(sliding_window_view(padf, wf), 20, axis=1)
        busy = neighbor_mask | skirt_mask
        floor_mask = look & ~own & ~busy & (local_floor > floor + FLOOR_DB)
        for a, b in _runs(floor_mask, 2):
            if (b - a + 1) * self.bin_hz < 30_000:
                continue
            lo, hi = f[a] - self.bin_hz / 2, f[b] + self.bin_hz / 2
            rise = float(np.max(local_floor[a:b + 1]) - floor)
            flags.append(Flag("floor", lo, hi, float(np.clip(rise / 15, 0.2, 1)),
                              f"+{rise:.0f} dB"))

        # Birdies that drift or hop between nearby frequencies: each frame's narrow peak,
        # gathered over time. If peaks keep showing up within a few kHz in most frames,
        # mark their range as a spur even when the median smears them below the threshold.
        hits = []
        for fr in self.frames:
            for w, thr in ((7, SPUR_DB - 2.0),):
                pad = np.pad(fr, w // 2, mode="edge")
                local = np.median(sliding_window_view(pad, w), axis=1)
                m = look & ~neighbor_mask & (fr - local > thr)
                for a, b in _runs(m, 0):
                    if b - a + 1 <= hop_w:
                        hits.append(float(f[(a + b) // 2]))
        if len(self.frames) >= 6 and hits:
            hits = np.sort(np.asarray(hits))
            used = np.zeros(len(hits), bool)
            need = max(3, int(0.3 * len(self.frames)))
            for i, h in enumerate(hits):
                if used[i]:
                    continue
                grp = (hits >= h) & (hits <= h + 8_000) & ~used
                if grp.sum() >= need:
                    used |= grp
                    lo_h, hi_h = float(hits[grp].min()), float(hits[grp].max())
                    mid = (lo_h + hi_h) / 2
                    if any(abs(mid - c) < 6_000 for c in spur_centres):
                        continue
                    spur_centres.append(mid)
                    half = max(self.bin_hz, 2_000.0)
                    flags.append(Flag("spur", lo_h - half, hi_h + half,
                                      float(np.clip(grp.sum() / len(self.frames), 0.2, 1)),
                                      f"{mid / 1000:+.0f} kHz, intermittent ({grp.sum()} of "
                                      f"{len(self.frames)} frames)"))
                    if rep.has_station and -occ_lo <= mid <= occ_hi:
                        spur_in_band = True

        if rep.impulse_rate >= 0.12:
            flags.append(Flag("impulse", -self.span_hz / 2, self.span_hz / 2,
                              float(np.clip(rep.impulse_rate * 2, 0.2, 1)),
                              f"{rep.impulse_rate * 100:.0f}% of recent frames"))

        rep.flags = flags
        notes = []
        if not rep.has_station:
            notes.append("No station here: what you hear is noise.")
        elif snr < WEAK_SNR_DB:
            notes.append(f"Weak station ({snr:.0f} dB): noise is in-band. Narrowing can still cut "
                         "hiss; for more, try Optimize gain or the antenna.")
        if spur_in_band:
            notes.append("A spur sits inside the station's own band; the filter can't remove it. "
                         "Look for a nearby noise source (USB hub, charger, LED lamp).")
        if rep.impulse_rate >= 0.12:
            notes.append("Impulse bursts are broadband, so edges can't help. A noise source "
                         "nearby (motor, ignition, dimmer) or moving the antenna away from it may.")
        rep.in_band = " ".join(notes)
        rep.spectrum_db = avg
        rep.freqs_hz = f
        if rep.has_station:
            # Edges are measured from the tuned frequency; a ppm error of a few kHz doesn't
            # matter here, and spectrum-based centre estimates are biased by programme content.
            rep.center_offset_hz = 0.0
        return rep


# ---------------------------------------------------------------------------
# Fit edges (v3.5.1): choose both edges by a score, with stated priorities.
#
# Priorities, in order:
#   1. Keep the station's own signal. Don't cut closer than its core.
#   2. Keep narrow spurs / birdies outside the passband.
#   3. Keep out strong neighbours and their splatter: trim the side facing them first and most.
#   4. On a weak station, narrow deeply: less bandwidth means less noise. That is what helped
#      on 106.7 MHz. Strong, clean stations stay wide.
#   5. Never go below a sensible floor (FIT_FLOOR_HZ on a side that carries signal).
# ---------------------------------------------------------------------------
FIT_FLOOR_HZ = 30_000        # narrowest edge Fit edges / Auto width will choose
FIT_GRID_HZ = 2_500
WEAK_FIT_SNR_DB = 20.0
STRONG_FIT_SNR_DB = 25.0
CORE_WEAK_HZ = 35_000        # protected core of a weak station (mono content)
CORE_STRONG_HZ = 60_000      # protected core when stereo is worth keeping (38 kHz subcarrier)
SPUR_MARGIN_HZ = 3_000
NEIGHBOR_MARGIN_HZ = 5_000
NEAR_HZ = 250_000            # neighbours/splatter farther out than this don't matter


@dataclass
class FitPlan:
    lo: int
    hi: int
    text: str
    caps: tuple = (EDGE_MAX_HZ, EDGE_MAX_HZ)   # hard limits per side (spurs, neighbours)
    floors: tuple = (FIT_FLOOR_HZ, FIT_FLOOR_HZ)


def _profile(report: StaticReport):
    avg = np.asarray(report.spectrum_db, float)
    f = np.asarray(report.freqs_hz, float)
    floor = float(report.floor_db)
    rel = 10 ** ((avg - floor) / 10.0)            # power in units of the noise floor
    return f, rel


def _side_power(f, rel, c, side, edge_lo, edge_hi):
    if side < 0:
        m = (f <= c - edge_lo) & (f > c - edge_hi)
    else:
        m = (f >= c + edge_lo) & (f < c + edge_hi)
    return float(np.sum(rel[m]))


def plan_fit(report: StaticReport, current: tuple[int, int],
             stereo_wanted: bool = True) -> FitPlan:
    if report.spectrum_db is None or not report.has_station:
        lo, hi, text = _fit_edges_flags(report, current)
        return FitPlan(lo, hi, text)
    f, rel = _profile(report)
    c = float(report.center_offset_hz)
    snr = float(report.snr_db)
    weak = snr < WEAK_FIT_SNR_DB
    strong = snr >= STRONG_FIT_SNR_DB
    core = CORE_STRONG_HZ if (strong and stereo_wanted) else CORE_WEAK_HZ
    notes: list[str] = []

    # 2. spurs: hard cap on the side they sit on (unless inside the core: can't help)
    caps = [-1e9 * 0 + EDGE_MAX_HZ, EDGE_MAX_HZ]
    spur_caps = [None, None]
    for fl in report.flags:
        if fl.kind != "spur":
            continue
        mid = (fl.lo_hz + fl.hi_hz) / 2 - c
        half = (fl.hi_hz - fl.lo_hz) / 2
        idx = 0 if mid < 0 else 1
        lim = abs(mid) - half - SPUR_MARGIN_HZ
        if lim < core:
            continue
        spur_caps[idx] = lim if spur_caps[idx] is None else min(spur_caps[idx], lim)
        caps[idx] = min(caps[idx], lim)

    # station extent per side (from the occupied-bandwidth walk)
    occ = [max(20_000.0, float(report.occupied_hz[0])), max(20_000.0, float(report.occupied_hz[1]))]

    # 3. neighbours / splatter: where does the interference start on each side?
    threat = [None, None]
    for fl in report.flags:
        if fl.kind not in ("neighbor", "splatter", "floor"):
            continue
        if fl.kind == "neighbor" and -occ[0] - 5_000 <= (fl.lo_hz + fl.hi_hz) / 2 - c <= occ[1] + 5_000:
            continue          # a lump of the station's own modulation, not a neighbour
        if fl.hi_hz - c < 0:
            d = c - fl.hi_hz
            idx = 0
        elif fl.lo_hz - c > 0:
            d = fl.lo_hz - c
            idx = 1
        else:
            continue
        if d > NEAR_HZ:
            continue
        w = 1.0 if fl.kind in ("neighbor", "splatter") else 0.5
        if threat[idx] is None or d < threat[idx][0]:
            threat[idx] = (d, w, fl.kind)
    for idx in (0, 1):
        if threat[idx] is not None and threat[idx][2] in ("neighbor", "splatter"):
            keep = max(core, occ[idx] if strong else 0.0)   # strong: keep the occupied width
            caps[idx] = min(caps[idx], max(keep, threat[idx][0] - NEIGHBOR_MARGIN_HZ))

    # Candidate edges per side: a grid plus the cap itself.
    def grid(cap):
        g = list(np.arange(EDGE_MIN_HZ, min(EDGE_MAX_HZ, cap) + 1, FIT_GRID_HZ, dtype=float))
        g.append(float(min(EDGE_MAX_HZ, cap)))
        return sorted(set(round(x, 1) for x in g))

    # Score of one side at edge e: wanted signal kept minus noise and interference let in.
    # Signal model: measured excess power inside the station extent, and beyond it the
    # station is assumed gone. Interference: measured excess power outside the extent.
    floor_units = 1.0
    bin_hz = float(f[1] - f[0]) if len(f) > 1 else 2734.0

    def side_score(idx, e):
        side = -1 if idx == 0 else 1
        sig = inter = noise = 0.0
        if side < 0:
            m = (f <= c) & (f > c - e)
        else:
            m = (f >= c) & (f < c + e)
        rel_in = rel[m]
        ff = np.abs(f[m] - c)
        own = ff <= occ[idx] + bin_hz
        excess = np.clip(rel_in - floor_units, 0, None)
        sig = float(np.sum(excess[own]))
        inter = float(np.sum(excess[~own]))
        noise = float(len(rel_in)) * floor_units
        # FM: noise rises with frequency offset (triangular), weight outer bins more
        if len(rel_in):
            noise = float(np.sum(0.3 + 0.7 * (ff / 100_000) ** 2))
            inter = float(np.sum((excess * (0.3 + 0.7 * (ff / 100_000) ** 2))[~own]))
        total_sig = _station_total(idx)
        kept = sig / total_sig if total_sig > 0 else 1.0
        # quality: signal-to-(noise+interference) of what passes
        q = 10 * math.log10(max(sig, 1e-9) / max(noise + inter, 1e-9))
        s = q
        # 1. keep the station: penalty for lost signal, stronger when the station is strong
        s -= (6.0 if strong else 2.0) * max(0.0, -10 * math.log10(max(kept, 1e-3)))
        if strong and stereo_wanted and e < CORE_STRONG_HZ + 15_000 and threat[idx] is None:
            s -= 4.0 * (CORE_STRONG_HZ + 15_000 - e) / 10_000
        # 5. floor
        if e < FIT_FLOOR_HZ:
            s -= 3.0 * (FIT_FLOOR_HZ - e) / 5_000
        # 4. weak stations: FM noise grows with frequency offset, so narrowing pays off
        #    more the weaker the station is.
        if weak:
            s -= 3.0 * (WEAK_FIT_SNR_DB - snr) / 10 * e / 50_000
        # 3. neighbour side: the noise there is louder than thermal (splatter), and it
        #    costs more the closer the edge gets to the neighbour.
        if threat[idx] is not None:
            d, w, kind = threat[idx]
            s -= 2.0 * w * e / 50_000
            if e > d - 20_000:
                s -= 2.0 * w * (e - (d - 20_000)) / 10_000
        return s

    totals = {}

    def _station_total(idx):
        if idx in totals:
            return totals[idx]
        side = -1 if idx == 0 else 1
        if side < 0:
            m = (f <= c) & (f > c - occ[idx] - bin_hz)
        else:
            m = (f >= c) & (f < c + occ[idx] + bin_hz)
        totals[idx] = float(np.sum(np.clip(rel[m] - floor_units, 0, None)))
        return totals[idx]

    chosen = []
    for idx in (0, 1):
        best_e, best_s = None, -1e18
        for e in grid(caps[idx]):
            s = side_score(idx, e)
            if s > best_s + 1e-9:
                best_e, best_s = e, s
        chosen.append(best_e)
    lo, hi = chosen
    lt = threat[0] is not None and threat[0][2] in ("neighbor", "splatter")
    rt = threat[1] is not None and threat[1][2] in ("neighbor", "splatter")
    if lt and not rt and lo > hi:
        lo = hi
    if rt and not lt and hi > lo:
        hi = lo
    # On a strong clean station, stay wide (default or wider), never narrower than 100 kHz.
    if strong:
        # a strong station keeps a wide edge on every side that has no neighbour/splatter
        # and no spur in the way (the other side may be trimmed toward its neighbour)
        from modules.fm_reception import DEFAULT_EDGE_HZ
        # keep a wide setting the user already has; otherwise go to at least 100 kHz a side
        want_lo = max(100_000, current[0]) if current[0] >= 100_000 else 100_000
        want_hi = max(100_000, current[1]) if current[1] >= 100_000 else 100_000
        clean = [threat[i] is None or threat[i][2] not in ("neighbor", "splatter") for i in (0, 1)]
        if clean[0]:
            lo = max(lo, min(caps[0], want_lo, DEFAULT_EDGE_HZ))
        if clean[1]:
            hi = max(hi, min(caps[1], want_hi, DEFAULT_EDGE_HZ))
        # ...and on a side facing a neighbour, it still keeps its own occupied width
        # (never narrower than that, unless a spur is in the way).
        if not clean[0] and spur_caps[0] is None:
            lo = max(lo, min(caps[0], occ[0], PROTECT_HZ))
        if not clean[1] and spur_caps[1] is None:
            hi = max(hi, min(caps[1], occ[1], PROTECT_HZ))
    # 5. sensible floor, unless a spur/neighbour cap forces a side narrower
    lo = max(lo, FIT_FLOOR_HZ) if caps[0] >= FIT_FLOOR_HZ else lo
    hi = max(hi, FIT_FLOOR_HZ) if caps[1] >= FIT_FLOOR_HZ else hi
    # snap to the step; outward (never into the station) when a protection rule set the edge,
    # otherwise down so caps (spurs) are respected
    snapped = []
    for e, cp in ((lo, caps[0]), (hi, caps[1])):
        if strong and PROTECT_HZ - 15_000 <= e < EDGE_MAX_HZ - EDGE_STEP_HZ:
            v = math.ceil(e / EDGE_STEP_HZ - 1e-6) * EDGE_STEP_HZ
            if v > cp + 1 and cp < EDGE_MAX_HZ - 1 and not (strong and cp >= occ[0 if cp is caps[0] else 1] - 1):
                v -= EDGE_STEP_HZ       # stay under a spur cap; a station-protection cap may be passed by < 1 step
        else:
            v = math.floor(e / EDGE_STEP_HZ + 1e-6) * EDGE_STEP_HZ
        snapped.append(clamp_edge(v))
    lo, hi = snapped

    side_names = ("left", "right")
    for idx, (old, new) in enumerate(zip(current, (lo, hi))):
        if (spur_caps[idx] is not None and old > spur_caps[idx] + EDGE_STEP_HZ
                and new <= spur_caps[idx] + EDGE_STEP_HZ and new >= spur_caps[idx] - 10_000):
            notes.append(f"kept clear of the spur on the {side_names[idx]}")
        elif threat[idx] is not None and threat[idx][2] in ("neighbor", "splatter") and new < old - 1000:
            notes.append(f"trimmed the {side_names[idx]} side toward the "
                         f"{'neighbour' if threat[idx][2] == 'neighbor' else 'splatter'}")
    if weak and lo + hi < current[0] + current[1] - 1000:
        notes.append(f"narrowed because the station is weak ({snr:.0f} dB): less noise")
    if strong and (lo, hi) == (int(current[0]), int(current[1])):
        notes.append("strong, clean station: left wide")
    text = f"Edges set to -{lo / 1000:g} / +{hi / 1000:g} kHz"
    if notes:
        text += " (" + "; ".join(dict.fromkeys(notes)) + ")"
    if report.in_band:
        text += ". " + report.in_band
    floors = tuple(int(min(FIT_FLOOR_HZ, max(EDGE_MIN_HZ, cp))) for cp in caps)
    return FitPlan(int(lo), int(hi), text, (int(caps[0]), int(caps[1])), floors)


def fit_edges(report: StaticReport, current: tuple[int, int],
              margin_hz: float = 3_000, stereo_wanted: bool = True) -> tuple[int, int, str]:
    """Choose filter edges for this report. Returns (lo, hi, explanation)."""
    p = plan_fit(report, current, stereo_wanted)
    return p.lo, p.hi, p.text


def _fit_edges_flags(report: StaticReport, current: tuple[int, int],
                     margin_hz: float = 3_000) -> tuple[int, int, str]:
    """Fallback without a spectrum (or no station): the v3.5 flag-distance rule."""
    occ = tuple(min(o, PROTECT_HZ) for o in report.occupied_hz)
    out = []
    for side, idx in (("left", 0), ("right", 1)):
        occ_side = max(EDGE_MIN_HZ, occ[idx]) if report.has_station else EDGE_MIN_HZ
        dists = []
        for fl in report.flags:
            if fl.kind not in EDGE_KINDS:
                continue
            if side == "left" and fl.hi_hz < 0:
                dists.append(-fl.hi_hz)
            elif side == "right" and fl.lo_hz > 0:
                dists.append(fl.lo_hz)
        if not dists:
            out.append(clamp_edge(max(current[idx], occ_side)))
            continue
        out.append(clamp_edge(max(occ_side, min(EDGE_MAX_HZ, min(dists) - margin_hz))))
    return out[0], out[1], f"Edges set to -{out[0] / 1000:g} / +{out[1] / 1000:g} kHz"



# ---------------------------------------------------------------------------
# Auto width (v3.5.1)
# ---------------------------------------------------------------------------
class AutoWidthController:
    """Adaptive IF width, like a car radio: follows plan_fit() with hysteresis and smoothing.

    A new target is accepted only when it differs from the current edges by at least
    HYST_HZ on one side and has been suggested AGREE times in a row. Edges then move
    toward it by at most STEP_HZ per update, so the audio doesn't jump or pump.
    """

    HYST_HZ = 7_500
    AGREE = 2
    STEP_HZ = 5_000

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._cand = None
        self._agree = 0
        self._target = None

    def update(self, current: tuple[int, int], plan) -> tuple[int, int] | None:
        """Returns new edges to apply, or None to leave them alone."""
        cur = (int(current[0]), int(current[1]))
        if self._target is None:
            want = (int(plan.lo), int(plan.hi))
            if max(abs(want[0] - cur[0]), abs(want[1] - cur[1])) < self.HYST_HZ:
                self._cand, self._agree = None, 0
                return None
            if self._cand is not None and max(abs(want[0] - self._cand[0]),
                                              abs(want[1] - self._cand[1])) < self.HYST_HZ:
                self._agree += 1
            else:
                self._cand, self._agree = want, 1
            if self._agree < self.AGREE:
                return None
            self._target = self._cand
            self._cand, self._agree = None, 0
        tgt = self._target
        new = []
        for c, t in zip(cur, tgt):
            d = t - c
            new.append(c + max(-self.STEP_HZ, min(self.STEP_HZ, d)))
        if tuple(new) == tgt or max(abs(new[0] - tgt[0]), abs(new[1] - tgt[1])) < 500:
            new = list(tgt)
            self._target = None
        new = tuple(int(round(v / 500.0) * 500) for v in new)
        return None if new == cur else new
