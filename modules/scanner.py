"""FM band auto-scan engine and saved-scan storage (v3.6).

Quick Scan steps the receiver across the band in wide windows, averages FFTs and
measures every channel: signal, noise floor, SNR, occupied width and the strongest
adjacent channel. Deep Scan then dwells on each detected station with the normal FM
demodulator to read the stereo pilot, stereo blend and RDS.

The saved JSON (schema_version 1) keeps the full channel profile, so later tools such
as a propagation map can see heard and unheard channels alike.
"""

from __future__ import annotations

from platform_fixes import installed_data_dir

import csv
import datetime as _dt
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
LEVEL_SCALE = "dbfs_coherent_v2"   # v3.6.1 scaling; v3.6.0 files lack this key

def quality_label(snr_db) -> str:
    """Signal quality from SNR: Strong >= 25, Good >= 16, Weak >= 11, else Marginal."""
    try:
        v = float(snr_db)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(v):
        return ""
    if v >= 25.0:
        return "Strong"
    if v >= 16.0:
        return "Good"
    if v >= 11.0:
        return "Weak"
    return "Marginal"


def normalize_loaded_levels(record: dict) -> dict:
    """Return a copy of a loaded scan with signal levels on the v3.6.1 dBFS scale.

    v3.6.0 live (rtlsdr) scans used a PSD scaled about +31.35 dB too high; shift their
    signal/peak/noise/adjacent levels down for display. SNR is a difference and is
    unchanged. Simulated scans were already on a dBFS-like scale. Files are not rewritten.
    """
    if not isinstance(record, dict) or record.get("level_scale") == LEVEL_SCALE:
        return record
    if record.get("source") != "rtlsdr":
        return record
    out = dict(record)
    shift = float(V360_LIVE_OFFSET_DB)
    for key in ("stations", "channels"):
        rows = []
        for row in record.get(key, []) or []:
            r = dict(row)
            for k in ("signal_db", "peak_db", "noise_floor_db", "adjacent_max_db"):
                if r.get(k) is not None:
                    r[k] = round(float(r[k]) - shift, 2)
            rows.append(r)
        out[key] = rows
    if record.get("band_noise_floor_db") is not None:
        out["band_noise_floor_db"] = round(float(record["band_noise_floor_db"]) - shift, 2)
    out["level_scale"] = LEVEL_SCALE
    out["levels_converted_from"] = "v3.6.0"
    return out

SCAN_FS = 1_920_000
FFT_N = 2048                 # ~937 Hz per bin at 1.92 Msps
V360_LIVE_OFFSET_DB = 10 * np.log10(
    float(np.sum(np.hanning(FFT_N))) ** 2 / float(np.sum(np.hanning(FFT_N) ** 2)))

FRAMES_PER_HOP = 24
SETTLE_SAMPLES = 65_536
USABLE_HALF_HZ = 750_000     # inner +/-750 kHz of each hop (1.5 MHz)
DEFAULT_THRESHOLD_DB = 12.0   # v3.6.1: was 8.0 (8-10 dB hits were mostly noise/splatter)
DEEP_DWELL_S = 2.2
PROJECT_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Band description (Commercial AM can be added the same way later)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Band:
    name: str
    start_mhz: float
    stop_mhz: float
    step_mhz: float

    def channels(self) -> list[float]:
        n = int(round((self.stop_mhz - self.start_mhz) / self.step_mhz)) + 1
        return [round(self.start_mhz + i * self.step_mhz, 3) for i in range(n)]


FM_BAND = Band("fm", 88.1, 107.9, 0.2)

# v3.7.2: modulation presets for scans started from the Station Map.
MODULATIONS = {
    "WBFM": {"band": "fm", "start_mhz": 88.1, "end_mhz": 107.9, "step_mhz": 0.2,
             "half_bw_hz": 80_000, "decimals": 1},
    "NFM": {"band": "nfm", "start_mhz": 144.0, "end_mhz": 148.0, "step_mhz": 0.025,
            "half_bw_hz": 6_000, "decimals": 4},
    "AM": {"band": "am", "start_mhz": 0.53, "end_mhz": 1.71, "step_mhz": 0.01,
           "half_bw_hz": 4_500, "decimals": 3},
}


# v3.7.2: Band presets offered on the Station Map scan bar.
BAND_PRESETS = [
    # name, modulation, start MHz, end MHz, step MHz
    ("Commercial FM", "WBFM", 88.1, 107.9, 0.2),
    ("Commercial AM", "AM", 0.530, 1.710, 0.010),
    ("NOAA Weather", "NFM", 162.400, 162.550, 0.025),
    ("2m Ham", "NFM", 144.000, 148.000, 0.025),
    ("70cm Ham", "NFM", 420.000, 450.000, 0.025),
    ("Airband", "AM", 118.000, 137.000, 0.025),
]


def make_band(modulation: str = "WBFM", start_mhz: float | None = None,
              end_mhz: float | None = None, step_mhz: float | None = None,
              name: str | None = None) -> Band:
    """Band for a modulation, optionally with a custom start/end (MHz)."""
    mod = (modulation or "WBFM").upper()
    p = MODULATIONS.get(mod, MODULATIONS["WBFM"])
    lo = float(p["start_mhz"] if start_mhz is None else start_mhz)
    hi = float(p["end_mhz"] if end_mhz is None else end_mhz)
    if hi < lo:
        lo, hi = hi, lo
    if hi - lo < p["step_mhz"] / 2:
        hi = lo
    bname = name or (p["band"] if mod in MODULATIONS else "fm")
    step = float(step_mhz) if step_mhz else p["step_mhz"]
    b = Band(bname, round(lo, 4), round(hi, 4), step)
    object.__setattr__(b, 'modulation', mod if mod in MODULATIONS else 'WBFM')
    return b


def band_params(band: Band) -> dict:
    mod = getattr(band, "modulation", None)
    if mod is None:
        for m, p in MODULATIONS.items():
            if p["band"] == band.name:
                mod = m
                break
    mod = mod or "WBFM"
    p = dict(MODULATIONS[mod], modulation=mod)
    if band.step_mhz < 0.1 and p["decimals"] < 3:
        p["decimals"] = 3
    return p


def hop_centers(band: Band = FM_BAND, usable_hz: float = 2 * USABLE_HALF_HZ) -> list[float]:
    """Center frequencies (MHz) whose usable windows cover the whole band."""
    centers = []
    lo = band.start_mhz * 1e6 - 100_000
    end = band.stop_mhz * 1e6 + 100_000
    step = usable_hz * 0.95
    c = lo + usable_hz / 2
    while True:
        centers.append(round(c / 1e6, 4))
        if c + usable_hz / 2 >= end:
            break
        c += step
    return centers


# ---------------------------------------------------------------------------
# Spectrum measurement
# ---------------------------------------------------------------------------
def welch_psd_db(iq: np.ndarray, nfft: int = FFT_N, max_frames: int = FRAMES_PER_HOP) -> np.ndarray:
    """Averaged power spectrum in dB, fftshifted so index 0 is the lowest frequency."""
    x = np.asarray(iq, np.complex64)
    n_frames = len(x) // nfft
    if n_frames <= 0:
        return np.full(nfft, -200.0, np.float32)
    if n_frames > max_frames:
        step = n_frames / max_frames
        starts = [int(i * step) * nfft for i in range(max_frames)]
    else:
        starts = [i * nfft for i in range(n_frames)]
    win = np.hanning(nfft).astype(np.float32)
    # v3.6.1: coherent-gain normalisation, so a full-scale complex tone (|x| = 1)
    # reads 0 dBFS. v3.6.0 divided by sum(win**2), which read about +31 dB too high.
    norm = float(np.sum(win)) ** 2
    acc = np.zeros(nfft, np.float64)
    for s in starts:
        seg = x[s:s + nfft] * win
        spec = np.fft.fftshift(np.fft.fft(seg))
        acc += (spec.real ** 2 + spec.imag ** 2)
    acc /= len(starts) * norm
    db = 10 * np.log10(acc + 1e-20)
    # A real ADC cannot exceed full scale; rounding/quantisation can push a tone a
    # hair over 0 dB, so cap at 0.
    return np.minimum(db, 0.0).astype(np.float32)


def measure_hop(psd_db: np.ndarray, center_mhz: float, channels: list[float],
                fs: float = SCAN_FS, usable_half_hz: float = USABLE_HALF_HZ,
                half_bw_hz: float = 80_000, decimals: int = 1) -> tuple[list[dict], float]:
    """Measure channels that fall inside this hop's usable window."""
    n = len(psd_db)
    bin_hz = fs / n
    freqs = center_mhz * 1e6 + (np.arange(n) - n / 2) * bin_hz
    usable = np.abs(freqs - center_mhz * 1e6) <= usable_half_hz
    # Ignore the DC spike of the receiver when estimating the noise floor.
    dc = np.abs(freqs - center_mhz * 1e6) < 3 * bin_hz
    floor_src = psd_db[usable & ~dc]
    floor = float(np.percentile(floor_src, 25)) if floor_src.size else float(np.median(psd_db))
    lin = 10 ** (psd_db.astype(np.float64) / 10)
    out = []
    for ch in channels:
        f = ch * 1e6
        if abs(f - center_mhz * 1e6) > usable_half_hz:
            continue
        in_ch = np.abs(freqs - f) <= half_bw_hz
        if not np.any(in_ch):
            continue
        # Channel power relative to one bin, averaged over the channel: robust to the
        # carrier peak. Use the median bin level inside the channel plus the peak.
        ch_db = float(10 * np.log10(np.mean(lin[in_ch]) + 1e-20))
        peak_db = float(np.max(psd_db[in_ch]))
        signal_db = ch_db
        # Occupied width: bins within the channel span that are > 6 dB over the floor.
        span = np.abs(freqs - f) <= half_bw_hz * 1.25
        occ = np.abs(freqs[span] - f)[psd_db[span] > floor + 6.0]
        bw_khz = float((occ.max() - occ.min()) / 1e3) if occ.size > 1 else 0.0
        out.append({
            "freq_mhz": round(ch, decimals),
            "signal_db": round(signal_db, 2),
            "peak_db": round(peak_db, 2),
            "noise_floor_db": round(floor, 2),
            "snr_db": round(signal_db - floor, 2),
            "channel_bw_khz": round(bw_khz, 1),
            "_dist": abs(f - center_mhz * 1e6),
        })
    return out, floor


ADJ_REJECT_DB = 12.0   # a "channel" this far below a neighbour and not a local peak is a skirt


def is_station(m: dict, merged: list[dict], band: Band, threshold_db: float) -> bool:
    """Detected if SNR is above the threshold and it is not just the skirt of a much
    stronger neighbour (skirts make the channels next to a strong station look busy)."""
    if m["snr_db"] < threshold_db:
        return False
    dec = band_params(band)["decimals"]
    by = {round(c["freq_mhz"], dec): c for c in merged}
    f = round(m["freq_mhz"], dec)
    neigh = [by[round(f + d, dec)]["signal_db"] for d in (-band.step_mhz, band.step_mhz)
             if round(f + d, dec) in by]
    if neigh and m["signal_db"] < max(neigh) - ADJ_REJECT_DB:
        # allow it only if it is a local peak against the other side and clearly separated
        return False
    return True


def merge_channels(per_hop: list[list[dict]], band: Band, floors: list[float],
                   decimals: int = 1) -> list[dict]:
    """One record per channel; if a channel was seen in two hops keep the one nearer a centre."""
    best: dict[float, dict] = {}
    for hop in per_hop:
        for m in hop:
            cur = best.get(m["freq_mhz"])
            if cur is None or m["_dist"] < cur["_dist"] - 1.0:
                best[m["freq_mhz"]] = m
    band_floor = float(np.median(floors)) if floors else -100.0
    result = []
    for ch in band.channels():
        key = round(ch, decimals)
        m = best.get(key)
        if m is None:
            m = {"freq_mhz": key, "signal_db": round(band_floor, 2), "peak_db": round(band_floor, 2),
                 "noise_floor_db": round(band_floor, 2), "snr_db": 0.0, "channel_bw_khz": 0.0}
        rec = {k: v for k, v in m.items() if not k.startswith("_")}
        result.append(rec)
    by_freq = {r["freq_mhz"]: r for r in result}
    for r in result:
        adj = [by_freq[round(r["freq_mhz"] + d, decimals)]["signal_db"]
               for d in (-band.step_mhz, band.step_mhz) if round(r["freq_mhz"] + d, decimals) in by_freq]
        r["adjacent_max_db"] = round(max(adj), 2) if adj else None
    return result


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def gain_args(gain) -> tuple[bool, float]:
    """(auto, dB) from a scan's gain: ("auto", 0), (True / False, dB) or (dB, dB) from the menu."""
    auto, db = gain
    return auto is True or auto == "auto", float(db)


class SimScanSource:
    """Simulated RF: spectrum frames from SimulatedFmSource, RDS from the sim table."""

    kind = "sim"

    def __init__(self, spectrum_source=None) -> None:
        from modules.spectrum import SimulatedFmSource
        self.src = spectrum_source or SimulatedFmSource(bins=FFT_N, span_mhz=SCAN_FS / 1e6, seed=3)
        self.center = 0.0

    def open(self, gain=("auto", 0.0)) -> None:
        self.src.set_gain(*gain_args(gain))

    def tune(self, center_mhz: float) -> None:
        self.center = center_mhz

    def spectrum(self) -> np.ndarray:
        return np.asarray(self.src.read_frame(self.center), np.float32)

    def read_iq(self, n: int):
        return None

    def close(self) -> None:
        pass


class RtlScanSource:
    kind = "rtlsdr"

    def __init__(self, library_factory=None) -> None:
        from modules import sdr_devices
        self.library_factory = library_factory or sdr_devices.active_library_factory()
        self.dev = None
        self.usable_hz = None           # set for an SDR that captures less than SCAN_FS
        self.fm_offset_hz = None        # set for an SDR with its own FM tuning offset

    def open(self, gain=("auto", 0.0)) -> None:
        lib = self.library_factory()
        if lib.device_count() <= 0:
            raise RuntimeError("No RTL-SDR dongle found.")
        self.dev = lib.open(0)
        self.dev.set_sample_rate(SCAN_FS)
        self.usable_hz = getattr(self.dev, "usable_hz", None)
        self.fm_offset_hz = getattr(self.dev, "fm_offset_hz", None)
        self.dev.set_gain(*gain_args(gain))

    def tune(self, center_mhz: float) -> None:
        self.dev.set_center_freq(int(round(center_mhz * 1e6)))
        try:
            self.dev.reset_buffer()
        except Exception:
            pass
        self.dev.read_iq(SETTLE_SAMPLES)       # discard settling samples
        fit = getattr(self.dev, "fit_gain", None)
        if fit is not None:
            fit()                              # Auto on an SDR whose own AGC overloads

    def read_iq(self, n: int) -> np.ndarray:
        return self.dev.read_iq(n)

    def spectrum(self) -> np.ndarray:
        iq = self.dev.read_iq(FFT_N * FRAMES_PER_HOP)
        return welch_psd_db(iq)

    def close(self) -> None:
        if self.dev is not None:
            try:
                self.dev.close()
            finally:
                self.dev = None


# ---------------------------------------------------------------------------
# Scan logic (usable without Qt)
# ---------------------------------------------------------------------------
@dataclass
class ScanCancelled(Exception):
    pass


def quick_scan(source, band: Band = FM_BAND, threshold_db: float = DEFAULT_THRESHOLD_DB,
               cancel: threading.Event | None = None, progress=None, *,
               modulation: str | None = None, start_mhz: float | None = None,
               end_mhz: float | None = None) -> dict:
    if modulation is not None or start_mhz is not None or end_mhz is not None:
        band = make_band(modulation or band_params(band)["modulation"], start_mhz, end_mhz)
    bp = band_params(band)
    channels = band.channels()
    half = USABLE_HALF_HZ
    if getattr(source, "usable_hz", None):      # whole channels only, up to the edge
        half = min(half, source.usable_hz / 2 - bp["half_bw_hz"])
    centers = hop_centers(band, 2 * half)
    per_hop, floors = [], []
    for i, c in enumerate(centers):
        if cancel is not None and cancel.is_set():
            raise ScanCancelled()
        source.tune(c)
        if source.kind == "sim":
            frames = np.mean([10 ** (source.spectrum() / 10) for _ in range(4)], axis=0)
            psd = (10 * np.log10(frames + 1e-20)).astype(np.float32)
        else:
            psd = source.spectrum()
        measured, floor = measure_hop(psd, c, channels, usable_half_hz=half,
                                      half_bw_hz=bp["half_bw_hz"], decimals=bp["decimals"])
        per_hop.append(measured)
        floors.append(floor)
        if progress is not None:
            progress(i + 1, len(centers), c)
    merged = merge_channels(per_hop, band, floors, bp["decimals"])
    stations = sorted((dict(m) for m in merged if is_station(m, merged, band, threshold_db)),
                      key=lambda m: m["freq_mhz"])
    for s in stations:
        s["detected"] = True
    return {
        "channels": merged,
        "stations": stations,
        "band_noise_floor_db": round(float(np.median(floors)), 2) if floors else None,
        "hops": len(centers),
        "band": band,
    }


def deep_dwell_sim(freq_mhz: float) -> dict:
    from modules.spectrum import sim_rds_for
    info = sim_rds_for(freq_mhz)
    stereo = freq_mhz not in (93.9,)   # one simulated station is mono
    out = {"stereo_pilot": stereo, "stereo_blend": 100 if stereo else 0,
           "rds_pi": None, "rds_ps": "", "rds_rt": ""}
    if info:
        pi, ps, rt, _pty = info
        out.update(rds_pi=f"{pi:04X}", rds_ps=ps, rds_rt=rt)
    return out


def deep_dwell_live(source, freq_mhz: float, dwell_s: float, cancel: threading.Event | None) -> dict:
    """Tune to the station (offset like the FM tab) and demodulate for dwell_s."""
    from modules.live_fm import LiveFmPipeline
    from modules.wbfm import OFFSET_HZ
    offset = getattr(source, "fm_offset_hz", None) or OFFSET_HZ
    source.tune(freq_mhz - offset / 1e6)
    pipe = LiveFmPipeline(offset_hz=offset)
    end = time.monotonic() + dwell_s
    stereo_votes = 0
    blocks = 0
    blends = []
    rds_ps, rds_rt, rds_pi = "", "", None
    while time.monotonic() < end:
        if cancel is not None and cancel.is_set():
            raise ScanCancelled()
        iq = source.read_iq(131_072)
        block = pipe.process(iq, int(round(freq_mhz * 1e6)))
        blocks += 1
        stereo_votes += 1 if block.stereo else 0
        blends.append(float(getattr(block, "blend", 1.0)))
        rds = block.rds
        if rds is not None:
            ps = getattr(rds, "ps", "") or ""
            rt = getattr(rds, "radiotext", "") or getattr(rds, "rt", "") or ""
            pi = getattr(rds, "pi", None)
            if ps.strip():
                rds_ps = ps.strip()
            if rt.strip():
                rds_rt = rt.strip()
            if pi is not None:
                rds_pi = f"{int(pi):04X}" if not isinstance(pi, str) else pi
    pilot = blocks > 0 and stereo_votes >= blocks / 2
    blend = int(round(100 * float(np.median(blends)))) if blends and pilot else 0
    return {"stereo_pilot": bool(pilot), "stereo_blend": max(0, min(100, blend)),
            "rds_pi": rds_pi, "rds_ps": rds_ps, "rds_rt": rds_rt}


def deep_scan(source, result: dict, dwell_s: float = DEEP_DWELL_S,
              cancel: threading.Event | None = None, progress=None, hop_done=None) -> dict:
    stations = result["stations"]
    for i, st in enumerate(stations):
        if cancel is not None and cancel.is_set():
            raise ScanCancelled()
        if progress is not None:
            progress(i, len(stations), st["freq_mhz"])
        if source.kind == "sim":
            # keep it cancelable and quick, but not instant
            t_end = time.monotonic() + min(dwell_s, 0.15)
            while time.monotonic() < t_end:
                if cancel is not None and cancel.is_set():
                    raise ScanCancelled()
                time.sleep(0.01)
            info = deep_dwell_sim(st["freq_mhz"])
        else:
            info = deep_dwell_live(source, st["freq_mhz"], dwell_s, cancel)
        st.update(info)
        if hop_done is not None:
            hop_done(st)
    return result


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def scans_dir() -> Path:
    env = os.environ.get("RADIO_BROWSER_SCANS")
    return Path(env) if env else installed_data_dir(PROJECT_DIR) / "scans"


def make_record(result: dict, mode: str, source: str, gain, threshold_db: float,
                band: Band = FM_BAND, when: _dt.datetime | None = None) -> dict:
    when = when or _dt.datetime.now().astimezone()
    if gain == "auto" or gain is None:
        gain_val = "auto"
    elif isinstance(gain, (tuple, list)):
        auto, db = gain_args(gain)
        gain_val = "auto" if auto else db
    else:
        gain_val = float(gain)
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_iso": when.isoformat(timespec="seconds"),
        "band": band.name,
        "band_start_mhz": band.start_mhz,
        "band_stop_mhz": band.stop_mhz,
        "band_step_mhz": band.step_mhz,
        "modulation": band_params(band)["modulation"],
        "mode": "am" if band.name == "am" else band.name,
        "start_mhz": band.start_mhz,
        "end_mhz": band.stop_mhz,
        "scan_mode": mode,
        "source": source,
        "gain_db": gain_val,
        "threshold_db": float(threshold_db),
        "level_scale": LEVEL_SCALE,
        "band_noise_floor_db": result.get("band_noise_floor_db"),
        "stations": result["stations"],
        "channels": result["channels"],
    }


def save_scan(record: dict, directory: Path | None = None) -> Path:
    directory = Path(directory) if directory else scans_dir()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    base = f"{stamp}_{record.get('band', 'fm')}_{record.get('scan_mode', 'quick')}"
    path = directory / f"{base}.json"
    i = 2
    while path.exists():
        path = directory / f"{base}_{i}.json"
        i += 1
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def list_scans(directory: Path | None = None) -> list[dict]:
    """Saved scans, newest first: [{path, record}] (unreadable files skipped)."""
    directory = Path(directory) if directory else scans_dir()
    if not directory.is_dir():
        return []
    out = []
    for p in directory.glob("*.json"):
        try:
            rec = normalize_loaded_levels(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
        out.append({"path": p, "record": rec})
    out.sort(key=lambda e: (e["record"].get("timestamp_iso", ""), e["path"].name), reverse=True)
    return out


def load_scan(path) -> dict:
    return normalize_loaded_levels(json.loads(Path(path).read_text(encoding="utf-8")))


def delete_scan(path) -> bool:
    try:
        Path(path).unlink()
        return True
    except FileNotFoundError:
        return False


def export_csv(record: dict, path) -> Path:
    path = Path(path)
    cols = ["freq_mhz", "signal_db", "noise_floor_db", "snr_db", "channel_bw_khz", "adjacent_max_db"]
    detected = {round(float(s["freq_mhz"]), 1) for s in record.get("stations", [])}
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + ["detected"])
        for ch in record.get("channels", []):
            w.writerow([ch.get(c) for c in cols] + [round(float(ch["freq_mhz"]), 1) in detected])
    return path


# ---------------------------------------------------------------------------
# Background thread
# ---------------------------------------------------------------------------
try:
    from PySide6.QtCore import QThread, Signal

    class ScanThread(QThread):
        progress = Signal(str, float)          # status text, fraction 0..1
        hit_found = Signal(dict)
        finished_scan = Signal(dict, str)      # record, saved path ("" if not saved)
        failed = Signal(str)
        cancelled = Signal()

        def __init__(self, mode: str = "quick", source_kind: str = "sim", gain=("auto", 0.0),
                     threshold_db: float = DEFAULT_THRESHOLD_DB, source_factory=None,
                     save: bool = True, dwell_s: float = DEEP_DWELL_S, parent=None,
                     modulation: str = "WBFM", start_mhz: float | None = None,
                     end_mhz: float | None = None, step_mhz: float | None = None,
                     band_name: str | None = None) -> None:
            super().__init__(parent)
            self.modulation = (modulation or "WBFM").upper()
            self.band = make_band(self.modulation, start_mhz, end_mhz, step_mhz, band_name)
            self.mode = mode
            self.source_kind = source_kind
            self.gain = gain
            self.threshold_db = float(threshold_db)
            self.source_factory = source_factory
            self.save = save
            self.dwell_s = dwell_s
            self._cancel = threading.Event()

        def cancel(self) -> None:
            self._cancel.set()

        def _source(self):
            if self.source_factory is not None:
                return self.source_factory()
            return SimScanSource() if self.source_kind == "sim" else RtlScanSource()

        def run(self) -> None:  # noqa: D401
            source = None
            try:
                source = self._source()
                source.open(self.gain)

                def prog(i, n, c):
                    self.progress.emit(f"Scanning {c:.1f} MHz... hop {i}/{n}", 0.6 * i / n
                                       if self.mode == "deep" else i / n)

                result = quick_scan(source, self.band, self.threshold_db, self._cancel, prog)
                for st in result["stations"]:
                    self.hit_found.emit(dict(st))
                if self.mode == "deep" and self.band.name == "fm":
                    def dprog(i, n, f):
                        self.progress.emit(
                            f"Deep scan {f:.1f} MHz... station {i + 1}/{n}, "
                            f"{len(result['stations'])} stations found", 0.6 + 0.4 * i / max(1, n))
                    deep_scan(source, result, self.dwell_s, self._cancel, dprog,
                              lambda st: self.hit_found.emit(dict(st)))
                if self._cancel.is_set():
                    raise ScanCancelled()
                record = make_record(result, self.mode, source.kind, self.gain, self.threshold_db,
                                     band=self.band)
                if self.mode == "deep" and self.band.name != "fm":
                    record["deep_note"] = ("Deep dwell (stereo/RDS) only applies to WBFM; "
                                           "spectral-power hits reported")
                    for st in record["stations"]:
                        st["spectral_only"] = True
                path = str(save_scan(record)) if self.save else ""
                self.finished_scan.emit(record, path)
            except ScanCancelled:
                self.cancelled.emit()
            except Exception as exc:  # reported to the UI
                self.failed.emit(str(exc) or exc.__class__.__name__)
            finally:
                if source is not None:
                    try:
                        source.close()
                    except Exception:
                        pass
except ImportError:  # pragma: no cover
    pass
