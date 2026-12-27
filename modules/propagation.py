"""Scan-to-FCC matching and propagation analysis for the Map view (v3.7)."""

from __future__ import annotations

import math

from modules.scanner import quality_label
from modules.station_db import KM_PER_MI, bearing_deg, compass, haversine_km

RX_HEIGHT_M = 9.0            # assumed receive antenna height above ground
N_SECTORS = 8
SECTOR_NAMES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DX_MIN_KM = 100.0


def radio_horizon_km(haat_m: float | None, rx_m: float = RX_HEIGHT_M) -> float:
    """VHF radio horizon (4/3 earth): 4.12 * (sqrt(h_tx) + sqrt(h_rx)) km."""
    h = max(float(haat_m or 30.0), 1.0)
    return 4.12 * (math.sqrt(h) + math.sqrt(max(rx_m, 1.0)))


def expected_score_db(erp_kw: float | None, haat_m: float | None, dist_km: float) -> float:
    """Rough expected received strength (relative dB): ERP, HAAT and distance, plus a
    smooth penalty beyond the radio horizon."""
    erp = max(float(erp_kw or 0.1), 0.001)
    haat = max(float(haat_m or 30.0), 5.0)
    d = max(dist_km, 1.0)
    score = 10 * math.log10(erp) + 20 * math.log10(haat / 30.0) * 0.5 - 20 * math.log10(d)
    horizon = radio_horizon_km(haat)
    if d > horizon:
        score -= 25.0 * math.log10(d / horizon) + 3.0
    return score


def _norm_pi(pi) -> str | None:
    if pi in (None, ""):
        return None
    s = str(pi).strip().upper().replace("0X", "")
    return s.zfill(4) if s else None


def match_scan(scan: dict | None, fcc: list[dict], qth: dict, radius_km: float = 250.0) -> list[dict]:
    """Cross-reference a saved scan with FCC transmitters around qth.

    Returns one entry per candidate station (FCC transmitter), with heard info when the
    selected scan detected its frequency and it is the best candidate on that frequency.
    Scan hits with no FCC candidate are returned as unmatched entries (no coordinates).
    """
    lat0, lon0 = float(qth["lat"]), float(qth["lon"])
    stations = []
    seen = set()
    for s in fcc or []:
        if s.get("service") not in ("FM", "FX", "FB") or s.get("status") not in ("LIC", "STA"):
            continue
        call = s.get("callsign", "")
        if not call or call == "-":
            continue
        d = haversine_km(lat0, lon0, s["lat"], s["lon"])
        if d > radius_km:
            continue
        key = (call, s["freq_mhz"], round(s["lat"], 3), round(s["lon"], 3))
        if key in seen:
            continue
        seen.add(key)
        b = bearing_deg(lat0, lon0, s["lat"], s["lon"])
        stations.append({
            "id": f"{call}@{s['freq_mhz']:.1f}",
            "callsign": call, "freq_mhz": s["freq_mhz"], "city": s.get("city", ""),
            "state": s.get("state", ""), "lat": s["lat"], "lon": s["lon"],
            "erp_kw": s.get("erp_kw"), "haat_m": s.get("haat_m"),
            "station_class": s.get("station_class", ""), "service": s.get("service", ""),
            "pi_expected": s.get("pi"),
            "distance_km": round(d, 1), "distance_mi": round(d / KM_PER_MI, 1),
            "bearing_deg": round(b, 1), "bearing_compass": compass(b),
            "expected_db": round(expected_score_db(s.get("erp_kw"), s.get("haat_m"), d), 2),
            "horizon_km": round(radio_horizon_km(s.get("haat_m")), 1),
            "heard": False, "match": "", "match_confidence": "",
        })

    hits = list((scan or {}).get("stations", []) or [])
    by_freq: dict[float, list[dict]] = {}
    for st in stations:
        by_freq.setdefault(round(float(st["freq_mhz"]), 1), []).append(st)

    for hit in hits:
        f = round(float(hit["freq_mhz"]), 1)
        cands = by_freq.get(f, [])
        info = {"snr_db": hit.get("snr_db"), "signal_db": hit.get("signal_db"),
                "rds_ps": (hit.get("rds_ps") or "").strip(), "rds_rt": (hit.get("rds_rt") or "").strip(),
                "rds_pi": _norm_pi(hit.get("rds_pi")), "stereo_pilot": hit.get("stereo_pilot")}
        if not cands:
            stations.append({
                "id": f"?@{f:.1f}", "callsign": "", "freq_mhz": f, "city": "", "state": "",
                "lat": None, "lon": None, "erp_kw": None, "haat_m": None, "station_class": "",
                "service": "", "pi_expected": None, "distance_km": None, "distance_mi": None,
                "bearing_deg": None, "bearing_compass": "", "expected_db": None, "horizon_km": None,
                "heard": True, "match": "unmatched", "match_confidence": "none", **info,
                "quality": quality_label(hit.get("snr_db")),
            })
            continue
        pi = info["rds_pi"]
        pi_hits = [c for c in cands if pi and c.get("pi_expected") == pi]
        if pi_hits:
            best = min(pi_hits, key=lambda c: c["distance_km"])
            best["match"], best["match_confidence"] = "rds_pi", "high"
        else:
            # v3.8.0: rank every same-frequency candidate (full-power FM, FX translators,
            # FB boosters) by predicted strength at the receiver, so a nearby translator
            # beats a distant full-power station.
            best = max(cands, key=lambda c: c["expected_db"])
            best["match"] = "frequency+predicted_strength"
            best["match_confidence"] = "medium" if len(cands) == 1 else "low"
            if pi:
                best["match_confidence"] = "low"
        best["heard"] = True
        best.update(info)
        best["alternates"] = [
            {k: c.get(k) for k in ("id", "callsign", "city", "state", "distance_mi", "service",
                                   "erp_kw", "expected_db")}
            for c in sorted(cands, key=lambda c: c["expected_db"], reverse=True) if c is not best]
        best["quality"] = quality_label(hit.get("snr_db"))
        best["dx"] = bool(best["distance_km"] is not None and best["distance_km"] >= DX_MIN_KM
                          and best["distance_km"] > 1.15 * (best["horizon_km"] or 0))
    return stations


def apply_history(stations: list[dict], hist: dict) -> None:
    from modules.station_history import find_history
    for st in stations:
        h = find_history(hist, st["freq_mhz"], st.get("callsign", ""))
        st["ever_heard"] = h is not None
        st["history"] = h


def status_of(st: dict) -> str:
    if st.get("heard"):
        return st.get("quality") or "Weak"
    if st.get("ever_heard"):
        return "Heard previously"
    return "Unheard nearby"


def analyze_propagation(stations: list[dict], scan: dict | None) -> dict:
    heard = [s for s in stations if s.get("heard") and s.get("distance_km") is not None]
    sectors = [{"name": SECTOR_NAMES[i], "center_deg": i * 360.0 / N_SECTORS, "known": 0,
                "heard": 0, "snr_sum": 0.0, "max_distance_km": 0.0} for i in range(N_SECTORS)]
    for s in stations:
        if s.get("bearing_deg") is None:
            continue
        idx = int(((s["bearing_deg"] + 360.0 / N_SECTORS / 2) % 360.0) // (360.0 / N_SECTORS))
        sec = sectors[idx]
        sec["known"] += 1
        if s.get("heard"):
            sec["heard"] += 1
            if s.get("snr_db") is not None:
                sec["snr_sum"] += float(s["snr_db"])
            sec["max_distance_km"] = max(sec["max_distance_km"], float(s["distance_km"]))
    for sec in sectors:
        sec["avg_snr_db"] = round(sec["snr_sum"] / sec["heard"], 1) if sec["heard"] else None
        sec["ratio"] = round(sec["heard"] / sec["known"], 3) if sec["known"] else 0.0
        sec["max_distance_km"] = round(sec["max_distance_km"], 1)
        del sec["snr_sum"]
    snrs = [float(s["snr_db"]) for s in heard if s.get("snr_db") is not None]
    with_heard = [s for s in sectors if s["heard"]]
    best = max(with_heard, key=lambda s: (s["max_distance_km"], s["avg_snr_db"] or 0)) if with_heard else None
    # weakest: lowest ratio among sectors that have known stations (ties -> fewer heard)
    cand = [s for s in sectors if s["known"]]
    weakest = (min(cand, key=lambda s: (s["ratio"], s["avg_snr_db"] if s["avg_snr_db"] is not None else -1))
               if cand and heard else None)
    dx = sorted((s for s in heard if s.get("dx")), key=lambda s: -s["distance_km"])
    maxd = max((s["distance_km"] for s in heard), default=None)
    channels = (scan or {}).get("channels", []) or []
    return {
        "heard_count": sum(1 for s in stations if s.get("heard")),
        "heard_located": len(heard),
        "known_count": sum(1 for s in stations if s.get("lat") is not None),
        "max_distance_km": maxd,
        "max_distance_mi": round(maxd / KM_PER_MI, 1) if maxd is not None else None,
        "avg_snr_db": round(sum(snrs) / len(snrs), 1) if snrs else None,
        "best_direction": best["name"] if best else None,
        "weakest_direction": weakest["name"] if weakest else None,
        "dx": [{"callsign": s["callsign"], "freq_mhz": s["freq_mhz"], "distance_km": s["distance_km"],
                "distance_mi": s["distance_mi"]} for s in dx],
        "sectors": sectors,
        "channels_profiled": len(channels),
        "channels_detected": sum(1 for c in channels if c.get("snr_db") is not None
                                 and scan and c["snr_db"] >= float(scan.get("threshold_db", 12.0))),
    }


# ---------------------------------------------------------------------------
# v3.8.0: AM broadcast matching
# ---------------------------------------------------------------------------
def am_expected_score_db(power_kw: float | None, dist_km: float, freq_khz: float,
                         night: bool = False) -> float:
    """Relative AM field strength at the receiver.

    Groundwave: inverse-distance plus frequency-dependent ground absorption
    (higher AM frequencies lose more per km). At night, skywave (ionospheric)
    propagation adds a floor so distant stations remain plausible.
    """
    p = max(float(power_kw or 0.25), 0.001)
    d = max(float(dist_km), 1.0)
    f_mhz = max(float(freq_khz), 100.0) / 1000.0
    ground = 10 * math.log10(p) - 20 * math.log10(d) - 0.045 * d * math.sqrt(f_mhz)
    if not night:
        return ground
    sky = 10 * math.log10(p) - 10 * math.log10(d) - 32.0 - 6.0 * math.log10(f_mhz / 1.0)
    return max(ground, sky)


def match_am_scan(scan: dict | None, fcc_am: list[dict], qth: dict, radius_km: float = 400.0,
                 night: bool | None = None) -> list[dict]:
    """Cross-reference an AM scan with FCC AM stations around qth."""
    import datetime as _dt
    if night is None:
        h = _dt.datetime.now().hour
        night = h >= 20 or h < 6
    lat0, lon0 = float(qth["lat"]), float(qth["lon"])
    stations = []
    seen = set()
    for s in fcc_am or []:
        if s.get("status") not in ("LIC", "STA", None, ""):
            continue
        call = s.get("callsign", "")
        if not call or call == "-":
            continue
        d = haversine_km(lat0, lon0, s["lat"], s["lon"])
        if d > radius_km:
            continue
        key = (call, s["freq_khz"], round(s["lat"], 3))
        if key in seen:
            continue
        seen.add(key)
        power = s.get("night_power_kw") if night else s.get("day_power_kw")
        if power is None:
            power = s.get("day_power_kw") or s.get("night_power_kw")
        b = bearing_deg(lat0, lon0, s["lat"], s["lon"])
        stations.append({
            "id": f"{call}@{s['freq_khz']}am",
            "callsign": call, "freq_mhz": round(s["freq_khz"] / 1000.0, 3),
            "freq_khz": s["freq_khz"], "band": "am",
            "city": s.get("city", ""), "state": s.get("state", ""),
            "lat": s["lat"], "lon": s["lon"],
            "erp_kw": power, "haat_m": None,
            "day_power_kw": s.get("day_power_kw"), "night_power_kw": s.get("night_power_kw"),
            "station_class": s.get("station_class", ""),
            "class_label": s.get("class_label", ""),
            "service": "AM", "pi_expected": None,
            "distance_km": round(d, 1), "distance_mi": round(d / KM_PER_MI, 1),
            "bearing_deg": round(b, 1), "bearing_compass": compass(b),
            "expected_db": round(am_expected_score_db(power, d, s["freq_khz"], night), 2),
            "night_match": bool(night),
            "horizon_km": None,
            "heard": False, "match": "", "match_confidence": "",
        })
    by_freq: dict[int, list[dict]] = {}
    for st in stations:
        by_freq.setdefault(int(st["freq_khz"]), []).append(st)
    for hit in (scan or {}).get("stations", []) or []:
        khz = int(round(float(hit["freq_mhz"]) * 1000))
        cands = []
        for k in (khz - 1, khz, khz + 1):
            cands += by_freq.get(k, [])
        info = {"snr_db": hit.get("snr_db"), "signal_db": hit.get("signal_db"),
                "rds_ps": "", "rds_rt": "", "rds_pi": None, "stereo_pilot": None}
        if not cands:
            stations.append({
                "id": f"?@{khz}am", "callsign": "", "freq_mhz": round(khz / 1000.0, 3),
                "freq_khz": khz, "band": "am", "city": "", "state": "",
                "lat": None, "lon": None, "erp_kw": None, "haat_m": None,
                "station_class": "", "service": "AM", "pi_expected": None,
                "distance_km": None, "distance_mi": None, "bearing_deg": None,
                "bearing_compass": "", "expected_db": None, "horizon_km": None,
                "heard": True, "match": "unmatched", "match_confidence": "none", **info,
                "quality": quality_label(hit.get("snr_db")),
            })
            continue
        best = max(cands, key=lambda c: c["expected_db"])
        best["match"] = "frequency+predicted_strength"
        best["match_confidence"] = "medium" if len(cands) == 1 else "low"
        best["heard"] = True
        best.update(info)
        best["alternates"] = [
            {k: c.get(k) for k in ("id", "callsign", "city", "state", "distance_mi", "service",
                                   "erp_kw", "expected_db")}
            for c in sorted(cands, key=lambda c: c["expected_db"], reverse=True) if c is not best]
        best["quality"] = quality_label(hit.get("snr_db"))
    return stations
