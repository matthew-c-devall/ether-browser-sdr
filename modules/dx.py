"""Long-distance candidates for the Station Map and Station Hunt Mode (v3.8.6).

The FCC AM Query is downloaded once for a continent-wide radius and cached in map_cache/.
Local (groundwave) matches keep priority; far stations are only offered when nothing local
is on the frequency, and are clearly marked as candidates until the user confirms one.
"""

from __future__ import annotations

import datetime as _dt
import math

from modules.station_db import KM_PER_MI, bearing_deg, compass, haversine_km

DX_RADIUS_KM = 4500.0
FOREIGN_PREFIXES = ("C", "X")       # Canada and Mexico, listed by the FCC without "LIC"


def is_night(now: _dt.datetime | None = None) -> bool:
    """Skywave hours for ranking far candidates (deliberately generous in winter)."""
    h = (now or _dt.datetime.now()).hour
    return h >= 17 or h < 7


def _usable(s: dict) -> bool:
    call = s.get("callsign", "")
    if not call or call == "-" or call == "NEW":
        return False
    if s.get("status") in ("LIC", "STA", None, ""):
        return True
    return s.get("country") in ("CA", "MX") and call.startswith(FOREIGN_PREFIXES)


def score_db(s: dict, dist_km: float, bearing: float, night: bool, loop: dict | None) -> float:
    """Relative likelihood of hearing a station far away (only used for ranking)."""
    power = s.get("night_power_kw") if night else s.get("day_power_kw")
    if power is None:        # no night licence: a daytimer is off the air after dark
        power = (s.get("day_power_kw") or 0.25) * (0.001 if night else 1.0)
    slope = 14.0 if night else 40.0
    score = 10 * math.log10(max(float(power), 0.001)) - slope * math.log10(max(dist_km, 150.0))
    if str(s.get("station_class", "")).startswith("A"):
        score += 4.0
    if loop and loop.get("enabled"):
        off = math.radians(bearing - float(loop.get("angle", 0.0)))
        score += 20 * math.log10(max(abs(math.cos(off)), 0.25))
    return round(score, 2)


def candidates(fcc: list[dict], qth: dict, freq_mhz: float, mode: str = "am",
               loop: dict | None = None, night: bool | None = None) -> list[dict]:
    """Every usable FCC station on exactly this frequency, most likely first."""
    night = is_night() if night is None else night
    lat0, lon0 = float(qth["lat"]), float(qth["lon"])
    am = mode == "am"
    want = int(round(freq_mhz * 1000)) if am else round(freq_mhz, 1)
    out, seen = [], set()
    for s in fcc or []:
        have = s.get("freq_khz") if am else round(float(s.get("freq_mhz") or 0), 1)
        if have != want or not _usable(s) or s.get("callsign") in seen:
            continue
        seen.add(s["callsign"])
        d = haversine_km(lat0, lon0, s["lat"], s["lon"])
        b = bearing_deg(lat0, lon0, s["lat"], s["lon"])
        row = {
            "id": f"{s['callsign']}@{want}{'am' if am else 'fm'}", "callsign": s["callsign"],
            "freq_mhz": round(want / 1000.0, 3) if am else want, "band": "am" if am else "fm",
            "city": s.get("city", ""), "state": s.get("state", ""), "lat": s["lat"], "lon": s["lon"],
            "day_power_kw": s.get("day_power_kw"), "night_power_kw": s.get("night_power_kw"),
            "erp_kw": (s.get("night_power_kw") if night else s.get("day_power_kw")) if am else s.get("erp_kw"),
            "haat_m": s.get("haat_m"), "station_class": s.get("station_class", ""),
            "class_label": s.get("class_label", ""), "service": s.get("service", ""),
            "distance_km": round(d, 1), "distance_mi": round(d / KM_PER_MI, 1),
            "bearing_deg": round(b, 1), "bearing_compass": compass(b),
            "heard": False, "match": "", "match_confidence": "",
        }
        if am:
            row["expected_db"] = score_db(s, d, b, night, loop)
        else:
            erp = max(float(s.get("erp_kw") or 0.01), 0.001)
            row["expected_db"] = round(10 * math.log10(erp) - 30 * math.log10(max(d, 1.0)), 2)
        out.append(row)
    return sorted(out, key=lambda r: r["expected_db"], reverse=True)


def apply_dx(stations: list[dict], fcc_wide: list[dict], qth: dict, hist: dict,
             loop: dict | None = None, night: bool | None = None) -> list[dict]:
    """Refine an AM match list in place: honour confirmed / ruled-out, name far hits."""
    from modules import station_history as hist_mod
    for i, st in enumerate(stations):
        if not st.get("heard"):
            continue
        freq = st["freq_mhz"]
        conf = hist_mod.confirmed(hist, "am", freq)
        out = hist_mod.ruled_out(hist, "am", freq)
        current = st.get("callsign", "")
        if not conf and current and current not in out:
            continue                                   # local match keeps priority
        cands = candidates(fcc_wide, qth, freq, "am", loop, night)
        if conf:
            pick = next((c for c in cands if c["callsign"] == conf.get("callsign")), None)
            if pick is None and conf.get("callsign") == current:
                st.update(match="confirmed", match_confidence="confirmed", confirmed=True)
                continue
        else:
            local = [c for c in (st.get("alternates") or []) if c.get("callsign") not in out]
            names = {c.get("callsign") for c in local}
            pick = next((c for c in cands if c["callsign"] in names), None) if names else None
            if pick is None:
                pick = next((c for c in cands if c["callsign"] not in out), None)
        if pick is None:
            if current and current in out:
                stations[i] = dict(st, id=f"?@{int(round(freq * 1000))}am", callsign="", city="",
                                   state="", lat=None, lon=None, distance_km=None, distance_mi=None,
                                   bearing_deg=None, bearing_compass="", alternates=[],
                                   match="unmatched", match_confidence="none")
            continue
        heard = {k: st.get(k) for k in ("heard", "snr_db", "signal_db", "quality", "rds_ps", "rds_rt",
                                         "rds_pi", "stereo_pilot")}
        far = pick["distance_km"] > 400.0 and not conf
        new = dict(pick, **heard, confirmed=bool(conf), distant=far,
                   match="confirmed" if conf else ("distant candidate" if far else "frequency"),
                   match_confidence="confirmed" if conf else "low")
        new["alternates"] = [c for c in cands if c["callsign"] != pick["callsign"]
                             and c["callsign"] not in out][:8]
        stations[i] = new
    ids = {}
    for st in stations:            # a heard far pick replaces its own unheard local twin
        if st.get("heard"):
            ids[st["id"]] = True
    stations[:] = [s for s in stations if s.get("heard") or s["id"] not in ids]
    return stations
