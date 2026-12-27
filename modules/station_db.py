"""Known FM transmitters from the FCC FM Query, with a local disk cache (v3.7).

Endpoint (verified live, no API key):
  https://transition.fcc.gov/fcc-bin/fmq?list=4&dist=<km>&dlat2=..&mlat2=..&slat2=..&dlon2=..&mlon2=..&slon2=..
returns one pipe-delimited line per record.
"""

from __future__ import annotations

from platform_fixes import installed_data_dir

import datetime as _dt
import hashlib
import json
import math
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "EtherBrowser/3.8.6 (amateur radio hobby project)"
FCC_USER_AGENT = "curl/8.0"   # the FCC site returns 403 to Python/browser user agents
FCC_FMQ_URL = "https://transition.fcc.gov/fcc-bin/fmq"
DEFAULT_RADIUS_KM = 160.0
PROJECT_DIR = Path(__file__).resolve().parent.parent
EARTH_KM = 6371.0088
KM_PER_MI = 1.609344


def cache_dir() -> Path:
    env = os.environ.get("RADIO_BROWSER_MAP_CACHE")
    return Path(env) if env else installed_data_dir(PROJECT_DIR) / "map_cache"


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


COMPASS_16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def compass(bearing: float) -> str:
    return COMPASS_16[int((bearing % 360.0) / 22.5 + 0.5) % 16]


# ---------------------------------------------------------------------------
# RDS PI codes (NRSC-4-B) for US call signs
# ---------------------------------------------------------------------------
def callsign_to_pi(callsign: str) -> str | None:
    """US call sign -> expected RDS PI code (hex), or None if not a K/W call.

    4 letters: PI = base + 676*L2 + 26*L3 + L4, base 4096 (K) or 21672 (W), letters A=0.
    3 letters: K = 4096 + 26*L2 + L3; W = 21672 + 26*L2 + L3.
    Translators (e.g. W201BO) and non-K/W calls return None.
    """
    c = (callsign or "").strip().upper()
    c = re.sub(r"-FM$", "", c)
    if not re.fullmatch(r"[KW][A-Z]{2,3}", c):
        return None
    base = 4096 if c[0] == "K" else 21672
    v = [ord(ch) - 65 for ch in c[1:]]
    if len(v) == 3:
        pi = base + 676 * v[0] + 26 * v[1] + v[2]
    else:
        pi = base + 26 * v[0] + v[1]
    return f"{pi:04X}"


# ---------------------------------------------------------------------------
# FCC FM Query
# ---------------------------------------------------------------------------
def _dms(d: float) -> tuple[int, int, float]:
    d = abs(d)
    deg = int(d)
    m = (d - deg) * 60
    minutes = int(m)
    sec = round((m - minutes) * 60, 1)
    if sec >= 60:
        sec = 0.0
        minutes += 1
    if minutes >= 60:
        minutes = 0
        deg += 1
    return deg, minutes, sec


def fcc_query_url(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> str:
    lad, lam, las = _dms(lat)
    lod, lom, los = _dms(lon)
    q = {
        "list": 4,
        "dist": int(round(radius_km)),
        "dlat2": lad if lat >= 0 else -lad, "mlat2": lam, "slat2": las,
        "dlon2": lod if lon >= 0 else -lod, "mlon2": lom, "slon2": los,
    }
    return FCC_FMQ_URL + "?" + urllib.parse.urlencode(q)


def _num(text: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(m.group(0)) if m else None


def _coord(hemi: str, d: str, m: str, s: str) -> float | None:
    try:
        v = abs(float(d)) + float(m) / 60 + float(s) / 3600
    except ValueError:
        return None
    return -v if hemi.strip().upper() in ("S", "W") else v


def parse_fmq(text: str) -> list[dict]:
    """Parse FCC FM Query list=4 output into station dicts."""
    out = []
    for line in (text or "").splitlines():
        if not line.startswith("|"):
            continue
        f = [p.strip() for p in line.split("|")]
        if len(f) < 34:
            continue
        try:
            freq = _num(f[2])
            lat = _coord(f[19], f[20], f[21], f[22])
            lon = _coord(f[23], f[24], f[25], f[26])
        except IndexError:
            continue
        if freq is None or lat is None or lon is None:
            continue
        call = f[1].upper()
        service = f[3].upper()
        erp_kw = _num(f[14])
        if erp_kw is None:
            erp_kw = _num(f[15])
        haat = _num(f[31]) if len(f) > 31 else None
        if haat is None and len(f) > 32:
            haat = _num(f[32])
        fac = f[35] if len(f) > 35 and f[35] not in ("-", "") else ""
        out.append({
            "callsign": call,
            "freq_mhz": round(freq, 1),
            "service": service,             # FM full-service, FX translator, FB booster, FS ...
            "station_class": f[7],
            "status": f[9],
            "city": f[10].title(),
            "state": f[11].upper(),
            "country": f[12].upper(),
            "erp_kw": erp_kw,
            "haat_m": haat,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "licensee": f[27] if len(f) > 27 else "",
            "facility_id": fac,
            "pi": callsign_to_pi(call) if service == "FM" else None,
        })
    return out


def _cache_key(lat: float, lon: float, radius_km: float) -> str:
    return f"fcc_fm_{lat:.2f}_{lon:.2f}_{int(round(radius_km))}"


def cache_path(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> Path:
    return cache_dir() / (_cache_key(lat, lon, radius_km) + ".json")


def load_cached(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> dict | None:
    p = cache_path(lat, lon, radius_km)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("stations"), list):
            return data
    except (OSError, ValueError):
        pass
    return None


NEARBY_CACHE_KM = 20.0


def find_nearby_cache(band: str, lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM,
                      max_km: float = NEARBY_CACHE_KM) -> dict | None:
    """Closest cached FCC download (same band and radius) centred within max_km (v3.8.4)."""
    best, best_km = None, max_km
    r = int(round(radius_km))
    for path in cache_dir().glob(f"fcc_{band}_*_{r}.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            clat, clon = data.get("lat"), data.get("lon")
            if clat is None or clon is None:
                clat, clon = path.stem.split("_")[2:4]
            km = haversine_km(lat, lon, float(clat), float(clon))
            if km <= best_km and isinstance(data.get("stations"), list):
                best, best_km = dict(data, lat=float(clat), lon=float(clon)), km
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return best


def load_cached_near(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> dict | None:
    return load_cached(lat, lon, radius_km) or find_nearby_cache("fm", lat, lon, radius_km)


def load_cached_am_near(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> dict | None:
    return load_cached_am(lat, lon, radius_km) or find_nearby_cache("am", lat, lon, radius_km)


def _call_getter(getter, url, timeout):
    """Call getter; pass the curl-style FCC User-Agent when the getter accepts it."""
    import inspect
    try:
        n = len([p for p in inspect.signature(getter).parameters.values()
                 if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        var = any(p.kind == p.VAR_POSITIONAL for p in inspect.signature(getter).parameters.values())
    except (TypeError, ValueError):
        n, var = 2, False
    if var or n >= 3:
        return getter(url, timeout, FCC_USER_AGENT)
    return getter(url, timeout)


def http_get(url: str, timeout: float = 25.0, user_agent: str | None = None) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent or USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


class FccError(Exception):
    pass


def fetch_fcc(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM,
              refresh: bool = False, timeout: float = 40.0, getter=None) -> dict:
    """Return {stations, fetched_iso, from_cache, stale, message}. Uses cache unless refresh.

    On network failure falls back to any cached copy (stale=True).
    """
    cached = load_cached_near(lat, lon, radius_km)
    if cached is not None and not refresh:
        return dict(cached, from_cache=True, stale=False, message="FCC data from local cache")
    getter = getter or http_get
    url = fcc_query_url(lat, lon, radius_km)
    try:
        text = _call_getter(getter, url, timeout)
        if "<html" in text[:2000].lower() and "|" not in text:
            raise FccError("FCC FM Query returned a web page instead of data")
        stations = parse_fmq(text)
        if not stations and "|" not in text:
            raise FccError("FCC FM Query returned no readable records")
    except Exception as exc:
        if cached is not None:
            return dict(cached, from_cache=True, stale=True,
                        message=f"Offline or FCC unavailable ({exc}); using cached FCC data")
        raise FccError(f"Could not download FCC station data: {exc}") from exc
    data = {
        "lat": lat, "lon": lon, "radius_km": radius_km,
        "fetched_iso": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_url": url,
        "stations": stations,
    }
    try:
        p = cache_path(lat, lon, radius_km)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass
    return dict(data, from_cache=False, stale=False,
                message=f"FCC data downloaded ({len(stations)} records)")


# ---------------------------------------------------------------------------
# v3.8.0: FCC AM Query (commercial AM broadcast)
# ---------------------------------------------------------------------------
FCC_AMQ_URL = "https://transition.fcc.gov/fcc-bin/amq"

AM_CLASS_LABELS = {
    "A": "Class A (Clear Channel)",
    "B": "Class B (Regional)",
    "C": "Class C (Local)",
    "D": "Class D (Regional, day/limited night)",
}


def am_class_label(cls: str) -> str:
    c = (cls or "").strip().upper()
    return AM_CLASS_LABELS.get(c[:1], f"Class {c}" if c else "")


def fcc_am_query_url(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "W" if lon < 0 else "E"
    d1, m1, s1 = _dms(abs(lat))
    d2, m2, s2 = _dms(abs(lon))
    q = {"list": 4, "dist": int(round(radius_km)),
         "dlat2": d1, "mlat2": m1, "slat2": f"{s1:.0f}", "NS": ns,
         "dlon2": d2, "mlon2": m2, "slon2": f"{s2:.0f}", "EW": ew}
    return FCC_AMQ_URL + "?" + urllib.parse.urlencode(q)


def parse_amq(text: str) -> list[dict]:
    """Parse FCC AM Query list=4 output. Day and night rows are merged per station."""
    merged: dict = {}
    order = []
    for line in (text or "").splitlines():
        if not line.startswith("|"):
            continue
        f = [p.strip() for p in line.split("|")]
        if len(f) < 27:
            continue
        khz = _num(f[2].replace("kHz", ""))
        lat = _coord(f[19], f[20], f[21], f[22])
        lon = _coord(f[23], f[24], f[25], f[26])
        if khz is None or lat is None or lon is None:
            continue
        call = f[1].upper()
        fac = f[31] if len(f) > 31 and f[31] not in ("-", "") else ""
        key = (call, round(khz), fac)
        st = merged.get(key)
        if st is None:
            st = {
                "callsign": call,
                "freq_khz": int(round(khz)),
                "freq_mhz": round(khz / 1000.0, 3),
                "service": "AM",
                "band": "am",
                "station_class": f[7].strip().upper(),
                "class_label": am_class_label(f[7]),
                "status": f[9],
                "city": f[10].title(),
                "state": f[11].upper(),
                "country": f[12].upper(),
                "day_power_kw": None,
                "night_power_kw": None,
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "licensee": f[27] if len(f) > 27 else "",
                "facility_id": fac,
                "hours": [],
            }
            merged[key] = st
            order.append(key)
        power = _num(f[14].replace("kW", ""))
        hours = f[5].upper()
        st["hours"].append(hours)
        if hours == "NIG":
            st["night_power_kw"] = power
        elif hours == "DAY":
            st["day_power_kw"] = power
        else:  # UNL unlimited, CRI critical hours
            if st["day_power_kw"] is None:
                st["day_power_kw"] = power
            if hours == "UNL" and st["night_power_kw"] is None:
                st["night_power_kw"] = power
    out = []
    for key in order:
        st = merged[key]
        if st["day_power_kw"] is None:
            st["day_power_kw"] = st["night_power_kw"]
        st["erp_kw"] = st["day_power_kw"]
        out.append(st)
    return out


def am_cache_path(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> Path:
    return cache_dir() / f"fcc_am_{lat:.2f}_{lon:.2f}_{int(round(radius_km))}.json"


def load_cached_am(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> dict | None:
    try:
        data = json.loads(am_cache_path(lat, lon, radius_km).read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("stations"), list):
            return data
    except (OSError, ValueError):
        pass
    return None


def fetch_fcc_am(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM,
                refresh: bool = False, timeout: float = 40.0, getter=None) -> dict:
    """FCC AM stations around lat/lon, cached in map_cache/. Falls back to cache offline."""
    cached = load_cached_am_near(lat, lon, radius_km)
    if cached is not None and not refresh:
        return dict(cached, from_cache=True, stale=False, message="FCC AM data from local cache")
    getter = getter or http_get
    url = fcc_am_query_url(lat, lon, radius_km)
    try:
        text = _call_getter(getter, url, timeout)
        if "<html" in text[:2000].lower() and "|" not in text:
            raise FccError("FCC AM Query returned a web page instead of data")
        stations = parse_amq(text)
        if not stations and "|" not in text:
            raise FccError("FCC AM Query returned no readable records")
    except Exception as exc:
        if cached is not None:
            return dict(cached, from_cache=True, stale=True,
                        message=f"Offline or FCC unavailable ({exc}); using cached FCC AM data")
        raise FccError(f"Could not download FCC AM station data: {exc}") from exc
    data = {"lat": lat, "lon": lon, "radius_km": radius_km, "band": "am",
            "fetched_iso": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "source_url": url, "stations": stations}
    try:
        p = am_cache_path(lat, lon, radius_km)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass
    return dict(data, from_cache=False, stale=False,
                message=f"FCC AM data downloaded ({len(stations)} stations)")
