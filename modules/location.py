"""User location for the Map view (v3.7, exact addresses in v3.8.3). Location-neutral: no default coordinates.

The saved default lives in a local user config file:
RADIO_BROWSER_LOCATION, else ~/.radio_browser/map_location.json.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
from pathlib import Path

from modules.station_db import USER_AGENT, http_get

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
ZIPPOPOTAM_URL = "https://api.zippopotam.us/us/"
IP_GEO_URL = "http://ip-api.com/json"     # free, no key (http only on the free tier)


def location_path() -> Path:
    env = os.environ.get("RADIO_BROWSER_LOCATION")
    return Path(env) if env else Path.home() / ".radio_browser" / "map_location.json"


def _valid(lat, lon) -> bool:
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def load_default_location() -> dict | None:
    try:
        d = json.loads(location_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(d, dict) and _valid(d.get("lat"), d.get("lon")):
        return {"lat": float(d["lat"]), "lon": float(d["lon"]), "label": str(d.get("label") or "")}
    return None


def _read_config() -> dict:
    try:
        d = json.loads(location_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _write_config(data: dict) -> bool:
    p = location_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return True
    except OSError:
        return False


def save_default_location(lat: float, lon: float, label: str = "") -> bool:
    if not _valid(lat, lon):
        return False
    data = _read_config()                       # keeps the loop overlay fields
    data.update({"lat": float(lat), "lon": float(lon), "label": label})
    return _write_config(data)


DEFAULT_LOOP_ANGLE = 90.0      # loop plane azimuth: 0 = N/S, 90 = E/W


def load_loop_overlay() -> dict:
    d = _read_config()
    try:
        angle = float(d.get("loop_angle", DEFAULT_LOOP_ANGLE)) % 180.0
    except (TypeError, ValueError):
        angle = DEFAULT_LOOP_ANGLE
    if angle != angle:          # NaN
        angle = DEFAULT_LOOP_ANGLE
    return {"enabled": d.get("loop_overlay") is True, "angle": angle}


def save_loop_overlay(enabled: bool, angle: float) -> bool:
    data = _read_config()
    data.update({"loop_overlay": bool(enabled), "loop_angle": float(angle) % 180.0})
    return _write_config(data)


def bearing_text(bearing: float | None, cardinal: str = "") -> str:
    """'174° S', '042° NE' (true bearing, 3 digits)."""
    if bearing is None:
        return ""
    return f"{int(round(bearing)) % 360:03d}° {cardinal}".rstrip()


def angle_off_loop(bearing: float, loop_angle: float) -> float:
    """Degrees (0-90) between a station bearing and the loop's peak axis."""
    d = (float(bearing) - float(loop_angle)) % 180.0
    return min(d, 180.0 - d)


def clear_default_location() -> bool:
    try:
        location_path().unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


LATLON_RE = re.compile(r"^\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[,;/ ]\s*(-?\d+(?:\.\d+)?)\s*\)?\s*$")


def parse_latlon(text: str) -> tuple[float, float] | None:
    m = LATLON_RE.match(text or "")
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    return (lat, lon) if _valid(lat, lon) else None


class GeocodeError(Exception):
    pass


def parse_zippopotam(text: str, zipcode: str) -> dict:
    d = json.loads(text)
    places = d.get("places") or []
    if not places:
        raise GeocodeError(f"ZIP code {zipcode} not found")
    p = places[0]
    label = f"{p.get('place name', '')}, {p.get('state abbreviation', '')} {zipcode}".strip(", ")
    return {"lat": float(p["latitude"]), "lon": float(p["longitude"]), "label": label}


def parse_nominatim(text: str, query: str) -> dict:
    arr = json.loads(text)
    if not isinstance(arr, list) or not arr:
        raise GeocodeError(f"Could not find '{query}'")
    p = arr[0]
    label = p.get("display_name", query)
    a = p.get("address") or {}
    parts = [s.strip() for s in label.split(",")]
    exact = bool(a.get("house_number")) or p.get("addresstype") in ("house", "building")
    if a.get("house_number") and a.get("road"):
        town = a.get("city") or a.get("town") or a.get("village") or a.get("hamlet") or a.get("county")
        state = (a.get("ISO3166-2-lvl4") or "").split("-")[-1] or a.get("state")
        label = ", ".join(x for x in (f"{a['house_number']} {a['road']}", town, state) if x)
    elif len(parts) > 3:
        label = ", ".join([parts[0]] + parts[-3:-1])
    out = {"lat": float(p["lat"]), "lon": float(p["lon"]), "label": label}
    if re.match(r"\s*\d+\s+\S", query) and not exact:
        out["approximate"] = True       # asked for a house, got a street / area
    return out


def parse_ip_geo(text: str) -> dict:
    d = json.loads(text)
    if d.get("status") not in (None, "success") or not _valid(d.get("lat"), d.get("lon")):
        raise GeocodeError("Auto-detect could not determine a location")
    label = ", ".join(s for s in (d.get("city"), d.get("region")) if s) or "Auto-detected"
    return {"lat": float(d["lat"]), "lon": float(d["lon"]), "label": label + " (approx.)"}


def geocode(text: str, getter=None, timeout: float = 15.0) -> dict:
    """Resolve 'lat, lon', a US ZIP code, or City/State to {lat, lon, label}."""
    getter = getter or http_get
    text = (text or "").strip()
    if not text:
        raise GeocodeError("Enter a street address, ZIP code, City/State, or lat, lon")
    ll = parse_latlon(text)
    if ll is not None:
        return {"lat": ll[0], "lon": ll[1], "label": f"{ll[0]:.5f}, {ll[1]:.5f}"}
    try:
        if re.fullmatch(r"\d{5}", text):
            return parse_zippopotam(getter(ZIPPOPOTAM_URL + text, timeout), text)
        url = NOMINATIM_URL + "?" + urllib.parse.urlencode(
            {"q": text, "format": "json", "limit": 1, "countrycodes": "us", "addressdetails": 1})
        return parse_nominatim(getter(url, timeout), text)
    except GeocodeError:
        raise
    except Exception as exc:
        raise GeocodeError(f"Location lookup failed (offline?): {exc}") from exc


def auto_detect(getter=None, timeout: float = 12.0) -> dict:
    """Approximate location from the public IP address. Only called on explicit user click."""
    getter = getter or http_get
    try:
        return parse_ip_geo(getter(IP_GEO_URL, timeout))
    except GeocodeError:
        raise
    except Exception as exc:
        raise GeocodeError(f"Auto-detect failed (offline?): {exc}") from exc
