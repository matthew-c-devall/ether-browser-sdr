"""Persistent 'ever heard' station history for the Map view (v3.7).

Stored in RADIO_BROWSER_HISTORY/station_history.json, else <project>/history/station_history.json.
"""

from __future__ import annotations

from platform_fixes import installed_data_dir

import datetime as _dt
import json
import os
from pathlib import Path

from modules.scanner import PROJECT_DIR


def history_path() -> Path:
    env = os.environ.get("RADIO_BROWSER_HISTORY")
    return (Path(env) if env else installed_data_dir(PROJECT_DIR) / "history") / "station_history.json"


def station_key(freq_mhz: float, callsign: str = "") -> str:
    call = (callsign or "").strip().upper()
    f = float(freq_mhz)
    text = f"{f:.3f}" if f < 30.0 else f"{f:.1f}"       # AM needs 1 kHz resolution
    return f"{text}|{call}"


def load_history(path: Path | None = None) -> dict:
    p = Path(path) if path else history_path()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("stations"), dict):
            return d
    except (OSError, ValueError):
        pass
    return {"schema_version": 1, "stations": {}, "processed_scans": []}


def save_history(hist: dict, path: Path | None = None) -> bool:
    p = Path(path) if path else history_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(hist, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        return True
    except OSError:
        return False


def clear_history(path: Path | None = None) -> None:
    p = Path(path) if path else history_path()
    try:
        p.unlink()
    except OSError:
        pass


def record_heard(hist: dict, *, freq_mhz: float, callsign: str = "", city: str = "", state: str = "",
                 when_iso: str, snr_db: float | None, rds_ps: str = "", rds_pi: str | None = None,
                 qth: dict | None = None) -> dict:
    key = station_key(freq_mhz, callsign)
    st = hist["stations"].get(key)
    if st is None:
        st = {"callsign": (callsign or "").upper(), "freq_mhz": round(float(freq_mhz), 3 if float(freq_mhz) < 30.0 else 1),
              "city": city, "state": state, "first_heard": when_iso, "last_heard": when_iso,
              "best_snr_db": None, "times_heard": 0, "last_rds_ps": "", "last_rds_pi": None,
              "last_qth": None}
        hist["stations"][key] = st
    st["times_heard"] = int(st.get("times_heard", 0)) + 1
    if when_iso >= st.get("last_heard", ""):
        st["last_heard"] = when_iso
        if rds_ps:
            st["last_rds_ps"] = rds_ps
        if rds_pi:
            st["last_rds_pi"] = rds_pi
        if qth:
            st["last_qth"] = {"lat": qth.get("lat"), "lon": qth.get("lon"), "label": qth.get("label", "")}
    if when_iso < st.get("first_heard", when_iso):
        st["first_heard"] = when_iso
    if snr_db is not None and (st.get("best_snr_db") is None or snr_db > st["best_snr_db"]):
        st["best_snr_db"] = round(float(snr_db), 2)
    if city and not st.get("city"):
        st["city"], st["state"] = city, state
    return st


def find_history(hist: dict, freq_mhz: float, callsign: str = "") -> dict | None:
    sts = hist.get("stations", {})
    if callsign:
        hit = sts.get(station_key(freq_mhz, callsign))
        if not hit and float(freq_mhz) < 30.0:          # entries saved before v3.8.3
            hit = sts.get(f"{float(freq_mhz):.1f}|{callsign.strip().upper()}")
        if hit:
            return hit
    for st in sts.values():
        if abs(float(st.get("freq_mhz", 0)) - float(freq_mhz)) < (0.0005 if float(freq_mhz) < 30.0 else 0.05):
            if not callsign or not st.get("callsign") or st.get("callsign") == callsign.upper():
                return st
    return None


# -- v3.8.6: confirmed matches, ruled-out candidates, per-station settings ---------------------
def freq_key(mode: str, freq_mhz: float) -> str:
    """am|1470 (kHz) or fm|97.9 (MHz)."""
    if mode == "am":
        return f"am|{int(round(float(freq_mhz) * 1000))}"
    if mode == "ssb":      # v3.10.0: 10 Hz tuning, so key by Hz
        return f"ssb|{int(round(float(freq_mhz) * 1_000_000))}"
    return f"fm|{float(freq_mhz):.1f}"


def station_settings(hist: dict, mode: str, freq_mhz: float) -> dict | None:
    return (hist.get("settings", {}).get(freq_key(mode, freq_mhz)) or {}).get("values")


def save_station_settings(mode: str, freq_mhz: float, values: dict) -> None:
    hist = load_history()
    hist.setdefault("settings", {})[freq_key(mode, freq_mhz)] = {
        "values": dict(values), "saved": _dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    save_history(hist)


def confirmed(hist: dict, mode: str, freq_mhz: float) -> dict | None:
    return hist.get("confirmed", {}).get(freq_key(mode, freq_mhz))


def ruled_out(hist: dict, mode: str, freq_mhz: float) -> set:
    return set(hist.get("ruled_out", {}).get(freq_key(mode, freq_mhz), []))


def set_ruled_out(mode: str, freq_mhz: float, callsign: str, out: bool) -> dict:
    hist = load_history()
    key = freq_key(mode, freq_mhz)
    calls = ruled_out(hist, mode, freq_mhz)
    calls.add(callsign) if out else calls.discard(callsign)
    hist.setdefault("ruled_out", {})[key] = sorted(calls)
    if out and (confirmed(hist, mode, freq_mhz) or {}).get("callsign") == callsign:
        hist["confirmed"].pop(key, None)
    save_history(hist)
    return hist


def confirm_station(mode: str, station: dict, snr_db: float | None = None, qth: dict | None = None) -> dict:
    """Mark station as the confirmed one on its frequency and add it to the history."""
    hist = load_history()
    freq, call = float(station["freq_mhz"]), station.get("callsign", "")
    key = freq_key(mode, freq)
    keep = ("callsign", "freq_mhz", "city", "state", "lat", "lon")
    when = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    hist.setdefault("confirmed", {})[key] = dict({k: station.get(k) for k in keep}, confirmed=when)
    calls = ruled_out(hist, mode, freq) - {call}
    hist.setdefault("ruled_out", {})[key] = sorted(calls)
    old = hist["stations"].get(station_key(freq, call))
    if old is None:
        old = record_heard(hist, freq_mhz=freq, callsign=call, city=station.get("city", ""),
                           state=station.get("state", ""), when_iso=when, snr_db=snr_db, qth=qth)
    old["lat"], old["lon"] = station.get("lat"), station.get("lon")
    save_history(hist)
    return hist


def unconfirm_station(mode: str, freq_mhz: float) -> dict:
    hist = load_history()
    hist.get("confirmed", {}).pop(freq_key(mode, freq_mhz), None)
    save_history(hist)
    return hist


def history_entries(hist: dict) -> list[dict]:
    """One entry per logged, confirmed or settings-only station, for the Station History map."""
    out, seen = [], set()
    for st in hist.get("stations", {}).values():
        freq, call = float(st.get("freq_mhz", 0)), st.get("callsign", "")
        mode = "am" if freq < 30.0 else "fm"
        conf = confirmed(hist, mode, freq)
        if conf and not call:          # the anonymous hit is now identified
            continue
        seen.add(freq_key(mode, freq))
        out.append(dict(st, mode=mode, confirmed=bool(conf and conf.get("callsign") == call)))
    for key in hist.get("settings", {}):
        if key not in seen:
            mode, text = key.split("|")
            freq = float(text) / 1000.0 if mode == "am" else float(text)
            out.append({"callsign": "", "freq_mhz": freq, "mode": mode, "confirmed": False,
                        "best_snr_db": None, "times_heard": 0})
    for st in out:
        st["settings"] = station_settings(hist, st["mode"], st["freq_mhz"])
    return out


def ingest_scan(hist: dict, scan_id: str, record: dict, matches: list[dict], qth: dict | None) -> bool:
    """Add the matched heard stations of one saved scan once. Returns True if added."""
    if scan_id in hist.setdefault("processed_scans", []):
        return False
    when = record.get("timestamp_iso") or _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    for m in matches:
        if not m.get("heard"):
            continue
        guess = bool(m.get("distant"))        # an unconfirmed far candidate is not a catch yet
        entry = record_heard(hist, freq_mhz=m["freq_mhz"], callsign="" if guess else m.get("callsign", ""),
                             city="" if guess else m.get("city", ""),
                             state="" if guess else m.get("state", ""), when_iso=when,
                             snr_db=m.get("snr_db"), rds_ps=m.get("rds_ps", ""),
                             rds_pi=m.get("rds_pi"), qth=qth)
        if not guess and m.get("lat") is not None:
            entry["lat"], entry["lon"] = m["lat"], m["lon"]
    hist["processed_scans"].append(scan_id)
    return True
