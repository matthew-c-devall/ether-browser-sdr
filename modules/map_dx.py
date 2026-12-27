"""v3.8.6 Station Map features: wide AM lookup, Station Hunt Mode, Station History and the
Scan-to-Scan \u0394 dB column. Mixed into MapView."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QInputDialog, QLabel, QMenu, QPushButton,
                               QTableWidgetItem)

from modules import dx
from modules import location as loc
from modules import scan_compare as cmp
from modules import scanner
from modules import station_db as sdb
from modules import station_history as hist_mod

HISTORY_VIEW = "Station History"
DELTA_COL = 7


def call_text(s: dict) -> str:
    """Call sign for tables and pins: far unconfirmed candidates carry a '?'."""
    call = s.get("callsign") or (s.get("rds_ps") or "?")
    if s.get("distant"):
        return f"{call}?"
    return f"\u2713 {call}" if s.get("confirmed") and s.get("callsign") else call


def settings_summary(values: dict | None) -> str:
    if not values:
        return "no saved settings"
    gain = "Auto gain" if values.get("gain_auto") else f"gain {values.get('gain_db', 0):.1f} dB"
    if "demod" not in values:
        return f"BW {values.get('bandwidth_hz', 0) / 1000:g} kHz, {gain}"
    parts = [values.get("demod", ""), f"BW {values.get('bandwidth_khz', 0):g} kHz",
             f"AGC {values.get('agc')}", f"DNR {values.get('dnr', 'Off')}", gain]
    cuts = [f"{name} {values[key]:.0f} Hz" for key, name in (("low_cut", "low-cut"), ("high_cut", "high-cut"))
            if values.get(key)]
    eq = [values.get(k, 0) for k in ("bass", "mid", "treble")]
    if any(eq):
        cuts.append("EQ " + "/".join(f"{v:+d}" for v in eq))
    if values.get("antifade"):
        cuts.append("Anti-Fade")
    return ", ".join(parts + cuts)


class MapDxMixin:
    # ------------------------------------------------------------ setup
    def _init_dx(self) -> None:
        self.hunt: dict | None = None          # {"freq": MHz, "mode": "am"/"fm"}
        self.hunt_rows: list[dict] = []
        self.history_rows: list[dict] = []
        self.compare_record: dict | None = None
        self._wide: tuple = (None, [])         # (cache key, stations)
        self._wide_requested: set = set()
        self._fit_token = 0
        self._sort_before_hunt = None

    def _build_compare_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel("Compare to:"))
        self.compare_combo = QComboBox()
        self.compare_combo.setObjectName("mapCompareCombo")
        self.compare_combo.setMinimumContentsLength(12)
        self.compare_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.compare_combo.addItem("Previous scan", cmp.PREVIOUS)
        self.compare_combo.addItem("None", "")
        self.compare_combo.activated.connect(lambda _i: self._compare_changed())
        row.addWidget(self.compare_combo, 1)
        return row

    def _build_hunt_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.hunt_button = QPushButton("Hunt Mode")
        self.hunt_button.setObjectName("mapHuntButton")
        self.hunt_button.setToolTip("Show every FCC station on the selected frequency")
        self.confirm_button = QPushButton("Confirm Match")
        self.confirm_button.setObjectName("mapConfirmButton")
        self.rule_button = QPushButton("Rule Out")
        self.rule_button.setObjectName("mapRuleButton")
        self.hunt_button.clicked.connect(self._hunt_clicked)
        self.confirm_button.clicked.connect(self.confirm_selected)
        self.rule_button.clicked.connect(self.rule_out_selected)
        for b in (self.hunt_button, self.confirm_button, self.rule_button):
            row.addWidget(b)
        self.confirm_button.setVisible(False)
        self.rule_button.setVisible(False)
        return row

    def _setup_table_menu(self) -> None:
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)

    def _table_menu(self, pos) -> None:
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        self.select_station(self._row_id(row))
        s = self._station(self.selected_id)
        if not s:
            return
        menu = QMenu(self)
        if self.hunt:
            menu.addAction("Confirm Match", self.confirm_selected)
            menu.addAction(self.rule_button.text(), self.rule_out_selected)
            menu.addAction("Exit Hunt Mode", self.exit_hunt)
        else:
            f = float(s["freq_mhz"])
            menu.addAction("Hunt this frequency", lambda: self.start_hunt(f))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------ views
    def view_mode(self) -> str:
        if getattr(self, "hunt", None):
            return "hunt"
        combo = getattr(self, "filter_combo", None)
        return "history" if combo is not None and combo.currentText() == HISTORY_VIEW else "scan"

    def view_stations(self) -> list[dict]:
        return {"hunt": self.hunt_rows, "history": self.history_rows}.get(self.view_mode(), self.stations)

    def _refresh_views(self) -> None:
        """Rebuild the hunt / history rows after data changes."""
        if self.hunt:
            self.hunt_rows = self._make_hunt_rows()
        if self.filter_combo.currentText() == HISTORY_VIEW:
            self.history_rows = self._make_history_rows()

    def _show_views(self) -> None:
        self._refresh_views()
        self.populate_table()
        self.select_station(self.selected_id if self._station(self.selected_id) else None)
        self.push_to_map()

    # ------------------------------------------------------------ wide FCC AM list
    def wide_am(self) -> list[dict]:
        """Continent-wide FCC AM list: from map_cache/, else downloaded once in the background."""
        if self.qth is None:
            return []
        lat, lon = self.qth["lat"], self.qth["lon"]
        key = (round(lat, 1), round(lon, 1))
        if self._wide[0] == key:
            return self._wide[1]
        cached = sdb.load_cached_am_near(lat, lon, dx.DX_RADIUS_KM)
        if cached is not None:
            self._wide = (key, list(cached.get("stations") or []))
            return self._wide[1]
        if (self.network_enabled and key not in self._wide_requested
                and not os.environ.get("RADIO_BROWSER_NO_DX_FETCH")):
            self._wide_requested.add(key)
            self.set_status("Downloading the nationwide FCC AM list (once)...")
            self._start_job(lambda: sdb.fetch_fcc_am(lat, lon, dx.DX_RADIUS_KM, timeout=90.0),
                            self._wide_loaded, self._wide_failed)
        return []

    def _wide_loaded(self, data: dict) -> None:
        if self.qth is None:
            return
        self._wide = ((round(self.qth["lat"], 1), round(self.qth["lon"], 1)), list(data.get("stations") or []))
        self.set_status(f"Nationwide FCC AM list ready ({len(self._wide[1])} stations)")
        self.rebuild()

    def _wide_failed(self, msg: str) -> None:
        self.set_status(f"Long-distance lookup unavailable: {msg} (Refresh FCC retries)")

    def refresh_wide(self) -> None:
        """Refresh FCC also renews the nationwide AM list if it is in use."""
        if self.qth is None or not self.network_enabled or os.environ.get("RADIO_BROWSER_NO_DX_FETCH"):
            return
        lat, lon = self.qth["lat"], self.qth["lon"]
        key = (round(lat, 1), round(lon, 1))
        if sdb.load_cached_am_near(lat, lon, dx.DX_RADIUS_KM) is None and key not in self._wide_requested:
            return
        self._start_job(lambda: sdb.fetch_fcc_am(lat, lon, dx.DX_RADIUS_KM, refresh=True, timeout=90.0),
                        self._wide_loaded, self._wide_failed)

    def apply_dx(self, stations: list[dict]) -> None:
        hist = hist_mod.load_history()
        dx.apply_dx(stations, self.wide_am() or self._am_stations(), self.qth, hist, self.loop_overlay)

    # ------------------------------------------------------------ Station Hunt Mode
    def _hunt_clicked(self) -> None:
        if self.hunt:
            self.exit_hunt()
            return
        s = self._station(self.selected_id)
        if s:
            self.start_hunt(float(s["freq_mhz"]))
            return
        khz, ok = QInputDialog.getInt(self, "Station Hunt Mode", "AM frequency (kHz):", 1160, 530, 1700, 10)
        if ok:
            self.start_hunt(khz / 1000.0)

    def start_hunt(self, freq_mhz: float, mode: str | None = None) -> bool:
        if self.qth is None:
            self.set_status("Set your location first: Hunt Mode measures from your home pin.")
            return False
        mode = mode or ("am" if float(freq_mhz) < 30.0 else "fm")
        freq = round(float(freq_mhz), 3 if mode == "am" else 1)
        if self.filter_combo.currentText() == HISTORY_VIEW:
            self.filter_combo.setCurrentText("Heard in Scan")
        if not self.hunt:
            self._sort_before_hunt = (self._sort_col, self._sort_order)
        self.hunt = {"freq": freq, "mode": mode}
        self._set_sort(2, Qt.SortOrder.AscendingOrder)      # likelihood order
        self.selected_id = None
        self._fit_token += 1
        self._update_hunt_ui()
        self._show_views()
        n = len(self.hunt_rows)
        what = f"{freq * 1000:.0f} kHz" if mode == "am" else f"{freq:.1f} MHz"
        self.set_status(f"Hunting {what}: {n} FCC station{'s' if n != 1 else ''}"
                        + ("" if n else " (the list may still be downloading)"))
        return True

    def exit_hunt(self) -> None:
        if not self.hunt:
            return
        self.hunt, self.hunt_rows, self.selected_id = None, [], None
        if self._sort_before_hunt:
            self._set_sort(*self._sort_before_hunt)
        self._fit_token += 1
        self._update_hunt_ui()
        self.set_status("Back to the scan map")
        self.rebuild()
        self.select_station(None)

    def _set_sort(self, col, order) -> None:
        self._sort_col, self._sort_order = col, order
        self._filling = True
        self.table.horizontalHeader().setSortIndicator(col, order)
        self._filling = False

    def _update_hunt_ui(self) -> None:
        on = self.hunt is not None
        self.hunt_button.setText("Exit Hunt Mode" if on else "Hunt Mode")
        self.confirm_button.setVisible(on)
        self.rule_button.setVisible(on)
        self.filter_combo.setEnabled(not on)

    def _make_hunt_rows(self) -> list[dict]:
        freq, mode = self.hunt["freq"], self.hunt["mode"]
        fcc = (self.wide_am() or self._am_stations()) if mode == "am" else self.fcc
        rows = dx.candidates(fcc, self.qth, freq, mode, self.loop_overlay)
        hist = hist_mod.load_history()
        conf = (hist_mod.confirmed(hist, mode, freq) or {}).get("callsign")
        out = hist_mod.ruled_out(hist, mode, freq)
        snr = next((s.get("snr_db") for s in self.stations
                    if s.get("heard") and abs(float(s["freq_mhz"]) - freq) < 0.0005), None)
        for rank, row in enumerate(rows):
            call = row["callsign"]
            row["rank"] = rank
            row["snr_db"] = snr
            row["confirmed"] = call == conf
            row["ruled_out"] = call in out
            row["status"] = "Confirmed" if row["confirmed"] else ("Ruled out" if row["ruled_out"] else "Candidate")
        return rows

    def confirm_selected(self) -> None:
        s = self._station(self.selected_id)
        if not s or not self.hunt:
            return
        hist_mod.confirm_station(self.hunt["mode"], s, s.get("snr_db"), self.qth)
        self.history = hist_mod.load_history()
        khz = f"{s['freq_mhz'] * 1000:.0f} kHz" if self.hunt["mode"] == "am" else f"{s['freq_mhz']:.1f} MHz"
        call = s["callsign"]
        self.exit_hunt()
        self.set_status(f"Confirmed {call} on {khz} (saved to Station History)")

    def rule_out_selected(self) -> None:
        s = self._station(self.selected_id)
        if not s or not self.hunt:
            return
        out = not s.get("ruled_out")
        hist_mod.set_ruled_out(self.hunt["mode"], self.hunt["freq"], s["callsign"], out)
        self.history = hist_mod.load_history()
        self._show_views()
        self.set_status(f"{s['callsign']} {'ruled out' if out else 'restored'}")

    def _selection_changed(self, s: dict | None) -> None:
        if self.hunt:
            self.confirm_button.setEnabled(s is not None)
            self.rule_button.setEnabled(s is not None)
            self.rule_button.setText("Restore" if s and s.get("ruled_out") else "Rule Out")

    # ------------------------------------------------------------ Station History
    def _make_history_rows(self) -> list[dict]:
        hist = hist_mod.load_history()
        entries = hist_mod.history_entries(hist)
        if not entries:
            return []
        am_list = None
        rows = []
        for e in entries:
            lat, lon, city, state = e.get("lat"), e.get("lon"), e.get("city", ""), e.get("state", "")
            call = e.get("callsign", "")
            if lat is None and call:
                if e["mode"] == "am" and am_list is None:
                    am_list = self.wide_am() or self._am_stations()
                for s in (am_list if e["mode"] == "am" else self.fcc) or []:
                    if s.get("callsign") == call and abs(float(s["freq_mhz"]) - e["freq_mhz"]) < 0.0005:
                        lat, lon, city, state = s["lat"], s["lon"], s.get("city", ""), s.get("state", "")
                        break
            row = {"id": f"h|{e['mode']}|{e['freq_mhz']}|{call}", "callsign": call,
                   "freq_mhz": e["freq_mhz"], "band": e["mode"], "city": city, "state": state,
                   "lat": lat, "lon": lon, "snr_db": e.get("best_snr_db"), "confirmed": e["confirmed"],
                   "status": "Confirmed" if e["confirmed"] else "Heard previously", "heard": False,
                   "ever_heard": True, "history": e, "settings": e.get("settings"),
                   "distance_km": None, "distance_mi": None, "bearing_deg": None, "bearing_compass": ""}
            if lat is not None and self.qth is not None:
                d = sdb.haversine_km(self.qth["lat"], self.qth["lon"], lat, lon)
                b = sdb.bearing_deg(self.qth["lat"], self.qth["lon"], lat, lon)
                row.update(distance_km=round(d, 1), distance_mi=round(d / sdb.KM_PER_MI, 1),
                           bearing_deg=round(b, 1), bearing_compass=sdb.compass(b))
            rows.append(row)
        return rows

    def describe_extra(self, s: dict) -> list[str]:
        lines = []
        if s.get("distant"):
            lines.append("<b>Distant candidate</b>, not confirmed. Use Hunt Mode to check it.")
        if s.get("confirmed"):
            lines.append("<b>Confirmed match</b>")
        if self.view_mode() == "history":
            lines.append(f"Saved settings: {settings_summary(s.get('settings'))}")
        if self.view_mode() == "hunt" and s.get("night_power_kw") is None and s.get("band") == "am":
            lines.append("No night power listed (likely a daytime-only station).")
        if s.get("heard") and not s.get("callsign") and self.view_mode() == "scan":
            lines.append("Click Hunt Mode to see the candidates on this frequency.")
        return lines

    # ------------------------------------------------------------ Delta dB
    def _fill_compare(self, scans: list[dict]) -> None:
        keep = self.compare_combo.currentData()
        self.compare_combo.blockSignals(True)
        while self.compare_combo.count() > 2:
            self.compare_combo.removeItem(2)
        for s in scans:
            rec = s["record"]
            ts = rec.get("timestamp_iso", "")[:19].replace("T", " ")
            self.compare_combo.addItem(f"{ts}  {len(rec.get('stations', []))} stations", str(s["path"]))
        i = self.compare_combo.findData(keep)
        self.compare_combo.setCurrentIndex(max(0, i))
        self.compare_combo.blockSignals(False)

    def _resolve_compare(self) -> None:
        data = self.compare_combo.currentData()
        self.compare_record = None
        if not data or self.scan_record is None:
            return
        try:
            if data == cmp.PREVIOUS:
                self.compare_record = cmp.previous_scan(self.scan_record, self.scan_path, scanner.list_scans())
            elif str(data) != str(self.scan_path):
                self.compare_record = scanner.load_scan(data)
        except Exception:
            self.compare_record = None

    def _compare_changed(self) -> None:
        self._resolve_compare()
        self.populate_table()

    def delta_item(self, s: dict):
        value = cmp.NONE
        if self.view_mode() == "scan" and s.get("heard"):
            value = cmp.delta(self.scan_record, self.compare_record, s["freq_mhz"], s.get("snr_db"))
        return cmp.delta_text(value), cmp.sort_value(value, s.get("snr_db"))
