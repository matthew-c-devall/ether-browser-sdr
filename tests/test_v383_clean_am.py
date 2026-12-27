"""v3.8.3: carrier-referenced AGC, SAM-USB/LSB, audio DNR, AM startup settings, exact
address location, bearings, AM kHz labels and the loop antenna overlay."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from modules import location as loc
from modules import station_history as hist
from modules.am_dsp import (AGC_SPEEDS, AM_PRESETS, DEMOD_MODES, DNR_LEVELS, AmDemodulator, HighPass,
                            SpectralDenoiser, match_preset, soft_limit)
from rf_router import parse_address

FS = 48_000


def tone(f, n, phase=0.0):
    return np.cos(2 * np.pi * f * np.arange(n) / FS + phase)


def amp(x, f):
    """Amplitude of the f Hz component."""
    w = np.hanning(len(x))
    return float(2 * np.abs(np.sum(x * w * np.exp(-2j * np.pi * f * np.arange(len(x)) / FS))) / w.sum())


def run(d, x, block=4096):
    return np.concatenate([d.process(x[i:i + block]) for i in range(0, len(x), block)])


def demod(mode="AM", agc="Medium", bw=10):
    d = AmDemodulator(FS)
    d.set_mode(mode)
    d.set_agc(agc)
    d.set_bandwidth(bw)
    return d


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


class CarrierAgcTests(unittest.TestCase):
    def test_modulation_depth_preserved_at_any_carrier_level(self):
        n = FS
        for carrier in (0.002, 0.05, 0.8):
            for speed in AGC_SPEEDS:
                for depth in (0.3, 0.9):
                    x = carrier * (1 + depth * tone(700, n)) + 0j
                    out = run(demod(agc=speed), x)[n // 2:]
                    self.assertAlmostEqual(amp(out, 700), 0.5 * depth, delta=0.035,
                                           msg=f"{carrier} {speed} {depth}")

    def test_no_noise_pumping_between_words(self):
        rng = np.random.default_rng(1)
        n = FS
        noise = 0.002 * (rng.standard_normal(3 * n) + 1j * rng.standard_normal(3 * n))
        mod = np.concatenate((0.8 * tone(800, n), np.zeros(2 * n)))
        for speed in AGC_SPEEDS:
            out = run(demod(agc=speed), 0.2 * (1 + mod) + noise)
            early = rms(out[n + 2400: n + 7200])      # right after the "word"
            late = rms(out[-4800:])                   # long pause
            self.assertLess(early / late, 1.3, speed)
            self.assertGreater(early / late, 0.75, speed)
            self.assertLess(late, rms(out[n // 2:n]) / 10, speed)

    def test_overmodulation_and_crashes_never_clip(self):
        n = FS
        x = 0.1 * np.abs(1 + 1.6 * tone(500, n)) + 0j
        x[::5000] += 3.0
        for mode in DEMOD_MODES:
            out = run(demod(mode), x)
            self.assertLess(np.max(np.abs(out)), 1.0, mode)

    def test_soft_limit_transparent_below_knee(self):
        x = np.linspace(-0.79, 0.79, 101)
        np.testing.assert_array_equal(soft_limit(x), x)
        self.assertLess(np.max(np.abs(soft_limit(x * 20))), 1.0)

    def test_retune_reacquires_carrier(self):
        d = demod(agc="Slow")
        d.process(np.full(FS, 0.5, complex))
        d.process(np.full(FS // 4, 0.005, complex))       # 40 dB weaker station
        self.assertAlmostEqual(d.agc.carrier, 0.005, delta=0.002)     # Slow release alone: ~0.4

    def test_high_pass_80hz(self):
        for f, lo, hi in ((0, 0.0, 0.001), (20, 0.0, 0.08), (80, 0.68, 0.73), (300, 0.98, 1.01)):
            x = tone(f, FS) if f else np.ones(FS)
            y = HighPass(FS).process(x)[FS // 2:]
            a = amp(y, f) if f else float(np.abs(y).max())
            self.assertTrue(lo <= a <= hi, (f, a))


class SyncSidebandTests(unittest.TestCase):
    def signal(self, up_hz=900, low_hz=1700):
        n = 2 * FS
        t = np.arange(n) / FS
        # carrier + one tone only above and a different one only below (the interferer)
        return (0.3 + 0.06 * np.exp(2j * np.pi * up_hz * t) + 0.06 * np.exp(-2j * np.pi * low_hz * t))

    def levels(self, mode):
        out = run(demod(mode), self.signal(), 3001)[FS:]
        return amp(out, 900), amp(out, 1700)

    def test_usb_rejects_lower(self):
        up, low = self.levels("SAM-USB")
        self.assertGreater(up, 0.15)
        self.assertLess(low, up / 25)         # better than 28 dB

    def test_lsb_rejects_upper(self):
        up, low = self.levels("SAM-LSB")
        self.assertGreater(low, 0.15)
        self.assertLess(up, low / 25)

    def test_dsb_station_level_matches_am(self):
        x = 0.3 * (1 + 0.5 * tone(1000, 2 * FS)) + 0j
        levels = [amp(run(demod(m), x)[FS:], 1000) for m in ("AM", "SAM", "SAM-USB", "SAM-LSB")]
        for v in levels:
            self.assertAlmostEqual(v, 0.25, delta=0.02)

    def test_sideband_rejection_with_carrier_offset(self):
        x = self.signal() * np.exp(2j * np.pi * 25 * np.arange(2 * FS) / FS)
        out = run(demod("SAM-USB"), x)[FS:]
        self.assertGreater(amp(out, 900), 0.15)
        self.assertLess(amp(out, 1700), amp(out, 900) / 30)

    def test_switching_modes_mid_stream(self):
        d = demod()
        x = 0.3 * (1 + 0.5 * tone(1000, 4096)) + 0j
        for mode in DEMOD_MODES * 2:
            d.set_mode(mode)
            self.assertEqual(len(d.process(x)), len(x), mode)


class DnrTests(unittest.TestCase):
    def speechlike(self):
        rng = np.random.default_rng(3)
        n = 4 * FS
        gate = ((np.arange(n) // (FS // 4)) % 2).astype(float)      # 250 ms words / gaps
        clean = gate * (0.2 * tone(500, n) + 0.1 * tone(1300, n))
        return clean, clean + 0.02 * rng.standard_normal(n), gate

    def process(self, x, level, blocks):
        d = SpectralDenoiser()
        d.set_level(level)
        out, pos, k = [], 0, 0
        while pos < len(x):
            size = blocks[k % len(blocks)]
            y = d.process(x[pos:pos + size])
            self.assertEqual(len(y), len(x[pos:pos + size]))
            out.append(y)
            pos += size
            k += 1
        return np.concatenate(out)

    def test_off_is_bit_exact(self):
        _c, x, _g = self.speechlike()
        np.testing.assert_array_equal(self.process(x, "Off", (4096,)), x)

    def test_block_size_does_not_matter(self):
        _c, x, _g = self.speechlike()
        a = self.process(x, "Medium", (len(x),))
        b = self.process(x, "Medium", (1, 7, 300, 4096, 1023, 5000))
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_levels_reduce_noise_and_keep_voice(self):
        clean, x, gate = self.speechlike()
        gap = (gate == 0)
        gap &= np.roll(gap, 2000) & np.roll(gap, -2000)
        word = (gate == 1) & np.roll(gate == 1, 2000) & np.roll(gate == 1, -2000)
        gap[:2 * FS] = word[:2 * FS] = False
        floors = []
        for level in DNR_LEVELS:
            y = self.process(x, level, (6553,))
            if level != "Off":
                y = y[SpectralDenoiser.N:]                     # fixed 21 ms delay
                y = np.concatenate((y, np.zeros(SpectralDenoiser.N)))
            y, g, w = y[:-SpectralDenoiser.N], gap[:-SpectralDenoiser.N], word[:-SpectralDenoiser.N]
            floors.append(rms(y[g]))
            self.assertAlmostEqual(rms(y[w]) / rms(clean[:len(y)][w]), 1.0, delta=0.08, msg=level)
        db = 20 * np.log10(np.array(floors) / floors[0])
        self.assertLess(db[1], -5.0)
        self.assertLess(db[2], db[1] - 3.0)
        self.assertLess(db[3], db[2] - 3.0)

    def test_level_changes_are_safe(self):
        d = demod()
        x = 0.3 * (1 + 0.5 * tone(1000, 4096)) + 0j
        for level in ("Low", "Off", "High", "Medium", "Off", "Low"):
            d.set_dnr(level)
            y = d.process(x)
            self.assertEqual(len(y), len(x))
            self.assertTrue(np.all(np.isfinite(y)))

    def test_presets_carry_dnr(self):
        self.assertEqual({n: p["dnr"] for n, p in AM_PRESETS.items()},
                         {"AM Talk / News": "Medium", "AM Music / Local": "Off", "AM Night DX": "High",
                          "Local Hi-Fi": "Off", "AM DX Voice": "High"})          # v3.8.6 presets
        s = dict(AM_PRESETS["AM Talk / News"])
        self.assertEqual(match_preset(s), "AM Talk / News")
        s["dnr"] = "Low"
        self.assertEqual(match_preset(s), "Custom")


class _Env(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.loc_file = base / "map_location.json"
        self.env = mock.patch.dict(os.environ, {
            "RADIO_BROWSER_PRESETS": str(base / "presets.json"),
            "RADIO_BROWSER_SCANS": str(base / "scans"),
            "RADIO_BROWSER_HISTORY": str(base / "history"),
            "RADIO_BROWSER_MAP_CACHE": str(base / "cache"),
            "RADIO_BROWSER_LOCATION": str(self.loc_file),
            "RADIO_BROWSER_RECORDINGS": str(base / "rec"),
            "RADIO_BROWSER_SOURCE": "sim",
        })
        self.env.start()
        self.widgets = []

    def tearDown(self):
        for w in self.widgets:
            try:
                (w.stop if hasattr(w, "stop") else w.shutdown)()
                w.deleteLater()
            except Exception:
                pass
        self.app.processEvents()
        self.env.stop()
        self.tmp.cleanup()


class AmStartupTests(_Env):
    def test_live_settings_applied_when_dongle_opens_slowly(self):
        from modules.am_tab import AmRadioTab
        from modules.rtlsdr_source import RtlSdrLibrary
        from tests.fakes import FakeCDLL

        def slow():
            time.sleep(0.7)                    # longer than the old 300 ms timer
            return RtlSdrLibrary(FakeCDLL())

        os.environ["RADIO_BROWSER_SOURCE"] = ""
        with mock.patch.object(AmRadioTab, "default_live_library_factory", staticmethod(slow)), \
                mock.patch.object(AmRadioTab, "detect", lambda self: (True, "fake")):
            tab = AmRadioTab(parse_address("rf.am.1090"))
            self.widgets.append(tab)
            tab._user_change(demod="SAM-LSB")          # changed while still opening
            end = time.time() + 8
            while time.time() < end and "Listening" not in tab.status_label.text():
                self.app.processEvents()
                time.sleep(0.02)
            self.assertIn("Listening", tab.status_label.text())
            s = tab._worker.pipeline.demod.settings()
        for key in ("demod", "bandwidth_khz", "agc", "nb", "notch", "eq", "dnr"):
            self.assertEqual(s[key], tab.settings[key], key)
        self.assertEqual(s["bandwidth_khz"], 5)
        self.assertEqual(s["dnr"], "Medium")

    def test_factory_builds_a_configured_pipeline_and_no_timer_race(self):
        from modules.am_tab import AmRadioTab
        tab = AmRadioTab(parse_address("rf.am.1090"), auto_start=False)
        self.widgets.append(tab)
        d = tab._pipeline_factory()().demod
        self.assertEqual((d.bandwidth_khz, d.eq, d.dnr.level), (5, "speech", "Medium"))
        import inspect
        self.assertNotIn("singleShot", inspect.getsource(AmRadioTab._start_worker))

    def test_sim_tab_and_controls(self):
        from modules.am_tab import AmAudioSettingsDialog, AmRadioTab
        tab = AmRadioTab(parse_address("rf.am.1090"))
        self.widgets.append(tab)
        self.assertEqual(tab._worker.pipeline.demod.dnr.level, "Medium")
        self.assertEqual([tab.demod_combo.itemText(i) for i in range(tab.demod_combo.count())],
                         list(DEMOD_MODES))
        tab.demod_combo.setCurrentText("SAM-USB")
        tab.dnr_combo.setCurrentText("Low")
        d = tab._worker.pipeline.demod
        self.assertEqual((d.mode, d.dnr.level), ("SAM-USB", "Low"))
        self.assertEqual(tab.current_audio_preset(), "Custom")
        self.assertEqual(tab._iq_info(1090)["dnr"], "Low")
        dlg = AmAudioSettingsDialog(tab)
        self.assertEqual(dlg.dnr.currentText(), "Low")
        dlg.dnr.setCurrentText("High")
        self.assertEqual(d.dnr.level, "High")


ADDRESS_REPLY = json.dumps([{
    "lat": "39.1234567", "lon": "-88.5432109", "addresstype": "house",
    "display_name": "123, West Example Avenue, Effingham, Effingham County, Illinois, 62401, United States",
    "address": {"house_number": "123", "road": "West Example Avenue", "city": "Effingham",
                "state": "Illinois", "ISO3166-2-lvl4": "US-IL"}}])
STREET_REPLY = json.dumps([{
    "lat": "39.12", "lon": "-88.54", "addresstype": "road",
    "display_name": "West Example Avenue, Effingham, Effingham County, Illinois, United States",
    "address": {"road": "West Example Avenue", "city": "Effingham"}}])


class LocationTests(_Env):
    def test_street_address(self):
        urls = []
        r = loc.geocode("123 W Example Ave, Effingham IL", getter=lambda u, t: urls.append(u) or ADDRESS_REPLY)
        self.assertEqual((r["lat"], r["lon"]), (39.1234567, -88.5432109))
        self.assertEqual(r["label"], "123 West Example Avenue, Effingham, IL")
        self.assertNotIn("approximate", r)
        self.assertIn("addressdetails=1", urls[0])
        self.assertIn("nominatim.openstreetmap.org", urls[0])

    def test_street_only_match_is_flagged(self):
        r = loc.geocode("999 W Example Ave, Effingham IL", getter=lambda u, t: STREET_REPLY)
        self.assertTrue(r["approximate"])

    def test_not_found_and_offline_are_graceful(self):
        with self.assertRaises(loc.GeocodeError):
            loc.geocode("1 Nowhere Rd", getter=lambda u, t: "[]")

        def down(u, t):
            raise OSError("no network")
        with self.assertRaises(loc.GeocodeError):
            loc.geocode("1 Nowhere Rd", getter=down)

    def test_latlon_needs_no_network(self):
        r = loc.geocode("39.1200, -88.5434", getter=lambda u, t: self.fail("network"))
        self.assertEqual((r["lat"], r["lon"]), (39.12, -88.5434))

    def test_bearing_text_and_loop_angles(self):
        from modules.station_db import bearing_deg, compass
        for dlat, dlon, want in ((1, 0, "000° N"), (-1, 0, "180° S"), (0, 1, "090° E"), (0, -1, "270° W")):
            b = bearing_deg(0, 0, dlat, dlon)
            self.assertEqual(loc.bearing_text(b, compass(b)), want)
        self.assertEqual(loc.bearing_text(359.7, "N"), "000° N")
        self.assertEqual(loc.bearing_text(None), "")
        self.assertEqual(loc.angle_off_loop(270, 90), 0)
        self.assertEqual(loc.angle_off_loop(0, 90), 90)
        self.assertEqual(loc.angle_off_loop(10, 170), 20)

    def test_loop_overlay_persists_and_is_backwards_compatible(self):
        self.assertEqual(loc.load_loop_overlay(), {"enabled": False, "angle": 90.0})
        self.assertTrue(loc.save_loop_overlay(True, 200))
        self.assertIsNone(loc.load_default_location())        # first run stays location-neutral
        loc.save_default_location(39.1, -88.5, "Home")
        self.assertEqual(loc.load_loop_overlay(), {"enabled": True, "angle": 20.0})
        loc.save_loop_overlay(False, 0)
        self.assertEqual(loc.load_default_location(), {"lat": 39.1, "lon": -88.5, "label": "Home"})
        self.loc_file.write_text(json.dumps({"lat": 1, "lon": 2, "label": "old", "loop_angle": "junk"}))
        self.assertEqual(loc.load_loop_overlay(), {"enabled": False, "angle": 90.0})


class HistoryAmTests(unittest.TestCase):
    def test_neighbouring_am_channels_stay_separate(self):
        h = {"stations": {}}
        for f in (1.31, 1.34, 1.35):
            hist.record_heard(h, freq_mhz=f, callsign="", when_iso="2026-12-25T10:00:00", snr_db=10)
        self.assertEqual(len(h["stations"]), 3)
        self.assertIsNone(hist.find_history(h, 1.33))

    def test_old_one_decimal_am_entry_still_found(self):
        h = {"stations": {"1.1|WCRA": {"callsign": "WCRA", "freq_mhz": 1.1}}}
        self.assertIsNotNone(hist.find_history(h, 1.09, "WCRA"))


def am_station(call, khz, lat, lon, home=(39.0, -88.5)):
    from modules.station_db import bearing_deg, compass
    b = bearing_deg(*home, lat, lon)
    return {"id": f"{call}@{khz}am", "callsign": call, "freq_mhz": round(khz / 1000, 3), "freq_khz": khz,
            "band": "am", "lat": lat, "lon": lon, "heard": True, "status": "Strong", "snr_db": 20.0,
            "distance_km": 20.0, "distance_mi": 12.4, "bearing_deg": round(b, 1),
            "bearing_compass": compass(b), "city": "X", "state": "IL"}


class MapViewTests(_Env):
    def view(self):
        from modules.map_view import MapView
        m = MapView()
        m.network_enabled = False
        m.web = None            # no Chromium page or tile downloads needed here
        self.widgets.append(m)
        return m

    def stations(self, m):
        m.qth = {"lat": 39.0, "lon": -88.5, "label": "Home"}
        fm = am_station("WFM", 1000, 39.0, -88.0)
        fm.update(id="WFM@97.9", band=None, freq_mhz=97.9)
        m.stations = [am_station("WCRA", 1090, 39.2, -88.5), am_station("WEFF", 1350, 38.8, -88.5),
                      am_station("WILL", 580, 39.0, -88.0), am_station("WJBC", 1340, 39.0, -89.0), fm]
        m.populate_table()

    def column(self, m, c):
        return {m.table.item(r, 1).text(): m.table.item(r, c).text() for r in range(m.table.rowCount())}

    def test_am_in_khz_everywhere_and_bearing_column(self):
        m = self.view()
        self.stations(m)
        self.assertEqual(self.column(m, 0), {"WCRA": "1090", "WEFF": "1350", "WILL": "580",
                                             "WJBC": "1340", "WFM": "97.9"})
        self.assertEqual(m.table.horizontalHeaderItem(5).text(), "Bearing")
        self.assertEqual(self.column(m, 5)["WCRA"], "000° N")
        self.assertEqual(self.column(m, 5)["WEFF"], "180° S")
        data = {s["callsign"]: s for s in m.map_data()["stations"]}
        self.assertEqual((data["WCRA"]["freq_label"], data["WCRA"]["freq_unit"]), ("1090", "1090 kHz"))
        self.assertEqual(data["WFM"]["freq_unit"], "97.9 MHz")
        self.assertEqual(data["WEFF"]["bearing_label"], "180° S")
        text = m.describe(m.stations[0])
        self.assertIn("1090 kHz", text)
        self.assertIn("Bearing: 000° N", text)
        html = (Path(__file__).resolve().parents[1] / "modules" / "map_page.html").read_text(encoding="utf-8")
        self.assertNotIn("freq_mhz.toFixed", html)

    def test_loop_controls_state_and_popup(self):
        m = self.view()
        self.stations(m)
        self.assertFalse(m.map_data()["loop"]["enabled"])
        m.loop_ew_button.click()
        self.assertEqual(m.map_data()["loop"], {"enabled": True, "angle": 90.0})
        self.assertIn("near the NULL", m.describe(m.stations[0]))        # due north of an E/W loop
        m.loop_ns_button.click()
        self.assertIn("near the peak", m.describe(m.stations[0]))
        m.loop_spin.setValue(45)
        self.assertEqual(loc.load_loop_overlay(), {"enabled": True, "angle": 45.0})
        m.loop_check.setChecked(False)
        again = self.view()
        self.assertEqual(again.loop_overlay, {"enabled": False, "angle": 45.0})
        self.assertEqual(again.loop_spin.value(), 45)

    def test_pick_on_map_saves_exact_point_and_restores_style(self):
        m = self.view()
        m.load_fcc = lambda *a, **k: None
        m.set_on_map_button.setChecked(True)
        self.assertEqual(m.tile_style, "satellite")
        self.assertTrue(m.map_data()["set_location_mode"])
        m._ask_save_default = lambda place: m.set_location(place, session_only=False)
        m.handle_map_message("setloc:39.12345,-88.54321")
        self.assertEqual(m.tile_style, "dark")
        self.assertEqual(loc.load_default_location(),
                         {"lat": 39.12345, "lon": -88.54321, "label": "39.12345, -88.54321"})

    def test_dialog_pick_button_starts_pick_mode(self):
        from modules import map_view
        m = self.view()

        def fake_exec(dlg):
            dlg.pick_on_map()
            return map_view.QDialog.DialogCode.Rejected
        with mock.patch.object(map_view.LocationDialog, "exec", fake_exec):
            m.prompt_location()
        self.assertTrue(m.set_location_mode)
        self.assertIsNone(m.qth)
        self.assertFalse(self.loc_file.exists())

    def test_loop_geometry_in_real_page(self):
        from modules.map_view import MapView
        import shutil, subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        m = self.view()
        self.stations(m)
        m.set_loop(90)
        m.qth = {"lat": 39.0, "lon": -88.5, "label": "Home"}
        script = MapView.map_html(m).split("<script>")[1].split("</script>")[0]
        stub = """
var log=[]; function ctxStub(){ return new Proxy({}, {get:function(t,k){ if(k in t) return t[k];
  return function(){ log.push([k, Array.prototype.slice.call(arguments)]); }; }, set:function(t,k,v){t[k]=v; return true;}}); }
function el(){ return {style:{}, getContext:ctxStub, addEventListener:function(){}}; }
var els={}; var document={getElementById:function(i){return els[i]||(els[i]=el());}, createElement:el};
var window={devicePixelRatio:1, innerWidth:800, innerHeight:600, addEventListener:function(){}};
var location={protocol:'file:', hostname:''}; function Image(){}
"""
        out = subprocess.run([node, "-e", stub + script + "\nconsole.log(JSON.stringify(stats));"],
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        stats = json.loads(out.stdout)
        self.assertEqual(stats["lastError"], "")
        self.assertEqual((stats["loop"]["angle"], stats["loop"]["nullAngle"]), (90, 0))
        self.assertEqual((stats["loop"]["x"], stats["loop"]["y"]), (400, 300))


if __name__ == "__main__":
    unittest.main()
