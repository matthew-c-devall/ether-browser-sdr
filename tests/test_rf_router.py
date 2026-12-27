"""Unit tests for rf_router (no GUI required)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rf_router import RfTarget, format_rf_address, parse_address  # noqa: E402


class RfAddressTests(unittest.TestCase):
    def test_fm(self):
        t = parse_address("rf.fm.97.9")
        self.assertIsInstance(t, RfTarget)
        self.assertEqual(t.mode, "fm")
        self.assertAlmostEqual(t.frequency, 97.9)
        self.assertEqual(t.unit, "MHz")
        self.assertEqual(t.freq_hz, 97_900_000)
        self.assertEqual(t.params, {})
        self.assertEqual(t.label, "Commercial FM")

    def test_am_defaults_to_khz(self):
        t = parse_address("rf.am.1090")
        self.assertEqual(t.mode, "am")
        self.assertEqual(t.unit, "kHz")
        self.assertEqual(t.freq_hz, 1_090_000)

    def test_repeater_with_query_params(self):
        t = parse_address("rf.rpt.146.880?offset=-0.6&tone=103.5")
        self.assertEqual(t.mode, "rpt")
        self.assertEqual(t.freq_hz, 146_880_000)
        self.assertEqual(t.params, {"offset": "-0.6", "tone": "103.5"})

    def test_case_insensitive(self):
        t = parse_address("RF.FM.102.3")
        self.assertEqual(t.mode, "fm")
        self.assertEqual(t.freq_hz, 102_300_000)
        self.assertEqual(format_rf_address(t), "rf.fm.102.3")

    def test_whitespace_stripped(self):
        t = parse_address("   rf.fm.98.9  ")
        self.assertEqual(t.raw, "rf.fm.98.9")
        self.assertEqual(t.freq_hz, 98_900_000)

    def test_other_modes(self):
        cases = {
            "rf.wx.162.550": 162_550_000,
            "rf.aprs.144.390": 144_390_000,
            "rf.nbfm.146.520": 146_520_000,
            "rf.cw.7.040": 7_040_000,
            "rf.ssb.14.250": 14_250_000,
            "rf.sstv.14.230": 14_230_000,
            "rf.adsb.1090": 1_090_000_000,
            "rf.ais.162.025": 162_025_000,
            "rf.sat.145.800": 145_800_000,
        }
        for address, hz in cases.items():
            with self.subTest(address=address):
                t = parse_address(address)
                self.assertIsInstance(t, RfTarget)
                self.assertEqual(t.freq_hz, hz)

    def test_alias(self):
        t = parse_address("rf.noaa.162.400")
        self.assertEqual(t.mode, "wx")

    def test_explicit_unit(self):
        t = parse_address("rf.am.1.090MHz")
        self.assertEqual(t.freq_hz, 1_090_000)
        self.assertEqual(t.unit, "kHz")  # v3.8.0: AM is displayed in kHz

    def test_unknown_mode_allowed(self):
        t = parse_address("rf.drm.9.5")
        self.assertEqual(t.mode, "drm")
        self.assertEqual(t.freq_hz, 9_500_000)

    def test_band_edges_allowed(self):
        for address in ("rf.fm.88.0", "rf.fm.108", "rf.am.530", "rf.am.1700"):
            with self.subTest(address=address):
                self.assertIsInstance(parse_address(address), RfTarget)


class RfErrorTests(unittest.TestCase):
    def assertBad(self, address):
        with self.assertRaises(ValueError, msg=address):
            parse_address(address)

    def test_fm_out_of_band(self):
        self.assertBad("rf.fm.120.0")
        self.assertBad("rf.fm.80")

    def test_am_out_of_band(self):
        self.assertBad("rf.am.2000")
        self.assertBad("rf.am.100")

    def test_wx_out_of_band(self):
        self.assertBad("rf.wx.160.0")

    def test_missing_frequency(self):
        self.assertBad("rf.fm")
        self.assertBad("rf.fm.")

    def test_missing_mode(self):
        self.assertBad("rf.")
        self.assertBad("rf.97.9")

    def test_non_numeric_frequency(self):
        self.assertBad("rf.fm.abc")
        self.assertBad("rf.fm.97.9.9")

    def test_unknown_unit(self):
        self.assertBad("rf.fm.97.9ghz")

    def test_error_message_is_helpful(self):
        with self.assertRaises(ValueError) as ctx:
            parse_address("rf.fm.120")
        self.assertIn("outside", str(ctx.exception))


class WebAddressTests(unittest.TestCase):
    def test_https_passthrough(self):
        self.assertEqual(parse_address("https://example.com"), "https://example.com")

    def test_http_passthrough(self):
        self.assertEqual(parse_address("http://example.com/a"), "http://example.com/a")

    def test_bare_domain(self):
        self.assertEqual(parse_address("example.com"), "https://example.com")

    def test_bare_domain_with_path(self):
        self.assertEqual(parse_address("example.com/radio"), "https://example.com/radio")

    def test_search_terms_with_spaces(self):
        url = parse_address("ham radio antennas")
        self.assertTrue(url.startswith("https://duckduckgo.com/?q="))
        self.assertIn("ham+radio+antennas", url)

    def test_single_word_search(self):
        url = parse_address("python")
        self.assertTrue(url.startswith("https://duckduckgo.com/?q="))
        self.assertIn("python", url)

    def test_localhost(self):
        self.assertEqual(parse_address("localhost:8000"), "http://localhost:8000")

    def test_empty(self):
        with self.assertRaises(ValueError):
            parse_address("   ")


class FormatTests(unittest.TestCase):
    def test_format_fm(self):
        self.assertEqual(format_rf_address(parse_address("rf.fm.97.90")), "rf.fm.97.9")

    def test_format_am(self):
        self.assertEqual(format_rf_address(parse_address("RF.AM.1090")), "rf.am.1090")

    def test_format_with_params(self):
        t = parse_address("rf.rpt.146.880?offset=-0.6&tone=103.5")
        self.assertEqual(
            format_rf_address(t), "rf.rpt.146.88?offset=-0.6&tone=103.5"
        )


if __name__ == "__main__":
    unittest.main()
