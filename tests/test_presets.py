"""Tests for the JSON preset store and FM helper functions (no Qt needed)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.fm_utils import (  # noqa: E402
    clamp_fm_mhz,
    fmt_mhz,
    s_meter_text,
    snap_fm_mhz,
    step_fm_mhz,
)
from modules.presets import DEFAULT_PRESETS, PresetStore, default_presets_path  # noqa: E402


class FmUtilsTests(unittest.TestCase):
    def test_step_normal(self):
        self.assertAlmostEqual(step_fm_mhz(97.9, 0.2), 98.1)
        self.assertAlmostEqual(step_fm_mhz(97.9, -0.2), 97.7)

    def test_step_clamps_at_edges(self):
        self.assertEqual(step_fm_mhz(107.9, 0.2), 107.9)
        self.assertEqual(step_fm_mhz(107.8, 0.2), 107.9)
        self.assertEqual(step_fm_mhz(88.1, -0.2), 88.1)
        self.assertEqual(step_fm_mhz(88.2, -0.2), 88.1)

    def test_step_never_moves_backwards(self):
        # Typed edge values outside the channel grid stay put.
        self.assertEqual(step_fm_mhz(88.0, -0.2), 88.0)
        self.assertEqual(step_fm_mhz(108.0, 0.2), 108.0)

    def test_snap_and_clamp(self):
        self.assertEqual(snap_fm_mhz(97.44), 97.4)
        self.assertEqual(snap_fm_mhz(97.46), 97.5)
        self.assertEqual(snap_fm_mhz(50.0), 88.1)
        self.assertEqual(snap_fm_mhz(120.0), 107.9)
        self.assertEqual(clamp_fm_mhz(99.0), 99.0)

    def test_format(self):
        self.assertEqual(fmt_mhz(97.9), "97.9")
        self.assertEqual(fmt_mhz(102.3), "102.3")
        self.assertEqual(fmt_mhz(88.0), "88")
        self.assertEqual(fmt_mhz(97.95), "97.95")

    def test_s_meter(self):
        self.assertEqual(s_meter_text(0), "S0")
        self.assertEqual(s_meter_text(20), "S3")
        self.assertEqual(s_meter_text(54), "S9")
        self.assertEqual(s_meter_text(75), "S9+20")


class PresetStoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "sub" / "presets.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_seeded_defaults_without_writing(self):
        store = PresetStore(self.path)
        got = [(p.freq_mhz, p.label) for p in store.presets()]
        self.assertEqual(got, [(97.9, "979 XFM"), (98.9, "98.9 The Game"),
                               (102.3, "KJ Country")])
        self.assertEqual(len(DEFAULT_PRESETS), 3)
        self.assertFalse(self.path.exists())

    def test_add_persists_and_reloads(self):
        store = PresetStore(self.path)
        store.add(95.7, "Rock 95")
        self.assertTrue(self.path.exists())
        again = PresetStore(self.path)
        self.assertEqual(again.get(95.7).label, "Rock 95")
        self.assertEqual(len(again), 4)
        self.assertEqual([p.freq_mhz for p in again.presets()],
                         [95.7, 97.9, 98.9, 102.3])

    def test_default_label(self):
        store = PresetStore(self.path)
        self.assertEqual(store.add(100.5, "   ").label, "FM 100.5")

    def test_relabel_same_frequency(self):
        store = PresetStore(self.path)
        store.add(97.9, "New Name")
        self.assertEqual(len(store), 3)
        self.assertEqual(PresetStore(self.path).get(97.9).label, "New Name")

    def test_remove_persists(self):
        store = PresetStore(self.path)
        self.assertTrue(store.remove(98.9))
        self.assertFalse(store.remove(98.9))
        self.assertIsNone(PresetStore(self.path).get(98.9))
        self.assertEqual(len(PresetStore(self.path)), 2)

    def test_file_format(self):
        store = PresetStore(self.path)
        store.add(95.7, "Rock 95")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], 1)
        self.assertIn({"freq": 95.7, "label": "Rock 95"}, data["presets"])

    def test_corrupt_file_falls_back_to_defaults(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json", encoding="utf-8")
        store = PresetStore(self.path)
        self.assertEqual(len(store), 3)

    def test_env_override(self):
        old = os.environ.get("RADIO_BROWSER_PRESETS")
        os.environ["RADIO_BROWSER_PRESETS"] = str(self.path)
        try:
            self.assertEqual(default_presets_path(), self.path)
        finally:
            if old is None:
                del os.environ["RADIO_BROWSER_PRESETS"]
            else:
                os.environ["RADIO_BROWSER_PRESETS"] = old


if __name__ == "__main__":
    unittest.main()
