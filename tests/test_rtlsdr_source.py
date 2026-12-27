"""Tests for the ctypes librtlsdr wrapper with the DLL mocked or absent."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.rtlsdr_source import (  # noqa: E402
    ENV_DLL,
    RtlSdrError,
    RtlSdrLibrary,
    RtlSdrNotFound,
    candidate_paths,
    detect_rtlsdr,
    find_rtlsdr_library,
    iq_from_u8,
    nearest_gain,
)
from tests.fakes import R820T_GAINS, FakeCDLL  # noqa: E402


class FindLibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "project"
        (self.root / "drivers").mkdir(parents=True)
        self.pathdir = Path(self.tmp.name) / "onpath"
        self.pathdir.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def find(self, environ=None):
        return find_rtlsdr_library(self.root, str(self.pathdir), "win32", environ or {})

    def test_absent(self):
        self.assertIsNone(self.find())

    def test_search_order(self):
        (self.pathdir / "rtlsdr.dll").write_bytes(b"x")
        self.assertEqual(self.find(), self.pathdir / "rtlsdr.dll")
        (self.root / "drivers" / "rtlsdr.dll").write_bytes(b"x")
        self.assertEqual(self.find(), self.root / "drivers" / "rtlsdr.dll")
        (self.root / "rtlsdr.dll").write_bytes(b"x")
        self.assertEqual(self.find(), self.root / "rtlsdr.dll")
        custom = Path(self.tmp.name) / "custom.dll"
        custom.write_bytes(b"x")
        self.assertEqual(self.find({ENV_DLL: str(custom)}), custom)

    def test_candidates_cover_root_drivers_and_path(self):
        paths = candidate_paths(self.root, str(self.pathdir), "win32", {})
        self.assertEqual(paths[0], self.root / "rtlsdr.dll")
        self.assertIn(self.root / "drivers" / "rtlsdr.dll", paths)
        self.assertIn(self.pathdir / "rtlsdr.dll", paths)

    def test_linux_names(self):
        paths = candidate_paths(self.root, "", "linux", {})
        self.assertEqual(paths[0].name, "librtlsdr.so.0")


class LoadTests(unittest.TestCase):
    def test_not_found_message(self):
        with self.assertRaises(RtlSdrNotFound) as ctx:
            RtlSdrLibrary.load(finder=lambda: None)
        self.assertIn("drivers", str(ctx.exception))
        self.assertIn("README", str(ctx.exception))

    def test_loader_oserror_is_friendly(self):
        def bad_loader(path):
            raise OSError("[WinError 193] %1 is not a valid Win32 application")
        with self.assertRaises(RtlSdrError) as ctx:
            RtlSdrLibrary.load(path=Path("rtlsdr.dll"), loader=bad_loader)
        self.assertIn("64-bit", str(ctx.exception))

    def test_missing_symbol(self):
        with self.assertRaises(RtlSdrError) as ctx:
            RtlSdrLibrary(FakeCDLL(missing=("rtlsdr_read_sync",)))
        self.assertIn("rtlsdr_read_sync", str(ctx.exception))

    def test_binds_argtypes(self):
        cdll = FakeCDLL()
        RtlSdrLibrary(cdll)
        self.assertIsNotNone(cdll.rtlsdr_open.argtypes)
        self.assertIsNotNone(cdll.rtlsdr_read_sync.restype)

    def test_load_with_fake_loader(self):
        lib = RtlSdrLibrary.load(path=Path("rtlsdr.dll"), loader=lambda p: FakeCDLL())
        self.assertEqual(lib.device_count(), 1)
        self.assertEqual(lib.device_name(0), "Generic RTL2832U OEM")
        self.assertEqual(lib.usb_strings(0), ("RTLSDRBlog", "Blog V4", "00000001"))


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.cdll = FakeCDLL()
        self.lib = RtlSdrLibrary(self.cdll)

    def test_open_tune_and_read(self):
        dev = self.lib.open(0)
        dev.set_sample_rate(1_920_000)
        dev.set_center_freq(97_650_000)
        self.assertIn(("open", 0), self.cdll.calls)
        self.assertIn(("rate", 1_920_000), self.cdll.calls)
        self.assertIn(("freq", 97_650_000), self.cdll.calls)
        self.assertEqual(dev.tuner_name(), "R828D (RTL-SDR Blog V4)")
        iq = dev.read_iq(16_384)
        self.assertEqual(iq.dtype, np.complex64)
        self.assertEqual(len(iq), 16_384)
        self.assertLess(float(np.max(np.abs(iq.real))), 1.01)
        dev.close()
        self.assertIn(("close",), self.cdll.calls)

    def test_gains_and_manual_mapping(self):
        dev = self.lib.open(0)
        self.assertEqual(dev.tuner_gains(), R820T_GAINS)
        self.assertEqual(dev.tuner_gains_db()[-1], 49.6)
        self.assertEqual(dev.set_gain(False, 30.0), 29.7)  # nearest supported
        self.assertIn(("gain_mode", 1), self.cdll.calls)
        self.assertIn(("gain", 297), self.cdll.calls)
        self.assertIsNone(dev.set_gain(True))
        self.assertIn(("gain_mode", 0), self.cdll.calls)
        self.assertIn(("agc", 0), self.cdll.calls)

    def test_open_failure(self):
        lib = RtlSdrLibrary(FakeCDLL(open_error=-3))
        with self.assertRaises(RtlSdrError) as ctx:
            lib.open(0)
        self.assertIn("Zadig", str(ctx.exception))

    def test_read_rounds_to_usb_multiple(self):
        dev = self.lib.open(0)
        self.assertEqual(len(dev.read_bytes(1000)) % 512, 0)


class DetectTests(unittest.TestCase):
    def test_absent_dll(self):
        def loader():
            raise RtlSdrNotFound("rtlsdr.dll not found.")
        found, msg = detect_rtlsdr(loader)
        self.assertFalse(found)
        self.assertIn("not found", msg)

    def test_real_detector_never_raises(self):
        found, msg = detect_rtlsdr()
        self.assertIsInstance(found, bool)
        self.assertTrue(msg)

    def test_no_device(self):
        found, msg = detect_rtlsdr(lambda: RtlSdrLibrary(FakeCDLL(devices=0)))
        self.assertFalse(found)
        self.assertIn("no RTL-SDR dongle", msg)

    def test_found(self):
        found, msg = detect_rtlsdr(lambda: RtlSdrLibrary(FakeCDLL()))
        self.assertTrue(found)
        self.assertIn("Generic RTL2832U OEM", msg)

    def test_unexpected_exception(self):
        def loader():
            raise RuntimeError("boom")
        self.assertEqual(detect_rtlsdr(loader)[0], False)


class HelperTests(unittest.TestCase):
    def test_iq_from_u8(self):
        iq = iq_from_u8(bytes([255, 0, 128, 127]))
        self.assertTrue(np.allclose(iq, [1 - 1j, 0.0039 - 0.0039j], atol=1e-3))

    def test_nearest_gain(self):
        self.assertEqual(nearest_gain(R820T_GAINS, 0), 0)
        self.assertEqual(nearest_gain(R820T_GAINS, 49.6), 496)
        self.assertEqual(nearest_gain(R820T_GAINS, 40.0), 402)
        self.assertEqual(nearest_gain([], 12.3), 123)


if __name__ == "__main__":
    unittest.main()
