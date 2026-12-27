"""MonitorWorker (shared-dongle receiver, parked) against the fake RTL-SDR library."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication

    from modules.monitor_worker import MonitorWorker
    from modules.multichannel import ParkState
    from tests.fakes import FakeLibrary
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class MonitorWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def run_worker(self, muted, seconds=2.0, channels=None, focus="a"):
        statuses, audio = [], []
        channels = channels or {"a": (97_900_000, "fm"), "b": (98_300_000, "fm")}
        park = ParkState(channels, muted, focus=focus)
        w = MonitorWorker(library_factory=lambda: FakeLibrary(), audio_write=audio.append)
        w.status_ready.connect(statuses.append)
        w.set_park(channels, park.muted, park.center_hz)
        w.start()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.02)
        w.stop_and_wait()
        self.app.processEvents()
        return statuses, audio, park

    def test_parallel_channels_status_and_audio(self):
        statuses, audio, _ = self.run_worker({"a": False, "b": True})
        self.assertTrue(statuses, "status should arrive about 4x a second")
        last = statuses[-1]
        self.assertEqual(set(last), {"a", "b"})
        self.assertTrue(last["a"]["in_range"] and last["b"]["in_range"])
        self.assertEqual(last["a"]["state"], "live")
        self.assertTrue(audio, "unmuted channel audio should reach the mixer output")
        self.assertLessEqual(max(float(abs(a).max()) for a in audio), 0.95 + 1e-6)

    def test_all_muted_means_no_audio(self):
        statuses, audio, _ = self.run_worker({"a": True, "b": True}, seconds=1.2)
        self.assertTrue(statuses)
        self.assertFalse(audio)

    def test_far_channel_is_out_of_range_not_scanned(self):
        statuses, audio, park = self.run_worker(
            {"a": False, "b": True}, seconds=2.5,
            channels={"a": (89_500_000, "fm"), "b": (107_100_000, "fm")})
        self.assertTrue(statuses)
        for st in statuses:
            self.assertTrue(st["a"]["in_range"])
            self.assertFalse(st["b"]["in_range"])
            self.assertEqual(st["b"]["state"], "out")
        self.assertTrue(audio)


if __name__ == "__main__":
    unittest.main()
