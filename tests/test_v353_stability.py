"""v3.5.3: audio output stall recovery and window title version."""

import time
import unittest

try:
    import numpy as np
    from PySide6.QtWidgets import QApplication
    HAVE_QT = True
except ImportError:  # pragma: no cover
    HAVE_QT = False

if HAVE_QT:
    from modules import audio_out
    from modules.audio_out import AudioOutput


class CardSink:
    """Minimal pull sink without state()/error(), like the older test doubles."""

    def __init__(self):
        self.device = None
        self.stopped = False
        self.starts = 0

    def start(self, device):
        self.device = device
        self.starts += 1
        self.stopped = False

    def stop(self):
        self.stopped = True

    def pull(self, frames=480):
        return self.device.read(frames * 4)


class _State:
    def __init__(self, name):
        self.name = name


class StatefulSink(CardSink):
    def __init__(self):
        super().__init__()
        self._state = "ActiveState"
        self._error = "NoError"

    def state(self):
        return _State(self._state)

    def error(self):
        return _State(self._error)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class SinkRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return False

    def make(self, cls=CardSink, fail_after=None):
        sinks = []

        def factory():
            if fail_after is not None and len(sinks) >= fail_after:
                raise RuntimeError("device busy")
            s = cls()
            sinks.append(s)
            return s
        out = AudioOutput(sink_factory=factory)
        self.assertTrue(out.start())
        return out, sinks

    def test_stall_after_pulling_restarts_sink(self):
        out, sinks = self.make()
        try:
            first = sinks[0]
            for _ in range(3):
                first.pull()
            self.assertTrue(self.wait_for(lambda: len(sinks) >= 2, 6.0), "no restart")
            self.assertTrue(first.stopped)
            self.assertIsNotNone(sinks[1].device)
            self.assertIsNot(sinks[1].device, first.device)
            self.assertTrue(sinks[1].device.isOpen())
            # the new device serves audio
            out.write(np.full((48000, 2), 0.5, np.float32))
            data = np.frombuffer(sinks[1].pull(4800), "<i2")
            self.assertEqual(len(data), 9600)
            self.assertEqual(out._thread.restarts, 1)
        finally:
            out.stop()

    def test_never_pulled_fake_is_left_alone(self):
        out, sinks = self.make()
        try:
            time.sleep(2.6)
            self.assertEqual(len(sinks), 1)
        finally:
            out.stop()

    def test_stopped_state_with_error_restarts(self):
        out, sinks = self.make(StatefulSink)
        try:
            sinks[0]._state = "StoppedState"
            sinks[0]._error = "IOError"
            self.assertTrue(self.wait_for(lambda: len(sinks) >= 2, 4.0))
        finally:
            out.stop()

    def test_stopped_state_without_error_is_not_restarted(self):
        out, sinks = self.make(StatefulSink)
        try:
            sinks[0]._state = "StoppedState"
            time.sleep(1.5)
            self.assertEqual(len(sinks), 1)
        finally:
            out.stop()

    def test_failing_factory_backs_off(self):
        out, sinks = self.make(CardSink, fail_after=1)
        try:
            sinks[0].pull()
            time.sleep(5.0)
            thread = out._thread
            self.assertIsNone(thread._sink)
            self.assertGreater(thread._backoff, audio_out.RECOVERY_COOLDOWN_S)
            self.assertLessEqual(thread._backoff, audio_out.RECOVERY_MAX_BACKOFF_S)
        finally:
            out.stop()

    def test_stop_after_failed_restart_is_clean(self):
        out, sinks = self.make(CardSink, fail_after=1)
        sinks[0].pull()
        time.sleep(3.0)
        out.stop()
        self.assertFalse(out.active)


@unittest.skipUnless(HAVE_QT, "PySide6 / numpy not installed")
class WindowTitleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_title_shows_version(self):
        import browser
        from version import __version__
        w = browser.RadioBrowserWindow()
        try:
            self.assertEqual(w.windowTitle(), f"Ether Browser v{__version__}")
            self.assertEqual(w.windowTitle(), f"Ether Browser v{__version__}")
        finally:
            w.close()
            w.deleteLater()


if __name__ == "__main__":
    unittest.main()
