"""v3.5.4: rolling audio delay / timeshift."""

import os
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    HAVE_NP = True
except ImportError:  # pragma: no cover
    HAVE_NP = False

try:
    from PySide6.QtWidgets import QApplication
    HAVE_QT = HAVE_NP
except ImportError:  # pragma: no cover
    HAVE_QT = False

if HAVE_NP:
    from modules.audio_delay import AudioDelay

FS = 1000   # small sample rate keeps tests fast; logic is rate independent


class Counter:
    def __init__(self):
        self.pos = 0

    def block(self, n=100):
        i = np.arange(self.pos + 1, self.pos + n + 1)
        self.pos += n
        return np.stack([i, -i], 1).astype(np.int16)


def tail(out, k=20):
    return out[-k:, 0].astype(int)


@unittest.skipUnless(HAVE_NP, "numpy missing")
class AudioDelayTests(unittest.TestCase):
    def setUp(self):
        self.d = AudioDelay(max_delay_s=20, fs=FS)
        self.c = Counter()

    def feed(self, blocks=1, n=100):
        out = None
        for _ in range(blocks):
            out = self.d.process(self.c.block(n))
        return out

    def test_lazy_allocation(self):
        d = AudioDelay()
        self.assertEqual(d.status()["allocated_bytes"], 0)
        self.assertEqual(d.capacity * 4, 115_200_000)

    def test_live_passthrough(self):
        for _ in range(5):
            b = self.c.block()
            out = self.d.process(b)
            np.testing.assert_array_equal(out, b)
        self.assertEqual(self.d.status()["state"], "live")

    def test_float_input_live(self):
        x = np.full((100, 2), 0.5, np.float32)
        out = self.d.process(x)
        self.assertTrue(np.all(np.abs(out.astype(int) - 16384) <= 1))

    def test_delay_uses_history_with_exact_alignment(self):
        self.feed(100)                       # 10 s buffered while live
        self.d.set_delay_s(6.0)
        for _ in range(4):
            out = self.feed()
            self.assertEqual(self.c.pos - int(out[-1, 0]), 6000)
        self.assertEqual(self.d.status()["state"], "delayed")
        # exact samples, not just the end (skip the 8 ms fade at the jump)
        out = self.feed()
        expected = np.arange(self.c.pos - 6000 - 99, self.c.pos - 6000 + 1)
        np.testing.assert_array_equal(out[:, 0].astype(int), expected)
        np.testing.assert_array_equal(out[:, 1].astype(int), -expected)

    def test_delay_across_ring_wrap(self):
        self.feed(260)                       # 26 s, capacity 20 s
        self.d.set_delay_s(15)
        for _ in range(3):
            out = self.feed()
            self.assertEqual(self.c.pos - int(out[-1, 0]), 15000)

    def test_buffering_then_delayed(self):
        self.feed(20)                        # 2 s
        self.d.set_delay_s(5.0)
        st = self.d.status()
        self.assertEqual(st["state"], "buffering")
        states = []
        for _ in range(40):
            out = self.feed()
            states.append(self.d.status()["state"])
            if states[-1] == "buffering":
                self.assertTrue(np.all(out[-50:] == 0))
            else:
                break
        self.assertEqual(states[-1], "delayed")
        self.assertGreaterEqual(len(states), 28)
        for _ in range(3):
            out = self.feed()
            self.assertEqual(self.c.pos - int(out[-1, 0]), 5000)

    def test_pause_resume_holds_position(self):
        self.feed(100)
        self.d.set_delay_s(2.0)
        self.feed(3)
        self.d.pause()
        for _ in range(5):
            out = self.feed()
            self.assertTrue(np.all(out[20:] == 0))
        st = self.d.status()
        self.assertEqual(st["state"], "paused")
        self.assertAlmostEqual(st["delay_s"], 2.5, places=2)
        self.d.resume()
        for _ in range(3):
            out = self.feed()
            self.assertEqual(self.c.pos - int(out[-1, 0]), 2500)
        self.assertEqual(self.d.status()["state"], "delayed")

    def test_pause_clamps_at_max_without_wrapping(self):
        self.feed(50)
        self.d.pause()
        self.feed(400)                       # 40 s paused, max 20 s
        st = self.d.status()
        self.assertTrue(st["at_max"])
        self.assertAlmostEqual(st["delay_s"], 20.0, places=2)
        self.d.resume()
        outs = [self.feed() for _ in range(3)]
        vals = np.concatenate([o[:, 0] for o in outs]).astype(int)
        expected_first = self.c.pos - len(vals) - 20000 + 100   # oldest stored audio
        self.assertGreaterEqual(int(vals[-1]), self.c.pos - 300 - 20000)
        self.assertTrue(np.all(np.diff(vals[20:]) == 1), "playback must be continuous, no wrap")
        self.assertLess(vals[-1], self.c.pos)

    def test_go_live_unpauses(self):
        self.feed(100)
        self.d.set_delay_s(3)
        self.feed(2)
        self.d.pause()
        self.feed(2)
        self.d.go_live()
        out = self.feed()
        self.assertEqual(int(out[-1, 0]), self.c.pos)
        st = self.d.status()
        self.assertEqual(st["state"], "live")
        self.assertFalse(st["paused"])

    def test_reset_clears_history_and_state(self):
        self.feed(100)
        self.d.set_delay_s(3)
        self.d.pause()
        self.d.reset()
        st = self.d.status()
        self.assertEqual(st["state"], "live")
        self.assertEqual(st["buffered_s"], 0.0)
        self.d.set_delay_s(1.0)
        self.assertEqual(self.d.status()["state"], "buffering", "old station audio must not be reusable")

    def test_nudge_directions_and_clamp(self):
        self.feed(200)
        self.d.set_delay_s(60)
        self.d.nudge_s(10)
        self.assertAlmostEqual(self.d.status()["target_s"], 20.0)   # clamped to max
        self.d.set_delay_s(60 / 60)
        self.feed(1)
        self.d.nudge_s(10)
        self.assertAlmostEqual(self.d.status()["delay_s"], 11.0, places=1)
        self.d.nudge_s(-1)
        self.assertAlmostEqual(self.d.status()["delay_s"], 10.0, places=1)
        self.d.nudge_s(-10)
        self.assertAlmostEqual(self.d.status()["delay_s"], 0.0, places=1)
        self.assertEqual(self.d.status()["state"], "live")
        self.d.nudge_s(-10)
        self.assertEqual(self.d.status()["state"], "live")

    def test_jump_fades_avoid_clicks(self):
        x = np.full((100, 2), 0.5, np.float32)
        for _ in range(100):
            self.d.process(x)
        self.d.set_delay_s(2)
        out = self.d.process(x).astype(int)
        self.assertLess(abs(int(out[0, 0]) - 16384) , 2000)
        self.d.pause()
        out = self.d.process(x).astype(int)
        self.assertGreater(int(out[0, 0]), 12000)
        self.assertEqual(int(out[-1, 0]), 0)


@unittest.skipUnless(HAVE_QT, "Qt missing")
class DelayUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        os.environ["RADIO_BROWSER_SOURCE"] = "sim"
        from modules.fm_tab import FmRadioTab
        from modules.settings import Settings
        from rf_router import parse_address
        self.tmp = tempfile.TemporaryDirectory()
        self.tab = FmRadioTab(parse_address("rf.fm.97.9"), settings=Settings(Path(self.tmp.name) / "s.json"))
        self.tab.resize(1200, 850)
        self.tab.show()
        self.app.processEvents()
        # small buffer for the UI tests
        from modules.audio_delay import AudioDelay
        self.tab.audio_delay = AudioDelay(max_delay_s=600)
        self.c = Counter()

    def tearDown(self):
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()
        self.tmp.cleanup()

    def feed(self, seconds):
        d = self.tab.audio_delay
        for _ in range(int(seconds * 48000 / 4800)):
            i = np.arange(4800)
            d.process(np.zeros((4800, 2), np.float32) + 0.1)

    def badge(self):
        self.tab._update_delay_ui()
        return self.tab.delay_badge.text(), self.tab.delay_badge.property("state")

    def test_initial_live(self):
        self.assertEqual(self.badge(), ("Live", "live"))
        self.assertEqual(self.tab.delay_pause_button.text(), "Pause")
        self.assertFalse(self.tab.delay_live_button.isEnabled())

    def test_nudges_and_labels(self):
        t = self.tab
        self.feed(120)
        t.delay_nudge_buttons["+10s"].click()
        self.assertEqual(self.badge(), ("Delayed -0:10", "delayed"))
        t.delay_nudge_buttons["+1s"].click()
        self.assertEqual(self.badge()[0], "Delayed -0:11")
        t.delay_nudge_buttons["-1s"].click()
        self.assertEqual(self.badge()[0], "Delayed -0:10")
        t.delay_nudge_buttons["-10s"].click()
        self.assertEqual(self.badge(), ("Live", "live"))
        self.assertEqual(t.delay_edit.text(), "0:00")

    def test_edit_buffering_pause_resume_live(self):
        t = self.tab
        self.feed(10)
        t.delay_edit.setText("1:00")
        t._on_delay_edited()
        text, state = self.badge()
        self.assertEqual(state, "buffering")
        self.assertTrue(text.startswith("Buffering 0:10 / 1:00"), text)
        self.feed(51)
        self.assertEqual(self.badge(), ("Delayed -1:00", "delayed"))
        t.delay_pause_button.click()
        self.assertEqual(t.delay_pause_button.text(), "Resume")
        self.feed(5)
        text, state = self.badge()
        self.assertEqual(state, "paused")
        self.assertEqual(text, "Paused (-1:05)")
        t.delay_pause_button.click()
        self.assertEqual(t.delay_pause_button.text(), "Pause")
        self.assertEqual(self.badge()[0], "Delayed -1:05")
        t.delay_live_button.click()
        self.assertEqual(self.badge(), ("Live", "live"))

    def test_retune_resets_to_live(self):
        t = self.tab
        self.feed(60)
        t.set_delay_target = None
        t.audio_delay.set_delay_s(30)
        t.audio_delay.pause()
        t.tune_to_mhz(98.1)
        self.assertEqual(self.badge(), ("Live", "live"))
        self.assertEqual(t.audio_delay.status()["buffered_s"], 0.0)

    def test_minimum_size_and_no_restyle_on_resize(self):
        t = self.tab
        self.assertLessEqual(t.minimumSizeHint().width(), 960)
        self.assertLessEqual(t.minimumSizeHint().height(), 850)
        from PySide6.QtCore import QEvent, QObject

        class Counter_(QObject):
            def __init__(self, w):
                super().__init__()
                self.n = 0
                w.installEventFilter(self)

            def eventFilter(self, obj, ev):
                if ev.type() == QEvent.Type.StyleChange:
                    self.n += 1
                return False
        counters = [Counter_(w) for w in (t.delay_badge, t.delay_edit, t.delay_pause_button)]
        for w in (1000, 960, 1250, 1100):
            t.resize(w, 850)
            self.app.processEvents()
        self.assertEqual([c.n for c in counters], [0, 0, 0])

    def test_write_audio_goes_through_delay(self):
        t = self.tab
        written = []
        t.audio.write = lambda a: written.append(np.array(a))
        x = np.full((4800, 2), 0.25, np.float32)
        t._write_audio(x)
        self.assertEqual(len(written), 1)
        self.assertGreater(t.audio_delay.status()["buffered_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
