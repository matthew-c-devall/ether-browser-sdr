"""Run by test_v341_resize_loop in a child process (QT_SCALE_FACTOR must be set before Qt
starts). Opens the browser with an FM tab, resizes it around its minimum size and checks
that the GUI goes idle: no endless resize / layout / re-polish loop. Prints one JSON line."""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RADIO_BROWSER_SOURCE"] = "sim"

from PySide6.QtCore import QEvent, QObject, QSize, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from browser import RadioBrowserWindow  # noqa: E402  (QtWebEngine: import before the app)

app = QApplication.instance() or QApplication([])


class Counter(QObject):
    KINDS = {QEvent.Type.Resize: "resize", QEvent.Type.LayoutRequest: "layout",
             QEvent.Type.Polish: "polish", QEvent.Type.StyleChange: "style",
             QEvent.Type.Paint: "paint"}

    def __init__(self):
        super().__init__()
        self.counts = dict.fromkeys(self.KINDS.values(), 0)

    def eventFilter(self, obj, event):  # noqa: N802
        kind = self.KINDS.get(event.type())
        if kind:
            self.counts[kind] += 1
        return False


def pump(sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.003)


win = RadioBrowserWindow()
first_paint = []
counter = Counter()
t0 = time.monotonic()
win.navigate_tab(win.current_tab(), "rf.fm.97.9")
radio = win.current_tab().radio
# Watch the window, the FM tab and every widget inside it (not app-wide: QtWebEngine's
# internal objects come and go and must not be touched from Python).
watched = [win, win.current_tab(), radio] + radio.findChildren(QWidget)
for w in watched:
    w.installEventFilter(counter)
radio.rec_iq_check.setChecked(True)          # exercises the record-row styling
radio.set_status("A long warning so the status line has to elide its text " * 3, warn=True)
win.show()
QTimer.singleShot(0, lambda: first_paint.append(time.monotonic() - t0))
pump(1.0)
minimum = win.minimumSizeHint().expandedTo(win.minimumSize())
sizes = [minimum, QSize(minimum.width() + 7, minimum.height() + 5), QSize(1000, 700),
         QSize(minimum.width() + 1, minimum.height() + 1)]
for size in sizes:
    win.resize(size)
    pump(0.4)
pump(0.6)                                    # let everything settle
settled = dict(counter.counts)
pump(1.5)                                    # now nothing should be happening
idle = {k: counter.counts[k] - settled[k] for k in settled}
for w in watched:
    w.removeEventFilter(counter)
print(json.dumps({"scale": os.environ.get("QT_SCALE_FACTOR", "1"), "idle": idle,
                  "total": counter.counts, "first_paint_s": first_paint[0] if first_paint else None}))
sys.stdout.flush()
win.close()
os._exit(0)                                  # skip QtWebEngine teardown in the child
