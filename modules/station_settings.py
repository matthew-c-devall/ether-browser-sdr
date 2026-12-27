"""Per-station "last used" tuning/DSP settings (v3.8.6).

A tracker polls the tab once a second. Settings are saved when the user changes something
while on a station, or after a few seconds on a station that has nothing saved yet, so merely
passing by (or tuning with other settings) never overwrites what was saved before.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QObject, QTimer

from modules import station_history as hist_mod

POLL_MS = 1000
DWELL_S = 8.0


class SettingsTracker(QObject):
    def __init__(self, key_fn, snapshot_fn, parent=None, clock=time.monotonic) -> None:
        """key_fn() -> (mode, freq_mhz) or None while not listening; snapshot_fn() -> dict."""
        super().__init__(parent)
        self.key_fn = key_fn
        self.snapshot_fn = snapshot_fn
        self.clock = clock
        self._key = None
        self._base: dict | None = None
        self._since = 0.0
        self._dwelled = False
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.poll)
        self.timer.start()

    def poll(self) -> None:
        try:
            key = self.key_fn()
            if key is None:
                self._key = None
                return
            snap = self.snapshot_fn()
            if key != self._key:
                self._key, self._base, self._since, self._dwelled = key, snap, self.clock(), False
            elif snap != self._base:
                self._base, self._dwelled = snap, True
                hist_mod.save_station_settings(key[0], key[1], snap)
            elif not self._dwelled and self.clock() - self._since >= DWELL_S:
                self._dwelled = True
                if hist_mod.station_settings(hist_mod.load_history(), *key) is None:
                    hist_mod.save_station_settings(key[0], key[1], snap)
        except Exception:          # history trouble must never stop the radio
            pass

    def flush(self) -> None:
        """Save pending changes before the tab moves to another station."""
        if self._key is not None and self.key_fn() == self._key:
            self.poll()
