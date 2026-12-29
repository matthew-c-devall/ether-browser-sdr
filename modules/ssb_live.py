"""Live shortwave SSB pipeline (v3.10.0).

Built on LiveAmPipeline (1.92 Msps I/Q -> 48 kHz baseband -> demodulator).
The dongle is parked SSB_OFFSET_HZ above a reference frequency. Small tuning
moves only change the digital mix (software offset), so the dongle is not
retuned and the audio does not break. The mix uses a phase accumulator so a
change of offset never jumps the phase.
"""

from __future__ import annotations

import numpy as np

from modules.am_live import LiveAmPipeline
from modules.ssb_dsp import SsbDemodulator

SSB_OFFSET_HZ = 100_000
# Keep the station this far below the dongle centre (DC spike) and inside the span.
MIN_BELOW_CENTER_HZ = 30_000
MAX_BELOW_CENTER_HZ = 600_000


class LiveSsbPipeline(LiveAmPipeline):
    software_tune = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.demod = SsbDemodulator(48_000)
        self.offset_hz = SSB_OFFSET_HZ
        self._hw_center: int | None = None
        self._phase = 0.0

    def _in_window(self, tuned_hz: int, center: int) -> bool:
        below = center - tuned_hz
        return MIN_BELOW_CENTER_HZ <= below <= MAX_BELOW_CENTER_HZ

    def hardware_center(self, tuned_hz: int) -> int:
        tuned_hz = int(tuned_hz)
        if self._hw_center is None or not self._in_window(tuned_hz, self._hw_center):
            self._hw_center = tuned_hz + SSB_OFFSET_HZ
        self.offset_hz = self._hw_center - tuned_hz
        return int(self._hw_center)

    def set_tuned(self, tuned_hz: int) -> None:
        self.hardware_center(tuned_hz)

    def baseband(self, iq: np.ndarray) -> np.ndarray:
        n = len(iq)
        w = 2 * np.pi * self.offset_hz / self.fs
        phase = self._phase + w * np.arange(n)
        self._phase = float((self._phase + w * n) % (2 * np.pi))
        mixed = np.asarray(iq) * np.exp(1j * phase)
        return self.decim(mixed)
