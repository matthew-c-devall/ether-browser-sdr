"""48 kHz stereo int16 audio output with QtMultimedia's QAudioSink.

Pull mode with its own thread: the sound card pulls from a thread-safe jitter
buffer (modules/audio_ring.py), and the sink lives in a dedicated QThread with
its own event loop. A busy GUI thread (software-rendered waterfall, web pages)
therefore can't starve the audio, and the DSP thread writes audio straight
into the ring without going through the GUI thread at all.
"""

from __future__ import annotations

import threading
import time

import numpy as np
from PySide6.QtCore import QIODevice, QObject, QThread, QTimer

from modules.audio_ring import CHANNELS, SAMPLE_RATE, AudioRing

BYTES_PER_FRAME = 2 * CHANNELS
BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_FRAME
SINK_BUFFER_MS = 150
SILENCE_CHUNK_FRAMES = SAMPLE_RATE // 100   # 10 ms of silence per pull while waiting
WATCHDOG_INTERVAL_MS = 500       # v3.5.3: how often the sink thread checks the sink
STALL_SECONDS = 1.8              # no pulls for this long while running = stalled
RECOVERY_COOLDOWN_S = 3.0        # minimum gap between restarts
RECOVERY_MAX_BACKOFF_S = 30.0    # backoff ceiling when restarts keep failing


def to_int16_bytes(audio: np.ndarray, gain: float) -> bytes:
    """(n, 2) float audio -> interleaved little-endian int16 bytes, clipped."""
    scaled = np.clip(np.asarray(audio, np.float32) * gain, -1.0, 1.0)
    return (scaled * 32767).astype("<i2").tobytes()


def volume_gain(percent: int, muted: bool) -> float:
    """Slider percent -> linear gain with a gentle (squared) curve."""
    if muted:
        return 0.0
    return (max(0, min(100, percent)) / 100.0) ** 2


class RingDevice(QIODevice):
    """Read-only QIODevice the sink pulls from. Hands out silence while the
    ring is (re)prebuffering so the stream keeps running."""

    def __init__(self, ring: AudioRing, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ring = ring
        self.pulls = 0

    def isSequential(self) -> bool:  # noqa: N802
        return True

    def bytesAvailable(self) -> int:  # noqa: N802
        wanted = max(self.ring.frames, SILENCE_CHUNK_FRAMES) * BYTES_PER_FRAME
        return int(wanted + super().bytesAvailable())

    def writeData(self, data) -> int:  # noqa: N802
        return -1

    def readData(self, maxlen: int) -> bytes:  # noqa: N802
        self.pulls += 1
        frames = int(maxlen) // BYTES_PER_FRAME
        if frames <= 0:
            return b""
        chunk = self.ring.read(frames)
        if len(chunk) == 0:
            n = min(frames, SILENCE_CHUNK_FRAMES)
            self.ring.silence_frames += n
            return bytes(n * BYTES_PER_FRAME)
        gain = self.ring.gain
        if gain != 1.0:
            chunk = (chunk.astype(np.float32) * np.float32(gain)).astype(np.int16)
        return chunk.astype("<i2", copy=False).tobytes()


def make_default_sink(device):
    from PySide6.QtMultimedia import QAudioFormat, QAudioSink
    fmt = QAudioFormat()
    fmt.setSampleRate(SAMPLE_RATE)
    fmt.setChannelCount(CHANNELS)
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    if not device.isFormatSupported(fmt):
        raise RuntimeError("The audio device doesn't support 48 kHz 16-bit stereo.")
    sink = QAudioSink(device, fmt)
    sink.setBufferSize(int(SINK_BUFFER_MS / 1000 * BYTES_PER_SECOND))
    return sink


class _SinkThread(QThread):
    """Owns the sink and its pull device; runs an event loop for Qt's audio timers."""

    def __init__(self, ring: AudioRing, factory, parent=None) -> None:
        super().__init__(parent)
        self.ring = ring
        self.factory = factory
        self.ready = threading.Event()
        self.ok = False
        self.error = ""
        self.device_pulls = 0

    def run(self) -> None:
        self._sink = self._device = None
        self.restarts = 0
        self._last_pulls = 0
        self._last_pull_time = time.monotonic()
        self._last_restart = 0.0
        self._backoff = RECOVERY_COOLDOWN_S
        self._timer = None
        try:
            self._sink, self._device = self._open_sink()
            self.ok = True
        except Exception as exc:
            self.error = str(exc) or exc.__class__.__name__
        finally:
            self.ready.set()
        if self.ok:
            # Watchdog lives on this thread's event loop (v3.5.3).
            self._timer = QTimer()
            self._timer.setInterval(WATCHDOG_INTERVAL_MS)
            # Direct connection through a lambda: connecting the bound method of this
            # QThread subclass did not deliver timeouts in testing.
            self._timer.timeout.connect(lambda: self._check_sink())
            self._timer.start()
            self.exec()
            self._timer.stop()
        self._close_sink()

    # -- sink lifecycle (sink thread only) ------------------------------------
    def _open_sink(self):
        sink = self.factory()
        device = RingDevice(self.ring)
        # Unbuffered: QIODevice must not read ahead into its own 16 KB buffer.
        device.open(QIODevice.OpenModeFlag.ReadOnly | QIODevice.OpenModeFlag.Unbuffered)
        sink.start(device)
        return sink, device

    def _close_sink(self) -> None:
        sink, device = self._sink, self._device
        self._sink = self._device = None
        try:
            if sink is not None:
                sink.stop()
        except Exception:
            pass
        try:
            if device is not None:
                device.close()
        except Exception:
            pass

    @staticmethod
    def _sink_failed(sink) -> bool:
        """StoppedState with an error. Fake/minimal sinks may lack state()/error()."""
        try:
            state = sink.state()
        except Exception:
            return False
        name = getattr(state, "name", str(state))
        if "Stopped" not in str(name):
            return False
        try:
            err = sink.error()
        except Exception:
            return True          # stopped and can't tell why: treat as failed
        err_name = str(getattr(err, "name", err))
        return "NoError" not in err_name

    def _check_sink(self) -> None:
        device = self._device
        now = time.monotonic()
        if device is None:
            stalled = True
        else:
            pulls = device.pulls
            self.device_pulls = pulls
            if pulls != self._last_pulls:
                self._last_pulls = pulls
                self._last_pull_time = now
                self._backoff = RECOVERY_COOLDOWN_S
                return
            # Only a sink that was pulling and then stopped counts as stalled by time;
            # test doubles never pull at all. A sink that never started is caught by
            # its StoppedState + error instead.
            stalled = ((self._last_pulls > 0 and now - self._last_pull_time >= STALL_SECONDS)
                       or self._sink_failed(self._sink))
        if not stalled:
            return
        if now - self._last_restart < self._backoff:
            return
        self._last_restart = now
        self._close_sink()
        try:
            self._sink, self._device = self._open_sink()
        except Exception as exc:
            self._sink = self._device = None
            self._backoff = min(self._backoff * 2, RECOVERY_MAX_BACKOFF_S)
            print(f"Audio output stalled, restart failed: {exc}", flush=True)
            return
        self.restarts += 1
        self._last_pulls = self._device.pulls
        self._last_pull_time = time.monotonic()
        print("Audio output stalled, restarted", flush=True)


class AudioOutput(QObject):
    """Audio sink facade. write() is thread-safe and may be called from the DSP thread."""

    OUTPUT_LEVEL = 0.8
    default_sink_factory = None      # tests inject a fake sound card here

    def __init__(self, parent: QObject | None = None, sink_factory=None,
                 ring: AudioRing | None = None) -> None:
        super().__init__(parent)
        self._sink_factory = sink_factory or type(self).default_sink_factory  # runs in the audio thread
        self.ring = ring or AudioRing()
        self._thread: _SinkThread | None = None
        self._volume = volume_gain(70, False)
        self.error = ""
        self._apply_gain()

    # -- control ------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._thread is not None

    def start(self) -> bool:
        if self._thread is not None:
            return True
        factory = self._sink_factory
        if factory is None:
            try:
                from PySide6.QtMultimedia import QMediaDevices
                device = QMediaDevices.defaultAudioOutput()   # resolved on the GUI thread
                if device.isNull():
                    raise RuntimeError("No audio output device found.")
            except Exception as exc:
                self.error = str(exc)
                return False
            factory = lambda: make_default_sink(device)  # noqa: E731
        self.ring.clear()
        self.ring.reset_stats()
        thread = _SinkThread(self.ring, factory)
        thread.start()
        thread.ready.wait(5.0)
        if not thread.ok:
            self.error = thread.error or "The audio device refused to start."
            thread.quit()
            thread.wait(2000)
            return False
        self.error = ""
        self._thread = thread
        return True

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.quit()
            thread.wait(3000)
        self.ring.clear()

    def set_volume(self, percent: int, muted: bool) -> None:
        self._volume = volume_gain(percent, muted)
        self._apply_gain()

    def _apply_gain(self) -> None:
        self.ring.gain = self._volume * self.OUTPUT_LEVEL

    @property
    def gain(self) -> float:
        """The slider/mute gain (before the fixed 0.8 output headroom)."""
        return self._volume

    # -- data and stats -------------------------------------------------------
    def write(self, audio: np.ndarray) -> None:
        """Thread-safe. Ignored while stopped."""
        if self._thread is not None:
            self.ring.write(audio)

    @property
    def underruns(self) -> int:
        return self.ring.underruns

    def stats(self) -> dict:
        return self.ring.stats()
