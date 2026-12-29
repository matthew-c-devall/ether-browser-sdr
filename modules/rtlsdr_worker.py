"""Live FM engine: USB reader thread -> DSP thread (this QThread) -> audio ring + display.

  * A reader thread streams raw I/Q chunks into a small queue. It uses
    librtlsdr's asynchronous API when the DLL has it (USB transfers stay queued
    while we process, so no samples are lost); otherwise a tight read_sync loop.
  * This thread does all the DSP, hands audio straight to the audio ring (no
    GUI thread involved), and only emits a spectrum frame to the GUI at a
    limited rate and only when the GUI has finished drawing the last one.
"""

from __future__ import annotations

import collections
import math
import os
import threading
import time
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QThread, Signal

from modules.live_fm import LiveFmPipeline
from modules import sdr_devices
from modules.rtlsdr_source import RtlSdrError, RtlSdrLibrary, iq_from_u8
from modules.wbfm import DEFAULT_BANDWIDTH_HZ, FS_IN, OFFSET_HZ
from modules.fm_reception import GainSweep, clip_fraction, rms_counts
from modules.spectrum import estimate_snr

BLOCK_SAMPLES = 131_072             # tests / sync fallback: 262144 bytes (~68 ms)
CHUNK_BYTES = 2 * BLOCK_SAMPLES     # one USB buffer (256 KiB, about 68 ms at 1.92 Msps)
ASYNC_BUFFERS = 4                   # transfers kept in flight (about 0.27 s of slack)
QUEUE_CHUNKS = 12                   # DSP backlog allowed before the oldest chunk is dropped
DEFAULT_DISPLAY_FPS = 12
ENV_FPS = "RADIO_BROWSER_DISPLAY_FPS"
ENV_READ_MODE = "RADIO_BROWSER_RTL_READ"   # "sync" forces the read_sync fallback


def display_fps_from_env(default: float = DEFAULT_DISPLAY_FPS) -> float:
    try:
        value = float(os.environ.get(ENV_FPS, ""))
    except ValueError:
        return default
    return max(1.0, min(60.0, value))


class ChunkQueue:
    """Bounded FIFO between the USB reader and the DSP; drops the oldest when full."""

    def __init__(self, maxlen: int = QUEUE_CHUNKS) -> None:
        self._dq: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self.maxlen = maxlen
        self.dropped = 0

    def put(self, item) -> None:
        with self._cv:
            if len(self._dq) >= self.maxlen:
                self._dq.popleft()
                self.dropped += 1
            self._dq.append(item)
            self._cv.notify()

    def get(self, timeout: float):
        with self._cv:
            if not self._dq:
                self._cv.wait(timeout)
            return self._dq.popleft() if self._dq else None

    def clear(self) -> None:
        with self._cv:
            self._dq.clear()

    def __len__(self) -> int:
        return len(self._dq)


class RtlSdrWorker(QThread):
    opened = Signal(int, str, object)    # generation, description, gains (dB list)
    block_ready = Signal(object)         # LiveBlock (spectrum/SNR/stereo; audio is not sent)
    failed = Signal(int, str)            # generation, message
    sweep_progress = Signal(object)      # dict: index, total, gain_db, snr_db, clip, points
    sweep_done = Signal(object)          # dict: best (GainPoint or None), points, cancelled, message

    def __init__(self, tuned_hz: int, auto_gain: bool = True, gain_db: float = 28.0,
                 generation: int = 0, device_index: int = 0,
                 library_factory: Callable[[], RtlSdrLibrary] | None = None,
                 parent=None, audio_write: Callable[[np.ndarray], None] | None = None,
                 display_fps: float | None = None, ack_required: bool = True,
                 bandwidth_hz: int = DEFAULT_BANDWIDTH_HZ,
                 read_mode: str | None = None, edges_hz: tuple | None = None,
                 equalizer: bool = False, stereo_blend: bool = True,
                 ppm: int = 0, bias_tee: bool = False, pipeline_factory=None) -> None:
        super().__init__(parent)
        self.generation = generation
        self.device_index = device_index
        self.library_factory = library_factory or sdr_devices.active_library_factory()
        self.audio_write = audio_write
        self.display_fps = display_fps if display_fps is not None else display_fps_from_env()
        self.ack_required = ack_required
        self.read_mode = (read_mode or os.environ.get(ENV_READ_MODE, "")).lower() or "auto"
        self._lock = threading.Lock()
        self._freq = int(tuned_hz)
        self._gain = (bool(auto_gain), float(gain_db))
        self._bandwidth = int(bandwidth_hz)
        self._edges = tuple(int(e) for e in edges_hz) if edges_hz else None
        self._eq = equalizer if isinstance(equalizer, str) else bool(equalizer)
        self._blend = bool(stereo_blend)
        self._ppm = int(ppm)
        self._bias = bool(bias_tee)
        self._gain_settle_s = 0.0       # from the device
        self._sweep_request = None      # list of gains to sweep, or "cancel"
        self.sweep: GainSweep | None = None
        self.caps = {"bias_tee": False, "ppm": False}
        self.bias_tee_on = False
        self.last_clip = 0.0
        self._stop = threading.Event()
        self._sent = 0
        self._acked = 0
        self.applied_gain_db: float | None = None
        # diagnostics (written by this thread, read by the GUI)
        self.active_read_mode = ""
        self.chunks = 0
        self.dsp_ms_avg = 0.0
        self.dsp_ms_peak = 0.0
        self.late_chunks = 0          # chunks whose DSP took longer than real time
        self.budget_ms = CHUNK_BYTES / 2 / FS_IN * 1000
        self.frames_sent = 0
        self.frames_skipped = 0
        self.queue = ChunkQueue()
        # Optional IQ recorder hook. Called on the reader thread with every raw chunk
        # (before the DSP queue, so DSP lateness can't create gaps). Must not block.
        self.iq_tap: Callable | None = None
        self.pipeline: LiveFmPipeline | None = None
        self.pipeline_factory = pipeline_factory

    # -- thread-safe controls (GUI thread) ---------------------------------
    def set_frequency(self, hz: int) -> None:
        with self._lock:
            self._freq = int(hz)

    def set_gain(self, auto: bool, gain_db: float) -> None:
        with self._lock:
            self._gain = (bool(auto), float(gain_db))

    def set_bandwidth(self, hz: int) -> None:
        with self._lock:
            self._bandwidth = int(hz)
            self._edges = None

    def set_edges(self, lo_hz: int, hi_hz: int) -> None:
        with self._lock:
            self._edges = (int(lo_hz), int(hi_hz))
            self._bandwidth = int(lo_hz) + int(hi_hz)

    def set_equalizer(self, on) -> None:
        """True / False or a Smart EQ mode ("off", "auto", "on")."""
        with self._lock:
            self._eq = on if isinstance(on, str) else bool(on)

    def set_stereo_blend(self, on: bool) -> None:
        with self._lock:
            self._blend = bool(on)

    def set_ppm(self, ppm: int) -> None:
        with self._lock:
            self._ppm = int(ppm)

    def set_bias_tee(self, on: bool) -> None:
        with self._lock:
            self._bias = bool(on)

    def start_gain_sweep(self, gains: list[float]) -> None:
        """Measure SNR and overload at each gain, then keep the best (runs in the DSP thread)."""
        with self._lock:
            self._sweep_request = list(gains)

    def cancel_gain_sweep(self) -> None:
        with self._lock:
            self._sweep_request = "cancel"

    @property
    def gain_setting(self) -> tuple[bool, float]:
        with self._lock:
            return self._gain

    def ack_display(self) -> None:
        """The GUI finished drawing a frame; the next one may be sent."""
        self._acked += 1

    def request_stop(self) -> None:
        self._stop.set()

    def stop_and_wait(self, timeout_ms: int = 4000) -> None:
        self.request_stop()
        self.wait(timeout_ms)

    def stats(self, reset_peak: bool = True) -> dict:
        peak = self.dsp_ms_peak
        if reset_peak:
            self.dsp_ms_peak = 0.0
        return {
            "read_mode": self.active_read_mode,
            "dsp_ms": self.dsp_ms_avg,
            "dsp_peak_ms": peak,
            "budget_ms": self.budget_ms,
            "late_chunks": self.late_chunks,
            "usb_dropped": self.queue.dropped,
            "frames_sent": self.frames_sent,
            "frames_skipped": self.frames_skipped,
            "chunks": self.chunks,
        }

    def _put_chunk(self, chunk) -> None:
        tap = self.iq_tap
        if tap is not None:
            try:
                tap(chunk)
            except Exception:
                self.iq_tap = None      # a broken recorder must never break the radio
        self.queue.put(chunk)

    # -- USB reader threads ---------------------------------------------------
    def _start_reader(self, device) -> threading.Thread:
        use_async = (self.read_mode != "sync" and getattr(device, "supports_async", False)
                     and hasattr(device, "read_async"))
        self.active_read_mode = "async" if use_async else "sync"
        self._reader_error: Exception | None = None
        self._reader_done = threading.Event()

        def run_async():
            try:
                device.read_async(self._put_chunk, ASYNC_BUFFERS, CHUNK_BYTES)
            except Exception as exc:
                self._reader_error = exc
            finally:
                self._reader_done.set()

        def run_sync():
            try:
                while not self._stop.is_set():
                    iq = device.read_iq(BLOCK_SAMPLES)
                    if len(iq):
                        self._put_chunk(iq)
            except Exception as exc:
                self._reader_error = exc
            finally:
                self._reader_done.set()

        thread = threading.Thread(target=run_async if use_async else run_sync,
                                  name="rtlsdr-reader", daemon=True)
        thread.start()
        return thread

    def _stream_error(self) -> RtlSdrError:
        """Why the stream ended. Driver errors already name the radio (Airspy, SDRplay...)."""
        exc = self._reader_error
        if isinstance(exc, RtlSdrError):
            return RtlSdrError(str(exc))
        return RtlSdrError(f"The SDR stopped streaming: {exc}" if exc is not None
                           else "The SDR stopped streaming.")

    # -- DSP thread helpers ---------------------------------------------------------
    def _apply_ppm(self, device, ppm: int) -> int:
        if self.caps.get("ppm") and hasattr(device, "set_freq_correction"):
            try:
                device.set_freq_correction(int(ppm))
            except Exception:
                pass
        return int(ppm)

    def _apply_bias(self, device, on: bool) -> bool:
        if not self.caps.get("bias_tee"):
            self.bias_tee_on = False
            return bool(on)
        try:
            device.set_bias_tee(bool(on))
            self.bias_tee_on = bool(on)
        except Exception:
            self.bias_tee_on = False
        return bool(on)

    def _sweep_command(self, device, request, applied_gain):
        if request == "cancel":
            if self.sweep is not None:
                return self._finish_sweep(device, applied_gain, cancelled=True,
                                          message="Gain sweep cancelled; gain put back.")
            return applied_gain
        if not request:
            return applied_gain
        self.sweep = GainSweep(list(request))
        self._sweep_restore = applied_gain
        self.applied_gain_db = device.set_gain(False, self.sweep.current_gain)
        self.sweep.hold(self._in_flight())
        return applied_gain

    def _in_flight(self) -> int:
        """Chunks already captured at the old gain: queued here plus librtlsdr's USB buffers."""
        blocks = ASYNC_BUFFERS if self.active_read_mode == "async" else 0
        # Some radios also need a moment (gain_settle_s) before the new gain can be measured.
        settle = math.ceil(self._gain_settle_s * 1000 / max(1.0, self.budget_ms))
        return len(self.queue) + max(blocks, settle)

    def _sweep_step(self, device, pipeline, raw, iq, freq, result, applied_gain):
        sweep = self.sweep
        frame = pipeline.spectrum(iq)
        snr = estimate_snr(frame, freq / 1e6, pipeline.span_hz / 1e6, pipeline.bandwidth_hz / 1e6)
        clip = clip_fraction(raw)
        if sweep.feed(snr, clip, rms_counts(raw)):
            p = sweep.points[-1]
            self.sweep_progress.emit({"index": sweep.index, "total": len(sweep.gains),
                                      "gain_db": p.gain_db, "snr_db": p.snr_db, "clip": p.clip,
                                      "rms": p.rms,
                                      "points": list(sweep.points)})
            if sweep.done:
                return self._finish_sweep(device, applied_gain, cancelled=False)
            self.applied_gain_db = device.set_gain(False, sweep.current_gain)
            sweep.hold(self._in_flight())
        return applied_gain

    def _finish_sweep(self, device, applied_gain, cancelled: bool, message: str = ""):
        sweep, self.sweep = self.sweep, None
        best = None if cancelled else sweep.best()
        if best is not None:
            new = (False, float(best.gain_db))
            with self._lock:
                self._gain = new
            self.applied_gain_db = device.set_gain(*new)
            applied_gain = new
        else:
            restore = getattr(self, "_sweep_restore", applied_gain)
            self.applied_gain_db = device.set_gain(*restore)
            applied_gain = restore
        self.sweep_done.emit({"best": best, "points": list(sweep.points),
                              "cancelled": cancelled, "message": message})
        return applied_gain

    # -- DSP thread ------------------------------------------------------------
    def run(self) -> None:  # runs in the worker thread
        device = None
        reader = None
        try:
            lib = self.library_factory()
            if lib.device_count() <= 0:
                raise RtlSdrError("No RTL-SDR dongle found. Plug it in and press Start.")
            name = lib.device_name(self.device_index)
            device = lib.open(self.device_index)
            device.set_sample_rate(FS_IN)
            pipeline = self.pipeline = (self.pipeline_factory() if self.pipeline_factory
                                        else LiveFmPipeline(offset_hz=getattr(
                                            device, "fm_offset_hz", OFFSET_HZ)))
            if hasattr(pipeline, "set_usable"):
                pipeline.set_usable(getattr(device, "usable_hz", None))
            with self._lock:
                pipeline.set_bandwidth(self._bandwidth)
                if self._edges:
                    pipeline.set_edges(*self._edges)
                eq, blend, ppm, bias = self._eq, self._blend, self._ppm, self._bias
                freq = self._freq
            self._gain_settle_s = float(getattr(device, "gain_settle_s", 0.0))
            gain_note_at = getattr(device, "gain_note_at", None)
            pipeline.demod.set_equalizer(eq)
            pipeline.demod.blend_enabled = blend
            applied_eq, applied_blend = eq, blend
            self.caps = {
                "bias_tee": bool(getattr(device, "supports_bias_tee", False)),
                "bias_tee_note": str(getattr(device, "bias_tee_note", "")),
                "ppm": bool(getattr(device, "supports_ppm", hasattr(device, "set_freq_correction"))),
                "ppm_note": str(getattr(device, "ppm_note", "")),
                "auto_gain": bool(getattr(device, "supports_auto_gain", True)),
                "gain_note": gain_note_at(freq) if gain_note_at is not None else "",
                "experimental": bool(getattr(device, "experimental", False)),
            }
            applied_ppm = self._apply_ppm(device, ppm)
            applied_bias = self._apply_bias(device, bias)
            gains = device.tuner_gains_db()
            desc = f"{name}, {device.tuner_name()}, {FS_IN / 1e6:.2f} Msps"
            self.opened.emit(self.generation, desc, gains)

            applied_freq = None
            applied_gain = None
            applied_bw = pipeline.bandwidth_hz
            applied_edges = self._edges
            # Tune and set gain before the stream starts.
            with self._lock:
                freq, gain = self._freq, self._gain
            applied_hw_center = int(pipeline.hardware_center(freq))
            device.set_center_freq(applied_hw_center)
            applied_freq = freq
            self.applied_gain_db = device.set_gain(*gain)
            applied_gain = gain
            device.reset_buffer()
            reader = self._start_reader(device)
            last_display = 0.0
            interval = 1.0 / self.display_fps
            alpha = 0.1

            while not self._stop.is_set():
                raw = self.queue.get(0.25)
                if raw is None:
                    if self._reader_done.is_set() and not self._stop.is_set():
                        raise self._stream_error()
                    continue
                with self._lock:
                    freq, gain, bw = self._freq, self._gain, self._bandwidth
                    edges, eq, blend = self._edges, self._eq, self._blend
                    ppm, bias = self._ppm, self._bias
                    request, self._sweep_request = self._sweep_request, None
                if edges != applied_edges or (edges is None and bw != applied_bw):
                    if edges:
                        pipeline.set_edges(*edges)
                    else:
                        pipeline.set_bandwidth(bw)
                    applied_bw, applied_edges = pipeline.bandwidth_hz, edges
                if eq != applied_eq:
                    pipeline.demod.set_equalizer(eq)
                    applied_eq = eq
                if blend != applied_blend:
                    pipeline.demod.blend_enabled = blend
                    applied_blend = blend
                if ppm != applied_ppm:
                    applied_ppm = self._apply_ppm(device, ppm)
                if bias != applied_bias:
                    applied_bias = self._apply_bias(device, bias)
                if request is not None:
                    applied_gain = self._sweep_command(device, request, applied_gain)
                if gain != applied_gain:
                    self.applied_gain_db = device.set_gain(*gain)
                    applied_gain = gain
                if freq != applied_freq and getattr(pipeline, "software_tune", False) \
                        and applied_freq is not None \
                        and int(pipeline.hardware_center(freq)) == applied_hw_center:
                    # v3.10.0 SSB: small move inside the captured span; only the digital
                    # mix changes, so the dongle keeps running and the audio is smooth.
                    pipeline.set_tuned(freq)
                    applied_freq = freq
                elif freq != applied_freq:
                    if self.sweep is not None:
                        applied_gain = self._finish_sweep(device, applied_gain, cancelled=True,
                                                          message="Gain sweep stopped: you retuned.")
                    applied_hw_center = int(pipeline.hardware_center(freq))
                    device.set_center_freq(applied_hw_center)
                    if self.active_read_mode == "sync":
                        device.reset_buffer()
                    pipeline.reset()
                    self.queue.clear()
                    applied_freq = freq
                    continue  # this chunk was captured before the retune
                if self._stop.is_set():
                    break

                t0 = time.perf_counter()
                iq = raw if isinstance(raw, np.ndarray) else iq_from_u8(raw)
                if len(iq) == 0:
                    continue
                result = pipeline.demodulate(iq)
                if self.audio_write is not None:
                    self.audio_write(result.audio)
                now = time.perf_counter()
                if self.sweep is not None:
                    applied_gain = self._sweep_step(device, pipeline, raw, iq, applied_freq,
                                                    result, applied_gain)
                due = (now - last_display) >= interval
                if due and self.ack_required and self.frames_sent - self._acked >= 1:
                    due = False
                    self.frames_skipped += 1  # the GUI is behind: drop this frame
                if due:
                    block = pipeline.display(iq, applied_freq, result, self.generation)
                    block.audio = block.audio[:0]
                    block.clip = self.last_clip = clip_fraction(raw)
                    last_display = now
                    self.frames_sent += 1
                    self._sent += 1
                    self.block_ready.emit(block)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self.chunks += 1
                self.dsp_ms_avg = elapsed_ms if self.chunks == 1 else (
                    (1 - alpha) * self.dsp_ms_avg + alpha * elapsed_ms)
                self.dsp_ms_peak = max(self.dsp_ms_peak, elapsed_ms)
                self.budget_ms = len(iq) / FS_IN * 1000
                if elapsed_ms > self.budget_ms:
                    self.late_chunks += 1
        except RtlSdrError as exc:
            self.failed.emit(self.generation, str(exc))
        except Exception as exc:  # keep the GUI alive whatever happens
            self.failed.emit(self.generation, f"The SDR stopped: {exc}")
        finally:
            self._stop.set()
            if device is not None and self.bias_tee_on:
                self._apply_bias(device, False)       # always off when the radio closes
            if device is not None:
                try:
                    device.cancel_async()
                except Exception:
                    pass
            if reader is not None:
                reader.join(3.0)
            if device is not None:
                try:
                    device.close()
                except Exception:
                    pass
