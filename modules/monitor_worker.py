"""Live multi-channel worker: one RTL-SDR parked on the unmuted station(s).

No scanning: the dongle stays on one capture window (about 1.6 MHz usable). Every
monitored channel inside that window is demodulated in parallel; channels outside it
are reported as out of range and never produce audio.
"""

from __future__ import annotations

import threading
import time

from PySide6.QtCore import Signal

from modules.multichannel import AudioMixer, Channelizer, DongleSpec, in_window
from modules.rtlsdr_source import RtlSdrError, iq_from_u8
from modules.rtlsdr_worker import RtlSdrWorker
from modules.wbfm import FS_IN


class MonitorWorker(RtlSdrWorker):
    status_ready = Signal(object)   # key -> {"snr", "in_range", "state", "name"}

    STATUS_INTERVAL_S = 0.25

    def __init__(self, library_factory=None, audio_write=None, dwell_s: float = 2.0,
                 dongle: DongleSpec = DongleSpec(), parent=None,
                 gain: tuple = (True, 0.0)) -> None:
        super().__init__(100_000_000, library_factory=library_factory, audio_write=audio_write,
                         parent=parent, ack_required=False)
        self._gain = (bool(gain[0]), float(gain[1]))
        self.dongle = dongle
        self._chan_lock = threading.Lock()
        self._channels: dict = {}
        self._muted: dict = {}
        self._am_settings: dict = {}
        self._center: int | None = None
        self._dirty = True
        self.mixer = AudioMixer()
        self.channel_ms_avg = 0.0
        self.retunes = 0

    def set_park(self, channels: dict, muted: dict, center_hz: int | None,
                 am_settings: dict | None = None) -> None:
        with self._chan_lock:
            if am_settings is not None:
                self._am_settings = dict(am_settings)
            self._channels = dict(channels)
            self._muted = dict(muted)
            self._center = None if center_hz is None else int(center_hz)
            self._dirty = True

    def set_channels(self, channels: dict, muted: dict) -> None:   # compatibility
        self.set_park(channels, muted, self._center)

    def set_muted(self, key, muted: bool) -> None:
        with self._chan_lock:
            self._muted[key] = bool(muted)
            self._dirty = True

    def run(self) -> None:  # DSP thread
        device = None
        reader = None
        try:
            lib = self.library_factory()
            if lib.device_count() <= 0:
                raise RtlSdrError("No RTL-SDR dongle found.")
            device = lib.open(0)
            device.set_sample_rate(FS_IN)
            device.set_gain(*self._gain)
            channelizer = None
            in_range: dict = {}
            names: dict = {}
            snrs: dict = {}
            applied_center = None
            last_status = 0.0
            reader_started = False
            while not self._stop.is_set():
                with self._chan_lock:
                    dirty = self._dirty
                    self._dirty = False
                    channels = dict(self._channels)
                    muted = dict(self._muted)
                    center = self._center
                    am_settings = dict(self._am_settings)
                if dirty and channels and center is not None:
                    in_range = {k: in_window(f, center, self.dongle)
                                for k, (f, _m) in channels.items()}
                    inside = {k: v for k, v in channels.items() if in_range[k]}
                    if center != applied_center or channelizer is None:
                        device.set_center_freq(center)
                        if applied_center is not None:
                            self.retunes += 1
                        applied_center = center
                        self.queue.clear()
                    channelizer = Channelizer(center, inside, am_settings=am_settings, muted=muted,
                                              previous=channelizer,
                                              usable_hz=getattr(device, "usable_hz", None))
                    if not reader_started:
                        device.reset_buffer()
                        reader = self._start_reader(device)
                        reader_started = True
                if channelizer is None:
                    time.sleep(0.1)
                    continue
                raw = self.queue.get(0.25)
                if raw is None:
                    if reader_started and self._reader_done.is_set():
                        raise self._stream_error()
                    continue
                t0 = time.perf_counter()
                iq = raw if not isinstance(raw, (bytes, bytearray)) else iq_from_u8(raw)
                results = channelizer.process(iq)
                mix = []
                for key, res in results.items():
                    snrs[key] = res["snr"]
                    if res["rds"] is not None and res["rds"].ps:
                        names[key] = res["rds"].ps
                    # AM audio is None unless playing (or fading out after a mute)
                    if res["audio"] is not None and (key in channelizer.am or not muted.get(key, True)):
                        mix.append(res["audio"])
                if self.audio_write is not None and mix:
                    self.audio_write(self.mixer.mix(mix))
                ms = (time.perf_counter() - t0) * 1000
                self.chunks += 1
                self.dsp_ms_avg = ms if self.chunks == 1 else 0.9 * self.dsp_ms_avg + 0.1 * ms
                now = time.monotonic()
                if now - last_status >= self.STATUS_INTERVAL_S:
                    last_status = now
                    self.status_ready.emit({
                        k: {"snr": snrs.get(k, 0.0) if in_range.get(k) else 0.0,
                            "in_range": bool(in_range.get(k)),
                            "state": "live" if in_range.get(k) else "out",
                            "name": names.get(k, "")}
                        for k, v in channels.items()})
        except RtlSdrError as exc:
            self.failed.emit(self.generation, str(exc))
        except Exception as exc:
            self.failed.emit(self.generation, f"The SDR stopped: {exc}")
        finally:
            self._stop.set()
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
