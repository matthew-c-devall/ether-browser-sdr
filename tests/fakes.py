"""Test doubles for librtlsdr: a fake ctypes DLL and a fake RtlSdrLibrary."""

import ctypes

import numpy as np

from modules.wbfm import WbfmTestSignal

R820T_GAINS = [0, 9, 14, 27, 37, 77, 87, 125, 144, 157, 166, 197, 207, 229, 254,
               280, 297, 328, 338, 364, 372, 386, 402, 421, 434, 439, 445, 480, 496]


class _Fn:
    """Callable with settable argtypes/restype, like a ctypes function pointer."""

    def __init__(self, impl):
        self.impl = impl
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.impl(*args)


class FakeCDLL:
    """Behaves like ctypes.CDLL('rtlsdr.dll') for the calls our wrapper makes."""

    def __init__(self, devices=1, open_error=0, missing=(), signal=None):
        self.calls = []
        self.devices = devices
        self.open_error = open_error
        self.signal = signal or WbfmTestSignal()
        impls = {
            "rtlsdr_get_device_count": lambda: self.devices,
            "rtlsdr_get_device_name": lambda i: b"Generic RTL2832U OEM",
            "rtlsdr_get_device_usb_strings": self._usb_strings,
            "rtlsdr_open": self._open,
            "rtlsdr_close": lambda dev: self._log("close") or 0,
            "rtlsdr_set_sample_rate": lambda dev, hz: self._log("rate", hz) or 0,
            "rtlsdr_get_sample_rate": lambda dev: 1_920_000,
            "rtlsdr_set_center_freq": lambda dev, hz: self._log("freq", hz) or 0,
            "rtlsdr_get_center_freq": lambda dev: 0,
            "rtlsdr_set_freq_correction": lambda dev, ppm: 0,
            "rtlsdr_get_tuner_type": lambda dev: 6,
            "rtlsdr_get_tuner_gains": self._gains,
            "rtlsdr_set_tuner_gain_mode": lambda dev, m: self._log("gain_mode", m) or 0,
            "rtlsdr_set_tuner_gain": lambda dev, g: self._log("gain", g) or 0,
            "rtlsdr_get_tuner_gain": lambda dev: 0,
            "rtlsdr_set_agc_mode": lambda dev, m: self._log("agc", m) or 0,
            "rtlsdr_reset_buffer": lambda dev: self._log("reset") or 0,
            "rtlsdr_read_sync": self._read_sync,
            "rtlsdr_read_async": self._read_async,
            "rtlsdr_cancel_async": self._cancel_async,
        }
        self._cancel = False
        for name, impl in impls.items():
            if name not in missing:
                setattr(self, name, _Fn(impl))

    def _log(self, *entry):
        self.calls.append(entry)

    def _usb_strings(self, index, m, p, s):
        m.value, p.value, s.value = b"RTLSDRBlog", b"Blog V4", b"00000001"
        return 0

    def _open(self, handle_ref, index):
        if self.open_error:
            return self.open_error
        handle_ref._obj.value = 0x1234
        self._log("open", index)
        return 0

    def _gains(self, dev, arr):
        if arr is not None:
            for i, g in enumerate(R820T_GAINS):
                arr[i] = g
        return len(R820T_GAINS)

    def _read_async(self, dev, cb, ctx, buf_num, buf_len):
        """Like librtlsdr: call cb(buf, len, ctx) from this thread until cancelled."""
        import time
        self._cancel = False
        self._log("read_async", buf_num, buf_len)
        buf = (ctypes.c_ubyte * buf_len)()
        while not self._cancel:
            data = self.signal.block_u8(buf_len // 2)
            ctypes.memmove(buf, data, len(data))
            cb(ctypes.addressof(buf), buf_len, ctx)
            time.sleep(0.004)
        return 0

    def _cancel_async(self, dev):
        self._cancel = True
        self._log("cancel_async")
        return 0

    def _read_sync(self, dev, buf, length, n_read_ref):
        data = self.signal.block_u8(length // 2)
        ctypes.memmove(buf, data, len(data))
        n_read_ref._obj.value = len(data)
        return 0


class FakeDevice:
    def __init__(self, signal, paced=False):
        self.signal = signal
        self.paced = paced  # block for the real duration of each read, like a dongle
        self.freqs = []
        self.gains = []
        self.closed = False

    def set_sample_rate(self, hz): self.rate = hz
    def tuner_name(self): return "R828D (RTL-SDR Blog V4)"
    def tuner_gains_db(self): return [g / 10 for g in R820T_GAINS]
    def set_center_freq(self, hz): self.freqs.append(hz)
    def reset_buffer(self): pass
    def cancel_async(self): pass

    def set_gain(self, auto, db):
        self.gains.append((auto, db))
        return None if auto else db

    def read_iq(self, n):
        if self.paced:
            import time
            # Synthesizing FM costs more than real time, so paced reads replay one block.
            if getattr(self, "_cached", None) is None or len(self._cached) != n:
                self._cached = self.signal.block(n)
            time.sleep(n / 1_920_000)
            return self._cached
        return self.signal.block(n)

    def close(self): self.closed = True


class FakeLibrary:
    """Stands in for RtlSdrLibrary in worker / tab tests."""

    def __init__(self, devices=1, signal=None, fail_open=None, paced=False):
        self.devices = devices
        self.path = None
        self.device = FakeDevice(signal or WbfmTestSignal(noise=0.02), paced)
        self.fail_open = fail_open

    def device_count(self): return self.devices
    def device_name(self, i=0): return "Fake RTL-SDR"

    def open(self, index=0):
        if self.fail_open:
            from modules.rtlsdr_source import RtlSdrError
            raise RtlSdrError(self.fail_open)
        return self.device


def silent_block(n):
    return np.zeros(n, np.complex64)
