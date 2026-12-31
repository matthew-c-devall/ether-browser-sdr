"""v3.8.8 (Part B): Multi-SDR backends, fallback DLL loading, resampler, and SDR Setup tests."""

from __future__ import annotations

import ctypes
import io
import struct
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from modules import driver_install as di
from modules import rtlsdr_source as rs
from modules import sdr_backends as sb
from modules import sdr_devices as sd
from modules.settings import Settings
from modules.wbfm import FS_IN


def _fake_pe(machine: int = 0x8664) -> bytes:
    """Minimal valid Windows PE header (x64 = 0x8664, x86 = 0x14C)."""
    buf = bytearray(0x80)
    buf[0:2] = b"MZ"
    buf[0x3C:0x40] = (0x40).to_bytes(4, "little")
    buf[0x40:0x44] = b"PE\0\0"
    buf[0x44:0x46] = machine.to_bytes(2, "little")
    return bytes(buf)


class _FakeSettings:
    def __init__(self, **initial) -> None:
        self.data = dict(initial)

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value
        return True


# ---------------------------------------------------------------------------
# Fake C libraries for Airspy R2/Mini, Airspy HF+, HackRF One, and SDRplay
# ---------------------------------------------------------------------------



class _CFunc:
    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _FakeCDLLBase:
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)

    def _wrap_c_methods(self):
        for name in dir(self):
            if name.startswith("_"):
                continue
            val = getattr(self, name)
            if callable(val) and not isinstance(val, _CFunc):
                setattr(self, name, _CFunc(val))


class _FakeAirspyCDLL(_FakeCDLLBase):
    def __init__(self, count: int = 1, open_ret: int = 0, rates=(2_500_000, 10_000_000),
                 unplug_after_chunks: int | None = None) -> None:
        self.count = count
        self.open_ret = open_ret
        self.rates = list(rates)
        self.unplug_after_chunks = unplug_after_chunks
        self.freq = 0
        self.rate = 0
        self.gain = -1
        self.bias = 0
        self.streaming = False
        self.closed = False
        self._thread: threading.Thread | None = None
        self._wrap_c_methods()

    def airspy_list_devices(self, buf, max_count):
        n = min(self.count, max_count)
        for i in range(n):
            buf[i] = 0x1122334455667780 + i
        return n

    def airspy_open_sn(self, handle_ptr, sn):
        if self.open_ret != 0:
            return self.open_ret
        handle_ptr._obj.value = 0xA101
        return 0

    def airspy_open(self, handle_ptr):
        return self.airspy_open_sn(handle_ptr, 0)

    def airspy_close(self, dev):
        self.closed = True
        self.streaming = False
        return 0

    def airspy_get_samplerates(self, dev, buf_ptr, length):
        if length == 0:
            buf_ptr._obj.value = len(self.rates)
            return 0
        for i, r in enumerate(self.rates[:length]):
            buf_ptr[i] = r
        return 0

    def airspy_set_samplerate(self, dev, rate):
        self.rate = int(rate)
        return 0

    def airspy_set_sample_type(self, dev, stype):
        return 0

    def airspy_set_freq(self, dev, hz):
        self.freq = int(hz)
        return 0

    def airspy_set_linearity_gain(self, dev, val):
        self.gain = int(val)
        return 0

    def airspy_set_rf_bias(self, dev, val):
        self.bias = int(val)
        return 0

    def airspy_board_id_read(self, dev, out_ptr):
        out_ptr._obj.value = 0
        return 0

    def airspy_board_id_name(self, bid):
        return b"AIRSPY"

    def airspy_is_streaming(self, dev):
        return 1 if self.streaming else 0

    def airspy_start_rx(self, dev, cb, ctx):
        self.streaming = True

        def _feed():
            n = 2048
            iq = (np.ones(n * 2, dtype=np.float32) * 0.25)
            buf = iq.ctypes.data
            sent = 0
            while self.streaming:
                tr = sb.AirspyTransfer(
                    device=dev, ctx=None, samples=buf,
                    sample_count=n, dropped_samples=0,
                    sample_type=sb.AIRSPY_SAMPLE_FLOAT32_IQ,
                )
                if cb(ctypes.byref(tr)) != 0:
                    break
                sent += 1
                if self.unplug_after_chunks is not None and sent >= self.unplug_after_chunks:
                    self.streaming = False
                    break
                time.sleep(0.005)

        self._thread = threading.Thread(target=_feed, daemon=True)
        self._thread.start()
        return 0

    def airspy_stop_rx(self, dev):
        self.streaming = False
        if self._thread is not None:
            self._thread.join(1.0)
        return 0


class _FakeAirspyHfCDLL(_FakeCDLLBase):
    def __init__(self, count: int = 1, open_ret: int = 0, rates=(768_000, 384_000),
                 unplug_after_chunks: int | None = None) -> None:
        self.count = count
        self.open_ret = open_ret
        self.rates = list(rates)
        self.unplug_after_chunks = unplug_after_chunks
        self.freq = 0
        self.rate = 0
        self.agc = -1
        self.att = -1
        self.streaming = False
        self.closed = False
        self._thread: threading.Thread | None = None
        self._wrap_c_methods()

    def airspyhf_list_devices(self, buf, max_count):
        n = min(self.count, max_count)
        for i in range(n):
            buf[i] = 0x2233445566778800 + i
        return n

    def airspyhf_open_sn(self, handle_ptr, sn):
        if self.open_ret != 0:
            return self.open_ret
        handle_ptr._obj.value = 0xB201
        return 0

    def airspyhf_open(self, handle_ptr):
        return self.airspyhf_open_sn(handle_ptr, 0)

    def airspyhf_close(self, dev):
        self.closed = True
        self.streaming = False
        return 0

    def airspyhf_get_samplerates(self, dev, buf_ptr, length):
        if length == 0:
            buf_ptr._obj.value = len(self.rates)
            return 0
        for i, r in enumerate(self.rates[:length]):
            buf_ptr[i] = r
        return 0

    def airspyhf_set_samplerate(self, dev, rate):
        self.rate = int(rate)
        return 0

    def airspyhf_set_freq(self, dev, hz):
        self.freq = int(hz)
        return 0

    def airspyhf_set_hf_agc(self, dev, val):
        self.agc = int(val)
        return 0

    def airspyhf_set_hf_att(self, dev, val):
        self.att = int(val)
        return 0

    def airspyhf_is_streaming(self, dev):
        return 1 if self.streaming else 0

    def airspyhf_start(self, dev, cb, ctx):
        self.streaming = True

        def _feed():
            n = 1024
            iq = (np.ones(n * 2, dtype=np.float32) * 0.5)
            buf = iq.ctypes.data
            sent = 0
            while self.streaming:
                tr = sb.AirspyHfTransfer(
                    device=dev, ctx=None, samples=buf,
                    sample_count=n, dropped_samples=0,
                )
                if cb(ctypes.byref(tr)) != 0:
                    break
                sent += 1
                if self.unplug_after_chunks is not None and sent >= self.unplug_after_chunks:
                    self.streaming = False
                    break
                time.sleep(0.005)

        self._thread = threading.Thread(target=_feed, daemon=True)
        self._thread.start()
        return 0

    def airspyhf_stop(self, dev):
        self.streaming = False
        if self._thread is not None:
            self._thread.join(1.0)
        return 0


class _FakeHackRfCDLL(_FakeCDLLBase):
    def __init__(self, count: int = 1, open_ret: int = 0,
                 unplug_after_chunks: int | None = None) -> None:
        self.count = count
        self.open_ret = open_ret
        self.unplug_after_chunks = unplug_after_chunks
        self.freq = 0
        self.rate = 0.0
        self.lna = -1
        self.vga = -1
        self.amp = -1
        self.bias = 0
        self.streaming = False
        self.closed = False
        self._thread: threading.Thread | None = None
        self._wrap_c_methods()

    def hackrf_init(self):
        return 0

    def hackrf_exit(self):
        return 0

    def hackrf_device_list(self):
        sns = (ctypes.c_char_p * max(1, self.count))()
        for i in range(self.count):
            sns[i] = f"000000000000000{i}".encode("ascii")
        dl = sb.HackRfDeviceList(
            serial_numbers=sns, usb_board_ids=None, usb_device_index=None,
            devicecount=self.count, usb_devices=None, usb_devicecount=self.count,
        )
        self._keep_sns = sns
        self._keep_dl = dl
        return ctypes.pointer(dl)

    def hackrf_device_list_free(self, dl):
        return None

    def hackrf_open(self, handle_ptr):
        if self.open_ret != 0:
            return self.open_ret
        handle_ptr._obj.value = 0xC301
        return 0

    def hackrf_close(self, dev):
        self.closed = True
        self.streaming = False
        return 0

    def hackrf_set_sample_rate(self, dev, rate):
        self.rate = float(rate)
        return 0

    def hackrf_set_freq(self, dev, hz):
        self.freq = int(hz)
        return 0

    def hackrf_set_lna_gain(self, dev, val):
        self.lna = int(val)
        return 0

    def hackrf_set_vga_gain(self, dev, val):
        self.vga = int(val)
        return 0

    def hackrf_set_amp_enable(self, dev, val):
        self.amp = int(val)
        return 0

    def hackrf_set_antenna_enable(self, dev, val):
        self.bias = int(val)
        return 0

    def hackrf_is_streaming(self, dev):
        return 1 if self.streaming else 0

    def hackrf_start_rx(self, dev, cb, ctx):
        self.streaming = True

        def _feed():
            raw = (np.ones(4096, dtype=np.int8) * 32)
            sent = 0
            while self.streaming:
                tr = sb.HackRfTransfer(
                    device=dev, buffer=raw.ctypes.data,
                    buffer_length=len(raw), valid_length=len(raw),
                    rx_ctx=None, tx_ctx=None,
                )
                if cb(ctypes.byref(tr)) != 0:
                    break
                sent += 1
                if self.unplug_after_chunks is not None and sent >= self.unplug_after_chunks:
                    self.streaming = False
                    break
                time.sleep(0.005)

        self._thread = threading.Thread(target=_feed, daemon=True)
        self._thread.start()
        return 0

    def hackrf_stop_rx(self, dev):
        self.streaming = False
        if self._thread is not None:
            self._thread.join(1.0)
        return 0


class _FakeSdrPlayCDLL(_FakeCDLLBase):
    def __init__(self, count: int = 1, select_ret: int = 0, api_ver: float = 3.15,
                 unplug_after_chunks: int | None = None) -> None:
        self.count = count
        self.select_ret = select_ret
        self.api_ver = api_ver
        self.unplug_after_chunks = unplug_after_chunks
        self.dev_params = sb.SdrPlayDevParamsT()
        self.rx_a = sb.SdrPlayRxChannelParamsT()
        self.params = sb.SdrPlayDeviceParamsT(
            devParams=ctypes.pointer(self.dev_params),
            rxChannelA=ctypes.pointer(self.rx_a),
            rxChannelB=None,
        )
        self.updates: list[int] = []
        self.inits = 0
        self.events: list[tuple[int, int]] = []     # (event id, first int of its params) to send
        self.released = False
        self.streaming = False
        self._thread: threading.Thread | None = None
        self._wrap_c_methods()

    def sdrplay_api_Open(self):
        return 0

    def sdrplay_api_Close(self):
        return 0

    def sdrplay_api_ApiVersion(self, ver_ptr):
        ver_ptr._obj.value = self.api_ver
        return 0

    def sdrplay_api_LockDeviceApi(self):
        return 0

    def sdrplay_api_UnlockDeviceApi(self):
        return 0

    def sdrplay_api_GetDevices(self, arr, count_ptr, max_devs):
        n = min(self.count, max_devs)
        for i in range(n):
            arr[i].SerNo = f"200102030{i}".encode("ascii")
            arr[i].hwVer = 255  # RSP1A
            arr[i].valid = 1
        count_ptr._obj.value = n
        return 0

    def sdrplay_api_SelectDevice(self, dev_ptr):
        if self.select_ret != 0:
            return self.select_ret
        dev_ptr._obj.dev = 0xD401
        return 0

    def sdrplay_api_ReleaseDevice(self, dev_ptr):
        self.released = True
        return 0

    def sdrplay_api_GetDeviceParams(self, dev, params_ptr):
        params_ptr._obj.contents = self.params
        return 0

    def sdrplay_api_Update(self, dev, tuner, reason, ext):
        self.updates.append(int(reason))
        return 0

    def sdrplay_api_Init(self, dev, cbs_ptr, ctx):
        cbs = cbs_ptr._obj
        self.inits += 1
        self.streaming = True

        def _feed():
            for event_id, value in self.events:
                param = ctypes.c_int(value)
                cbs.EventCbFn(event_id, 1, ctypes.addressof(param), None)
            n = 1024
            xi = (ctypes.c_short * n)(*([8192] * n))
            xq = (ctypes.c_short * n)(*([-4096] * n))
            sent = 0
            while self.streaming:
                cbs.StreamACbFn(xi, xq, None, n, 0, None)
                sent += 1
                if self.unplug_after_chunks is not None and sent >= self.unplug_after_chunks:
                    self.streaming = False
                    cbs.EventCbFn(sb.SDRPLAY_EVENT_DEVICE_REMOVED, 1, None, None)
                    break
                time.sleep(0.005)

        self._thread = threading.Thread(target=_feed, daemon=True)
        self._thread.start()
        return 0

    def sdrplay_api_Uninit(self, dev):
        self.streaming = False
        if self._thread is not None:
            self._thread.join(1.0)
        return 0


# ---------------------------------------------------------------------------
# 1. Part A gap fix: fallback across multiple candidate rtlsdr.dll copies
# ---------------------------------------------------------------------------


class FallbackLoadTests(unittest.TestCase):
    def test_rtlsdr_skips_broken_earlier_copy_and_uses_later_copy(self):
        from tests.fakes import FakeCDLL
        bad = Path("/tmp/fake_bad_rtlsdr.dll")
        good = Path("/tmp/fake_good_rtlsdr.dll")
        calls = []

        def fake_loader(p):
            calls.append(p)
            if p == str(bad):
                raise OSError("bad image (32-bit)")
            return FakeCDLL()

        lib = rs.RtlSdrLibrary.load(
            loader=fake_loader,
            candidates_finder=lambda: [bad, good],
        )
        self.assertEqual(calls, [str(bad), str(good)])
        self.assertEqual(lib.path, good)
        self.assertEqual(len(lib.skipped_paths), 1)
        self.assertEqual(lib.skipped_paths[0][0], bad)

        res = sd.RtlSdrBackend(
            loader=fake_loader,
            candidates_finder=lambda: [bad, good],
        ).probe()
        self.assertEqual(res.state, sd.READY)
        self.assertEqual(res.library_path, good)
        self.assertIn(str(good), res.detail)
        self.assertIn("Skipped earlier copies", res.detail)

    def test_rtlsdr_all_copies_fail_reports_all(self):
        bad1 = Path("/tmp/bad1_rtlsdr.dll")
        bad2 = Path("/tmp/bad2_rtlsdr.dll")

        def fail_loader(p):
            raise OSError(f"cannot load {p}")

        with self.assertRaises(rs.RtlSdrError) as ctx:
            rs.RtlSdrLibrary.load(loader=fail_loader, candidates_finder=lambda: [bad1, bad2])
        self.assertIn("Found 2 copies", str(ctx.exception))
        self.assertIn("bad1_rtlsdr.dll", str(ctx.exception))
        self.assertIn("bad2_rtlsdr.dll", str(ctx.exception))


# ---------------------------------------------------------------------------
# 2. Sample format conversions & StreamingResampler
# ---------------------------------------------------------------------------


class SampleAndResamplerTests(unittest.TestCase):
    def test_iq_from_f32(self):
        raw = np.array([0.5, -0.25, -1.0, 0.75], dtype=np.float32).tobytes()
        iq = sb.iq_from_f32(raw)
        self.assertEqual(iq.dtype, np.complex64)
        np.testing.assert_allclose(iq, [0.5 - 0.25j, -1.0 + 0.75j], atol=1e-6)

    def test_iq_from_s8(self):
        raw = np.array([64, -64, 127, -128], dtype=np.int8).tobytes()
        iq = sb.iq_from_s8(raw)
        self.assertEqual(iq.dtype, np.complex64)
        np.testing.assert_allclose(iq[0], 0.5 - 0.5j, atol=1e-5)
        np.testing.assert_allclose(iq[1], 127 / 128 - 1.0j, atol=1e-5)

    def test_iq_from_i16_split(self):
        xi = np.array([16384, -32768], dtype=np.int16)
        xq = np.array([-8192, 0], dtype=np.int16)
        iq = sb.iq_from_i16_split(xi, xq)
        self.assertEqual(iq.dtype, np.complex64)
        np.testing.assert_allclose(iq, [0.5 - 0.25j, -1.0 + 0.0j], atol=1e-5)

    def test_resampler_downsample_and_upsample(self):
        # Downsample 2.5 Msps -> 1.92 Msps (Airspy R2)
        r_down = sb.StreamingResampler(2_500_000, FS_IN)
        t = np.arange(25_000, dtype=np.float64) / 2_500_000
        tone = np.exp(2j * np.pi * 100_000 * t).astype(np.complex64)
        out = np.concatenate([r_down.process(tone[:12_500]), r_down.process(tone[12_500:])])
        expected_n = int(round(25_000 * FS_IN / 2_500_000))
        self.assertAlmostEqual(len(out), expected_n, delta=5)
        self.assertEqual(out.dtype, np.complex64)

        # Upsample 768 ksps -> 1.92 Msps (Airspy HF+)
        r_up = sb.StreamingResampler(768_000, FS_IN)
        x = np.ones(7680, dtype=np.complex64) * (0.3 + 0.4j)
        out_up = r_up.process(x)
        self.assertAlmostEqual(len(out_up), 19_200, delta=5)
        np.testing.assert_allclose(out_up[10:-10], 0.3 + 0.4j, atol=1e-4)

        # Passthrough
        r_pass = sb.StreamingResampler(FS_IN, FS_IN)
        self.assertTrue(r_pass.passthrough)
        self.assertIs(r_pass.process(x), x)

    @staticmethod
    def _tone_through(fs_in, hz, sizes):
        r = sb.StreamingResampler(fs_in, FS_IN)
        x = np.exp(2j * np.pi * hz / fs_in * np.arange(sum(sizes))).astype(np.complex64)
        parts, at = [], 0
        for n in sizes:
            parts.append(r.process(x[at:at + n]))
            at += n
        return np.concatenate(parts)

    def test_resampler_is_continuous_across_blocks(self):
        """One input sample used to be skipped at every block join (36 deg at 250 kHz)."""
        for fs_in in (768_000, 912_000, 2_000_000, 2_500_000, 3_000_000, 10_000_000):
            whole = self._tone_through(fs_in, 250_000, [60_000])
            split = self._tone_through(fs_in, 250_000, [16_384, 1, 999, 20_000, 22_616])
            self.assertEqual(len(whole), len(split))
            np.testing.assert_allclose(split, whole, atol=1e-5)
            n = np.arange(len(whole))
            phase = np.unwrap(np.angle(whole * np.exp(-2j * np.pi * 250_000 / FS_IN * n)))[500:]
            self.assertLess(np.ptp(phase), 0.01, fs_in)

    def test_resampler_has_no_ghost_stations(self):
        for fs_in, hz in ((2_500_000, 800_000), (2_500_000, 1_150_000), (3_000_000, 800_000),
                          (10_000_000, 1_150_000), (768_000, 300_000)):
            y = self._tone_through(fs_in, hz, [200_000])[1000:33_768]
            w = np.blackman(len(y))
            db = 20 * np.log10(np.abs(np.fft.fft(y * w)) / w.sum() + 1e-12)
            if hz < FS_IN / 2:
                k = int(round(hz / FS_IN * len(y)))
                self.assertGreater(db[k - 2:k + 3].max(), -1.0, (fs_in, hz))
                db[k - 8:k + 9] = -200
            self.assertLess(db.max(), -60.0, (fs_in, hz))


# ---------------------------------------------------------------------------
# 3. Non-RTL backend tests (states, tuning limits, gain, streaming, unplug)
# ---------------------------------------------------------------------------


class AirspyBackendTests(unittest.TestCase):
    def tearDown(self):
        sb.AirspyLibrary._in_use.clear()

    def test_all_five_states(self):
        self.assertEqual(sd.AirspyBackend(candidates_finder=lambda: []).probe().state, sd.DRIVER_MISSING)
        self.assertEqual(
            sd.AirspyBackend(
                candidates_finder=lambda: [Path("/tmp/a.dll")],
                loader=lambda _p: (_ for _ in ()).throw(OSError("bad")),
            ).probe().state,
            sd.DRIVER_LOAD_FAILED,
        )
        self.assertEqual(
            sd.AirspyBackend(
                candidates_finder=lambda: [Path("/tmp/a.dll")],
                loader=lambda _p: _FakeAirspyCDLL(count=0),
            ).probe().state,
            sd.NO_DEVICE,
        )
        self.assertEqual(
            sd.AirspyBackend(
                candidates_finder=lambda: [Path("/tmp/a.dll")],
                loader=lambda _p: _FakeAirspyCDLL(count=1, open_ret=-1000),
            ).probe().state,
            sd.OPEN_FAILED,
        )
        res = sd.AirspyBackend(
            candidates_finder=lambda: [Path("/tmp/a.dll")],
            loader=lambda _p: _FakeAirspyCDLL(count=1),
        ).probe()
        self.assertEqual(res.state, sd.READY)
        self.assertTrue(res.experimental)

    def test_tuning_gain_bias_stream_and_unplug(self):
        fake = _FakeAirspyCDLL(count=1)
        lib = sb.AirspyLibrary(fake, Path("/tmp/airspy.dll"))
        dev = lib.open(0)
        dev.set_sample_rate(FS_IN)
        self.assertEqual(fake.rate, 2_500_000)
        self.assertEqual(dev.sample_rate(), FS_IN)
        # FM works, AM below 24 MHz fails honestly
        dev.set_center_freq(97_900_000)
        self.assertEqual(fake.freq, 97_900_000)
        with self.assertRaises(rs.RtlSdrError) as ctx:
            dev.set_center_freq(1_090_000)
        self.assertIn("24", str(ctx.exception))
        # Gain & bias-tee
        self.assertEqual(dev.set_gain(False, 34.0), 34.5)
        self.assertEqual(fake.gain, 15)
        dev.set_gain(False, 49.6)               # the top of the UI's slider
        self.assertEqual(fake.gain, 21)
        self.assertIsNone(dev.set_gain(True, 0.0))
        self.assertEqual(fake.gain, 12)
        self.assertTrue(dev.supports_bias_tee)
        self.assertFalse(dev.supports_ppm)
        dev.set_bias_tee(True)
        self.assertEqual(fake.bias, 1)
        # Streaming
        iq = dev.read_iq(1024)
        self.assertEqual(len(iq), 1024)
        self.assertEqual(iq.dtype, np.complex64)
        dev.close()
        self.assertEqual(fake.bias, 0)  # safety: bias-tee off on close

        # Unplugging raises RtlSdrError
        unplug_fake = _FakeAirspyCDLL(count=1, unplug_after_chunks=2)
        dev2 = sb.AirspyLibrary(unplug_fake, Path("/tmp/airspy.dll")).open(0)
        chunks = []
        with self.assertRaises(rs.RtlSdrError):
            dev2.read_async(chunks.append)
        self.assertGreaterEqual(len(chunks), 1)
        dev2.close()

    def test_stop_is_never_called_from_the_callback(self):
        fake = _FakeAirspyCDLL()
        callers = []
        stop = fake.airspy_stop_rx
        fake.airspy_stop_rx = _CFunc(lambda d: (callers.append(threading.current_thread()), stop(d))[1])
        dev = sb.AirspyLibrary(fake).open(0)
        self.assertEqual(len(dev.read_iq(1024)), 1024)
        self.assertEqual(callers, [threading.current_thread()])     # once, by the reader
        dev.close()

    def test_auto_gain_follows_the_signal(self):
        fake = _FakeAirspyCDLL()
        dev = sb.AirspyLibrary(fake).open(0)
        self.assertTrue(dev.supports_auto_gain)
        dev.AUTO_INTERVAL_S = 0.0
        dev.set_gain(True)
        for peak, level in ((0.3, 13), (0.7, 13), (0.95, 12), (0.0, 12)):
            dev._peak = peak
            dev._service_gain()
            self.assertEqual(fake.gain, level, peak)
        for _ in range(12):
            dev._peak = 0.1
            dev._service_gain()
        self.assertEqual(fake.gain, sb.AIRSPY_AUTO_MAX_LEVEL)
        dev.set_gain(False, 0.0)
        dev._peak = 0.1
        dev._service_gain()
        self.assertEqual(fake.gain, 0)          # manual gain is left alone
        dev.close()

    def test_overload_is_visible_to_the_clip_meter(self):
        from modules.fm_reception import CLIP_LIMIT, clip_fraction
        dev = sb.AirspyLibrary(_FakeAirspyCDLL()).open(0)
        for level, overloaded in ((0.25, False), (0.40, True)):
            iq = np.full(2000, level, dtype=np.float32)
            tr = sb.AirspyTransfer(samples=iq.ctypes.data, sample_count=1000,
                                   sample_type=sb.AIRSPY_SAMPLE_FLOAT32_IQ)
            dev._resampler = sb.StreamingResampler(FS_IN, FS_IN)
            self.assertEqual(clip_fraction(dev._convert_transfer(tr)) > CLIP_LIMIT, overloaded)
        dev.close()

    def test_own_radio_stays_listed_while_open(self):
        fake = _FakeAirspyCDLL()
        lib = sb.AirspyLibrary(fake)
        dev = lib.open(0)
        fake.count = 0                          # libairspy leaves out a radio that is in use
        self.assertEqual(lib.device_count(), 1)
        self.assertIn("1122334455667780", lib.device_name(0))
        with self.assertRaises(rs.RtlSdrError) as ctx:
            lib.open(0)
        self.assertIn("already in use", str(ctx.exception))
        dev.close()
        self.assertEqual(lib.device_count(), 0)


class AirspyHfBackendTests(unittest.TestCase):
    def tearDown(self):
        sb.AirspyHfLibrary._in_use.clear()

    def test_states_tuning_gain_stream_unplug(self):
        self.assertEqual(sd.AirspyHfBackend(candidates_finder=lambda: []).probe().state, sd.DRIVER_MISSING)
        res = sd.AirspyHfBackend(
            candidates_finder=lambda: [Path("/tmp/hf.dll")],
            loader=lambda _p: _FakeAirspyHfCDLL(count=1),
        ).probe()
        self.assertEqual(res.state, sd.READY)
        self.assertTrue(res.experimental)

        fake = _FakeAirspyHfCDLL(count=1)
        dev = sb.AirspyHfLibrary(fake, Path("/tmp/hf.dll")).open(0)
        dev.set_sample_rate(FS_IN)
        self.assertEqual(fake.rate, 768_000)
        # Both AM and FM work; 45 MHz gap fails
        dev.set_center_freq(1_090_000)
        dev.set_center_freq(97_900_000)
        with self.assertRaises(rs.RtlSdrError):
            dev.set_center_freq(45_000_000)
        # Gain (AGC + attenuation): below 31 MHz only, on FM the radio sets its own
        self.assertIsNone(dev.set_gain(False, 36.0))
        self.assertIn("own gain", dev.gain_note_at(97_900_000))
        dev.set_center_freq(1_090_000)
        self.assertEqual(dev.gain_note_at(1_090_000), "")
        self.assertIsNone(dev.set_gain(True))
        self.assertEqual(fake.agc, 1)
        self.assertEqual(dev.set_gain(False, 36.0), 36.0)
        self.assertEqual(fake.agc, 0)
        self.assertEqual(fake.att, 2)  # (48 - 36) / 6
        self.assertFalse(dev.supports_bias_tee)
        self.assertFalse(dev.supports_ppm)
        # Streaming
        iq = dev.read_iq(1024)
        self.assertEqual(len(iq), 1024)
        dev.close()

        # Unplug
        dev2 = sb.AirspyHfLibrary(_FakeAirspyHfCDLL(count=1, unplug_after_chunks=2)).open(0)
        with self.assertRaises(rs.RtlSdrError):
            dev2.read_async(lambda _c: None)
        dev2.close()

    def test_blocks_are_long_enough_for_stereo_and_am_zoom(self):
        from modules.am_live import FINE_FFT
        dev = sb.AirspyHfLibrary(_FakeAirspyHfCDLL()).open(0)
        dev.set_sample_rate(FS_IN)
        chunks = []

        def take(iq):
            chunks.append(iq)
            if len(chunks) == 3:
                dev.cancel_async()

        dev.read_async(take)
        self.assertEqual(len(chunks), 3)
        for iq in chunks:
            self.assertGreaterEqual(len(iq), 4 * FINE_FFT - 512)
        self.assertLess(max(map(len, chunks)) / FS_IN, 0.070)
        dev.close()

    def test_agc_command_is_sent_only_on_a_change(self):
        fake = _FakeAirspyHfCDLL()
        sent = []
        fake.airspyhf_set_hf_agc = _CFunc(lambda _d, on: sent.append(int(on)) or 0)
        dev = sb.AirspyHfLibrary(fake).open(0)
        for auto, db in ((True, 0), (True, 0), (False, 48), (False, 42), (False, 36), (True, 0)):
            dev.set_gain(auto, db)
        self.assertEqual(sent, [1, 0, 1])
        self.assertEqual(fake.att, 2)
        dev.close()

    def test_stop_is_never_called_from_the_callback(self):
        fake = _FakeAirspyHfCDLL()
        callers = []
        stop = fake.airspyhf_stop
        fake.airspyhf_stop = _CFunc(lambda d: (callers.append(threading.current_thread()), stop(d))[1])
        dev = sb.AirspyHfLibrary(fake).open(0)
        dev.read_async(lambda _iq: dev.cancel_async())
        self.assertEqual(callers, [threading.current_thread()])     # once, by the reader
        dev.close()

    def test_scan_hops_share_one_stream(self):
        fake = _FakeAirspyHfCDLL()
        starts = []
        start = fake.airspyhf_start
        fake.airspyhf_start = _CFunc(lambda *a: (starts.append(1), start(*a))[1])
        dev = sb.AirspyHfLibrary(fake).open(0)
        dev.set_sample_rate(FS_IN)
        for hz in (800_000, 1_400_000):
            dev.set_center_freq(hz)
            self.assertEqual(len(dev.read_iq(1000)), 1000)
        self.assertEqual(len(starts), 1)
        dev.close()
        self.assertFalse(fake.streaming)
        self.assertTrue(fake.closed)

    def test_unplug_while_scanning(self):
        dev = sb.AirspyHfLibrary(_FakeAirspyHfCDLL(unplug_after_chunks=2)).open(0)
        with self.assertRaises(rs.RtlSdrError):
            dev.read_iq(1_000_000)
        dev.close()

    def test_own_radio_stays_listed_while_open(self):
        fake = _FakeAirspyHfCDLL()
        lib = sb.AirspyHfLibrary(fake)
        dev = lib.open(0)
        fake.count = 0                          # libairspyhf leaves out a radio that is in use
        self.assertEqual(lib.device_count(), 1)
        with self.assertRaises(rs.RtlSdrError) as ctx:
            lib.open(0)
        self.assertIn("already in use", str(ctx.exception))
        dev.close()
        self.assertEqual(lib.device_count(), 0)

    def test_empty_spectrum_does_not_count_as_noise_floor(self):
        from modules.live_fm import LiveFmPipeline
        rng = np.random.default_rng(1)
        n = 65_536
        noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.01
        noise = np.fft.fft(noise)
        noise[np.abs(np.fft.fftfreq(n, 1 / FS_IN)) > 400_000] = 0       # what an HF+ delivers
        tone = 0.2 * np.exp(2j * np.pi * 250_000 / FS_IN * np.arange(n))
        iq = (np.fft.ifft(noise) + tone).astype(np.complex64)
        full = tone + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.01
        snr = {}
        for name, x, usable in (("full", full, None), ("hf", iq, 748_000), ("old", iq, None)):
            p = LiveFmPipeline()
            p.set_usable(usable)
            snr[name] = p.process(x.astype(np.complex64), 97_900_000).snr_db
        self.assertAlmostEqual(snr["hf"], snr["full"], delta=1.5)
        self.assertGreater(snr["old"], snr["full"] + 20)
        from modules.multichannel import Channelizer        # Monitor measures its own SNR
        mon = {name: Channelizer(97_650_000, {"a": (97_900_000, "fm")}, usable_hz=usable
                                 ).channel_snr(x.astype(np.complex64))["a"]
               for name, x, usable in (("full", full, None), ("hf", iq, 748_000))}
        self.assertAlmostEqual(mon["hf"], mon["full"], delta=1.5)

    def test_scan_hops_fit_the_bandwidth(self):
        from modules import scanner as sc

        class Source:
            kind = "rtlsdr"
            usable_hz = None

            def __init__(self):
                self.centers = []

            def tune(self, c):
                self.centers.append(c)

            def spectrum(self):
                return np.full(sc.FFT_N, -90.0, np.float32)

        wide, narrow = Source(), Source()
        narrow.usable_hz = 748_000
        sc.quick_scan(wide)
        sc.quick_scan(narrow)
        self.assertEqual(wide.centers, sc.hop_centers())            # other radios: as before
        for ch in sc.FM_BAND.channels():
            self.assertLessEqual(min(abs(ch - c) for c in narrow.centers), 0.294 + 1e-6, ch)

    def test_monitor_window_follows_the_selected_radio(self):
        from unittest import mock
        from PySide6.QtWidgets import QApplication
        from modules.monitor import MonitorEngine
        app = QApplication.instance() or QApplication([])
        engine = MonitorEngine()
        engine._start_live = lambda: None
        engine.set_channels({"a": (97_100_000, "fm"), "b": (98_100_000, "fm")},
                            {"a": False, "b": True}, focus_key="a")
        self.assertTrue(engine.in_range("b"))
        with mock.patch.object(sd, "selected_backend_id", lambda *_a: "airspyhf"):
            engine.start("rtl")
        self.assertTrue(engine.in_range("a"))
        self.assertFalse(engine.in_range("b"))
        with mock.patch.object(sd, "selected_backend_id", lambda *_a: ""):
            engine.start("rtl")
        self.assertTrue(engine.in_range("b"))
        engine.stop()
        _ = app

    def test_fm_station_sits_whole_inside_the_bandwidth(self):
        from modules import scanner as sc
        from modules.multichannel import DongleSpec, park_center
        from modules.rtlsdr_worker import RtlSdrWorker
        from modules.wbfm import MAX_BANDWIDTH_HZ, OFFSET_HZ
        hz = 100_300_000
        offsets = {}
        for name, lib_cls, fake in (("hf", sb.AirspyHfLibrary, _FakeAirspyHfCDLL(
                rates=(912_000, 768_000), unplug_after_chunks=40)),
                ("hackrf", sb.HackRfLibrary, _FakeHackRfCDLL(unplug_after_chunks=2))):
            w = RtlSdrWorker(hz, library_factory=lambda c=lib_cls, f=fake: c(f, Path("/tmp/x.dll")))
            w.run()
            offsets[name] = hz - int(fake.freq)
            self.assertEqual(w.pipeline.offset_hz, offsets[name])   # what a recording notes down
        self.assertEqual(offsets, {"hf": 150_000, "hackrf": OFFSET_HZ})
        self.assertLessEqual(offsets["hf"] + MAX_BANDWIDTH_HZ / 2, sb.AIRSPYHF_USABLE_HZ / 2)
        with_hf = DongleSpec(usable_hz=748_000, offset_hz=150_000)
        self.assertAlmostEqual(hz - park_center(hz, [hz], with_hf), 150_000, delta=12_500)
        self.assertEqual(hz - park_center(hz, [hz]), OFFSET_HZ)

        class Source:
            fm_offset_hz = 150_000
            centers = []

            def tune(self, c):
                self.centers.append(c)

        sc.deep_dwell_live(Source(), 100.3, 0.0, None)
        self.assertAlmostEqual(Source.centers[0], 100.15)

    def test_gain_sweep_waits_for_the_radio_to_settle(self):
        from modules.rtlsdr_worker import ASYNC_BUFFERS, RtlSdrWorker
        w = RtlSdrWorker(1_090_000, library_factory=lambda: sb.AirspyHfLibrary(
            _FakeAirspyHfCDLL(unplug_after_chunks=100)))
        w.run()
        w.queue.clear()
        self.assertLess(w.budget_ms, 50)
        self.assertGreaterEqual(w._in_flight() * w.budget_ms, 400)
        w._gain_settle_s = 0.0                  # other radios: as before
        self.assertEqual(w._in_flight(), ASYNC_BUFFERS)

    def test_fm_tab_turns_manual_gain_off_and_says_why(self):
        from PySide6.QtWidgets import QApplication
        from modules.fm_tab import FmRadioTab
        from modules.rtlsdr_worker import RtlSdrWorker
        from rf_router import parse_address
        app = QApplication.instance() or QApplication([])
        notes = {}
        for hz in (97_900_000, 1_090_000):
            w = RtlSdrWorker(hz, library_factory=lambda: sb.AirspyHfLibrary(
                _FakeAirspyHfCDLL(unplug_after_chunks=2)))
            w.run()
            notes[hz] = w.caps["gain_note"]
        self.assertEqual(notes[1_090_000], "")
        tab = FmRadioTab(parse_address("rf.fm.97.9"), auto_start=False)
        tab.gain_auto_check.setChecked(False)
        self.assertTrue(tab.gain_slider.isEnabled())
        tab._set_caps({"gain_note": notes[97_900_000]})
        for w in (tab.gain_slider, tab.gain_auto_check, tab.optimize_gain_button):
            self.assertFalse(w.isEnabled())
            self.assertIn("own gain", w.toolTip())
        self.assertEqual(tab.gain_label.text(), "AGC")
        tab._set_caps({})
        for w in (tab.gain_slider, tab.gain_auto_check, tab.optimize_gain_button):
            self.assertTrue(w.isEnabled())
        tab.close()
        _ = app


class HackRfBackendTests(unittest.TestCase):
    def test_states_tuning_gain_bias_stream_unplug(self):
        self.assertEqual(sd.HackRfBackend(candidates_finder=lambda: []).probe().state, sd.DRIVER_MISSING)
        res = sd.HackRfBackend(
            candidates_finder=lambda: [Path("/tmp/hackrf.dll")],
            loader=lambda _p: _FakeHackRfCDLL(count=1),
        ).probe()
        self.assertEqual(res.state, sd.READY)
        self.assertTrue(res.experimental)

        fake = _FakeHackRfCDLL(count=1)
        dev = sb.HackRfLibrary(fake, Path("/tmp/hackrf.dll")).open(0)
        dev.set_sample_rate(FS_IN)
        self.assertEqual(fake.rate, 2_000_000.0)
        # FM and upper AM (>= 1 MHz) work; < 1 MHz fails honestly
        dev.set_center_freq(97_900_000)
        dev.set_center_freq(1_090_000)
        with self.assertRaises(rs.RtlSdrError) as ctx:
            dev.set_center_freq(700_000)
        self.assertIn("1 MHz", str(ctx.exception))
        # Gain split (amp stays off)
        applied = dev.set_gain(False, 36.0)
        self.assertEqual(applied, 36.0)
        self.assertEqual(fake.amp, 0)
        self.assertEqual(fake.lna + fake.vga, 36)
        self.assertTrue(dev.supports_bias_tee)
        self.assertFalse(dev.supports_ppm)
        dev.set_bias_tee(True)
        self.assertEqual(fake.bias, 1)
        iq = dev.read_iq(1024)
        self.assertEqual(len(iq), 1024)
        dev.close()
        self.assertEqual(fake.bias, 0)

        # Unplug
        dev2 = sb.HackRfLibrary(_FakeHackRfCDLL(count=1, unplug_after_chunks=2)).open(0)
        with self.assertRaises(rs.RtlSdrError):
            dev2.read_async(lambda _c: None)
        dev2.close()


class SdrPlayBackendTests(unittest.TestCase):
    def tearDown(self):
        sb.SdrPlayLibrary._in_use.clear()           # a failed test must not fail the others

    def test_states_tuning_gain_ppm_stream_unplug(self):
        self.assertEqual(sd.SdrPlayBackend(candidates_finder=lambda: []).probe().state, sd.DRIVER_MISSING)
        res = sd.SdrPlayBackend(
            candidates_finder=lambda: [Path("/tmp/sdrplay_api.dll")],
            loader=lambda _p: _FakeSdrPlayCDLL(count=1),
        ).probe()
        self.assertEqual(res.state, sd.READY)
        self.assertTrue(res.experimental)
        self.assertIn("RSP1A", res.devices[0])

        fake = _FakeSdrPlayCDLL(count=1)
        dev = sb.SdrPlayLibrary(fake, Path("/tmp/sdrplay_api.dll")).open(0)
        dev.set_sample_rate(FS_IN)
        # 3.84 Msps decimated by 2 in the API: exactly 1.92 Msps
        self.assertEqual(fake.dev_params.fsFreq.fsHz, 3_840_000.0)
        self.assertEqual(fake.rx_a.ctrlParams.decimation.enable, 1)
        self.assertEqual(fake.rx_a.ctrlParams.decimation.decimationFactor, 2)
        self.assertEqual(fake.rx_a.tunerParams.bwType, 1536)
        # Both AM and FM work; > 2 GHz fails
        dev.set_center_freq(700_000)
        dev.set_center_freq(97_900_000)
        with self.assertRaises(rs.RtlSdrError):
            dev.set_center_freq(2_500_000_000)
        # Gain (AGC + manual gRdB) & ppm
        self.assertIsNone(dev.set_gain(True))
        self.assertEqual(fake.rx_a.ctrlParams.agc.enable, sb.SDRPLAY_AGC_50HZ)
        self.assertEqual(dev.set_gain(False, 24.0), 24.0)
        self.assertEqual(fake.rx_a.ctrlParams.agc.enable, 0)
        self.assertEqual(fake.rx_a.tunerParams.gain.LNAstate, 5)    # 26 dB at 97.9 MHz
        self.assertEqual(fake.rx_a.tunerParams.gain.gRdB, 38)       # 26 + 38 = 88 - 24
        self.assertTrue(dev.supports_ppm)
        self.assertFalse(dev.supports_bias_tee)
        dev.set_freq_correction(-3)
        self.assertEqual(fake.dev_params.ppm, -3.0)
        iq = dev.read_iq(512)
        self.assertEqual(len(iq), 512)
        dev.close()
        self.assertTrue(fake.released)

        # Unplug via DeviceRemoved event
        dev2 = sb.SdrPlayLibrary(_FakeSdrPlayCDLL(count=1, unplug_after_chunks=2)).open(0)
        with self.assertRaises(rs.RtlSdrError) as ctx:
            dev2.read_async(lambda _c: None)
        self.assertIn("disconnected", str(ctx.exception))
        dev2.close()

    @staticmethod
    def _open(fake):
        dev = sb.SdrPlayLibrary(fake, Path("/tmp/sdrplay_api.dll")).open(0)
        dev.set_sample_rate(FS_IN)
        dev.set_center_freq(97_900_000)
        return dev

    def test_api_constants_match_the_sdrplay_headers(self):
        self.assertEqual(sb.SDRPLAY_EVENT_DEVICE_REMOVED, 2)
        self.assertEqual(sb.SDRPLAY_EVENT_DEVICE_FAILURE, 4)
        self.assertEqual(sb.SDRPLAY_UPDATE_CTRL_DECIMATION, 0x00800000)
        self.assertEqual(sb.SDRPLAY_UPDATE_CTRL_AGC, 0x01000000)
        self.assertEqual(sb.SDRPLAY_UPDATE_CTRL_OVERLOAD_ACK, 0x04000000)

    def test_small_packets_are_collected_into_full_blocks(self):
        """The dropout bug: every 0.5 ms packet used to be a block of its own."""
        dev = self._open(_FakeSdrPlayCDLL())
        blocks = []

        def got(iq):
            blocks.append(iq)
            if len(blocks) == 3:
                dev.cancel_async()

        dev.read_async(got, 4, 2 * 2500)            # 2500 samples; the fake sends 1024 at a time
        dev.close()
        self.assertEqual([len(b) for b in blocks], [2500] * 3)
        np.testing.assert_allclose(np.concatenate(blocks), 0.25 - 0.125j, atol=1e-5)

    def test_read_iq_keeps_one_stream_running(self):
        fake = _FakeSdrPlayCDLL()
        dev = self._open(fake)
        for n in (1000, 20_000, 7):
            self.assertEqual(len(dev.read_iq(n)), n)
        dev.set_center_freq(101_700_000)
        self.assertEqual(len(dev.read_iq(1000)), 1000)
        self.assertEqual(fake.inits, 1)
        dev.close()
        self.assertFalse(fake.streaming)

    def test_rate_plan(self):
        self.assertEqual(sb.sdrplay_rate_plan(1_920_000), (3_840_000, 2, 1536))
        self.assertEqual(sb.sdrplay_rate_plan(2_400_000), (2_400_000, 1, 1536))
        self.assertEqual(sb.sdrplay_rate_plan(240_000), (3_840_000, 16, 200))

    def test_gain_split_is_exact_on_the_rsp1a(self):
        for hz in (1_000_000, 98_000_000, 500_000_000, 1_500_000_000):
            table = sb.sdrplay_lna_table(255, hz)
            for gain in range(0, 49):
                state, gr = sb.sdrplay_split_gain(gain, table)
                self.assertTrue(20 <= gr <= 59)
                self.assertEqual(table[state] + gr, 88 - gain, (hz, gain))

    def test_lna_state_counts_match_the_sdrplay_headers(self):
        def count(hw, mhz):
            return len(sb.sdrplay_lna_table(hw, mhz * 1e6))
        self.assertEqual([count(255, f) for f in (1, 100, 500, 1500)], [7, 10, 10, 9])
        self.assertEqual([count(6, f) for f in (1, 55, 100)], [7, 10, 10])
        self.assertEqual([count(2, f) for f in (100, 500)], [9, 6])
        self.assertEqual([count(4, f) for f in (1, 30, 55, 100, 300, 500, 1500)],
                         [19, 20, 25, 27, 28, 21, 19])
        self.assertEqual(sb.sdrplay_lna_table(99, 1e8), (0,))

    def test_changing_band_resets_the_lna_state(self):
        fake = _FakeSdrPlayCDLL()
        dev = self._open(fake)
        dev.set_gain(False, 0.0)
        self.assertEqual(fake.rx_a.tunerParams.gain.LNAstate, 8)
        dev.set_center_freq(1_100_000)              # only states 0-6 exist here
        self.assertLessEqual(fake.rx_a.tunerParams.gain.LNAstate, 6)
        dev.close()

    def test_auto_gain_steps_the_lna_and_acknowledges_overloads(self):
        fake = _FakeSdrPlayCDLL()
        gain = fake.rx_a.tunerParams.gain
        dev = self._open(fake)
        dev.LNA_INTERVAL_S = 0.0
        dev.set_gain(True)
        dev.read_iq(100)
        for if_gr, step in ((59, 1), (40, 0), (22, -1)):
            before = gain.LNAstate
            gain.gRdB = if_gr
            dev._service()
            self.assertEqual(gain.LNAstate - before, step, if_gr)
        dev.set_gain(False, 24.0)                   # manual: the LNA is the user's
        gain.gRdB = 59
        dev._service()
        self.assertEqual(gain.LNAstate, 5)
        dev.close()

        for kind, step in ((sb.SDRPLAY_OVERLOAD_DETECTED, 1), (1, 0)):
            fake = _FakeSdrPlayCDLL()
            fake.events = [(sb.SDRPLAY_EVENT_POWER_OVERLOAD, kind)]
            dev = self._open(fake)
            dev.LNA_INTERVAL_S = 0.0
            dev.set_gain(True)
            before = fake.rx_a.tunerParams.gain.LNAstate
            dev.read_iq(100)
            dev._service()
            self.assertIn(sb.SDRPLAY_UPDATE_CTRL_OVERLOAD_ACK, fake.updates)
            self.assertEqual(fake.rx_a.tunerParams.gain.LNAstate - before, step)
            dev.close()

    def test_radio_in_use_is_still_listed(self):
        fake = _FakeSdrPlayCDLL()
        lib = sb.SdrPlayLibrary(fake, Path("/tmp/sdrplay_api.dll"))
        dev = lib.open(0)
        fake.count = 0                              # the API hides a selected device
        self.assertEqual(lib.device_count(), 1)
        self.assertIn("RSP1A", lib.device_name(0))
        with self.assertRaises(rs.RtlSdrError) as ctx:
            lib.open(0)
        self.assertIn("already in use", str(ctx.exception))
        dev.close()
        self.assertEqual(lib.device_count(), 0)

    def test_silent_stream_is_reported(self):
        fake = _FakeSdrPlayCDLL()
        dev = self._open(fake)
        old, sb.SDRPLAY_STALL_S = sb.SDRPLAY_STALL_S, 0.1
        try:
            fake.sdrplay_api_Init = lambda *_a: 0   # starts, but no samples ever arrive
            with self.assertRaises(rs.RtlSdrError) as ctx:
                dev.read_async(lambda _iq: None)
        finally:
            sb.SDRPLAY_STALL_S = old
            dev.close()
        self.assertIn("stopped sending samples", str(ctx.exception))


# ---------------------------------------------------------------------------
# 4. Airspy verified installer & generic DLL chooser
# ---------------------------------------------------------------------------


class MultiDriverInstallTests(unittest.TestCase):
    def test_airspy_zip_install_and_checks(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pe = _fake_pe(0x8664)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                for _name, (member, _sha) in di.AIRSPY_DRIVER_MEMBERS.items():
                    zf.writestr(member, pe)
            zbytes = buf.getvalue()
            zsha = di.sha256_bytes(zbytes)
            pe_sha = di.sha256_bytes(pe)
            members = {k: (m, pe_sha) for k, (m, _) in di.AIRSPY_DRIVER_MEMBERS.items()}

            res = di.install_airspy_from_zip_bytes(
                zbytes, folder=root, expect_zip_sha256=zsha, members=members)
            self.assertEqual(res.path, root / "airspy" / "airspy.dll")
            self.assertTrue((root / "airspy" / "libusb-1.0.dll").is_file())
            self.assertTrue((root / "airspy" / "pthreadVC2.dll").is_file())

            # Hash mismatch rejected
            with self.assertRaises(di.DriverInstallError) as ctx:
                di.install_airspy_from_zip_bytes(zbytes, folder=root, expect_zip_sha256="0" * 64, members=members)
            self.assertEqual(ctx.exception.kind, "hash_mismatch")

    def test_generic_dll_chooser_rejects_x86_and_accepts_x64(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dll32 = root / "hackrf32.dll"
            dll32.write_bytes(_fake_pe(0x14C))
            with self.assertRaises(di.DriverInstallError):
                di.install_existing_dll(dll32, "hackrf", "hackrf.dll", folder=root / "dst")

            dll64 = root / "hackrf64.dll"
            dll64.write_bytes(_fake_pe(0x8664))
            res = di.install_existing_dll(dll64, "hackrf", "hackrf.dll", folder=root / "dst")
            self.assertEqual(res.path, root / "dst" / "hackrf" / "hackrf.dll")
            self.assertTrue(res.path.is_file())

            # SDRplay copy_file=False keeps original path
            sp = root / "sdrplay_api.dll"
            sp.write_bytes(_fake_pe(0x8664))
            res_sp = di.install_existing_dll(sp, "sdrplay", "sdrplay_api.dll", copy_file=False)
            self.assertEqual(res_sp.path, sp.resolve())


# ---------------------------------------------------------------------------
# 5. Device selection, default RTL-SDR priority, unsupported SDRs, and UI
# ---------------------------------------------------------------------------


class DeviceChoiceAndUiTests(unittest.TestCase):
    def test_rtlsdr_stays_default_unless_user_picks_another(self):
        r_rtl = sd.ProbeResult("rtlsdr", "RTL-SDR", sd.READY, "ok")
        r_air = sd.ProbeResult("airspy", "Airspy", sd.READY, "ok", experimental=True)
        # No preference -> RTL-SDR wins
        self.assertEqual(sd.choose_active_backend([r_air, r_rtl], "").backend_id, "rtlsdr")
        # User picked Airspy -> Airspy wins
        self.assertEqual(sd.choose_active_backend([r_air, r_rtl], "airspy").backend_id, "airspy")
        # User picked HackRF (not ready) -> falls back to RTL-SDR
        self.assertEqual(sd.choose_active_backend([r_air, r_rtl], "hackrf").backend_id, "rtlsdr")
        # Only Airspy ready -> Airspy wins
        self.assertEqual(sd.choose_active_backend([r_air], "").backend_id, "airspy")

    def test_unsupported_sdrs_listed_honestly(self):
        ids = {b.id: b for b in sd.backends()}
        for uid in ("plutosdr", "limesdr", "usrp", "bladerf", "funcube"):
            self.assertIn(uid, ids)
            b = ids[uid]
            self.assertFalse(b.supported)
            res = b.probe()
            self.assertEqual(res.state, sd.NOT_SUPPORTED)
            self.assertIn("not supported", res.message.lower())
            self.assertIn("https://", res.message)

    def test_sdr_setup_dialog_multi_sdr_and_saved_pick(self):
        from PySide6.QtWidgets import QApplication
        from modules.sdr_setup import SdrSetupDialog, USE_SDR

        app = QApplication.instance() or QApplication([])
        s = _FakeSettings()
        results = [
            sd.ProbeResult("rtlsdr", "RTL-SDR", sd.NO_DEVICE, "no rtl"),
            sd.ProbeResult("airspy", "Airspy R2 / Mini", sd.READY, "Ready (experimental)", experimental=True),
            sd.ProbeResult("airspyhf", "Airspy HF+", sd.DRIVER_MISSING, "missing", experimental=True),
            sd.ProbeResult("hackrf", "HackRF One", sd.DRIVER_MISSING, "missing", experimental=True),
            sd.ProbeResult("sdrplay", "SDRplay", sd.DRIVER_MISSING, "missing", experimental=True),
        ]
        d = SdrSetupDialog(settings=s, probe=lambda: results)
        # Auto-selects ready Airspy when RTL-SDR is not ready
        self.assertEqual(d._current_backend_id(), "airspy")
        self.assertTrue(d.use_button.isEnabled())
        self.assertFalse(d.experimental_label.isHidden())
        self.assertFalse(d.download_button.isHidden())

        # Select SDRplay -> no download button, open official page button shown
        d._select_backend_row("sdrplay")
        self.assertTrue(d.download_button.isHidden())
        self.assertFalse(d.open_page_button.isHidden())
        self.assertFalse(d.use_button.isEnabled())

        # Select PlutoSDR -> not supported yet, driver box hidden, Use disabled
        d._select_backend_row("plutosdr")
        self.assertEqual(d.state_label.text(), "Not supported yet")
        self.assertTrue(d.driver_box.isHidden())
        self.assertFalse(d.use_button.isEnabled())

        # Pick Airspy and confirm selection is saved in settings
        d._select_backend_row("airspy")
        d.use_sdr()
        self.assertEqual(d.choice, USE_SDR)
        self.assertEqual(s.get(sd.SELECTED_BACKEND_KEY), "airspy")
        _ = app




class RtlSdrAutoGainTests(unittest.TestCase):
    """Auto gain is set from the samples; only HF on other tuners than the V4's keeps the tuner's AGC."""

    class Radio:
        """Peak level follows the gain (tenths of a dB): the ADC is full at full_at."""

        def __init__(self, full_at):
            self.full_at = full_at
            self.gain = 0
            self.rng = np.random.default_rng(1)

        def block_u8(self, n):
            level = 127.5 * 10 ** ((self.gain - self.full_at) / 200)
            wave = 127.5 + level * np.sin(self.rng.uniform(0, 2 * np.pi, 2 * n))
            return np.clip(np.round(wave), 0, 255).astype(np.uint8).tobytes()

    class V3Radio:
        """A V3: past overload_at (tenths of a dB) the noise rises 3 dB per dB of gain."""

        def __init__(self, overload_at):
            self.overload_at = overload_at
            self.gain = 0
            self.rng = np.random.default_rng(1)

        def block_u8(self, n):
            g = 10 ** (self.gain / 200)
            over = 10 ** (max(0, self.gain - self.overload_at) / 100)
            t = np.arange(n)
            noise = self.rng.normal(size=(2, n))
            iq = 1.5 * g * np.exp(2j * np.pi * 0.13 * t) + (0.6 + 0.02 * g * over) * (
                noise[0] + 1j * noise[1])
            out = np.empty(2 * n)
            out[0::2], out[1::2] = iq.real, iq.imag
            return np.clip(np.round(127.5 + out), 0, 255).astype(np.uint8).tobytes()

    def _open(self, full_at=300, hz=97_100_000, radio=None, tuner=6, **kw):
        from tests.fakes import FakeCDLL, _Fn
        radio = radio or self.Radio(full_at)
        cdll = FakeCDLL(signal=radio, **kw)
        cdll.rtlsdr_get_tuner_type.impl = lambda _dev: tuner
        if tuner == 5:                          # the Blog driver on a V3, also right after opening
            cdll.direct = 2

            def tune(_dev, hz_):
                cdll._log("freq", hz_)
                direct = 2 if hz_ < 24_000_000 else 0
                if direct != cdll.direct:       # the tuner is reset: its AGC is on again
                    cdll.direct = direct
                    cdll._log("gain_mode", "reset")
                return 0
            cdll.rtlsdr_set_center_freq.impl = tune
            cdll.rtlsdr_get_direct_sampling = _Fn(lambda _dev: cdll.direct)

        def set_gain(_dev, gain):
            cdll._log("gain", gain)
            radio.gain = gain
            return 0
        cdll.rtlsdr_set_tuner_gain.impl = set_gain
        dev = rs.RtlSdrLibrary(cdll).open(0)
        dev.set_center_freq(hz)
        dev.set_gain(True)
        self.addCleanup(self._stop, dev)
        return dev, cdll, radio

    def _stop(self, dev):
        dev.cancel_async()
        if getattr(self, "thread", None) is not None:
            self.thread.join(5)
            self.assertFalse(self.thread.is_alive())
        dev.close()

    def _stream(self, dev):
        self.thread = threading.Thread(target=dev.read_async, args=(lambda _raw: None, 4, 16_384))
        self.thread.start()

    def _settled(self, dev, quiet_s=0.4, limit_s=8.0):
        """Wait until the gain has stopped changing."""
        end = time.monotonic() + limit_s
        last, since = None, time.monotonic()
        while time.monotonic() < end:
            if dev._auto_gain != last:
                last, since = dev._auto_gain, time.monotonic()
            if last is not None and time.monotonic() - since > quiet_s:
                return last
            time.sleep(0.01)
        self.fail("the gain never settled")

    def test_peak_measurement(self):
        self.assertEqual(rs.u8_peak(b""), (0.0, 0.0))
        peak, clipped = rs.u8_peak(bytes([127, 128]) * 500)
        self.assertLess(peak, 0.01)
        self.assertEqual(clipped, 0.0)
        peak, clipped = rs.u8_peak(bytes([0, 255]) * 500)
        self.assertEqual((peak, clipped), (1.0, 1.0))
        self.assertAlmostEqual(rs.u8_peak(bytes([64, 191]) * 500)[0], 0.5, delta=0.01)
        self.assertLess(rs.u8_peak(bytes([0]) + bytes([128]) * 9999)[0], 0.01, "one stray sample")

    def test_strong_signal_turns_the_gain_down_until_it_fits(self):
        dev, _cdll, radio = self._open(full_at=200)
        self._stream(dev)
        gain = self._settled(dev)
        self.assertLess(gain, 200)
        peak, clipped = rs.u8_peak(radio.block_u8(16_384))
        self.assertLess(clipped, 0.001)
        self.assertGreater(peak, 0.4)

    def test_weak_signal_stops_before_the_tuner_overloads(self):
        dev, _cdll, _radio = self._open(full_at=900)
        self._stream(dev)
        self.assertEqual(self._settled(dev), 364)

    def test_follows_a_stronger_station(self):
        dev, _cdll, radio = self._open(full_at=900)
        self._stream(dev)
        self._settled(dev)
        radio.full_at = 200
        dev.set_center_freq(101_700_000)
        end = time.monotonic() + 5
        while dev._auto_gain >= 200 and time.monotonic() < end:
            time.sleep(0.01)
        self.assertLess(dev._auto_gain, 200)

    def test_buffers_from_before_a_change_are_not_measured(self):
        dev, _cdll, _radio = self._open(full_at=200)
        self._stream(dev)
        self._settled(dev)
        dev._set_auto_gain(297)
        self.assertGreaterEqual(dev._hold, 1)
        self.assertEqual(dev._hold_buffers, 5)     # 4 in flight + the one being filled

    def test_v4_auto_gain_on_am_fits_a_big_antenna(self):
        dev, cdll, radio = self._open(full_at=60, hz=1_000_000)
        self._stream(dev)
        self.assertLess(self._settled(dev), 60)
        self.assertLess(rs.u8_peak(radio.block_u8(16_384))[1], 0.001)
        settled = dev._auto_gain
        dev.set_center_freq(1_250_000)              # same band: start from what fits
        self.assertEqual(dev._auto_gain, settled)
        cdll.calls.clear()
        dev.set_center_freq(97_100_000)             # AM to FM and back on one stream (Monitor)
        self.assertEqual([c for c in cdll.calls if c[0] == "gain"][0], ("gain", 297))
        cdll.calls.clear()
        dev.set_center_freq(1_000_000)
        self.assertEqual([c for c in cdll.calls if c[0] == "gain"][0], ("gain", 144))

    def test_v4_auto_gain_on_am_goes_up_for_a_small_antenna(self):
        dev, _cdll, _radio = self._open(full_at=900, hz=1_000_000)
        self._stream(dev)
        self.assertEqual(self._settled(dev), 364)

    def test_v4_am_scan_fits_auto_gain(self):
        dev, _cdll, _radio = self._open(full_at=100, hz=1_000_000)
        dev.fit_gain()
        self.assertLess(dev._auto_gain, 100)

    def test_other_tuners_keep_their_agc_on_hf(self):
        dev, cdll, _radio = self._open(hz=1_000_000, tuner=3)
        self._stream(dev)
        time.sleep(0.2)
        self.assertIsNone(dev._auto_gain)
        self.assertFalse([c for c in cdll.calls if c[0] == "gain"])
        dev.set_center_freq(97_100_000)             # AM to FM on the same stream (Monitor)
        self.assertIsNotNone(dev._auto_gain)
        dev.set_center_freq(1_000_000)
        self.assertIsNone(dev._auto_gain)
        self.assertEqual([c for c in cdll.calls if c[0] == "gain_mode"][-1], ("gain_mode", 0))

    def _v3(self, overload_at=220, hz=97_100_000):
        return self._open(radio=self.V3Radio(overload_at), tuner=5, hz=hz)

    def test_v3_backs_off_when_the_tuner_overloads_without_clipping(self):
        dev, _cdll, radio = self._v3(overload_at=80)
        self._stream(dev)
        self.assertLess(self._settled(dev, quiet_s=0.8), 197)
        self.assertLess(rs.u8_peak(radio.block_u8(16_384))[0], 0.45, "the ADC was never the limit")

    def test_v3_keeps_adding_gain_where_signals_are_weak(self):
        dev, _cdll, _radio = self._v3(overload_at=600)
        self._stream(dev)
        self.assertGreater(self._settled(dev, quiet_s=0.8), 197)

    def test_contrast_drops_when_only_the_noise_rises(self):
        rng = np.random.default_rng(2)
        tone = np.exp(2j * np.pi * 0.13 * np.arange(65_536))
        noise = rng.normal(size=65_536) + 1j * rng.normal(size=65_536)
        good = rs.band_contrast_db((tone + 0.01 * noise).astype(np.complex64))
        bad = rs.band_contrast_db((tone + 0.1 * noise).astype(np.complex64))
        self.assertAlmostEqual(good - bad, 20, delta=1.5)
        self.assertEqual(rs.band_contrast_db(np.empty(0, np.complex64)), 0.0)

    def test_v3_manual_gain_survives_the_driver_resetting_the_tuner(self):
        dev, cdll, _radio = self._open(radio=self.V3Radio(220), tuner=5, hz=1_000_000)
        dev.set_gain(False, 14.4)               # as in Monitor and scans: before tuning
        cdll.calls.clear()
        dev.set_center_freq(97_100_000)
        self.assertEqual([c for c in cdll.calls if c[0].startswith("gain")],
                         [("gain_mode", "reset"), ("gain_mode", 1), ("gain", 144)])
        cdll.calls.clear()
        dev.set_center_freq(98_500_000)         # no switch: nothing to put back
        self.assertFalse([c for c in cdll.calls if c[0].startswith("gain")])

    def test_v3_uses_the_digital_agc_on_am_only(self):
        dev, cdll, _radio = self._v3(hz=1_000_000)
        self.assertEqual([c for c in cdll.calls if c[0] == "agc"][-1], ("agc", 1))
        self.assertIn("direct sampling", dev.gain_note_at(1_000_000))
        self.assertEqual(dev.gain_note_at(97_100_000), "")
        dev.set_center_freq(97_100_000)
        self.assertEqual([c for c in cdll.calls if c[0] == "agc"][-1], ("agc", 0))
        v4, v4_cdll, _ = self._open(hz=1_000_000)
        self.assertEqual(v4.gain_note_at(1_000_000), "")
        self.assertNotIn(("agc", 1), v4_cdll.calls)

    def test_scan_fits_auto_gain_and_leaves_manual_alone(self):
        dev, _cdll, _radio = self._open(full_at=200)
        dev.fit_gain()
        self.assertLess(dev._auto_gain, 200)
        dev.set_gain(False, 40.2)
        dev.fit_gain()
        self.assertIsNone(dev._auto_gain)
        v3, _, _ = self._v3(overload_at=220)
        v3.fit_gain()
        first = v3._auto_gain
        v3.set_center_freq(100_000_000)
        v3.fit_gain()
        self.assertEqual(v3._auto_gain, first, "one gain for the whole scan")

    def test_scan_gain_menu_reaches_the_radio(self):
        from modules import scanner
        from modules.scan_view import GAIN_CHOICES
        from tests.fakes import FakeLibrary
        for label, data in GAIN_CHOICES:
            lib = FakeLibrary()
            src = scanner.RtlScanSource(lambda lib=lib: lib)
            src.open(data)
            expected = (True, 0.0) if label == "Auto" else (False, float(label.split()[0]))
            self.assertEqual(lib.device.gains, [expected], label)
        self.assertEqual(scanner.gain_args((True, 0.0)), (True, 0.0))
        self.assertEqual(scanner.gain_args((False, 20.7)), (False, 20.7))

    def test_am_tab_turns_gain_off_when_it_does_nothing(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        from modules.am_tab import AmRadioTab
        from rf_router import parse_address
        tab = AmRadioTab(parse_address("rf.am.1000"), auto_start=False)
        note = self._v3(hz=1_000_000)[0].gain_note_at(1_000_000)
        tab._show_gain_note(note)
        self.assertFalse(tab.gain_control.isEnabled())
        self.assertFalse(tab.optimize_button.isEnabled())
        self.assertEqual(tab.optimize_button.toolTip(), note)
        tab._worker = mock.Mock()
        self.assertEqual(tab.start_gain_optimizer(), note)
        tab._worker.start_gain_sweep.assert_not_called()
        tab._worker = None
        tab._show_gain_note("")
        self.assertTrue(tab.gain_control.isEnabled())
        self.assertTrue(tab.optimize_button.isEnabled())
        tab.deleteLater()

    def test_one_off_reads_keep_the_tuner_agc(self):
        dev, cdll, _radio = self._open()
        dev.read_iq(16_384)                         # one-off read: a scan
        self.assertEqual([c for c in cdll.calls if c[0] in ("gain", "gain_mode")], [("gain_mode", 0)])

    def test_manual_gain_is_left_alone(self):
        dev, cdll, _radio = self._open(full_at=200)
        self._stream(dev)
        self._settled(dev)
        self.assertEqual(dev.set_gain(False, 40.0), 40.2)
        cdll.calls.clear()
        time.sleep(0.3)
        self.assertFalse([c for c in cdll.calls if c[0] == "gain"], "it clips, but that's the user's choice")
        self.assertIsNone(dev.set_gain(True))
        self.assertLess(self._settled(dev), 200)


class WorkerIntegrationTests(unittest.TestCase):
    def test_rtlsdr_worker_streams_from_fake_hackrf_and_reports_caps(self):
        from PySide6.QtWidgets import QApplication
        from modules.rtlsdr_worker import RtlSdrWorker
        from modules.recorder import IqRecorder

        app = QApplication.instance() or QApplication([])
        fake = _FakeHackRfCDLL(count=1)
        opened = []
        blocks = []
        tapped = []
        failed = []

        worker = RtlSdrWorker(
            tuned_hz=97_900_000,
            auto_gain=False,
            gain_db=36.0,
            library_factory=lambda: sb.HackRfLibrary(fake, Path("/tmp/hackrf.dll")),
            ack_required=False,
            display_fps=60.0,
        )
        worker.iq_tap = tapped.append
        worker.opened.connect(lambda g, desc, gains: opened.append((g, desc, gains)))
        worker.block_ready.connect(blocks.append)
        worker.failed.connect(lambda g, msg: failed.append((g, msg)))
        worker.start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not (opened and tapped):
            app.processEvents()
            time.sleep(0.02)
        worker.stop_and_wait(3000)
        app.processEvents()

        self.assertEqual(failed, [])
        self.assertTrue(opened, "worker did not emit opened")
        self.assertIn("experimental", opened[0][1])
        self.assertFalse(worker.caps["ppm"])
        self.assertTrue(worker.caps["bias_tee"])
        self.assertTrue(worker.caps["experimental"])
        self.assertTrue(tapped, "iq_tap received no chunks")
        # Confirm IqRecorder can encode complex64 chunks from HackRF to .cu8
        u8 = IqRecorder.to_u8(tapped[0])
        self.assertEqual(len(u8), 2 * len(tapped[0]))
        _ = (app, blocks)

    def test_unplug_error_names_the_right_radio(self):
        """Unplugging an Airspy used to say "RTL-SDR stopped streaming: Airspy stopped..."."""
        from modules.monitor_worker import MonitorWorker
        from modules.rtlsdr_worker import RtlSdrWorker

        self.addCleanup(sb.AirspyLibrary._in_use.clear)
        self.addCleanup(sb.AirspyHfLibrary._in_use.clear)
        self.addCleanup(sb.SdrPlayLibrary._in_use.clear)
        path = Path("/tmp/fake.dll")
        for name, lib_cls, fake_cls in (
                ("Airspy", sb.AirspyLibrary, _FakeAirspyCDLL),
                ("Airspy HF+", sb.AirspyHfLibrary, _FakeAirspyHfCDLL),
                ("HackRF One", sb.HackRfLibrary, _FakeHackRfCDLL),
                ("SDRplay", sb.SdrPlayLibrary, _FakeSdrPlayCDLL)):
            for worker_cls in (RtlSdrWorker, MonitorWorker):
                with self.subTest(radio=name, worker=worker_cls.__name__):
                    def factory(lib_cls=lib_cls, fake_cls=fake_cls):
                        return lib_cls(fake_cls(unplug_after_chunks=2), path)

                    if worker_cls is MonitorWorker:
                        worker = MonitorWorker(library_factory=factory)
                        worker.set_park({"a": (97_900_000, "fm")}, {"a": True}, 98_000_000)
                    else:
                        worker = RtlSdrWorker(97_900_000, library_factory=factory)
                    failed = []
                    worker.failed.connect(lambda _g, msg, out=failed: out.append(msg))
                    worker.run()                    # in this thread; ends with the unplug
                    self.assertEqual(len(failed), 1)
                    self.assertTrue(failed[0].startswith(name + " "), failed[0])
                    self.assertNotIn("RTL-SDR", failed[0])


if __name__ == "__main__":
    unittest.main()
