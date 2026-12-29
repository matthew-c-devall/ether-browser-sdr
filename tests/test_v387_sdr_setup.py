"""v3.8.7: SDR Setup states, driver search paths, verified driver download."""

import hashlib
import io
import os
import socket
import stat
import sys
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from modules import driver_install as di  # noqa: E402
from modules import rtlsdr_source as rs  # noqa: E402
from modules import sdr_devices as sd  # noqa: E402
from modules.rtlsdr_source import RtlSdrError, RtlSdrLibrary, RtlSdrNotFound  # noqa: E402
from tests.fakes import FakeCDLL  # noqa: E402


def fake_pe(machine=0x8664, payload=b"") -> bytes:
    head = bytearray(b"MZ" + b"\0" * 62)
    head[0x3C:0x40] = (64).to_bytes(4, "little")
    return bytes(head) + b"PE\0\0" + machine.to_bytes(2, "little") + payload


def make_zip(entries) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries:
            if isinstance(name, zipfile.ZipInfo):
                zf.writestr(name, data)
            else:
                zf.writestr(name, data)
    return buf.getvalue()


class FakeResp:
    def __init__(self, data: bytes, length=None, fail_after=None):
        self._io = io.BytesIO(data)
        self.headers = {}
        if length is not None:
            self.headers["Content-Length"] = str(length)
        self.fail_after = fail_after
        self.read_total = 0

    def read(self, n=-1):
        if self.fail_after is not None and self.read_total >= self.fail_after:
            raise socket.timeout("timed out")
        chunk = self._io.read(n)
        self.read_total += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- states
class StateTests(unittest.TestCase):
    def probe(self, **kw):
        return sd.RtlSdrBackend(**kw).probe()

    def test_driver_missing(self):
        r = self.probe(finder=lambda: None)
        self.assertEqual(r.state, sd.DRIVER_MISSING)
        self.assertEqual(r.title, "Driver file missing")

    def test_driver_load_failed(self):
        def bad(path):
            raise OSError("[WinError 193] not a valid Win32 application")
        with tempfile.TemporaryDirectory() as d:
            dll = Path(d) / "rtlsdr.dll"
            dll.write_bytes(fake_pe(0x14C))
            r = self.probe(finder=lambda: dll, loader=bad)
        self.assertEqual(r.state, sd.DRIVER_LOAD_FAILED)
        self.assertIn("64-bit", r.detail)

    def test_missing_symbol_is_load_failed(self):
        r = self.probe(library_factory=lambda: RtlSdrLibrary(FakeCDLL(missing=("rtlsdr_open",))))
        self.assertEqual(r.state, sd.DRIVER_LOAD_FAILED)

    def test_no_device(self):
        r = self.probe(library_factory=lambda: RtlSdrLibrary(FakeCDLL(devices=0)))
        self.assertEqual(r.state, sd.NO_DEVICE)
        self.assertEqual(r.title, "No SDR detected")

    def test_open_failed(self):
        r = self.probe(library_factory=lambda: RtlSdrLibrary(FakeCDLL(open_error=-3)))
        self.assertEqual(r.state, sd.OPEN_FAILED)
        self.assertIn("WinUSB", r.message)

    def test_ready_opens_and_closes(self):
        cdll = FakeCDLL()
        r = self.probe(library_factory=lambda: RtlSdrLibrary(cdll))
        self.assertEqual(r.state, sd.READY)
        self.assertTrue(r.ready)
        self.assertIn(("open", 0), cdll.calls)
        self.assertIn(("close",), cdll.calls)

    def test_ready_without_open_when_in_use(self):
        cdll = FakeCDLL()
        r = sd.RtlSdrBackend(library_factory=lambda: RtlSdrLibrary(cdll)).probe(try_open=False)
        self.assertEqual(r.state, sd.READY)
        self.assertNotIn(("open", 0), cdll.calls)

    def test_real_probe_never_raises(self):
        r = sd.RtlSdrBackend().probe()
        self.assertIn(r.state, sd.STATES)

    def test_registry_allows_more_backends(self):
        class Other(sd.SdrBackend):
            id = "other"
            name = "Other SDR"
            experimental = True

            def probe(self, try_open=True):
                return sd.ProbeResult(self.id, self.name, sd.NO_DEVICE, "none")
        before = list(sd._BACKENDS)
        try:
            sd.register_backend(Other())
            ids = [r.backend_id for r in sd.probe_all()]
            self.assertEqual(ids[0], "rtlsdr")
            self.assertIn("other", ids)
        finally:
            sd._BACKENDS[:] = before

    def test_dll_bitness(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.dll"
            p.write_bytes(fake_pe(0x8664))
            self.assertEqual(sd.dll_bitness(p), "x64")
            p.write_bytes(fake_pe(0x14C))
            self.assertEqual(sd.dll_bitness(p), "x86")
            p.write_bytes(b"not a dll")
            self.assertIsNone(sd.dll_bitness(p))


# ---------------------------------------------------------------- paths
class PathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.user = Path(self.tmp.name) / "userdrv"

    def tearDown(self):
        self.tmp.cleanup()

    def test_source_mode_includes_user_driver_dir(self):
        env = {"ETHER_BROWSER_DRIVER_DIR": str(self.user), "PATH": ""}
        with mock.patch.object(sys, "frozen", False, create=True):
            paths = rs.candidate_paths(None, "", "win32", env)
        self.assertIn(self.user / "rtlsdr.dll", paths)
        self.assertIn(rs.PROJECT_ROOT / "drivers" / "rtlsdr.dll", paths)
        # existing project drivers folder still wins over the per-user folder
        self.assertLess(paths.index(rs.PROJECT_ROOT / "drivers" / "rtlsdr.dll"),
                        paths.index(self.user / "rtlsdr.dll"))

    def test_frozen_mode_paths(self):
        exe_dir = Path(self.tmp.name) / "Programs" / "Ether Browser"
        internal = exe_dir / "_internal"
        env = {"ETHER_BROWSER_DRIVER_DIR": str(self.user), "PATH": ""}
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "executable", str(exe_dir / "EtherBrowser.exe")), \
                mock.patch.object(sys, "_MEIPASS", str(internal), create=True), \
                mock.patch.object(rs, "PROJECT_ROOT", internal):
            paths = rs.candidate_paths(None, "", "win32", env)
        self.assertIn(exe_dir / "drivers" / "rtlsdr.dll", paths)
        self.assertIn(exe_dir / "rtlsdr.dll", paths)
        self.assertIn(internal / "drivers" / "rtlsdr.dll", paths)
        self.assertIn(self.user / "rtlsdr.dll", paths)

    def test_frozen_finds_dll_in_user_dir(self):
        exe_dir = Path(self.tmp.name) / "app"
        exe_dir.mkdir()
        self.user.mkdir()
        (self.user / "rtlsdr.dll").write_bytes(b"x")
        env = {"ETHER_BROWSER_DRIVER_DIR": str(self.user), "PATH": ""}
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "executable", str(exe_dir / "EtherBrowser.exe")), \
                mock.patch.object(rs, "PROJECT_ROOT", exe_dir / "_internal"):
            self.assertEqual(rs.find_rtlsdr_library(None, "", "win32", env), self.user / "rtlsdr.dll")

    def test_x64_subfolder_found(self):
        root = Path(self.tmp.name) / "project"
        (root / "drivers" / "x64").mkdir(parents=True)
        (root / "drivers" / "x64" / "rtlsdr.dll").write_bytes(b"x")
        self.assertEqual(rs.find_rtlsdr_library(root, "", "win32", {}),
                         root / "drivers" / "x64" / "rtlsdr.dll")

    def test_user_driver_dir_windows_and_linux(self):
        win = rs.user_driver_dir({"LOCALAPPDATA": "C:/Users/u/AppData/Local"}, "win32")
        self.assertEqual(win, Path("C:/Users/u/AppData/Local") / "Ether Browser" / "drivers")
        lin = rs.user_driver_dir({"XDG_DATA_HOME": "/home/u/.local/share"}, "linux")
        self.assertEqual(lin, Path("/home/u/.local/share") / "Ether Browser" / "drivers")


# ---------------------------------------------------------------- download / install
class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "drivers"
        self.dll = fake_pe(0x8664, b"driver")
        self.zip = make_zip([("x64/", b""), ("x64/rtlsdr.dll", self.dll), ("x86/rtlsdr.dll", b"x")])
        self.zip_sha = hashlib.sha256(self.zip).hexdigest()
        self.dll_sha = hashlib.sha256(self.dll).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def install(self, data, **kw):
        return di.install_from_zip_bytes(data, self.folder, self.zip_sha, self.dll_sha, **kw)

    def test_pinned_hashes(self):
        self.assertEqual(di.DRIVER_ZIP_SHA256,
                         "33d843f872ff317a43cb95300d011aa44a78ca9cfc1578f40a9b91fa90b88ea5")
        self.assertTrue(di.DRIVER_URL.startswith(
            "https://github.com/rtlsdrblog/rtl-sdr-blog/releases/download/"))

    def test_good_install(self):
        res = self.install(self.zip)
        self.assertEqual(res.path, self.folder / "rtlsdr.dll")
        self.assertEqual(res.path.read_bytes(), self.dll)
        self.assertFalse((self.folder / "rtlsdr.dll.part").exists())

    def test_zip_hash_mismatch(self):
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.install_from_zip_bytes(self.zip + b"x", self.folder, self.zip_sha, self.dll_sha)
        self.assertEqual(ctx.exception.kind, "hash_mismatch")
        self.assertFalse((self.folder / "rtlsdr.dll").exists())

    def test_dll_hash_mismatch(self):
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.install_from_zip_bytes(self.zip, self.folder, self.zip_sha, "00" * 32)
        self.assertEqual(ctx.exception.kind, "hash_mismatch")
        self.assertFalse((self.folder / "rtlsdr.dll").exists())

    def test_unsafe_parent_path(self):
        bad = make_zip([("x64/rtlsdr.dll", self.dll), ("../../evil.dll", b"x")])
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.install_from_zip_bytes(bad, self.folder, None, self.dll_sha)
        self.assertEqual(ctx.exception.kind, "unsafe_archive")
        self.assertFalse((self.folder / "rtlsdr.dll").exists())

    def test_unsafe_absolute_and_drive_paths(self):
        for name in ("/etc/evil", "C:/evil.dll", "..\\evil.dll"):
            bad = make_zip([("x64/rtlsdr.dll", self.dll), (name, b"x")])
            with self.assertRaises(di.DriverInstallError, msg=name) as ctx:
                di.install_from_zip_bytes(bad, self.folder, None, self.dll_sha)
            self.assertEqual(ctx.exception.kind, "unsafe_archive")

    def test_unsafe_symlink(self):
        info = zipfile.ZipInfo("x64/link.dll")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        bad = make_zip([("x64/rtlsdr.dll", self.dll), (info, "/etc/passwd")])
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.install_from_zip_bytes(bad, self.folder, None, self.dll_sha)
        self.assertEqual(ctx.exception.kind, "unsafe_archive")

    def test_not_a_zip(self):
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.install_from_zip_bytes(b"<html>not found</html>", self.folder, None, None)
        self.assertEqual(ctx.exception.kind, "unsafe_archive")

    def test_x86_dll_rejected(self):
        z = make_zip([("x64/rtlsdr.dll", fake_pe(0x14C))])
        with self.assertRaises(di.DriverInstallError):
            di.install_from_zip_bytes(z, self.folder, None, None)

    def test_download_success(self):
        opener = lambda req, timeout: FakeResp(self.zip, len(self.zip))
        seen = []
        data = di.download_bytes(opener=opener, progress=lambda g, t: seen.append(g))
        self.assertEqual(data, self.zip)
        self.assertTrue(seen)

    def test_offline(self):
        def opener(req, timeout):
            raise urllib.error.URLError("no route")
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.download_and_install(self.folder, opener=opener)
        self.assertEqual(ctx.exception.kind, "offline")
        self.assertFalse((self.folder / "rtlsdr.dll").exists())

    def test_partial_download_length_mismatch(self):
        opener = lambda req, timeout: FakeResp(self.zip[:100], len(self.zip))
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.download_and_install(self.folder, opener=opener,
                                    expect_zip_sha256=self.zip_sha)
        self.assertEqual(ctx.exception.kind, "partial")
        self.assertFalse((self.folder / "rtlsdr.dll").exists())

    def test_partial_download_interrupted(self):
        opener = lambda req, timeout: FakeResp(self.zip, len(self.zip), fail_after=10)
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.download_bytes(opener=opener)
        self.assertEqual(ctx.exception.kind, "partial")

    def test_cancelled(self):
        opener = lambda req, timeout: FakeResp(self.zip, len(self.zip))
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.download_bytes(opener=opener, cancelled=lambda: True)
        self.assertEqual(ctx.exception.kind, "cancelled")

    def test_refuses_http(self):
        with self.assertRaises(di.DriverInstallError):
            di.download_bytes("http://example.com/Release.zip")

    def test_manual_dll(self):
        src = Path(self.tmp.name) / "mine" / "rtlsdr.dll"
        src.parent.mkdir()
        src.write_bytes(self.dll)
        (src.parent / "libusb-1.0.dll").write_bytes(b"lib")
        res = di.install_existing(src, self.folder)
        self.assertEqual(res.path.read_bytes(), self.dll)
        self.assertTrue((self.folder / "libusb-1.0.dll").exists())

    def test_manual_x86_dll_rejected(self):
        src = Path(self.tmp.name) / "rtlsdr.dll"
        src.write_bytes(fake_pe(0x14C))
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.install_existing(src, self.folder)
        self.assertIn("64-bit", str(ctx.exception))

    def test_manual_zip_must_match_pin(self):
        src = Path(self.tmp.name) / "Release.zip"
        src.write_bytes(self.zip)
        with self.assertRaises(di.DriverInstallError) as ctx:
            di.install_existing(src, self.folder)
        self.assertEqual(ctx.exception.kind, "hash_mismatch")


# ---------------------------------------------------------------- dialog
try:
    from PySide6.QtWidgets import QApplication
    from modules.sdr_setup import DEMO, SdrSetupDialog, should_show_setup
    HAVE_QT = True
except Exception:  # pragma: no cover
    HAVE_QT = False


class FakeSettings:
    def __init__(self, **kw):
        self.d = dict(kw)

    def get(self, k, default=None):
        return self.d.get(k, default)

    def set(self, k, v):
        self.d[k] = v
        return True


def result(state):
    return sd.ProbeResult("rtlsdr", "RTL-SDR", state, f"msg {state}")


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, state, settings=None):
        return SdrSetupDialog(settings=settings, probe=lambda: [result(state)],
                              driver_folder=Path(tempfile.mkdtemp()))

    def test_each_state_shown(self):
        for state in sd.STATES:
            d = self.dialog(state)
            self.assertEqual(d.state_label.text(), sd.STATE_TITLES[state])
            self.assertEqual(d.use_button.isEnabled(), state == sd.READY)
            self.assertIn("Demo", d.demo_button.text())
            d.close()

    def test_source_and_license_shown(self):
        d = self.dialog(sd.DRIVER_MISSING)
        labels = " ".join(w.text() for w in d.findChildren(type(d.state_label)))
        self.assertIn(di.DRIVER_URL, labels)
        self.assertIn("GPL-2.0", labels)
        self.assertIn("zadig.akeo.ie", labels)
        self.assertIn("Interface 0", labels)
        d.close()

    def test_retry_updates_state(self):
        states = [sd.DRIVER_MISSING, sd.READY]
        d = SdrSetupDialog(probe=lambda: [result(states.pop(0))])
        self.assertEqual(d.state_label.text(), "Driver file missing")
        d.retry_button.click()
        self.assertEqual(d.state_label.text(), "Ready")
        self.assertTrue(d.use_button.isEnabled())
        d.close()

    def test_demo_is_explicit_choice(self):
        s = FakeSettings()
        d = self.dialog(sd.NO_DEVICE, s)
        d.demo_button.click()
        self.assertEqual(d.choice, DEMO)
        self.assertTrue(s.get("sdr_demo_chosen"))
        self.assertTrue(s.get("sdr_setup_seen"))

    def test_download_needs_consent(self):
        d = self.dialog(sd.DRIVER_MISSING)
        with mock.patch.object(d, "_confirm_download", return_value=False), \
                mock.patch.object(d, "start_download") as start:
            d.download_driver()
            start.assert_not_called()
        self.assertIn("Nothing was downloaded", d.install_label.text())
        d.close()

    def test_failure_messages(self):
        d = self.dialog(sd.DRIVER_MISSING)
        d._on_install_failed("Couldn't download the driver.", "offline")
        self.assertTrue(d.install_label.text().startswith("Offline:"))
        d._on_install_failed("bad", "hash_mismatch")
        self.assertTrue(d.install_label.text().startswith("Checksum mismatch:"))
        d.close()

    def test_should_show_setup(self):
        with mock.patch.dict(os.environ, {"RADIO_BROWSER_SOURCE": "", "ETHER_BROWSER_NO_SETUP": ""}):
            self.assertTrue(should_show_setup(FakeSettings(), [result(sd.READY)]))  # first run
            seen = FakeSettings(sdr_setup_seen=True)
            self.assertFalse(should_show_setup(seen, [result(sd.READY)]))
            self.assertTrue(should_show_setup(seen, [result(sd.DRIVER_MISSING)]))
            demo = FakeSettings(sdr_setup_seen=True, sdr_demo_chosen=True)
            self.assertFalse(should_show_setup(demo, [result(sd.NO_DEVICE)]))
        with mock.patch.dict(os.environ, {"RADIO_BROWSER_SOURCE": "sim"}):
            self.assertFalse(should_show_setup(FakeSettings(), [result(sd.READY)]))


if __name__ == "__main__":
    unittest.main()
