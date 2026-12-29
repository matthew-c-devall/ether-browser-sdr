r"""Download and install the official RTL-SDR Blog Windows driver file (v3.8.7).

The driver is never bundled with Ether Browser. SDR Setup can fetch it, only
after the user agrees, from the official RTL-SDR Blog release on GitHub:

    https://github.com/rtlsdrblog/rtl-sdr-blog/releases/download/V1.4.1/Release.zip

The zip's SHA256 is pinned here and checked before anything is extracted. Only
``x64/rtlsdr.dll`` is taken out of the zip, and only after every archive entry
has been checked for unsafe paths. It is saved to the per-user driver folder
(%LOCALAPPDATA%\Ether Browser\drivers), which both the installed app and the
project copy search.

rtlsdr.dll and the rtl-sdr-blog project are GPL-2.0 licensed.

Nothing here imports Qt.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import socket
import stat
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from modules.rtlsdr_source import user_driver_dir
from modules.sdr_devices import dll_bitness

DRIVER_VERSION = "V1.4.1"
DRIVER_URL = "https://github.com/rtlsdrblog/rtl-sdr-blog/releases/download/V1.4.1/Release.zip"
DRIVER_RELEASE_PAGE = "https://github.com/rtlsdrblog/rtl-sdr-blog/releases/tag/V1.4.1"
DRIVER_SOURCE_PAGE = "https://github.com/rtlsdrblog/rtl-sdr-blog"
# SHA256 of Release.zip itself (not of the DLL inside it).
DRIVER_ZIP_SHA256 = "33d843f872ff317a43cb95300d011aa44a78ca9cfc1578f40a9b91fa90b88ea5"
# SHA256 of x64/rtlsdr.dll inside that zip, checked again after extraction.
DRIVER_DLL_SHA256 = "271b84b41824eadc5d8995c240fea2509bc4eea9162007249bee95461a495863"
DRIVER_MEMBER = "x64/rtlsdr.dll"
DRIVER_LICENSE = "GPL-2.0"
DRIVER_LICENSE_URL = "https://github.com/rtlsdrblog/rtl-sdr-blog/blob/master/COPYING"
ZADIG_URL = "https://zadig.akeo.ie/"

MAX_ZIP_BYTES = 20 * 1024 * 1024
MAX_MEMBER_BYTES = 10 * 1024 * 1024
MAX_ENTRIES = 500
DOWNLOAD_TIMEOUT_S = 30


class DriverInstallError(Exception):
    """A driver download or install problem, with a plain-language message."""

    def __init__(self, message: str, kind: str = "error") -> None:
        super().__init__(message)
        self.kind = kind   # offline | hash_mismatch | unsafe_archive | partial | cancelled | error


@dataclass
class InstallResult:
    path: Path
    sha256: str
    source: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def target_dll_path(folder: Path | None = None) -> Path:
    folder = folder if folder is not None else user_driver_dir()
    if folder is None:
        raise DriverInstallError("Couldn't find a writable folder for the driver.")
    return Path(folder) / "rtlsdr.dll"


def download_bytes(url: str = DRIVER_URL, timeout: float = DOWNLOAD_TIMEOUT_S,
                   progress: Callable[[int, int | None], None] | None = None,
                   cancelled: Callable[[], bool] | None = None,
                   opener: Callable | None = None) -> bytes:
    """Fetch ``url`` into memory. Raises DriverInstallError for offline/partial/cancelled."""
    if not url.lower().startswith("https://"):
        raise DriverInstallError("Refusing to download the driver over a non-HTTPS address.")
    opener = opener or urllib.request.urlopen
    req = urllib.request.Request(url, headers={"User-Agent": "EtherBrowser-driver-setup"})
    try:
        resp = opener(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise DriverInstallError(
            f"The download server answered with an error (HTTP {exc.code}). Try again later, "
            "or choose an existing rtlsdr.dll.", "offline" if exc.code >= 500 else "error") from exc
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
        raise DriverInstallError(
            "Couldn't download the driver. Check your internet connection, then try again, "
            "or choose an existing rtlsdr.dll.", "offline") from exc
    try:
        with resp:
            length = None
            try:
                raw_len = resp.headers.get("Content-Length")
                length = int(raw_len) if raw_len is not None else None
            except (TypeError, ValueError, AttributeError):
                length = None
            if length is not None and length > MAX_ZIP_BYTES:
                raise DriverInstallError("The download is larger than expected, so it was stopped.")
            buf = io.BytesIO()
            while True:
                if cancelled is not None and cancelled():
                    raise DriverInstallError("Download cancelled.", "cancelled")
                try:
                    chunk = resp.read(64 * 1024)
                except (socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
                    raise DriverInstallError(
                        "The download was interrupted before it finished. Nothing was installed. "
                        "Check your connection and try again.", "partial") from exc
                if not chunk:
                    break
                buf.write(chunk)
                if buf.tell() > MAX_ZIP_BYTES:
                    raise DriverInstallError("The download is larger than expected, so it was stopped.")
                if progress is not None:
                    progress(buf.tell(), length)
            data = buf.getvalue()
    except DriverInstallError:
        raise
    except Exception as exc:
        raise DriverInstallError(
            "The download was interrupted before it finished. Nothing was installed.",
            "partial") from exc
    if not data:
        raise DriverInstallError("The download was empty. Nothing was installed.", "partial")
    if length is not None and len(data) != length:
        raise DriverInstallError(
            f"The download stopped early ({len(data)} of {length} bytes). Nothing was installed. "
            "Try again.", "partial")
    return data


def _unsafe_name(name: str) -> str | None:
    if not name:
        return "empty name"
    if "\0" in name:
        return "NUL byte"
    norm = name.replace("\\", "/")
    if norm.startswith("/") or norm.startswith("//"):
        return "absolute path"
    if len(norm) >= 2 and norm[1] == ":":
        return "drive letter"
    parts = PurePosixPath(norm).parts
    if ".." in parts:
        return "parent folder (..)"
    return None


def check_archive_safe(zf: zipfile.ZipFile) -> None:
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        raise DriverInstallError("The driver archive has too many files.", "unsafe_archive")
    for info in infos:
        why = _unsafe_name(info.filename)
        if why is None and getattr(info, "orig_filename", info.filename) != info.filename:
            why = "NUL byte"
        mode = (info.external_attr >> 16) & 0xFFFF
        if why is None and stat.S_ISLNK(mode):
            why = "symbolic link"
        if why is None and info.file_size > MAX_MEMBER_BYTES:
            why = "file too large"
        if why is not None:
            raise DriverInstallError(
                f"The driver archive contains an unsafe entry ({info.filename!r}: {why}). "
                "Nothing was installed.", "unsafe_archive")


def extract_driver_dll(zip_bytes: bytes, expect_dll_sha256: str | None = DRIVER_DLL_SHA256) -> bytes:
    """Return x64/rtlsdr.dll from a verified zip, after safety checks."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise DriverInstallError("The downloaded driver file isn't a valid zip archive. "
                                 "Nothing was installed.", "unsafe_archive") from exc
    with zf:
        check_archive_safe(zf)
        try:
            info = zf.getinfo(DRIVER_MEMBER)
        except KeyError as exc:
            raise DriverInstallError(
                f"The driver archive doesn't contain {DRIVER_MEMBER}. Nothing was installed.",
                "unsafe_archive") from exc
        try:
            data = zf.read(info)
        except (zipfile.BadZipFile, EOFError, OSError) as exc:
            raise DriverInstallError("The driver archive is damaged. Nothing was installed.",
                                     "unsafe_archive") from exc
    if expect_dll_sha256 and sha256_bytes(data) != expect_dll_sha256.lower():
        raise DriverInstallError(
            "The rtlsdr.dll inside the archive doesn't match the expected checksum. "
            "Nothing was installed.", "hash_mismatch")
    if dll_bitness_bytes(data) != "x64":
        raise DriverInstallError("The extracted rtlsdr.dll isn't a 64-bit Windows DLL. "
                                 "Nothing was installed.")
    return data


def dll_bitness_bytes(data: bytes) -> str | None:
    if len(data) < 64 or data[:2] != b"MZ":
        return None
    pe_off = int.from_bytes(data[0x3C:0x40], "little")
    sig = data[pe_off:pe_off + 6]
    if sig[:4] != b"PE\0\0":
        return None
    machine = int.from_bytes(sig[4:6], "little")
    return {0x8664: "x64", 0x14C: "x86", 0xAA64: "arm64"}.get(machine, hex(machine))


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise DriverInstallError(f"Couldn't save the driver to {path.parent} ({exc}).") from exc


def install_from_zip_bytes(zip_bytes: bytes, folder: Path | None = None,
                          expect_zip_sha256: str | None = DRIVER_ZIP_SHA256,
                          expect_dll_sha256: str | None = DRIVER_DLL_SHA256,
                          source: str = DRIVER_URL) -> InstallResult:
    got = sha256_bytes(zip_bytes)
    if expect_zip_sha256 and got != expect_zip_sha256.lower():
        raise DriverInstallError(
            "The downloaded driver doesn't match the expected SHA256 checksum, so it was not "
            f"installed. Expected {expect_zip_sha256.lower()}, got {got}.",
            "hash_mismatch")
    dll = extract_driver_dll(zip_bytes, expect_dll_sha256)
    dest = target_dll_path(folder)
    _atomic_write(dest, dll)
    return InstallResult(dest, sha256_bytes(dll), source)


def download_and_install(folder: Path | None = None, url: str = DRIVER_URL,
                         progress: Callable[[int, int | None], None] | None = None,
                         cancelled: Callable[[], bool] | None = None,
                         opener: Callable | None = None,
                         expect_zip_sha256: str | None = DRIVER_ZIP_SHA256,
                         expect_dll_sha256: str | None = DRIVER_DLL_SHA256) -> InstallResult:
    """Download the pinned release, verify it, and save x64/rtlsdr.dll. Call only after consent."""
    data = download_bytes(url, progress=progress, cancelled=cancelled, opener=opener)
    return install_from_zip_bytes(data, folder, expect_zip_sha256, expect_dll_sha256, url)


def install_existing(path: str | os.PathLike, folder: Path | None = None) -> InstallResult:
    """Use a driver the user already has: an rtlsdr.dll, or the official Release.zip.

    A zip must match the pinned SHA256. A DLL is copied as-is (the user chose it),
    but it must be a 64-bit Windows DLL.
    """
    src = Path(path)
    if not src.is_file():
        raise DriverInstallError(f"{src} doesn't exist.")
    if src.suffix.lower() == ".zip":
        if src.stat().st_size > MAX_ZIP_BYTES:
            raise DriverInstallError("That zip file is too large to be the RTL-SDR driver release.")
        return install_from_zip_bytes(src.read_bytes(), folder, source=str(src))
    bits = dll_bitness(src)
    if bits is None:
        raise DriverInstallError(f"{src.name} isn't a Windows DLL. Choose rtlsdr.dll or Release.zip.")
    if bits != "x64":
        raise DriverInstallError(
            f"{src.name} is a {bits} DLL, but Ether Browser needs the 64-bit (x64) rtlsdr.dll. "
            "Choose the file from the x64 folder.")
    dest = target_dll_path(folder)
    if src.resolve() != dest.resolve():
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
        except OSError as exc:
            raise DriverInstallError(f"Couldn't copy {src.name} ({exc}).") from exc
    # Older releases need libusb-1.0.dll / pthreadVC2.dll beside rtlsdr.dll: copy them if present.
    for companion in ("libusb-1.0.dll", "pthreadVC2.dll", "msvcr100.dll"):
        side = src.parent / companion
        if side.is_file():
            try:
                shutil.copyfile(side, dest.parent / companion)
            except OSError:
                pass
    return InstallResult(dest, sha256_file(dest), str(src))
