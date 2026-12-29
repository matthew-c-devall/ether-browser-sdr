r"""SDR Setup screen (v3.8.7).

Shown on first run, whenever no working SDR is available, and from the
"SDR Setup" toolbar button. It lists the known SDR types (RTL-SDR now; more can
be registered in ``modules.sdr_devices``), shows one plain-language state for
the selected type, and offers:

* downloading the official RTL-SDR Blog driver (only after the user agrees),
* choosing an existing rtlsdr.dll or Release.zip,
* the Zadig / WinUSB steps,
* Retry, without restarting the app,
* Simulated RF (Demo), as an explicit choice.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QScrollArea,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QWidget,
    QVBoxLayout,
)

from modules import driver_install as di
from modules import sdr_devices as sd

SETUP_SEEN_KEY = "sdr_setup_seen"
DEMO_CHOSEN_KEY = "sdr_demo_chosen"

DEMO = "demo"
USE_SDR = "sdr"

ZADIG_STEPS = (
    "1. Download Zadig from the official site: https://zadig.akeo.ie/ and run it.",
    "2. Plug in the RTL-SDR. In Zadig, open Options and tick \"List All Devices\".",
    "3. In the drop-down, pick \"Bulk-In, Interface (Interface 0)\". Do NOT pick Interface 1, "
    "and do not pick any other USB device: replacing the driver of the wrong device can stop "
    "a keyboard, mouse or other hardware from working.",
    "4. Make sure the driver on the right of the arrow is \"WinUSB\", then click "
    "\"Replace Driver\" or \"Install Driver\" and approve the Windows prompt.",
    "5. Unplug and replug the RTL-SDR, then click Retry here.",
)


class _DownloadThread(QThread):
    progress = Signal(int, object)
    done = Signal(object)      # InstallResult
    failed = Signal(str, str)  # message, kind

    def __init__(self, folder=None, parent=None) -> None:
        super().__init__(parent)
        self.folder = folder
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # noqa: D401
        try:
            res = di.download_and_install(
                self.folder,
                progress=lambda got, total: self.progress.emit(got, total),
                cancelled=self._cancel.is_set)
        except di.DriverInstallError as exc:
            self.failed.emit(str(exc), exc.kind)
        except Exception as exc:  # defensive
            self.failed.emit(f"The driver couldn't be installed ({exc}).", "error")
        else:
            self.done.emit(res)


class SdrSetupDialog(QDialog):
    """Device picker and driver setup."""

    def __init__(self, parent=None, settings=None, probe: Callable[[], list] | None = None,
                 driver_folder=None, radio_in_use: Callable[[], bool] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SDR Setup")
        self.setModal(True)
        self.resize(900, 720)
        self.settings = settings
        self._probe = probe
        self.driver_folder = driver_folder
        self._radio_in_use = radio_in_use or (lambda: False)
        self.choice: str | None = None
        self.results: list[sd.ProbeResult] = []
        self._thread: _DownloadThread | None = None
        self._build()
        self.refresh()

    # -- UI ----------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        intro = QLabel("Choose your SDR. Ether Browser checks the driver and the device and "
                       "tells you exactly what, if anything, is missing.")
        intro.setWordWrap(True)
        outer.addWidget(intro)

        row = QHBoxLayout()
        self.device_list = QListWidget()
        self.device_list.setMinimumWidth(250)
        self.device_list.setMaximumWidth(330)
        self.device_list.setWordWrap(True)
        self.device_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for b in sd.backends():
            item = QListWidgetItem(b.name + (" (experimental)" if b.experimental else ""))
            item.setData(Qt.ItemDataRole.UserRole, b.id)
            self.device_list.addItem(item)
        self.device_list.setCurrentRow(0)
        self.device_list.currentRowChanged.connect(lambda _i: self._show_selected())
        row.addWidget(self.device_list)

        right = QVBoxLayout()
        self.state_label = QLabel()
        self.state_label.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.state_label.setWordWrap(True)
        right.addWidget(self.state_label)
        self.message_label = QLabel()
        self.message_label.setWordWrap(True)
        self.message_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.message_label)
        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color: gray;")
        self.detail_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.detail_label)

        drv = QGroupBox("RTL-SDR driver file (rtlsdr.dll)")
        dl = QVBoxLayout(drv)
        src = QLabel(
            f'Source: official RTL-SDR Blog Windows release {di.DRIVER_VERSION}, '
            f'<a href="{di.DRIVER_URL}">Release.zip</a> '
            f'(<a href="{di.DRIVER_RELEASE_PAGE}">release page</a>).<br>'
            f'License: {di.DRIVER_LICENSE} '
            f'(<a href="{di.DRIVER_SOURCE_PAGE}">rtl-sdr-blog source</a>). '
            f'The download is checked against a pinned SHA256 before it is used.<br>'
            f'SHA256 of Release.zip:<br><small>{di.DRIVER_ZIP_SHA256[:32]}<br>'
            f'{di.DRIVER_ZIP_SHA256[32:]}</small>')
        src.setWordWrap(True)
        src.setOpenExternalLinks(True)
        src.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        dl.addWidget(src)
        btns = QHBoxLayout()
        self.download_button = QPushButton("Download official driver...")
        self.download_button.clicked.connect(self.download_driver)
        btns.addWidget(self.download_button)
        self.choose_button = QPushButton("Choose existing rtlsdr.dll or Release.zip...")
        self.choose_button.clicked.connect(self.choose_existing)
        btns.addWidget(self.choose_button)
        btns.addStretch(1)
        dl.addLayout(btns)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        dl.addWidget(self.progress)
        self.install_label = QLabel()
        self.install_label.setWordWrap(True)
        dl.addWidget(self.install_label)
        right.addWidget(drv)

        zad = QGroupBox("Windows USB driver (WinUSB, installed with Zadig)")
        zl = QVBoxLayout(zad)
        zt = QLabel("<br>".join(s.replace("https://zadig.akeo.ie/",
                                          f'<a href="{di.ZADIG_URL}">https://zadig.akeo.ie/</a>')
                                 for s in ZADIG_STEPS))
        zt.setWordWrap(True)
        zt.setOpenExternalLinks(True)
        zt.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        zl.addWidget(zt)
        right.addWidget(zad)
        right.addStretch(1)
        right_widget = QWidget()
        right_widget.setLayout(right)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(right_widget)
        row.addWidget(scroll, 1)
        outer.addLayout(row, 1)

        bottom = QHBoxLayout()
        self.retry_button = QPushButton("Retry")
        self.retry_button.setToolTip("Check the driver and device again, without restarting")
        self.retry_button.clicked.connect(self.refresh)
        bottom.addWidget(self.retry_button)
        bottom.addStretch(1)
        self.demo_button = QPushButton("Use Simulated RF (Demo)")
        self.demo_button.setToolTip("Explore Ether Browser without an SDR. Demo mode has no live audio.")
        self.demo_button.clicked.connect(self.choose_demo)
        bottom.addWidget(self.demo_button)
        self.use_button = QPushButton("Use this SDR")
        self.use_button.clicked.connect(self.choose_sdr)
        bottom.addWidget(self.use_button)
        outer.addLayout(bottom)

    # -- probing -------------------------------------------------------------
    def refresh(self) -> None:
        try:
            in_use = bool(self._radio_in_use())
        except Exception:
            in_use = False
        if self._probe is not None:
            self.results = list(self._probe())
        else:
            self.results = sd.probe_all(try_open=not in_use)
        for i in range(self.device_list.count()):
            bid = self.device_list.item(i).data(Qt.ItemDataRole.UserRole)
            for r in self.results:
                if r.backend_id == bid:
                    b = sd.backend_by_id(bid)
                    name = b.name if b else bid
                    self.device_list.item(i).setText(f"{name}  -  {r.title}")
        self._show_selected()

    def selected_result(self) -> sd.ProbeResult | None:
        item = self.device_list.currentItem()
        if item is None:
            return None
        bid = item.data(Qt.ItemDataRole.UserRole)
        for r in self.results:
            if r.backend_id == bid:
                return r
        return None

    def _show_selected(self) -> None:
        r = self.selected_result()
        if r is None:
            self.state_label.setText("")
            self.message_label.setText("")
            return
        self.state_label.setText(r.title)
        self.message_label.setText(r.message)
        bits = []
        if r.library_path:
            bits.append(f"Driver file: {r.library_path}")
        if r.detail and r.detail != r.message:
            bits.append(f"Details: {r.detail}")
        if r.state == sd.DRIVER_MISSING and r.searched:
            shown = [str(p) for p in r.searched if p.parent.name in ("drivers", "x64") or p.parent == p.parent.parent][:6]
            bits.append("Looked in: " + "; ".join(shown) + (" ..." if len(r.searched) > 8 else ""))
        self.detail_label.setText("\n".join(bits))
        self.use_button.setEnabled(r.ready)

    # -- driver install -------------------------------------------------------
    def _confirm_download(self) -> bool:
        folder = self.driver_folder or sd_user_dir()
        text = (f"Download the official RTL-SDR Blog driver {di.DRIVER_VERSION}?\n\n"
                f"From: {di.DRIVER_URL}\n"
                f"License: {di.DRIVER_LICENSE}\n\n"
                "The file is checked against its pinned SHA256, and only x64\\rtlsdr.dll is "
                f"saved, to:\n{folder}\n\nDownload now?")
        answer = QMessageBox.question(self, "Download driver", text,
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def download_driver(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        if not self._confirm_download():
            self.install_label.setText("Download cancelled. Nothing was downloaded.")
            return
        self.start_download()

    def start_download(self) -> None:
        """Start the download (call only after the user agreed)."""
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.install_label.setText("Downloading...")
        self.download_button.setEnabled(False)
        t = _DownloadThread(self.driver_folder, self)
        t.progress.connect(self._on_progress)
        t.done.connect(self._on_installed)
        t.failed.connect(self._on_install_failed)
        t.finished.connect(lambda: self.download_button.setEnabled(True))
        self._thread = t
        t.start()

    def _on_progress(self, got: int, total) -> None:
        if total:
            self.progress.setRange(0, int(total))
            self.progress.setValue(int(got))
        self.install_label.setText(f"Downloading... {got // 1024} KiB")

    def _on_installed(self, res) -> None:
        self.progress.setVisible(False)
        self.install_label.setText(f"Driver installed: {res.path}")
        self.refresh()

    def _on_install_failed(self, message: str, kind: str) -> None:
        self.progress.setVisible(False)
        prefix = {
            "offline": "Offline: ",
            "hash_mismatch": "Checksum mismatch: ",
            "partial": "Incomplete download: ",
            "unsafe_archive": "Unsafe archive: ",
        }.get(kind, "")
        self.install_label.setText(prefix + message)

    def choose_existing(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Choose rtlsdr.dll or the RTL-SDR Blog Release.zip", "",
                "RTL-SDR driver (rtlsdr.dll Release.zip);;DLL files (*.dll);;Zip files (*.zip);;All files (*)")
        if not path:
            return
        try:
            res = di.install_existing(path, self.driver_folder)
        except di.DriverInstallError as exc:
            self.install_label.setText(str(exc))
            return
        self.install_label.setText(f"Driver installed: {res.path}")
        self.refresh()

    # -- choices --------------------------------------------------------------
    def choose_demo(self) -> None:
        self.choice = DEMO
        if self.settings is not None:
            self.settings.set(SETUP_SEEN_KEY, True)
            self.settings.set(DEMO_CHOSEN_KEY, True)
        self.accept()

    def choose_sdr(self) -> None:
        self.choice = USE_SDR
        if self.settings is not None:
            self.settings.set(SETUP_SEEN_KEY, True)
            self.settings.set(DEMO_CHOSEN_KEY, False)
        self.accept()

    def reject(self) -> None:  # noqa: N802 - closed without choosing
        if self.settings is not None:
            self.settings.set(SETUP_SEEN_KEY, True)
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        t = self._thread
        if t is not None and t.isRunning():
            t.cancel()
            t.wait(5000)
        super().closeEvent(event)


def sd_user_dir():
    from modules.rtlsdr_source import user_driver_dir
    return user_driver_dir()


def should_show_setup(settings, results: list, forced_sim: bool | None = None) -> bool:
    """First run, or no working SDR unless the user already chose Demo."""
    if forced_sim is None:
        forced_sim = os.environ.get("RADIO_BROWSER_SOURCE", "").lower() == "sim"
    if forced_sim or os.environ.get("ETHER_BROWSER_NO_SETUP") == "1":
        return False
    if not settings.get(SETUP_SEEN_KEY, False):
        return True
    if sd.any_ready(results):
        return False
    return not bool(settings.get(DEMO_CHOSEN_KEY, False))


_ = QUrl
