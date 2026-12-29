r"""SDR Setup screen (v3.8.8).

Shown on first run, whenever no working SDR is available, and from the
"SDR Setup" toolbar button. It lists RTL-SDR, experimental non-RTL SDRs
(Airspy R2/Mini, Airspy HF+, HackRF One, SDRplay), and other common SDRs
(listed honestly as "Not supported yet" with official maker links).

Offers:
* one-click verified downloads (pinned SHA256, only after user consent) for
  RTL-SDR Blog V1.4.1 and Airspy v1.0.10,
* official download page links + choosing an existing 64-bit DLL for
  Airspy HF+, HackRF One, and SDRplay (proprietary),
* the Zadig / WinUSB steps where relevant,
* Retry without restarting,
* remembering the user's chosen SDR (defaulting to RTL-SDR when several are ready),
* Simulated RF (Demo), as an explicit choice.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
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
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from modules import driver_install as di
from modules import sdr_devices as sd

SETUP_SEEN_KEY = "sdr_setup_seen"
DEMO_CHOSEN_KEY = "sdr_demo_chosen"

DEMO = "demo"
USE_SDR = "sdr"

ZADIG_STEPS = (
    "1. Download Zadig from the official site: https://zadig.akeo.ie/ and run it.",
    "2. Plug in the SDR. In Zadig, open Options and tick \"List All Devices\".",
    "3. In the drop-down, pick your SDR (for RTL-SDR: \"Bulk-In, Interface (Interface 0)\" - "
    "do NOT pick Interface 1; for HackRF: \"HackRF One\"). Do not pick any other USB device: "
    "replacing the driver of the wrong device can stop a keyboard, mouse or other hardware.",
    "4. Make sure the driver on the right of the arrow is \"WinUSB\", then click "
    "\"Replace Driver\" or \"Install Driver\" and approve the Windows prompt.",
    "5. Unplug and replug the SDR, then click Retry here.",
)


class _DownloadThread(QThread):
    progress = Signal(int, object)
    done = Signal(object)      # InstallResult
    failed = Signal(str, str)  # message, kind

    def __init__(self, backend_id: str = "rtlsdr", folder=None, parent=None) -> None:
        super().__init__(parent)
        self.backend_id = backend_id
        self.folder = folder
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # noqa: D401
        try:
            if self.backend_id == "airspy":
                res = di.download_and_install_airspy(
                    self.folder,
                    progress=lambda got, total: self.progress.emit(got, total),
                    cancelled=self._cancel.is_set)
            else:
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
        self.resize(940, 740)
        self.settings = settings
        self._probe = probe
        self.driver_folder = driver_folder
        self._radio_in_use = radio_in_use or (lambda: False)
        self.choice: str | None = None
        self.selected_backend_id: str | None = None
        self.results: list[sd.ProbeResult] = []
        self._thread: _DownloadThread | None = None
        self._initial_pick_done = False
        self._build()
        self.refresh()

    # -- UI ----------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        intro = QLabel("Choose your SDR. Ether Browser checks the driver and the device and "
                       "tells you exactly what, if anything, is missing. Non-RTL SDRs are "
                       "experimental and untested on real hardware.")
        intro.setWordWrap(True)
        outer.addWidget(intro)

        row = QHBoxLayout()
        self.device_list = QListWidget()
        self.device_list.setMinimumWidth(260)
        self.device_list.setMaximumWidth(350)
        self.device_list.setWordWrap(True)
        self.device_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for b in sd.backends():
            item = QListWidgetItem(self._device_list_text(b))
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

        self.experimental_label = QLabel("")
        self.experimental_label.setWordWrap(True)
        self.experimental_label.setStyleSheet(
            "background: #3a2e00; color: #ffd966; padding: 6px; border-radius: 4px;")
        self.experimental_label.setVisible(False)
        right.addWidget(self.experimental_label)

        self.message_label = QLabel()
        self.message_label.setWordWrap(True)
        self.message_label.setOpenExternalLinks(True)
        self.message_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        right.addWidget(self.message_label)

        self.caps_label = QLabel()
        self.caps_label.setWordWrap(True)
        self.caps_label.setStyleSheet("color: #666;")
        right.addWidget(self.caps_label)

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color: gray;")
        self.detail_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.detail_label)

        self.driver_box = QGroupBox("Driver file")
        dl = QVBoxLayout(self.driver_box)
        self.driver_source_label = QLabel()
        self.driver_source_label.setWordWrap(True)
        self.driver_source_label.setOpenExternalLinks(True)
        self.driver_source_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction)
        dl.addWidget(self.driver_source_label)

        btns = QHBoxLayout()
        self.download_button = QPushButton("Download official driver...")
        self.download_button.clicked.connect(self.download_driver)
        btns.addWidget(self.download_button)
        self.open_page_button = QPushButton("Open official download page")
        self.open_page_button.clicked.connect(self.open_official_page)
        btns.addWidget(self.open_page_button)
        self.choose_button = QPushButton("Choose existing DLL...")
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
        right.addWidget(self.driver_box)

        self.zadig_box = QGroupBox("Windows USB driver (WinUSB, installed with Zadig)")
        zl = QVBoxLayout(self.zadig_box)
        zt = QLabel("<br>".join(s.replace("https://zadig.akeo.ie/",
                                          f'<a href="{di.ZADIG_URL}">https://zadig.akeo.ie/</a>')
                                 for s in ZADIG_STEPS))
        zt.setWordWrap(True)
        zt.setOpenExternalLinks(True)
        zt.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        zl.addWidget(zt)
        right.addWidget(self.zadig_box)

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
        self.demo_button.clicked.connect(self.use_demo)
        bottom.addWidget(self.demo_button)
        self.use_button = QPushButton("Use SDR")
        self.use_button.setDefault(True)
        self.use_button.clicked.connect(self.use_sdr)
        bottom.addWidget(self.use_button)
        outer.addLayout(bottom)

    # -- state -------------------------------------------------------------
    def _current_backend_id(self) -> str:
        item = self.device_list.currentItem()
        if item is not None:
            bid = item.data(Qt.ItemDataRole.UserRole)
            if bid:
                return str(bid)
        return "rtlsdr"

    def _current_backend(self) -> sd.SdrBackend | None:
        return sd.backend_by_id(self._current_backend_id())

    def _select_backend_row(self, backend_id: str) -> None:
        for i in range(self.device_list.count()):
            item = self.device_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == backend_id:
                self.device_list.setCurrentRow(i)
                return

    def refresh(self) -> None:
        if self._probe is not None:
            self.results = list(self._probe())
        else:
            self.results = sd.probe_all(
                try_open=not self._radio_in_use(),
                settings=self.settings)
        for i in range(self.device_list.count()):
            item = self.device_list.item(i)
            bid = item.data(Qt.ItemDataRole.UserRole)
            b = sd.backend_by_id(bid)
            if b is not None:
                item.setText(self._device_list_text(b, self._result_for(bid)))
        self.device_list.doItemsLayout()
        if not self._initial_pick_done:
            self._initial_pick_done = True
            pref = sd.selected_backend_id(self.settings) if self.settings is not None else ""
            active = sd.choose_active_backend(self.results, preferred_id=pref)
            if active is not None:
                self._select_backend_row(active.backend_id)
            elif pref:
                self._select_backend_row(pref)
        self._show_selected()

    @staticmethod
    def _device_list_text(b: sd.SdrBackend, res: sd.ProbeResult | None = None) -> str:
        if not b.supported:
            return f"{b.name} (not supported yet)"
        name = b.name + (" (experimental)" if b.experimental else "")
        return f"{name}  -  {res.title}" if res is not None else name

    def _result_for(self, backend_id: str) -> sd.ProbeResult | None:
        for r in self.results:
            if r.backend_id == backend_id:
                return r
        return None

    def _driver_html_for(self, backend: sd.SdrBackend) -> str:
        if backend.id == "rtlsdr":
            return (
                f'Source: official RTL-SDR Blog Windows release {di.DRIVER_VERSION}, '
                f'<a href="{di.DRIVER_URL}">Release.zip</a> '
                f'(<a href="{di.DRIVER_RELEASE_PAGE}">release page</a>).<br>'
                f'License: {di.DRIVER_LICENSE} '
                f'(<a href="{di.DRIVER_SOURCE_PAGE}">rtl-sdr-blog source</a>). '
                f'The download is checked against a pinned SHA256 before it is used.<br>'
                f'SHA256 of Release.zip:<br><small>{di.DRIVER_ZIP_SHA256[:32]}<br>'
                f'{di.DRIVER_ZIP_SHA256[32:]}</small>'
            )
        if backend.id == "airspy":
            return (
                f'Source: official Airspy Windows release {di.AIRSPY_DRIVER_VERSION}, '
                f'<a href="{di.AIRSPY_DRIVER_URL}">airspy_host_tools_win32_x86_x64_v1_0_10.zip</a> '
                f'(<a href="{di.AIRSPY_DRIVER_RELEASE_PAGE}">release page</a>).<br>'
                f'License: {di.AIRSPY_DRIVER_LICENSE} '
                f'(<a href="{di.AIRSPY_DRIVER_SOURCE_PAGE}">airspyone_host source</a>). '
                f'The download is checked against a pinned SHA256 before it is used.<br>'
                f'SHA256 of zip:<br><small>{di.AIRSPY_DRIVER_ZIP_SHA256[:32]}<br>'
                f'{di.AIRSPY_DRIVER_ZIP_SHA256[32:]}</small>'
            )
        if backend.id == "airspyhf":
            return (
                f'Official source: <a href="{di.AIRSPYHF_OFFICIAL_URL}">airspy/airspyhf</a> '
                f'(source only on GitHub) or the official <a href="{di.AIRSPYHF_DOWNLOAD_PAGE}">SDR# package</a> '
                f'(which includes airspyhf.dll).<br>'
                f'License: {di.AIRSPYHF_LICENSE}. No standalone Windows DLL zip is published on GitHub, '
                f'so choose an existing 64-bit airspyhf.dll below.'
            )
        if backend.id == "hackrf":
            return (
                f'Official source: <a href="{di.HACKRF_OFFICIAL_URL}">Great Scott Gadgets HackRF releases</a> '
                f'and <a href="{di.HACKRF_DOCS_URL}">Windows install docs</a> (Radioconda recommended).<br>'
                f'License: {di.HACKRF_LICENSE}. No standalone Windows DLL zip is published on GitHub, '
                f'so choose an existing 64-bit hackrf.dll below.'
            )
        if backend.id == "sdrplay":
            return (
                f'Official download: <a href="{di.SDRPLAY_OFFICIAL_URL}">SDRplay Hardware API v3 (sdrplay.com/api)</a>.<br>'
                f'License: {di.SDRPLAY_LICENSE}. Because the SDRplay API is proprietary, Ether Browser does '
                f'not download it for you. Install the official Windows API v3, then click Retry or choose '
                f'sdrplay_api.dll (typically in C:\\Program Files\\SDRplay\\API\\x64\\).'
            )
        return ""

    def _show_selected(self) -> None:
        bid = self._current_backend_id()
        backend = sd.backend_by_id(bid)
        res = self._result_for(bid)
        if res is None:
            if backend is not None and not backend.supported:
                res = backend.probe()
            else:
                self.state_label.setText("Not checked")
                self.message_label.setText("")
                self.detail_label.setText("")
                self.experimental_label.setVisible(False)
                self.caps_label.setText("")
                self.use_button.setEnabled(False)
                return

        self.state_label.setText(res.title)
        self.message_label.setText(res.message)
        experimental = bool(backend and backend.experimental)
        if experimental:
            name = backend.name.split("(")[0].strip()
            self.experimental_label.setText(
                f"Experimental: this hasn't been tried with a real {name} yet, "
                "so some things may not work.")
        else:
            self.experimental_label.setText("")
        self.experimental_label.setVisible(experimental)
        self.caps_label.setText(backend.capabilities_note if backend else "")
        self.caps_label.setVisible(bool(backend and backend.capabilities_note))

        parts = []
        if res.library_path is not None:
            parts.append(f"Driver file: {res.library_path}")
        if res.detail and (not res.library_path or res.detail != f"Driver file: {res.library_path}"):
            parts.append(res.detail)
        self.detail_label.setText("\n".join(parts))

        if backend is None or not backend.supported:
            self.driver_box.setVisible(False)
            self.zadig_box.setVisible(False)
            self.use_button.setEnabled(False)
            self.use_button.setText("Use SDR")
            return

        self.driver_box.setVisible(True)
        self.driver_box.setTitle(f"{backend.name} driver file ({backend.dll_label})")
        self.driver_source_label.setText(self._driver_html_for(backend))
        self.download_button.setVisible(backend.can_download)
        self.open_page_button.setVisible(not backend.can_download and bool(backend.official_url))
        if backend.id == "sdrplay":
            self.open_page_button.setText("Open official SDRplay API page")
        else:
            self.open_page_button.setText("Open official download page")
        self.choose_button.setVisible(backend.can_choose_dll)
        if backend.id == "rtlsdr":
            self.choose_button.setText("Choose existing rtlsdr.dll or Release.zip...")
        elif backend.id == "airspy":
            self.choose_button.setText("Choose existing airspy.dll or release zip...")
        else:
            self.choose_button.setText(f"Choose existing {backend.dll_label}...")
        self.zadig_box.setVisible(backend.show_zadig)

        self.use_button.setEnabled(res.ready)
        short = "RTL-SDR" if backend.id == "rtlsdr" else backend.name.split("(")[0].strip()
        self.use_button.setText(f"Use {short}")

    # -- actions -----------------------------------------------------------
    def open_official_page(self) -> None:
        backend = self._current_backend()
        if backend and backend.official_url:
            QDesktopServices.openUrl(QUrl(backend.official_url))

    def _confirm_download(self) -> bool:
        backend = self._current_backend()
        if backend is None or not backend.can_download:
            return False
        if backend.id == "airspy":
            title = "Download official Airspy driver?"
            body = (
                f"Ether Browser will download the official Airspy Windows release "
                f"({di.AIRSPY_DRIVER_VERSION}) from:\n\n{di.AIRSPY_DRIVER_URL}\n\n"
                f"License: {di.AIRSPY_DRIVER_LICENSE}\n"
                f"Expected SHA256: {di.AIRSPY_DRIVER_ZIP_SHA256}\n\n"
                "The x64 DLLs (airspy.dll, libusb-1.0.dll, pthreadVC2.dll) will be verified "
                "and saved to your per-user Ether Browser drivers\\airspy folder. Continue?"
            )
        else:
            title = "Download official RTL-SDR driver?"
            body = (
                f"Ether Browser will download the official RTL-SDR Blog Windows release "
                f"({di.DRIVER_VERSION}) from:\n\n{di.DRIVER_URL}\n\n"
                f"License: {di.DRIVER_LICENSE}\n"
                f"Expected SHA256: {di.DRIVER_ZIP_SHA256}\n\n"
                "Only x64/rtlsdr.dll will be extracted, after verifying the SHA256, and saved "
                "to your per-user Ether Browser drivers folder. Continue?"
            )
        reply = QMessageBox.question(
            self, title, body,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        return reply == QMessageBox.StandardButton.Yes

    def download_driver(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        if not self._confirm_download():
            self.install_label.setText("Nothing was downloaded.")
            return
        self.start_download()

    def start_download(self) -> None:
        backend = self._current_backend()
        bid = backend.id if backend is not None else "rtlsdr"
        self._set_busy(True)
        self.install_label.setText("Downloading and verifying official driver...")
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self._thread = _DownloadThread(backend_id=bid, folder=self.driver_folder, parent=self)
        self._thread.progress.connect(self._on_progress)
        self._thread.done.connect(self._on_download_done)
        self._thread.failed.connect(self._on_install_failed)
        self._thread.start()

    def _on_progress(self, got: int, total) -> None:
        if total:
            self.progress.setRange(0, int(total))
            self.progress.setValue(int(got))
        else:
            self.progress.setRange(0, 0)

    def _on_download_done(self, res: di.InstallResult) -> None:
        self._set_busy(False)
        self.progress.setVisible(False)
        self.install_label.setText(f"Installed verified {res.path.name} to {res.path}.")
        self.refresh()

    def _on_install_failed(self, message: str, kind: str) -> None:
        self._set_busy(False)
        self.progress.setVisible(False)
        prefix = {
            "offline": "Offline: ",
            "hash_mismatch": "Checksum mismatch: ",
            "unsafe_archive": "Unsafe archive: ",
            "partial": "Incomplete download: ",
            "cancelled": "Cancelled: ",
        }.get(kind, "")
        self.install_label.setText(prefix + message)

    def choose_existing(self) -> None:
        backend = self._current_backend()
        if backend is None or not backend.can_choose_dll:
            return
        if backend.id == "rtlsdr":
            filt = "RTL-SDR driver (rtlsdr.dll Release.zip *.dll *.zip);;All files (*)"
            title = "Choose rtlsdr.dll or Release.zip"
        elif backend.id == "airspy":
            filt = "Airspy driver (airspy.dll *.dll *.zip);;All files (*)"
            title = "Choose airspy.dll or Airspy release zip"
        else:
            filt = f"{backend.name} driver ({backend.dll_label} *.dll);;All files (*)"
            title = f"Choose {backend.dll_label}"
        path, _ = QFileDialog.getOpenFileName(self, title, "", filt)
        if not path:
            return
        try:
            if backend.id == "rtlsdr":
                res = di.install_existing(path, self.driver_folder)
            elif backend.id == "airspy":
                res = di.install_existing_airspy(path, self.driver_folder)
            elif backend.id == "sdrplay":
                # Keep SDRplay API DLL in place (it talks to the installed SDRplay service)
                res = di.install_existing_dll(
                    path, backend_id="sdrplay", target_name="sdrplay_api.dll",
                    folder=self.driver_folder, copy_file=False)
                if self.settings is not None:
                    sd.set_saved_dll_path("sdrplay", res.path, self.settings)
            else:
                res = di.install_existing_dll(
                    path, backend_id=backend.id, target_name=backend.dll_label,
                    folder=self.driver_folder, copy_file=True)
                if self.settings is not None:
                    sd.set_saved_dll_path(backend.id, res.path, self.settings)
        except di.DriverInstallError as exc:
            self.install_label.setText(str(exc))
            return
        self.install_label.setText(f"Using {res.path.name} from {res.path}.")
        self.refresh()

    def _set_busy(self, busy: bool) -> None:
        self.download_button.setEnabled(not busy)
        self.choose_button.setEnabled(not busy)
        self.retry_button.setEnabled(not busy)
        self.device_list.setEnabled(not busy)

    def use_sdr(self) -> None:
        bid = self._current_backend_id()
        self.selected_backend_id = bid
        if self.settings is not None:
            self.settings.set(SETUP_SEEN_KEY, True)
            self.settings.set(DEMO_CHOSEN_KEY, False)
            sd.set_selected_backend_id(bid, self.settings)
        self.choice = USE_SDR
        self.accept()

    def use_demo(self) -> None:
        if self.settings is not None:
            self.settings.set(SETUP_SEEN_KEY, True)
            self.settings.set(DEMO_CHOSEN_KEY, True)
        self.choice = DEMO
        self.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._thread is not None and self._thread.isRunning():
            self._thread.cancel()
            self._thread.wait(3000)
        super().closeEvent(event)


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
