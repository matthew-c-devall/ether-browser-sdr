"""Main window for Ether Browser, a radio-based internet browser.

A fully functional Chromium browser (QtWebEngine) whose tabs can also be
native SDR radio tabs. Typing rf.<mode>.<frequency> (for example
rf.fm.97.9) into the address bar turns the current tab into a radio tab;
typing a website turns it back into a web tab.
"""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QLabel,
    QLineEdit,
    QMainWindow,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import os
import modules  # noqa: F401  (registers built-in radio modules)
from modules.base import RadioTabWidget, create_radio_tab
from modules.monitor import MonitorView
from modules.scan_view import ScanView
from modules.map_view import MapView
from modules.presets import PresetStore
from modules.rtlsdr_worker import RtlSdrWorker  # v3.8.7: SDR Setup checks whether we hold the dongle
from rf_router import RfTarget, format_rf_address, parse_address
from version import APP_NAME, __version__

APP_TITLE = APP_NAME
HOME_ADDRESS = "home"

WELCOME_HTML = """
<!doctype html>
<html><head><meta charset="utf-8"><title>Ether Browser</title>
<style>
 body { font-family: Segoe UI, sans-serif; background: #1e2128; color: #e6e6e6;
        display: flex; justify-content: center; padding-top: 60px; }
 .card { max-width: 640px; }
 h1 { font-size: 36px; margin-bottom: 4px; }
 p.sub { color: #9aa0aa; margin-top: 0; }
 code { background: #2b303b; padding: 2px 6px; border-radius: 4px; }
 li { margin: 6px 0; }
 a { color: #6cb6ff; }
</style></head>
<body><div class="card">
 <h1>Ether Browser</h1>
 <p class="sub">A modern web browser with a software-defined radio built in.</p>
 <p>Type a website in the address bar, or tune a radio frequency with an
    <code>rf.</code> address:</p>
 <ol>
  <li><code>rf.fm.97.9</code> &mdash; Commercial FM</li>
  <li><code>rf.am.1090</code> &mdash; Commercial AM</li>
  <li><code>rf.ssb.14.250</code>: Shortwave SSB, ham voice, 1.8 to 30 MHz (receive-only, test version)</li>
  <li><code>rf.wx.162.550</code> &mdash; NOAA Weather Radio</li>
  <li><code>rf.rpt.146.880?offset=-0.6&amp;tone=103.5</code> &mdash; Repeater</li>
  <li><code>rf.aprs.144.390</code> &mdash; APRS</li>
 </ol>
 <p>Try it: <a href="https://rf.invalid/rf.fm.97.9">rf.fm.97.9</a></p>
</div></body></html>
"""


RF_LINK_HOST = "rf.invalid"


def rf_address_from_link(url) -> str | None:
    """'https://rf.invalid/rf.fm.97.9?...' -> 'rf.fm.97.9?...', else None."""
    try:
        if url.host().lower() != RF_LINK_HOST:
            return None
    except Exception:
        return None
    path = url.path().lstrip("/")
    if not path.lower().startswith("rf."):
        return None
    query = url.query()
    return f"{path}?{query}" if query else path


def monitor_icon() -> QIcon:
    """A small 2x2 tile grid, drawn so no image file is needed."""
    pix = QPixmap(18, 18)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#ffffff"))
    for row in range(2):
        for col in range(2):
            p.drawRoundedRect(1 + col * 9, 1 + row * 9, 7, 7, 1.5, 1.5)
    p.end()
    return QIcon(pix)


class PlusTabBar(QTabBar):
    """Tab bar with a Chrome-style "+" button right after the last tab."""

    GAP = 4

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.plus_button = QToolButton(self)
        self.plus_button.setText("+")
        self.plus_button.setToolTip("New tab (Ctrl+T)")
        self.plus_button.setAutoRaise(True)
        self.plus_button.setFixedSize(26, 22)
        self.plus_button.setStyleSheet("QToolButton { font-size: 16px; font-weight: 600; }")
        self.monitor_button = QToolButton(self)
        self.monitor_button.setObjectName("monitorButton")
        self.monitor_button.setText("Monitor")
        self.monitor_button.setIcon(monitor_icon())
        self.monitor_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.monitor_button.setToolTip("Monitor view (Ctrl+M)")
        self.monitor_button.setAutoRaise(False)
        self.monitor_button.setFixedHeight(24)
        self.monitor_button.setStyleSheet(
            "QToolButton { background: #1d6a99; color: #ffffff; border: 1px solid #2c8fc9;"
            " border-radius: 5px; padding: 1px 8px; font-weight: 600; }"
            "QToolButton:hover { background: #2380b6; }")
        self.monitor_button.adjustSize()
        self.scan_button = QToolButton(self)
        self.scan_button.setObjectName("scanButton")
        self.scan_button.setText("Scan")
        self.scan_button.setToolTip("FM auto-scan and saved scan results (Ctrl+Shift+S)")
        self.scan_button.setAutoRaise(False)
        self.scan_button.setFixedHeight(24)
        self.scan_button.setStyleSheet(self.monitor_button.styleSheet())
        self.scan_button.adjustSize()
        self.map_button = QToolButton(self)
        self.map_button.setObjectName("mapButton")
        self.map_button.setText("Map")
        self.map_button.setToolTip("Station map: visual station identifier (Ctrl+Shift+M)")
        self.map_button.setAutoRaise(False)
        self.map_button.setFixedHeight(24)
        self.map_button.setStyleSheet(self.monitor_button.styleSheet())
        self.map_button.adjustSize()

    def reposition_plus(self) -> None:
        b = self.plus_button
        if self.count() == 0:
            x = self.GAP
            y = max(0, (self.height() - b.height()) // 2)
        else:
            r = self.tabRect(self.count() - 1)
            x = r.right() + 1 + self.GAP
            y = r.top() + max(0, (r.height() - b.height()) // 2)
        m = self.monitor_button
        sc = self.scan_button
        room = self.width() - b.width() - m.width() - sc.width() - self.map_button.width() - 4 * self.GAP
        x = min(x, max(0, room))
        b.move(x, y)
        b.raise_()
        m.move(x + b.width() + self.GAP, y + (b.height() - m.height()) // 2)
        m.raise_()
        sc.move(m.x() + m.width() + self.GAP, y + (b.height() - sc.height()) // 2)
        sc.raise_()
        mp = self.map_button
        mp.move(sc.x() + sc.width() + self.GAP, y + (b.height() - mp.height()) // 2)
        mp.raise_()

    def sizeHint(self):  # noqa: N802
        hint = super().sizeHint()
        hint.setWidth(hint.width() + self.plus_button.width() + self.monitor_button.width()
                      + self.scan_button.width() + self.map_button.width() + 5 * self.GAP)
        return hint

    def tabLayoutChange(self) -> None:  # noqa: N802
        super().tabLayoutChange()
        self.reposition_plus()

    def tabInserted(self, index: int) -> None:  # noqa: N802
        super().tabInserted(index)
        QTimer.singleShot(0, self.reposition_plus)

    def tabRemoved(self, index: int) -> None:  # noqa: N802
        super().tabRemoved(index)
        QTimer.singleShot(0, self.reposition_plus)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.reposition_plus()


class BrowserTabWidget(QTabWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.plus_bar = PlusTabBar(self)
        self.setTabBar(self.plus_bar)


class RadioWebPage(QWebEnginePage):
    """Web page that routes rf. links (typed or clicked) to the browser."""

    def __init__(self, tab: "BrowserTab", profile=None) -> None:
        if profile is None:
            super().__init__(tab)
        else:
            super().__init__(profile, tab)
        self._tab = tab

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):  # noqa: N802
        text = url.toString()
        if is_main_frame and text.lower().startswith("rf."):
            self._tab.window_ref.navigate_tab(self._tab, text)
            return False
        # v3.6: links on the Home page (setHtml, base about:blank) can't use a bare
        # "rf." href; Chromium blocks it (about:blank#blocked). They use
        # https://rf.invalid/<rf address>, intercepted here before any network request.
        rf = rf_address_from_link(url)
        if rf is not None:
            if is_main_frame:
                self._tab.window_ref.navigate_tab(self._tab, rf)
            return False
        return super().acceptNavigationRequest(url, nav_type, is_main_frame)

    def createWindow(self, window_type):  # noqa: N802
        # Links that open a new window/tab open a new tab in our browser.
        new_tab = self._tab.window_ref.add_web_tab(QUrl("about:blank"))
        return new_tab.view.page()


class BrowserTab(QWidget):
    """One tab: holds either a Chromium web view or a native radio widget.

    Keeps its own back/forward history as a list of address strings.
    """

    def __init__(self, window_ref: "RadioBrowserWindow") -> None:
        super().__init__()
        self.window_ref = window_ref
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.view: QWebEngineView | None = None
        self.radio: RadioTabWidget | None = None
        self.error: QLabel | None = None
        self.address = HOME_ADDRESS
        self.history: list[str] = []
        self.history_index = -1

    # -- content helpers -------------------------------------------------
    @property
    def kind(self) -> str:
        if self.radio is not None:
            return "radio"
        if self.error is not None:
            return "error"
        return "web"

    def _clear_content(self) -> None:
        if self.radio is not None:
            self.radio.stop()
            self.layout_.removeWidget(self.radio)
            self.radio.hide()  # removed widgets stay painted until deleteLater runs
            self.radio.deleteLater()
            self.radio = None
        if self.view is not None:
            self.layout_.removeWidget(self.view)
            self.view.hide()  # otherwise the old web page shows through the radio tab
            self.view.deleteLater()
            self.view = None
        if self.error is not None:
            self.layout_.removeWidget(self.error)
            self.error.hide()
            self.error.deleteLater()
            self.error = None

    def _ensure_view(self) -> QWebEngineView:
        if self.view is None:
            self._clear_content()
            self.view = QWebEngineView(self)
            self.view.setPage(RadioWebPage(self))
            self.layout_.addWidget(self.view)
            self.view.urlChanged.connect(self._on_url_changed)
            self.view.titleChanged.connect(lambda _t: self.window_ref.refresh_tab(self))
        return self.view

    def show_welcome(self) -> None:
        view = self._ensure_view()
        view.setHtml(WELCOME_HTML, QUrl("about:blank"))
        self.address = HOME_ADDRESS

    def show_web(self, url: str) -> None:
        view = self._ensure_view()
        view.load(QUrl(url))
        self.address = url

    def show_radio(self, target: RfTarget) -> None:
        if self.radio is not None and self.radio.mode == target.mode:
            self.radio.tune(target)
        else:
            self._clear_content()
            self.window_ref.prepare_for_new_radio(self)
            self.radio = create_radio_tab(target, self)
            if target.mode == "am" and hasattr(self.radio, "presets"):
                shared = self.window_ref._shared_presets()
                if shared is not self.radio.presets:
                    self.radio.presets = shared
                    self.radio._rebuild_presets()
            self.radio.tuned.connect(lambda addr: self.window_ref.on_radio_tuned(self, addr))
            self.radio.title_changed.connect(lambda: self.window_ref.refresh_tab(self))
            self.layout_.addWidget(self.radio)
        self.address = format_rf_address(self.radio.target)
        self.window_ref.sync_radio_ownership()

    def show_error(self, attempted: str, message: str) -> None:
        self._clear_content()
        self.error = QLabel(self)
        self.error.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.TextFormat.RichText)
        self.error.setText(
            f"<h2>Can't tune {html.escape(attempted)}</h2>"
            f"<p>{html.escape(message)}</p>"
        )
        self.layout_.addWidget(self.error)
        self.address = attempted

    def tab_title(self) -> str:
        if self.radio is not None:
            return self.radio.tab_title()
        if self.error is not None:
            return "Error"
        if self.address == HOME_ADDRESS:
            return "Home"
        if self.view is not None and self.view.title():
            return self.view.title()
        return self.address

    def display_address(self) -> str:
        return "" if self.address == HOME_ADDRESS else self.address

    # -- history ---------------------------------------------------------
    def push_history(self, address: str) -> None:
        if self.history_index >= 0 and self.history[self.history_index] == address:
            return
        del self.history[self.history_index + 1:]
        self.history.append(address)
        self.history_index = len(self.history) - 1

    def _on_url_changed(self, url: QUrl) -> None:
        # Track navigation that happens inside the web page (links, redirects).
        if self.view is None or self.radio is not None:
            return
        text = url.toString()
        if not text or text == "about:blank":
            return
        self.address = text
        self.push_history(text)
        self.window_ref.refresh_tab(self)

    def stop(self) -> None:
        if self.radio is not None:
            self.radio.stop()
        if self.view is not None:
            self.view.stop()


class RadioBrowserWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE} v{__version__}")
        self.resize(1200, 800)

        self._first_paint_done = False
        self._startup_setup_pending = False
        self._startup_setup_fired = False
        self._startup_setup_fallback: QTimer | None = None
        self._closing = False
        self._build_toolbar()

        self.tabs = BrowserTabWidget()
        self.tabs.plus_bar.plus_button.clicked.connect(self.add_home_tab)
        self.tabs.plus_bar.monitor_button.clicked.connect(
            lambda: self.monitor_action.setChecked(True))
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.setDocumentMode(True)
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(self._on_current_changed)
        self.monitor = MonitorView()
        self.monitor.open_tab.connect(self.open_from_monitor)
        self.monitor.back_requested.connect(lambda: self.monitor_action.setChecked(False))
        self.stack = QStackedWidget()
        self.stack.addWidget(self.tabs)
        self.stack.addWidget(self.monitor)
        self.scan = ScanView(preset_store=self._shared_presets())
        self.scan.tune_requested.connect(self.tune_from_scan)
        self.scan.scan_started.connect(self._scan_started)
        self.scan.scan_ended.connect(self._scan_ended)
        self.scan.preset_added.connect(self._scan_preset_added)
        self.scan.back_requested = None
        self.scan.back_button.clicked.connect(lambda: self.scan_action.setChecked(False))
        self.stack.addWidget(self.scan)
        self._paused_for_scan: list = []
        self.map = MapView(preset_store=self._shared_presets())
        self.map.tune_requested.connect(self.tune_from_map)
        self.map.restore_requested.connect(self.tune_from_history)     # v3.8.6
        self.scan.hunt_requested.connect(self.hunt_from_scan)
        self.map.preset_requested.connect(self._map_preset)
        self.map.back_button.clicked.connect(lambda: self.map_action.setChecked(False))
        # v3.7.2: scans started from the Station Map share the Scan view's engine, settings and handoff
        self.map.scan_started.connect(self._map_scan_started)
        self.map.scan_ended.connect(self._map_scan_ended)
        self.map.scan_settings_provider = self._map_scan_settings
        # v3.8.5: one Scan Threshold, editable from the Scan view or the Station Map
        self.map.threshold_spin.setValue(self.scan.threshold_spin.value())
        self.map.threshold_spin.valueChanged.connect(self.scan.threshold_spin.setValue)
        self.scan.threshold_spin.valueChanged.connect(self.map.threshold_spin.setValue)
        self.map.external_scan_running = self.scan.is_scanning
        self.scan.external_scan_running = self.map.is_scanning
        self.map.library_factory = self.scan.library_factory
        self._map_scan_active = False
        self.stack.addWidget(self.map)
        self.tabs.plus_bar.map_button.clicked.connect(lambda: self.map_action.setChecked(
            not self.map_action.isChecked()))
        self.tabs.plus_bar.scan_button.clicked.connect(lambda: self.scan_action.setChecked(
            not self.scan_action.isChecked()))
        self.setCentralWidget(self.stack)
        self._paused_for_monitor: list = []
        self._monitor_exit_target = None

        self.statusBar().showMessage("Ready")
        self.add_home_tab()

    # -- toolbar ---------------------------------------------------------
    def _build_toolbar(self) -> None:
        bar = QToolBar("Navigation")
        bar.setMovable(False)
        self.addToolBar(bar)

        self.back_action = QAction("\u2190", self)
        self.back_action.setToolTip("Back")
        self.back_action.setShortcut(QKeySequence.StandardKey.Back)
        self.back_action.triggered.connect(self.go_back)
        bar.addAction(self.back_action)

        self.forward_action = QAction("\u2192", self)
        self.forward_action.setToolTip("Forward")
        self.forward_action.setShortcut(QKeySequence.StandardKey.Forward)
        self.forward_action.triggered.connect(self.go_forward)
        bar.addAction(self.forward_action)

        reload_action = QAction("Reload", self)
        reload_action.setShortcut(QKeySequence.StandardKey.Refresh)
        reload_action.triggered.connect(self.reload_tab)
        bar.addAction(reload_action)

        home_action = QAction("Home", self)
        home_action.triggered.connect(self.go_home)
        bar.addAction(home_action)

        self.address_bar = QLineEdit()
        self.address_bar.setPlaceholderText("Enter a website or rf.fm.97.9...")
        self.address_bar.setClearButtonEnabled(True)
        self.address_bar.returnPressed.connect(self._on_address_entered)
        bar.addWidget(self.address_bar)

        self.monitor_action = QAction(monitor_icon(), "Monitor", self)
        self.monitor_action.setCheckable(True)
        self.monitor_action.setShortcut(QKeySequence("Ctrl+M"))
        self.monitor_action.setToolTip("Monitor view: every tab as a tile (Ctrl+M)")
        self.monitor_action.toggled.connect(self.set_monitor_mode)
        bar.addAction(self.monitor_action)

        self.scan_action = QAction("Scan", self)
        self.scan_action.setCheckable(True)
        self.scan_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.scan_action.setToolTip("FM auto-scan: find stations and browse saved scans (Ctrl+Shift+S)")
        self.scan_action.toggled.connect(self.set_scan_mode)
        bar.addAction(self.scan_action)

        self.map_action = QAction("Map", self)
        self.map_action.setCheckable(True)
        self.map_action.setShortcut(QKeySequence("Ctrl+Shift+M"))
        self.map_action.setToolTip("Station map: visual station identifier (Ctrl+Shift+M)")
        self.map_action.toggled.connect(self.set_map_mode)
        bar.addAction(self.map_action)

        self.audio_action = QAction("Audio", self)
        self.audio_action.setToolTip("Audio settings for the current radio tab")
        self.audio_action.triggered.connect(self.open_audio_settings)
        bar.addAction(self.audio_action)

        # v3.8.7: reopen SDR Setup at any time
        self.sdr_setup_action = QAction("SDR Setup", self)
        self.sdr_setup_action.setToolTip("SDR Setup: check the driver and device, download the "
                                        "RTL-SDR driver, or choose Demo (Ctrl+Shift+D)")
        self.sdr_setup_action.setShortcut(QKeySequence("Ctrl+Shift+D"))
        self.sdr_setup_action.triggered.connect(lambda: self.open_sdr_setup())
        bar.addAction(self.sdr_setup_action)

        new_tab_action = QAction(self)  # the "+" lives next to the tabs; Ctrl+T still works
        new_tab_action.setShortcut(QKeySequence.StandardKey.AddTab)
        new_tab_action.triggered.connect(self.add_home_tab)
        self.addAction(new_tab_action)
        self.new_tab_action = new_tab_action

        focus_action = QAction(self)
        focus_action.setShortcut(QKeySequence("Ctrl+L"))
        focus_action.triggered.connect(self._focus_address_bar)
        self.addAction(focus_action)

        close_action = QAction(self)
        close_action.setShortcut(QKeySequence.StandardKey.Close)
        close_action.triggered.connect(lambda: self.close_tab(self.tabs.currentIndex()))
        self.addAction(close_action)

    def _focus_address_bar(self) -> None:
        self.address_bar.setFocus()
        self.address_bar.selectAll()

    # -- tab management --------------------------------------------------
    def current_tab(self) -> BrowserTab | None:
        widget = self.tabs.currentWidget()
        return widget if isinstance(widget, BrowserTab) else None

    def _add_tab(self, tab: BrowserTab, title: str) -> BrowserTab:
        index = self.tabs.addTab(tab, title)
        self.tabs.setCurrentIndex(index)
        return tab

    def add_home_tab(self) -> BrowserTab:
        tab = BrowserTab(self)
        self._add_tab(tab, "Home")
        self.navigate_tab(tab, HOME_ADDRESS)
        return tab

    def add_web_tab(self, url: QUrl) -> BrowserTab:
        tab = BrowserTab(self)
        self._add_tab(tab, "New Tab")
        tab._ensure_view()
        return tab

    def close_tab(self, index: int) -> None:
        tab = self.tabs.widget(index)
        if isinstance(tab, BrowserTab):
            tab.stop()
        self.tabs.removeTab(index)
        if isinstance(tab, BrowserTab):
            tab.deleteLater()
        if self.tabs.count() == 0:
            self.add_home_tab()

    def refresh_tab(self, tab: BrowserTab) -> None:
        index = self.tabs.indexOf(tab)
        if index < 0:
            return
        self.tabs.setTabText(index, tab.tab_title())
        self.tabs.setTabToolTip(index, tab.display_address() or "Home")
        if tab is self.current_tab() and not self.address_bar.hasFocus():
            self.address_bar.setText(tab.display_address())
        self._update_nav_actions()

    def _on_current_changed(self, _index: int) -> None:
        tab = self.current_tab()
        if tab is None:
            return
        self.address_bar.setText(tab.display_address())
        self._update_nav_actions()
        self.sync_radio_ownership()

    def _update_nav_actions(self) -> None:
        tab = self.current_tab()
        if tab is None:
            return
        self.back_action.setEnabled(tab.history_index > 0)
        self.forward_action.setEnabled(tab.history_index < len(tab.history) - 1)

    # -- navigation ------------------------------------------------------
    def _on_address_entered(self) -> None:
        tab = self.current_tab()
        if tab is None:
            return
        text = self.address_bar.text().strip()
        if not text:
            return
        self.navigate_tab(tab, text)
        self.address_bar.clearFocus()

    def navigate_tab(self, tab: BrowserTab, text: str, record: bool = True) -> None:
        """Navigate a tab to an address-bar string (web, rf., or home)."""
        text = text.strip()
        if text.lower() in (HOME_ADDRESS, "about:home", ""):
            tab.show_welcome()
            if record:
                tab.push_history(HOME_ADDRESS)
        else:
            try:
                result = parse_address(text)
            except ValueError as exc:
                tab.show_error(text, str(exc))
                if record:
                    tab.push_history(text)
            else:
                if isinstance(result, RfTarget):
                    tab.show_radio(result)
                    self._note_demo_fallback(tab)     # v3.8.7
                    if record:
                        tab.push_history(tab.address)
                else:
                    tab.show_web(result)
                    if record:
                        tab.push_history(result)
        self.refresh_tab(tab)
        if tab is self.current_tab():
            self.address_bar.setText(tab.display_address())

    def on_radio_tuned(self, tab: BrowserTab, address: str) -> None:
        """A radio tab re-tuned itself (e.g. preset button)."""
        tab.address = address
        tab.push_history(address)
        self.refresh_tab(tab)
        if tab is self.current_tab():
            self.address_bar.setText(address)

    def go_back(self) -> None:
        tab = self.current_tab()
        if tab and tab.history_index > 0:
            tab.history_index -= 1
            self.navigate_tab(tab, tab.history[tab.history_index], record=False)

    def go_forward(self) -> None:
        tab = self.current_tab()
        if tab and tab.history_index < len(tab.history) - 1:
            tab.history_index += 1
            self.navigate_tab(tab, tab.history[tab.history_index], record=False)

    def reload_tab(self) -> None:
        tab = self.current_tab()
        if tab is None:
            return
        if tab.view is not None and tab.address != HOME_ADDRESS:
            tab.view.reload()
        elif tab.radio is not None:
            tab.radio.tune(tab.radio.target)

    def go_home(self) -> None:
        tab = self.current_tab()
        if tab is not None:
            self.navigate_tab(tab, HOME_ADDRESS)

    # -- monitor view ------------------------------------------------------
    def is_monitor_mode(self) -> bool:
        return self.stack.currentWidget() is self.monitor

    def monitor_entries(self) -> list[dict]:
        entries = []
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if not isinstance(tab, BrowserTab):
                continue
            if tab.radio is not None:
                entries.append({"key": tab, "kind": "rf", "info": tab.radio.monitor_info()})
            else:
                entries.append({"key": tab, "kind": "web", "title": tab.tab_title(),
                                "url": tab.display_address() or "Home"})
        return entries

    # -- one dongle, one live tuning ----------------------------------------------
    def _radio_tabs(self) -> list:
        out = []
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if isinstance(tab, BrowserTab) and tab.radio is not None:
                out.append(tab)
        return out

    def prepare_for_new_radio(self, new_tab) -> None:
        """A tab is about to open a radio: free the dongle if it will be the active tab."""
        if self.is_monitor_mode() or new_tab is not self.current_tab():
            return
        for tab in self._radio_tabs():
            if tab is not new_tab:
                tab.radio.suspend_for_handoff()

    def sync_radio_ownership(self) -> None:
        """The selected radio tab owns the dongle and the audio; every other radio tab
        is paused. A selected web/home tab leaves things as they are (radio keeps playing)."""
        if self.is_monitor_mode():
            return
        active = self.current_tab()
        if active is None or active.radio is None:
            return
        for tab in self._radio_tabs():
            if tab is not active:
                tab.radio.suspend_for_handoff()
        active.radio.resume_from_handoff()

    # -- monitor view ------------------------------------------------------
    def set_monitor_mode(self, on: bool) -> None:
        if self.monitor_action.isChecked() != bool(on):
            self.monitor_action.setChecked(bool(on))   # re-enters via toggled
            return
        if on and self.is_scan_mode():
            self.set_scan_mode(False)
        if on and self.is_map_mode():
            self.set_map_mode(False)
        if on and not self.is_monitor_mode():
            self._paused_for_monitor = []
            for tab in self._radio_tabs():
                if tab.radio.pause_for_monitor():
                    self._paused_for_monitor.append(tab)
            active = self.current_tab()
            gain_src = active.radio if active is not None and hasattr(active.radio, "gain_auto") else None
            if gain_src is None:
                gain_src = next((t.radio for t in self._radio_tabs() if hasattr(t.radio, "gain_auto")), None)
            if gain_src is not None:
                auto, db = gain_src.gain_auto(), gain_src.gain_db()
                self.monitor.engine.gain = (bool(auto), float(db))
            source = self.monitor.choose_default_source()   # live when a dongle is present
            self.monitor.set_tabs(self.monitor_entries(), focus_key=active)
            self.stack.setCurrentWidget(self.monitor)
            self.monitor.start()
            self.statusBar().showMessage(
                "Monitor view - " + ("live from the RTL-SDR" if source == "rtlsdr"
                                      else "simulated") + " (Ctrl+M or Back to tabs to return)")
        elif not on and self.is_monitor_mode():
            # Which tab to land on: the one the user picked (tile click), else the tile that
            # was playing (most recently unmuted), else the tab that was selected before.
            target = self._monitor_exit_target or self.monitor.playing_key()
            self.monitor.stop()                       # closes the dongle before tabs reopen it
            self.stack.setCurrentWidget(self.tabs)
            if (target is not None and self.tabs.indexOf(target) >= 0
                    and getattr(target, "radio", None) is not None):
                self.tabs.setCurrentIndex(self.tabs.indexOf(target))
            active = self.current_tab()
            if active is not None and active.radio is not None:
                self.sync_radio_ownership()
            else:
                for tab in self._paused_for_monitor:
                    if self.tabs.indexOf(tab) >= 0 and tab.radio is not None:
                        tab.radio.resume_after_monitor()
            self._paused_for_monitor = []
            self.statusBar().showMessage("Ready")

    # -- scan view (v3.6) --------------------------------------------------
    def _shared_presets(self):
        for tab in self._radio_tabs():
            if hasattr(tab.radio, "presets"):
                return tab.radio.presets
        if getattr(self, "_scan_presets", None) is None:
            self._scan_presets = PresetStore()
        return self._scan_presets

    def is_scan_mode(self) -> bool:
        return self.stack.currentWidget() is self.scan

    def set_scan_mode(self, on: bool) -> None:
        if self.scan_action.isChecked() != bool(on):
            self.scan_action.setChecked(bool(on))
            return
        if on:
            if self.is_monitor_mode():
                self.set_monitor_mode(False)
            if self.is_map_mode():
                self.set_map_mode(False)
            if not self.is_scan_mode():
                self.scan.preset_store = self._shared_presets()
                if not getattr(self.scan, "_user_source", False) and not self.scan.is_scanning():
                    want = "sim"
                    if os.environ.get("RADIO_BROWSER_SOURCE", "").lower() != "sim":
                        try:
                            from modules.rtlsdr_source import detect_rtlsdr
                            want = "rtlsdr" if detect_rtlsdr()[0] else "sim"
                        except Exception:
                            want = "sim"
                    i = self.scan.source_combo.findData(want)
                    if i >= 0:
                        self.scan.source_combo.blockSignals(True)
                        self.scan.source_combo.setCurrentIndex(i)
                        self.scan.source_combo.blockSignals(False)
                self.scan.on_shown()
                self.stack.setCurrentWidget(self.scan)
                self.statusBar().showMessage("Scan view - Quick Scan or Deep Scan the FM band "
                                             "(Ctrl+Shift+S or Back to tabs to return)")
        elif self.is_scan_mode():
            if self.scan.is_scanning():
                self.scan.cancel_scan()
                self.scan.shutdown()
            self.stack.setCurrentWidget(self.tabs)
            self._resume_after_scan()
            self.statusBar().showMessage("Ready")

    def _scan_preset_added(self, freq_mhz: float, label: str) -> None:
        for tab in self._radio_tabs():
            store = getattr(tab.radio, "presets", None)
            if store is not None and store is not self.scan.preset_store:
                try:
                    store.reload()
                    tab.radio._rebuild_presets()
                except Exception:
                    pass
        self.statusBar().showMessage(f"Saved preset {label} (" + (f"{freq_mhz * 1000:.0f} kHz)" if freq_mhz < 30 else f"{freq_mhz:.1f} MHz)"), 4000)

    def _scan_started(self, kind: str) -> None:
        """Release the dongle before a live scan (same handoff as the monitor)."""
        if kind != "rtlsdr":
            return
        self._paused_for_scan = []
        for tab in self._radio_tabs():
            if tab.radio.pause_for_monitor():
                self._paused_for_scan.append(tab)
            else:
                tab.radio.suspend_for_handoff()

    def _scan_ended(self) -> None:
        # Keep the dongle free while Scan view stays open; Tune resumes the FM tab.
        pass

    def _resume_after_scan(self) -> None:
        if not self._paused_for_scan:
            return
        active = self.current_tab()
        if active is not None and active.radio is not None:
            self.sync_radio_ownership()
        else:
            for tab in self._paused_for_scan:
                if self.tabs.indexOf(tab) >= 0 and tab.radio is not None:
                    tab.radio.resume_after_monitor()
        self._paused_for_scan = []

    def tune_from_scan(self, freq_mhz: float, label: str = "") -> None:
        """Leave Scan view and open/focus rf.fm.<freq>, starting playback."""
        am = float(freq_mhz) < 2.0
        addr = f"rf.am.{freq_mhz * 1000:.0f}" if am else f"rf.fm.{freq_mhz:.1f}"
        if self.scan_action.isChecked():
            self.scan_action.setChecked(False)
        target = None
        for tab in self._radio_tabs():
            try:
                if (am and tab.radio.mode == "am" and abs(tab.radio.current_mhz() - freq_mhz) < 0.0005) or \
                        (not am and abs(tab.radio.current_mhz() - freq_mhz) < 0.05 and tab.radio.mode == "fm"):
                    target = tab
                    break
            except Exception:
                continue
        if target is not None:
            self.tabs.setCurrentIndex(self.tabs.indexOf(target))
        else:
            cur = self.current_tab()
            if cur is not None and cur.radio is None and cur.kind == "web" and cur.display_address() == "":
                target = cur
            else:
                target = self.add_home_tab()
            self.navigate_tab(target, addr)
        self.sync_radio_ownership()
        radio = target.radio
        if radio is not None and not radio.is_running():
            try:
                radio.start_stream()
            except Exception:
                pass
        self._resume_after_scan()
        self.statusBar().showMessage(f"Tuned to {label or addr} from scan", 4000)

    # -- map view (v3.7) ---------------------------------------------------
    def is_map_mode(self) -> bool:
        return self.stack.currentWidget() is self.map

    def set_map_mode(self, on: bool) -> None:
        if self.map_action.isChecked() != bool(on):
            self.map_action.setChecked(bool(on))
            return
        if on:
            if self.is_monitor_mode():
                self.set_monitor_mode(False)
            if self.is_scan_mode():
                self.set_scan_mode(False)
            if not self.is_map_mode():
                self.map.preset_store = self._shared_presets()
                self.stack.setCurrentWidget(self.map)
                self.map.on_shown()
                self.statusBar().showMessage("Station map (Ctrl+Shift+M or Back to tabs to return)")
        elif self.is_map_mode():
            if self.map.is_scanning():
                self.map.cancel_scan()
                if self.map.scan_thread is not None:
                    self.map.scan_thread.wait(5000)   # let the dongle be released before resuming
            self.stack.setCurrentWidget(self.tabs)
            self._resume_after_scan()
            self.statusBar().showMessage("Ready")

    def _map_scan_settings(self):
        """Use the Scan page's source / RF gain / threshold; pick the source like Scan view does."""
        sv = self.scan
        if not getattr(sv, "_user_source", False):
            want = "sim"
            if os.environ.get("RADIO_BROWSER_SOURCE", "").lower() != "sim":
                try:
                    from modules.rtlsdr_source import detect_rtlsdr
                    want = "rtlsdr" if detect_rtlsdr()[0] else "sim"
                except Exception:
                    want = "sim"
            i = sv.source_combo.findData(want)
            if i >= 0 and not sv.is_scanning():
                sv.source_combo.blockSignals(True)
                sv.source_combo.setCurrentIndex(i)
                sv.source_combo.blockSignals(False)
        kind = sv.source_combo.currentData() or "sim"
        gain = sv.gain_combo.currentData() or ("auto", 0.0)
        return kind, gain, float(sv.threshold_spin.value())

    def _map_scan_started(self, kind: str) -> None:
        self._map_scan_active = True
        self.scan._set_busy(True)          # Scan view cannot start a second scan meanwhile
        self._scan_started(kind)

    def _map_scan_ended(self) -> None:
        self._map_scan_active = False
        self.scan._set_busy(False)
        if not self.scan.is_scanning():
            self.scan.refresh_history(select_latest=True)
        # The scan released the dongle: give it back to the radio that was playing.
        self._resume_after_scan()

    def tune_from_map(self, freq_mhz: float, label: str = "") -> None:
        if self.map_action.isChecked():
            self.map_action.setChecked(False)
        self.tune_from_scan(freq_mhz, label)

    def tune_from_history(self, freq_mhz: float, label: str, settings: dict) -> None:
        """Station History "Tune": tune the station, then restore its last-used settings."""
        self.tune_from_map(freq_mhz, label)
        tab = self.current_tab()
        radio = tab.radio if tab is not None else None
        if radio is not None and hasattr(radio, "restore_station_settings"):
            radio.restore_station_settings(settings)

    def hunt_from_scan(self, freq_mhz: float) -> None:
        self.scan_action.setChecked(False)
        self.map_action.setChecked(True)
        self.map.start_hunt(freq_mhz)

    def _map_preset(self, freq_mhz: float, label: str) -> None:
        store = self._shared_presets()
        try:
            if store.get(freq_mhz) is None:
                store.add(freq_mhz, label, mode="am" if float(freq_mhz) < 2.0 else "fm")
        except Exception:
            pass
        self._scan_preset_added(freq_mhz, label)

    def open_from_monitor(self, tab) -> None:
        self._monitor_exit_target = tab
        try:
            self.set_monitor_mode(False)
        finally:
            self._monitor_exit_target = None
        index = self.tabs.indexOf(tab)
        if index >= 0:
            self.tabs.setCurrentIndex(index)

    # -- SDR Setup (v3.8.7) ------------------------------------------------
    def _sdr_settings(self):
        if getattr(self, "_setup_settings", None) is None:
            from modules.settings import Settings
            self._setup_settings = Settings()
        return self._setup_settings

    def _radio_in_use(self) -> bool:
        """True if one of our own tabs is streaming from the dongle right now."""
        for tab in self._radio_tabs():
            radio = tab.radio
            worker = getattr(radio, "_worker", None)
            if isinstance(worker, RtlSdrWorker):
                return True
        worker = getattr(getattr(self, "monitor", None), "worker", None)
        if isinstance(worker, RtlSdrWorker) and worker.isRunning():
            return True
        for th in (getattr(getattr(self, "scan", None), "thread", None),
                   getattr(getattr(self, "map", None), "scan_thread", None)):
            if th is not None and th.isRunning():
                return True
        return False

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._first_paint_done:
            wh = self.windowHandle()
            exposed = True if wh is None else wh.isExposed()
            if exposed:
                self._first_paint_done = True
                if self._startup_setup_pending and not self._startup_setup_fired:
                    QTimer.singleShot(0, self._fire_startup_sdr_setup)

    def schedule_startup_sdr_setup(self, fallback_ms: int = 1200) -> None:
        """Run startup SDR Setup only after the main window is exposed and painted.

        On Windows with QtWebEngine, opening a modal dialog before the parent window
        has had its first expose/paint can leave the main window invisible (taskbar
        only, blank white preview) after the dialog closes. A fallback timer ensures
        setup still runs if a headless/offscreen environment never delivers paintEvent.
        """
        if self._startup_setup_fired or self._closing:
            return
        self._startup_setup_pending = True
        if self._first_paint_done:
            QTimer.singleShot(0, self._fire_startup_sdr_setup)
            return
        if self._startup_setup_fallback is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._fire_startup_sdr_setup)
            self._startup_setup_fallback = timer
        self._startup_setup_fallback.start(max(1, int(fallback_ms)))

    def _fire_startup_sdr_setup(self) -> None:
        if self._startup_setup_fired or self._closing:
            return
        self._startup_setup_fired = True
        self._startup_setup_pending = False
        if self._startup_setup_fallback is not None:
            self._startup_setup_fallback.stop()
        self.maybe_show_sdr_setup()

    def _ensure_window_visible(self) -> None:
        """Make sure the main window is shown, repainted, raised and active without un-maximizing."""
        if self._closing:
            return
        state = self.windowState()
        if state & Qt.WindowState.WindowMinimized:
            self.setWindowState((state & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
        if not self.isVisible():
            self.show()
        self.raise_()
        self.activateWindow()
        self.update()
        self.repaint()
        central = self.centralWidget()
        if central is not None:
            central.update()

    def open_sdr_setup(self, startup: bool = False):
        """Show SDR Setup. Returns the dialog choice ('sdr', 'demo' or None)."""
        from modules.sdr_setup import DEMO, USE_SDR, SdrSetupDialog
        dlg = SdrSetupDialog(self, settings=self._sdr_settings(), radio_in_use=self._radio_in_use)
        try:
            dlg.exec()
            choice = dlg.choice
            if choice == USE_SDR:
                self._switch_radio_tabs_live()
                self.statusBar().showMessage("SDR ready.", 5000)
            elif choice == DEMO:
                self.statusBar().showMessage(
                    "Simulated RF (Demo) chosen. No live reception. Open SDR Setup to use an SDR later.",
                    8000)
        finally:
            dlg.deleteLater()
            self._ensure_window_visible()
            QTimer.singleShot(0, self._ensure_window_visible)
        return choice

    def maybe_show_sdr_setup(self) -> bool:
        """Called once after the window is shown: first run, or no working SDR."""
        from modules.sdr_devices import probe_all
        from modules.sdr_setup import should_show_setup
        settings = self._sdr_settings()
        try:
            results = probe_all(try_open=not self._radio_in_use())
        except Exception:
            results = []
        if not should_show_setup(settings, results):
            return False
        self.open_sdr_setup(startup=True)
        return True

    def _switch_radio_tabs_live(self) -> None:
        """After setup reports a ready SDR, move open radio tabs from Demo to the SDR."""
        for tab in self._radio_tabs():
            radio = tab.radio
            try:
                if hasattr(radio, "source_combo") and getattr(radio, "_source_key", None) == "sim":
                    radio.set_source("rtlsdr")
                elif hasattr(radio, "_start_worker") and not getattr(radio, "_sim", True) \
                        and radio.is_running():
                    radio._start_worker()      # AM: retry the dongle now that it is ready
            except Exception:
                pass

    def _note_demo_fallback(self, tab) -> None:
        """Say plainly when a radio tab is on Demo because no SDR is working."""
        if os.environ.get("RADIO_BROWSER_SOURCE", "").lower() == "sim":
            return
        radio = getattr(tab, "radio", None)
        if radio is None:
            return
        on_sim = getattr(radio, "_source_key", None) == "sim" or (
            not hasattr(radio, "_source_key") and getattr(radio, "_worker", None) is not None
            and type(radio._worker).__name__.startswith("Sim"))
        if not on_sim:
            return
        try:
            chosen = bool(self._sdr_settings().get("sdr_demo_chosen", False))
        except Exception:
            chosen = False
        if chosen:
            self.statusBar().showMessage("Simulated RF (Demo). Open SDR Setup to use an SDR.", 6000)
        else:
            self.statusBar().showMessage(
                "No working SDR found, so this tab is using Simulated RF (Demo), not live radio. "
                "Open SDR Setup (Ctrl+Shift+D) to fix it.", 10000)

    def open_audio_settings(self) -> None:
        tab = self.current_tab()
        if tab is not None and tab.radio is not None and hasattr(tab.radio, "open_audio_settings"):
            tab.radio.open_audio_settings()
        else:
            self.statusBar().showMessage("Audio settings apply to radio tabs - open an rf. tab first.",
                                         5000)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        if getattr(self, "_startup_setup_fallback", None) is not None:
            self._startup_setup_fallback.stop()
        self.monitor.stop()
        self.map.shutdown()
        self.scan.shutdown()
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if isinstance(tab, BrowserTab):
                tab.stop()
        super().closeEvent(event)
