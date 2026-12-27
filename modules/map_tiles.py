"""Local tile server for the Station Map (v3.7.1).

QtWebEngine loads the map page and its tiles from http://127.0.0.1:<port>/ on this
computer. Tiles are fetched by Python (urllib) with an identifying User-Agent,
cached on disk in map_cache/tiles/<style>/z/x/y.png, and served same-origin, so
CORS, custom base URLs and Chromium network quirks on Windows cannot block them.
Cached tiles keep working offline.
"""

from __future__ import annotations

import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from modules.station_db import cache_dir

TILE_UA = "RadioBrowser/3.7 (amateur radio station map; personal use)"

STYLES = {
    # OpenStreetMap standard tiles show towns, roads, county/state/country borders.
    "osm": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png",),
    # CARTO Voyager: colourful, labelled, borders visible.
    "voyager": ("https://a.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
                "https://b.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png"),
    # v3.7.2: clean dark canvas (Esri World Dark Gray Canvas: base + labels/boundaries).
    # CARTO basemaps now stamp "API KEY REQUIRED" on keyless tiles, so the dark style
    # uses Esri's keyless dark canvas instead; it is served under the "dark" style name.
    "dark": ("esri-dark-canvas",),
    # v3.8.3: aerial imagery, for dropping the home pin on the right roof.
    "satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
                  "MapServer/tile/{z}/{y}/{x}",),
}
FALLBACK_ORDER = {"osm": ("osm", "dark"), "voyager": ("voyager", "osm", "dark"),
                  "dark": ("dark", "osm"), "satellite": ("satellite",)}

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_{}/MapServer/tile/{z}/{y}/{x}"


def _esri_dark(z: int, x: int, y: int, timeout: float = 12.0) -> bytes:
    """Fetch Esri dark gray base + reference (labels, boundaries) and merge them into one PNG."""
    from PySide6.QtGui import QImage, QPainter

    def fetch(layer):
        req = urllib.request.Request(ESRI.format(layer, z=z, y=y, x=x), headers={"User-Agent": TILE_UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    base = QImage()
    if not base.loadFromData(fetch("Base")):
        raise OSError("bad tile")
    base = base.convertToFormat(QImage.Format.Format_ARGB32)
    try:
        ref = QImage()
        if ref.loadFromData(fetch("Reference")):
            p = QPainter(base)
            p.drawImage(0, 0, ref)
            p.end()
    except Exception:
        pass
    from PySide6.QtCore import QBuffer, QByteArray
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QBuffer.OpenModeFlag.WriteOnly)
    base.save(buf, "PNG")
    return bytes(ba)


def tiles_dir() -> Path:
    return cache_dir() / "tiles"


def _download(url: str, timeout: float = 12.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": TILE_UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if not data.startswith(b"\x89PNG") and not data.startswith(b"\xff\xd8"):
        raise OSError("not an image")
    return data


class TileStore:
    def __init__(self, fetcher=None, directory: Path | None = None):
        self.fetcher = fetcher or _download
        self.directory = Path(directory) if directory else tiles_dir()
        self.offline = False          # set after repeated network failures
        self._fail_streak = 0
        self._lock = threading.Lock()

    def path(self, style: str, z: int, x: int, y: int) -> Path:
        return self.directory / style / str(z) / str(x) / f"{y}.png"

    def cached(self, style: str, z: int, x: int, y: int) -> bytes | None:
        for st in FALLBACK_ORDER.get(style, (style,)):
            p = self.path(st, z, x, y)
            try:
                return p.read_bytes()
            except OSError:
                continue
        return None

    def get(self, style: str, z: int, x: int, y: int) -> tuple[bytes | None, str]:
        if style not in STYLES:
            return None, "unknown style"
        p = self.path(style, z, x, y)
        try:
            return p.read_bytes(), "cache"
        except OSError:
            pass
        last = "unavailable"
        for st in FALLBACK_ORDER[style]:
            for url in STYLES[st]:
                try:
                    if url == "esri-dark-canvas":
                        data = _esri_dark(z, x, y) if self.fetcher is _download else self.fetcher(
                            ESRI.format("Base", z=z, y=y, x=x))
                    else:
                        data = self.fetcher(url.format(z=z, x=x, y=y))
                except Exception as exc:
                    last = str(exc)
                    continue
                try:
                    q = self.path(st, z, x, y)
                    q.parent.mkdir(parents=True, exist_ok=True)
                    tmp = q.with_suffix(".tmp")
                    tmp.write_bytes(data)
                    tmp.replace(q)
                except OSError:
                    pass
                with self._lock:
                    self._fail_streak = 0
                    self.offline = False
                return data, st
        # network failed: use any cached variant
        c = self.cached(style, z, x, y)
        if c is not None:
            return c, "cache"
        with self._lock:
            self._fail_streak += 1
            if self._fail_streak >= 4:
                self.offline = True
        return None, last


class _Handler(BaseHTTPRequestHandler):
    server_version = "RadioBrowserMap/3.7"

    def log_message(self, *args):  # silence
        pass

    def do_GET(self):  # noqa: N802
        srv = self.server
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = srv.page_html().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        parts = path.strip("/").split("/")
        if len(parts) == 5 and parts[0] == "tiles":
            try:
                style, z, x, y = parts[1], int(parts[2]), int(parts[3]), int(parts[4].split(".")[0])
            except ValueError:
                self.send_error(400)
                return
            data, _src = srv.store.get(style, z, x, y)
            if data is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "max-age=604800")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)


class MapTileServer:
    def __init__(self, page_html, store: TileStore | None = None):
        self.store = store or TileStore()
        self._page_html = page_html
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.page_html = lambda: self._page_html()
        self.httpd.store = self.store
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="map-tiles")
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def stop(self):
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass
