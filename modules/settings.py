"""Tiny JSON settings file (last FM bandwidth, ...), kept next to the presets.

Location: RADIO_BROWSER_SETTINGS, else settings.json beside the presets file
(RADIO_BROWSER_PRESETS), else ~/.radio_browser/settings.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def default_settings_path() -> Path:
    explicit = os.environ.get("RADIO_BROWSER_SETTINGS")
    if explicit:
        return Path(explicit)
    presets = os.environ.get("RADIO_BROWSER_PRESETS")
    if presets:
        return Path(presets).with_name("settings.json")
    return Path.home() / ".radio_browser" / "settings.json"


class Settings:
    def __init__(self, path: str | os.PathLike | None = None) -> None:
        self.path = Path(path) if path is not None else default_settings_path()
        self._data: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._data = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            self._data = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> bool:
        """Store and save. Returns False (and keeps the value in memory) if saving fails."""
        self._data[key] = value
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            return True
        except OSError:
            return False
