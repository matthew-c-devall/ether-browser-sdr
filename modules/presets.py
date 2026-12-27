"""JSON-backed station preset store for the FM tab (no Qt needed)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ENV_PATH = "RADIO_BROWSER_PRESETS"


@dataclass(frozen=True)
class Preset:
    freq_mhz: float
    label: str
    edges: tuple | None = None      # channel filter (below, above) in Hz, if saved with it
    mode: str = "fm"                 # v3.8.0: "fm" or "am"


DEFAULT_PRESETS: tuple[Preset, ...] = (
    Preset(97.9, "979 XFM"),
    Preset(98.9, "98.9 The Game"),
    Preset(102.3, "KJ Country"),
)


def default_presets_path() -> Path:
    """~/.radio_browser/presets.json, or the RADIO_BROWSER_PRESETS override."""
    override = os.environ.get(ENV_PATH)
    if override:
        return Path(override)
    return Path.home() / ".radio_browser" / "presets.json"


def _key(freq_mhz: float) -> float:
    return round(float(freq_mhz), 3)


class PresetStore:
    """Loads presets from JSON (seeding defaults) and saves on every change.

    Nothing is written to disk until the first add/remove, so just opening the
    browser never creates files.
    """

    def __init__(self, path: str | os.PathLike | None = None,
                 defaults: tuple[Preset, ...] = DEFAULT_PRESETS) -> None:
        self.path = Path(path) if path is not None else default_presets_path()
        self._defaults = defaults
        self._presets: dict[float, Preset] = {}
        self.reload()

    # -- reading ---------------------------------------------------------
    def reload(self) -> None:
        self._presets = {}
        loaded = self._read_file()
        source = loaded if loaded is not None else list(self._defaults)
        for preset in source:
            self._presets[_key(preset.freq_mhz)] = preset

    def _read_file(self) -> list[Preset] | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            items = data["presets"]
            result = []
            for item in items:
                freq = _key(item["freq"])
                label = str(item.get("label", "")).strip()
                edges = item.get("edges")
                edges = (int(edges[0]), int(edges[1])) if isinstance(edges, list) and len(edges) == 2 else None
                mode = "am" if str(item.get("mode", "fm")).lower() == "am" else "fm"
                result.append(Preset(freq, label or f"FM {freq:g}", edges, mode))
            return result
        except (OSError, ValueError, KeyError, TypeError):
            # Missing or unreadable file: fall back to the built-in presets.
            return None

    def presets(self) -> list[Preset]:
        return sorted(self._presets.values(), key=lambda p: p.freq_mhz)

    def get(self, freq_mhz: float) -> Preset | None:
        return self._presets.get(_key(freq_mhz))

    def __len__(self) -> int:
        return len(self._presets)

    # -- changing --------------------------------------------------------
    def add(self, freq_mhz: float, label: str = "", edges: tuple | None = None,
            mode: str = "fm") -> Preset:
        """Add a preset (or relabel an existing one at the same frequency)."""
        freq = _key(freq_mhz)
        text = (label or "").strip() or f"FM {freq:g}"
        preset = Preset(freq, text, tuple(int(e) for e in edges) if edges else None,
                        "am" if mode == "am" else "fm")
        self._presets[freq] = preset
        self.save()
        return preset

    def remove(self, freq_mhz: float) -> bool:
        removed = self._presets.pop(_key(freq_mhz), None) is not None
        if removed:
            self.save()
        return removed

    def save(self) -> None:
        payload = {
            "version": 1,
            "presets": [
                ({ "freq": p.freq_mhz, "label": p.label} if not p.edges else
                 {"freq": p.freq_mhz, "label": p.label, "edges": list(p.edges)})
                for p in self.presets()
            ],
        }
        for item, p in zip(payload["presets"], self.presets()):
            if getattr(p, "mode", "fm") != "fm":
                item["mode"] = p.mode
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
