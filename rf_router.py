"""rf. address parser and router for Ether Browser.

Address syntax (locked in by Matthew):

    rf.<mode>.<frequency>[?key=value&key=value]

Examples:
    rf.fm.97.9
    rf.am.1090
    rf.rpt.146.880?offset=-0.6&tone=103.5

Anything that does not start with "rf." is treated as a normal web address
(or a search query) and returned as a normalized URL string.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, quote_plus, urlencode

RF_PREFIX = "rf."
SEARCH_URL = "https://duckduckgo.com/?q={query}"


@dataclass(frozen=True)
class ModeSpec:
    """Describes one radio mode: its label, default unit, and valid band."""

    mode: str
    label: str
    unit: str  # default unit for a bare number: "Hz", "kHz", or "MHz"
    min_freq: float  # lower bound, expressed in unit
    max_freq: float  # upper bound, expressed in unit


# Bounds are in each mode's default unit. Where a mode spans several bands
# (HF through UHF), the bounds are deliberately generous so future modules
# are not blocked; tighten them per module later if desired.
MODE_SPECS: dict[str, ModeSpec] = {
    "fm": ModeSpec("fm", "Commercial FM", "MHz", 88.0, 108.0),
    "am": ModeSpec("am", "Commercial AM", "kHz", 530.0, 1700.0),
    "wx": ModeSpec("wx", "NOAA Weather Radio", "MHz", 162.400, 162.550),
    "nbfm": ModeSpec("nbfm", "Narrowband FM", "MHz", 24.0, 1766.0),
    "rpt": ModeSpec("rpt", "Repeater (Narrowband FM)", "MHz", 24.0, 1766.0),
    "aprs": ModeSpec("aprs", "APRS Packet", "MHz", 24.0, 1300.0),
    "cw": ModeSpec("cw", "CW (Morse)", "MHz", 0.1, 1300.0),
    "ssb": ModeSpec("ssb", "Single Sideband", "MHz", 0.1, 1300.0),
    "sstv": ModeSpec("sstv", "Slow-Scan TV", "MHz", 0.1, 1300.0),
    "adsb": ModeSpec("adsb", "ADS-B Aircraft", "MHz", 960.0, 1215.0),
    "ais": ModeSpec("ais", "AIS Marine", "MHz", 156.0, 163.0),
    "sat": ModeSpec("sat", "Satellite", "MHz", 24.0, 2500.0),
}

# Alternate names accepted in the address bar -> canonical mode.
MODE_ALIASES: dict[str, str] = {
    "noaa": "wx",
    "repeater": "rpt",
    "morse": "cw",
}

UNIT_TO_HZ: dict[str, int] = {"hz": 1, "khz": 1_000, "mhz": 1_000_000}
UNIT_LABEL: dict[str, str] = {"hz": "Hz", "khz": "kHz", "mhz": "MHz"}

_FREQ_RE = re.compile(r"^(\d+(?:\.\d+)?|\.\d+)\s*([a-zA-Z]*)$")
_MODE_RE = re.compile(r"^[a-z][a-z0-9-]*$")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_SPECIAL_SCHEME_RE = re.compile(r"^(about|data|file|mailto|view-source):", re.IGNORECASE)


@dataclass
class RfTarget:
    """A parsed rf. address."""

    raw: str
    mode: str
    frequency: float  # numeric value as typed, in unit
    unit: str  # "Hz", "kHz", or "MHz"
    freq_hz: int
    params: dict[str, str] = field(default_factory=dict)

    @property
    def spec(self) -> ModeSpec | None:
        return MODE_SPECS.get(self.mode)

    @property
    def label(self) -> str:
        spec = self.spec
        return spec.label if spec else self.mode.upper()


def _format_number(value: float) -> str:
    """Format a frequency without trailing zeros (97.9, 1090, 146.88)."""
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def format_rf_address(target: RfTarget) -> str:
    """Return the canonical address for a target, e.g. rf.fm.97.9."""
    address = f"rf.{target.mode}.{_format_number(target.frequency)}"
    spec = target.spec
    default_unit = spec.unit if spec else "MHz"
    if target.unit != default_unit:
        address += target.unit.lower()
    if target.params:
        address += "?" + urlencode(target.params)
    return address


def _parse_rf(text: str) -> RfTarget:
    body = text[len(RF_PREFIX):]
    query = ""
    if "?" in body:
        body, query = body.split("?", 1)

    parts = body.split(".")
    if len(parts) < 2 or not parts[0]:
        raise ValueError(
            f"'{text}' is not a complete rf address. "
            "Use rf.<mode>.<frequency>, for example rf.fm.97.9."
        )

    mode = parts[0].strip().lower()
    if not _MODE_RE.match(mode):
        raise ValueError(f"'{parts[0]}' is not a valid mode name in '{text}'.")
    mode = MODE_ALIASES.get(mode, mode)

    freq_text = ".".join(parts[1:]).strip()
    if not freq_text:
        raise ValueError(
            f"Missing frequency in '{text}'. Add one, for example rf.{mode}.97.9."
        )

    match = _FREQ_RE.match(freq_text)
    if not match:
        raise ValueError(
            f"'{freq_text}' is not a valid frequency in '{text}'. "
            "Frequencies must be numbers, for example rf.fm.97.9."
        )
    number_text, unit_text = match.groups()
    frequency = float(number_text)
    if not math.isfinite(frequency) or frequency <= 0:
        raise ValueError(f"Frequency in '{text}' must be greater than zero.")

    spec = MODE_SPECS.get(mode)
    default_unit = spec.unit if spec else "MHz"

    if unit_text:
        unit_key = unit_text.lower()
        if unit_key not in UNIT_TO_HZ:
            raise ValueError(
                f"Unknown unit '{unit_text}' in '{text}'. Use Hz, kHz, or MHz."
            )
        unit = UNIT_LABEL[unit_key]
    else:
        unit = default_unit

    # v3.8.0: AM accepts MHz notation too (rf.am.1.090 -> 1090 kHz).
    if mode == "am" and not unit_text and frequency < 30.0:
        unit = "MHz"

    freq_hz = int(round(frequency * UNIT_TO_HZ[unit.lower()]))

    if spec is not None:
        # Compare in the mode's default unit so explicit units still validate.
        in_default = freq_hz / UNIT_TO_HZ[spec.unit.lower()]
        if not (spec.min_freq <= in_default <= spec.max_freq):
            raise ValueError(
                f"{_format_number(in_default)} {spec.unit} is outside the "
                f"{spec.label} ({spec.mode}) range of "
                f"{_format_number(spec.min_freq)}-{_format_number(spec.max_freq)} "
                f"{spec.unit}."
            )
    elif freq_hz > 6_000_000_000:
        raise ValueError(f"Frequency in '{text}' is too high (limit 6 GHz).")

    params: dict[str, str] = {}
    if query:
        for key, value in parse_qsl(query, keep_blank_values=True):
            params[key.strip().lower()] = value.strip()

    # v3.8.0: show AM in kHz even when it was typed in MHz.
    if mode == "am" and unit == "MHz":
        unit = "kHz"
        frequency = freq_hz / 1000.0

    return RfTarget(
        raw=text,
        mode=mode,
        frequency=frequency,
        unit=unit,
        freq_hz=freq_hz,
        params=params,
    )


def _looks_like_host(text: str) -> bool:
    if " " in text:
        return False
    host = text.split("/", 1)[0]
    lowered = host.lower()
    if lowered == "localhost" or lowered.startswith("localhost:"):
        return True
    return "." in host


def normalize_web_address(text: str) -> str:
    """Turn address-bar text into a normal URL or a search URL."""
    if _SCHEME_RE.match(text) or _SPECIAL_SCHEME_RE.match(text):
        return text
    if _looks_like_host(text):
        scheme = "http://" if text.lower().startswith("localhost") else "https://"
        return scheme + text
    return SEARCH_URL.format(query=quote_plus(text))


def parse_address(raw: str) -> RfTarget | str:
    """Parse address-bar text.

    Returns an RfTarget for rf. addresses, or a normalized web URL string
    for everything else. Raises ValueError for malformed or out-of-band
    rf. addresses, and for empty input.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("Enter a website or an rf address such as rf.fm.97.9.")
    if text.lower().startswith(RF_PREFIX):
        return _parse_rf(text)
    return normalize_web_address(text)
