"""RDS / RBDS decoder (Module #6), from scratch in numpy.

Signal path (MPX at 240 kHz, before audio decimation):
  57 kHz subcarrier -> complex baseband (locked to 3x the 19 kHz pilot when
  present, otherwise a free 57 kHz oscillator) -> lowpass + decimate to 12 kHz
  -> axis (phase) tracking -> biphase matched filter -> symbol timing recovery
  at 1187.5 bit/s -> differential decoding -> block sync with checkword /
  offset-word syndromes (A, B, C, C', D) and small burst-error correction ->
  group decoding (PI, PS, RadioText, PTY, TP/TA, CT).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from modules.dsp import TWO_PI, DecimatingFir, lowpass_taps

RDS_CARRIER_HZ = 57_000
RDS_BITRATE = 1187.5
POLY = 0x5B9  # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "Cp": 0x350, "D": 0x1B4}
SEQ_INDEX = {"A": 0, "B": 1, "C": 2, "Cp": 2, "D": 3}
_BY_SYNDROME = {v: k for k, v in OFFSETS.items()}

# US RBDS programme types
PTY_NAMES_RBDS = [
    "None", "News", "Information", "Sports", "Talk", "Rock", "Classic Rock",
    "Adult Hits", "Soft Rock", "Top 40", "Country", "Oldies", "Soft", "Nostalgia",
    "Jazz", "Classical", "Rhythm and Blues", "Soft R&B", "Language",
    "Religious Music", "Religious Talk", "Personality", "Public", "College",
    "Spanish Talk", "Spanish Music", "Hip Hop", "Unassigned", "Unassigned",
    "Weather", "Emergency Test", "Emergency",
]


def _poly_mod(value: int, nbits: int) -> int:
    for i in range(nbits - 1, 9, -1):
        if (value >> i) & 1:
            value ^= POLY << (i - 10)
    return value & 0x3FF


def _build_table() -> np.ndarray:
    idx = np.arange(65536, dtype=np.uint32)
    table = np.zeros(65536, dtype=np.uint32)
    for b in range(16):
        base = _poly_mod(1 << (b + 10), 26)
        table ^= np.where((idx >> b) & 1, base, 0).astype(np.uint32)
    return table


CRC_TABLE = _build_table()
_CRC = CRC_TABLE.tolist()


def syndrome(block26: int) -> int:
    return _CRC[block26 >> 10] ^ (block26 & 0x3FF)


def encode_block(info: int, offset: str) -> int:
    info &= 0xFFFF
    return (info << 10) | (_CRC[info] ^ OFFSETS[offset])


def _build_burst_table(max_burst: int) -> dict[int, int]:
    table: dict[int, int] = {}
    dup: set[int] = set()
    for length in range(1, max_burst + 1):
        for pattern in range(1 << (length - 1), 1 << length):
            if not pattern & 1:
                continue
            for shift in range(0, 27 - length):
                e = pattern << shift
                s = syndrome(e)
                if s in table and table[s] != e:
                    dup.add(s)
                table.setdefault(s, e)
    for s in dup:
        table.pop(s, None)
    return table


BURST_TABLE = _build_burst_table(2)


# ---------------------------------------------------------------------------
# Encoder (tests and the simulated band)
# ---------------------------------------------------------------------------
def group_bits(blocks: tuple[int, int, int, int], version_b: bool = False) -> list[int]:
    offs = ("A", "B", "Cp" if version_b else "C", "D")
    bits: list[int] = []
    for info, off in zip(blocks, offs):
        word = encode_block(info, off)
        bits.extend((word >> (25 - i)) & 1 for i in range(26))
    return bits


def _chars(text: str, n: int) -> list[int]:
    out = [ord(c) if 32 <= ord(c) < 127 else 0x20 for c in text[:n]]
    return out + [0x20] * (n - len(out))


def ps_groups(pi: int, ps: str, pty: int = 0, tp: bool = False, ta: bool = False):
    chars = _chars(ps, 8)
    groups = []
    for seg in range(4):
        b = (0 << 12) | (0 << 11) | (int(tp) << 10) | ((pty & 31) << 5) | (int(ta) << 4)             | (1 << 3) | seg
        d = (chars[2 * seg] << 8) | chars[2 * seg + 1]
        groups.append(((pi, b, 0xE0CD, d), False))
    return groups


def rt_groups(pi: int, text: str, ab: int = 0, pty: int = 0, tp: bool = False):
    text = text[:64]
    if len(text) < 64:
        text = text + "\r"
    n_seg = math.ceil(len(text) / 4)
    chars = [ord(c) if c == "\r" else c for c in text]
    codes = []
    for c in chars:
        codes.append(c if isinstance(c, int) else (ord(c) if 32 <= ord(c) < 127 else 0x20))
    codes += [0x20] * (n_seg * 4 - len(codes))
    groups = []
    for seg in range(n_seg):
        b = (2 << 12) | (0 << 11) | (int(tp) << 10) | ((pty & 31) << 5) | ((ab & 1) << 4) | seg
        c4 = codes[seg * 4:seg * 4 + 4]
        groups.append(((pi, b, (c4[0] << 8) | c4[1], (c4[2] << 8) | c4[3]), False))
    return groups


def station_bitstream(pi: int, ps: str, rt: str, pty: int = 0, tp: bool = False) -> list[int]:
    """One cycle of message bits: PS groups interleaved with RadioText groups."""
    ps_g = ps_groups(pi, ps, pty, tp)
    rt_g = rt_groups(pi, rt, 0, pty, tp)
    seq = []
    for i in range(0, len(rt_g), 2):
        seq += ps_g + rt_g[i:i + 2]
    seq += ps_g
    bits: list[int] = []
    for blocks, vb in seq:
        bits += group_bits(blocks, vb)
    return bits


def differential_encode(bits, prev: int = 0) -> np.ndarray:
    out = np.empty(len(bits), dtype=np.uint8)
    for i, b in enumerate(bits):
        prev ^= int(b)
        out[i] = prev
    return out


def biphase_baseband(symbols: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Manchester waveform (+ then - for a 1 symbol) at times t (seconds), cycling."""
    pos = t * RDS_BITRATE
    k = np.floor(pos).astype(np.int64) % len(symbols)
    frac = pos - np.floor(pos)
    sign = 2.0 * symbols[k].astype(np.float64) - 1.0
    return sign * np.where(frac < 0.5, 1.0, -1.0)


# ---------------------------------------------------------------------------
# Bits -> blocks -> groups
# ---------------------------------------------------------------------------
@dataclass
class RdsState:
    pi: int | None = None
    ps: str = ""
    radiotext: str = ""
    rt_complete: bool = False
    pty: int | None = None
    tp: bool = False
    ta: bool = False
    synced: bool = False
    quality: float = 0.0      # fraction of good blocks recently (0..1)
    clock: str = ""
    groups: int = 0

    @property
    def pty_name(self) -> str:
        return PTY_NAMES_RBDS[self.pty] if self.pty is not None else ""

    def snapshot(self) -> "RdsState":
        return RdsState(self.pi, self.ps, self.radiotext, self.rt_complete, self.pty,
                        self.tp, self.ta, self.synced, self.quality, self.clock, self.groups)


class RdsBitDecoder:
    """Block sync, error checking/correction and group decoding from message bits."""

    LOSE_AFTER_BAD = 8          # consecutive bad blocks before re-searching
    WINDOW = 50

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.state = RdsState()
        self._reg = 0
        self._nbits = 0
        self._synced = False
        self._candidates: list[tuple[int, str]] = []
        self._expect = 0
        self._count = 0
        self._bad_run = 0
        self._history: list[bool] = []
        self._group: list[int | None] = [None] * 4
        self._version_b = False
        self._ps_cand = [None] * 4
        self._ps_count = [0] * 4
        self._ps_conf: list[str | None] = [None] * 4
        self._rt = [" "] * 64
        self._rt_seen = [False] * 16
        self._rt_ab: int | None = None
        self._rt_end: int | None = None
        self.blocks_good = 0
        self.blocks_bad = 0
        self.blocks_corrected = 0

    def push_bits(self, bits) -> None:
        for b in bits:
            self._push(int(b))
        st = self.state
        st.synced = self._synced
        st.quality = (sum(self._history) / len(self._history)) if self._history else 0.0

    def _push(self, bit: int) -> None:
        self._reg = ((self._reg << 1) | bit) & 0x3FFFFFF
        self._nbits += 1
        if self._nbits < 26:
            return
        if not self._synced:
            s = syndrome(self._reg)
            kind = _BY_SYNDROME.get(s)
            if kind is None:
                return
            pos = self._nbits
            for p0, k0 in self._candidates:
                d = pos - p0
                if d % 26 == 0 and 26 <= d <= 104:
                    if (SEQ_INDEX[k0] + d // 26) % 4 == SEQ_INDEX[kind]:
                        self._synced = True
                        self._bad_run = 0
                        self._group = [None] * 4
                        self._expect = SEQ_INDEX[kind]
                        self._count = 0
                        self._accept(self._reg, kind)
                        self._candidates = []
                        return
            self._candidates = [(p, k) for p, k in self._candidates if pos - p <= 104]
            self._candidates.append((pos, kind))
            return
        self._count += 1
        if self._count < 26:
            return
        self._count = 0
        self._expect = (self._expect + 1) % 4
        idx = self._expect
        word = self._reg
        s = syndrome(word)
        kinds = ("A",) if idx == 0 else ("B",) if idx == 1 else ("C", "Cp") if idx == 2 else ("D",)
        for k in kinds:
            if s == OFFSETS[k]:
                self._accept(word, k)
                return
        for k in kinds:
            e = BURST_TABLE.get(s ^ OFFSETS[k])
            if e is not None:
                self.blocks_corrected += 1
                self._accept(word ^ e, k, corrected=True)
                return
        self._reject(idx)

    def _record(self, ok: bool) -> None:
        self._history.append(ok)
        if len(self._history) > self.WINDOW:
            del self._history[0]

    def _accept(self, word: int, kind: str, corrected: bool = False) -> None:
        idx = SEQ_INDEX[kind]
        self._expect = idx
        self._bad_run = 0
        self.blocks_good += 1
        self._record(True)
        if idx == 0:
            self._group = [None] * 4
        if kind == "Cp":
            self._version_b = True
        elif idx == 2:
            self._version_b = False
        self._group[idx] = word >> 10
        if idx == 3:
            self._decode_group()
            self._group = [None] * 4

    def _reject(self, idx: int) -> None:
        self.blocks_bad += 1
        self._record(False)
        self._bad_run += 1
        self._group[idx] = None
        if idx == 3:
            self._decode_group()
            self._group = [None] * 4
        if self._bad_run >= self.LOSE_AFTER_BAD:
            self._synced = False
            self._candidates = []

    def _decode_group(self) -> None:
        a, b, c, d = self._group
        st = self.state
        pi = a if a is not None else (c if self._version_b and c is not None else None)
        if pi is not None:
            if st.pi is not None and pi != st.pi:
                keep = st.synced
                self.reset_station()
                st = self.state
                st.synced = keep
            st.pi = pi
        if b is None:
            return
        st.groups += 1
        gtype = (b >> 12) & 0xF
        version_b = bool((b >> 11) & 1)
        st.tp = bool((b >> 10) & 1)
        st.pty = (b >> 5) & 0x1F
        if gtype == 0 and d is not None:
            st.ta = bool((b >> 4) & 1)
            seg = b & 3
            text = _decode_chars(d)
            if self._ps_cand[seg] == text:
                self._ps_count[seg] += 1
            else:
                self._ps_cand[seg] = text
                self._ps_count[seg] = 1
            if self._ps_count[seg] >= 2:
                self._ps_conf[seg] = text
            if all(p is not None for p in self._ps_conf):
                st.ps = "".join(self._ps_conf).strip()
        elif gtype == 2:
            ab = (b >> 4) & 1
            seg = b & 0xF
            if self._rt_ab is not None and ab != self._rt_ab:
                self._rt = [" "] * 64
                self._rt_seen = [False] * 16
                self._rt_end = None
            self._rt_ab = ab
            if not version_b and c is not None and d is not None:
                chars = _decode_raw(c) + _decode_raw(d)
                base = seg * 4
            elif version_b and d is not None:
                chars = _decode_raw(d)
                base = seg * 2
            else:
                return
            for i, ch in enumerate(chars):
                if base + i < 64:
                    if ch == "\r":
                        self._rt_end = base + i if self._rt_end is None else min(self._rt_end,
                                                                                base + i)
                    self._rt[base + i] = ch
            self._rt_seen[seg] = True
            self._update_rt(version_b)
        elif gtype == 4 and not version_b and c is not None and d is not None:
            mjd = ((b & 3) << 15) | (c >> 1)
            hour = ((c & 1) << 4) | (d >> 12)
            minute = (d >> 6) & 0x3F
            off = (d & 0x1F) * 30 * (-1 if d & 0x20 else 1)
            if hour < 24 and minute < 60 and mjd > 15000:
                yp = int((mjd - 15078.2) / 365.25)
                mp = int((mjd - 14956.1 - int(yp * 365.25)) / 30.6001)
                day = mjd - 14956 - int(yp * 365.25) - int(mp * 30.6001)
                k = 1 if mp in (14, 15) else 0
                year, month = 1900 + yp + k, mp - 1 - k * 12
                st.clock = (f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d} UTC"
                            f" ({off / 60:+.1f} h local)")

    def _update_rt(self, version_b: bool) -> None:
        per = 2 if version_b else 4
        limit = self._rt_end if self._rt_end is not None else 64
        n_seg = math.ceil(limit / per) if limit else 0
        text = []
        complete = True
        for seg in range(min(16, max(n_seg, 1))):
            if not self._rt_seen[seg]:
                complete = False
                break
            text.extend(self._rt[seg * per:(seg + 1) * per])
        joined = "".join(text)
        if "\r" in joined:
            joined = joined[:joined.index("\r")]
        self.state.radiotext = joined.rstrip()
        self.state.rt_complete = complete and self._rt_end is not None

    def reset_station(self) -> None:
        synced, history = self._synced, self._history
        self.state = RdsState()
        self._ps_cand = [None] * 4
        self._ps_count = [0] * 4
        self._ps_conf = [None] * 4
        self._rt = [" "] * 64
        self._rt_seen = [False] * 16
        self._rt_ab = None
        self._rt_end = None
        self._synced, self._history = synced, history


def _decode_raw(word: int) -> list[str]:
    out = []
    for c in ((word >> 8) & 0xFF, word & 0xFF):
        out.append("\r" if c == 0x0D else (chr(c) if 32 <= c < 127 else " "))
    return out


def _decode_chars(word: int) -> str:
    return "".join(ch if ch != "\r" else " " for ch in _decode_raw(word))


# ---------------------------------------------------------------------------
# MPX -> bits
# ---------------------------------------------------------------------------
class RdsDemodulator:
    DECIM = 20
    SUB = 192          # samples per phase-tracking sub-block at 12 kHz

    def __init__(self, fs: float = 240_000) -> None:
        self.fs = fs
        self.fs2 = fs / self.DECIM
        self.T = self.fs2 / RDS_BITRATE
        half = int(round(self.T / 2))
        self._tmpl = np.concatenate((np.ones(half), -np.ones(half))).astype(np.float32)
        self._taps = lowpass_taps(241, 2800, fs)
        self._w57 = TWO_PI * RDS_CARRIER_HZ / fs
        self.reset()

    def reset(self) -> None:
        self._fir = DecimatingFir(self._taps, self.DECIM, np.complex64)
        self._phase = 0.0
        self._phi2 = None
        self._rhist = np.zeros(len(self._tmpl) - 1, np.float32)
        self._ybuf = np.zeros(0, np.float32)
        self._pos: float | None = None
        self._last_sym = 0
        self._xcarry = np.zeros(0, np.complex64)

    def process(self, mpx: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
        n = len(mpx)
        if n == 0:
            return np.zeros(0, np.uint8)
        if ref is None:
            ph = self._phase + self._w57 * np.arange(n)
            lo = np.exp(-1j * ph).astype(np.complex64)
            self._phase = float((self._phase + self._w57 * n) % TWO_PI)
        else:
            lo = ref
            self._phase = float((self._phase + self._w57 * n) % TWO_PI)
        x = self._fir.process(np.asarray(mpx, np.float32) * lo)
        x = np.concatenate((self._xcarry, x))
        full = (len(x) // self.SUB) * self.SUB
        self._xcarry = x[full:]
        x = x[:full]
        if full == 0:
            return np.zeros(0, np.uint8)
        blocks = x.reshape(-1, self.SUB)
        ang2 = np.angle(np.sum(blocks * blocks, axis=1))
        prev = self._phi2 if self._phi2 is not None else ang2[0]
        ang2 = np.unwrap(np.concatenate(([prev], ang2)))[1:]
        if ref is not None:  # pilot-locked: the axis barely moves, so smooth it
            sm = np.empty_like(ang2)
            s = prev
            for i, a in enumerate(ang2):
                s = s + 0.25 * (a - s)
                sm[i] = s
            ang2 = sm
        self._phi2 = float(ang2[-1])
        r = np.real(blocks * np.exp(-0.5j * ang2)[:, None]).astype(np.float32).ravel()
        rr = np.concatenate((self._rhist, r))
        y = np.correlate(rr, self._tmpl, mode="valid").astype(np.float32)
        self._rhist = rr[len(rr) - (len(self._tmpl) - 1):]
        self._ybuf = np.concatenate((self._ybuf, y))
        return self._bits_from_ybuf()

    def _bits_from_ybuf(self) -> np.ndarray:
        y = self._ybuf
        T = self.T
        if self._pos is None:
            self._pos = T / 2
        k_max = int((len(y) - 2 - self._pos - T / 2) // T)
        if k_max < 16:
            return np.zeros(0, np.uint8)
        idx = np.arange(len(y))
        ks = np.arange(k_max)
        offs = np.linspace(-T / 2, T / 2, 17)
        absy = np.abs(y)
        scores = [np.mean(np.interp(np.clip(self._pos + d + ks * T, 0, len(y) - 1), idx, absy))
                  for d in offs]
        best = float(offs[int(np.argmax(scores))])
        self._pos = max(0.0, self._pos + (best if self._last_sym == 0 and not hasattr(self, "_locked")
                                          else 0.5 * best))
        self._locked = True
        vals = np.interp(self._pos + ks * T, idx, y)
        sym = (vals > 0).astype(np.uint8)
        prev = np.concatenate(([self._last_sym], sym[:-1]))
        bits = sym ^ prev
        self._last_sym = int(sym[-1])
        self._pos += k_max * T
        cut = max(0, int(self._pos) - 4)
        self._ybuf = y[cut:]
        self._pos -= cut
        return bits


class RdsDecoder:
    """MPX in, RdsState out. Call process() from the DSP thread."""

    def __init__(self, fs: float = 240_000) -> None:
        self.demod = RdsDemodulator(fs)
        self.bits = RdsBitDecoder()

    def reset(self) -> None:
        self.demod.reset()
        self.bits.reset()

    @property
    def state(self) -> RdsState:
        return self.bits.state

    def process(self, mpx: np.ndarray, ref: np.ndarray | None = None) -> RdsState:
        self.bits.push_bits(self.demod.process(mpx, ref))
        return self.bits.state


class SimRdsFeeder:
    """Feeds a station's RDS message bits at 1187.5 bit/s (simulated band)."""

    def __init__(self, pi: int, ps: str, rt: str, pty: int = 0, start_bit: int = 37) -> None:
        self.bits = station_bitstream(pi, ps, rt, pty)
        self._pos = start_bit % len(self.bits)
        self._frac = 0.0

    def take(self, seconds: float) -> list[int]:
        want = seconds * RDS_BITRATE + self._frac
        n = int(want)
        self._frac = want - n
        out = []
        while n > 0:
            chunk = self.bits[self._pos:self._pos + n]
            out += chunk
            n -= len(chunk)
            self._pos = (self._pos + len(chunk)) % len(self.bits)
        return out


def synth_mpx(groups_bits: list[int], seconds: float, fs: float = 240_000, level: float = 0.05,
              pilot: bool = True, noise: float = 0.0, freq_scale: float = 1.0,
              phase: float = 0.3, seed: int = 0, audio: float = 0.3) -> np.ndarray:
    """Composite (MPX) baseband carrying RDS, for tests. freq_scale mimics clock error."""
    n = int(seconds * fs)
    t = np.arange(n) / fs * freq_scale
    sym = differential_encode(groups_bits)
    psi = TWO_PI * 19_000 * t + phase
    m = audio * np.sin(TWO_PI * 1000 * t)
    if pilot:
        m += 0.1 * np.sin(psi)
    m += level * biphase_baseband(sym, t) * np.sin(3 * psi)
    if noise:
        m += noise * np.random.default_rng(seed).standard_normal(n)
    return m.astype(np.float32)
