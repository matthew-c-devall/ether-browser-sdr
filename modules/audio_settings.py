"""Audio Settings dialog (non-modal) and preset persistence for the audio chain."""

from __future__ import annotations

import copy

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget,
)

from modules.audio_fx import EQ_BANDS, EQ_PRESETS, PROFILES, make_params

from modules.audio_presets import AudioPresetStore  # noqa: F401  (re-exported)


class AudioSettingsDialog(QDialog):
    params_changed = Signal(dict)

    def __init__(self, params: dict, store: AudioPresetStore, title: str = "Audio settings",
                 parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.store = store
        self.params = make_params(**params)
        self._building = True
        self._w: dict = {}
        self._scales: dict = {}
        outer = QVBoxLayout(self)
        top = QHBoxLayout()
        self.bypass = QCheckBox("Bypass all")
        self.bypass.setChecked(self.params["bypass"])
        self.bypass.toggled.connect(lambda v: self._set("bypass", v))
        top.addWidget(self.bypass)
        top.addWidget(QLabel("Profile"))
        self.profile_combo = QComboBox()
        self.profile_combo.addItem("(custom)")
        self.profile_combo.addItems(list(store.profiles()))
        self.profile_combo.activated.connect(self._apply_profile)
        top.addWidget(self.profile_combo)
        self.profile_name = QLineEdit()
        self.profile_name.setPlaceholderText("New profile name")
        top.addWidget(self.profile_name)
        save = QPushButton("Save profile")
        save.clicked.connect(self._save_profile)
        top.addWidget(save)
        outer.addLayout(top)
        self.cost_label = QLabel("")
        self.cost_label.setObjectName("audioCost")
        outer.addWidget(self.cost_label)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.addWidget(self._music_box())
        lay.addWidget(self._ham_box())
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        self.resize(760, 640)
        self._building = False

    # -- helpers --------------------------------------------------------------
    def _check(self, key, text):
        cb = QCheckBox(text)
        cb.setChecked(bool(self.params[key]))
        cb.toggled.connect(lambda v, k=key: self._set(k, bool(v)))
        self._w[key] = cb
        return cb

    def _slider(self, key, lo, hi, scale=1.0, fmt="{:.0f}", orient=Qt.Orientation.Horizontal):
        s = QSlider(orient)
        s.setRange(int(lo / scale), int(hi / scale))
        s.setValue(int(round(float(self.params[key]) / scale)))
        lab = QLabel(fmt.format(float(self.params[key])))

        def changed(v, k=key):
            lab.setText(fmt.format(v * scale))
            self._set(k, v * scale)
        s.valueChanged.connect(changed)
        self._w[key] = s
        self._scales[key] = scale
        return s, lab

    def _row(self, grid, r, text, key, lo, hi, scale=1.0, fmt="{:.0f}"):
        s, lab = self._slider(key, lo, hi, scale, fmt)
        grid.addWidget(QLabel(text), r, 0)
        grid.addWidget(s, r, 1)
        grid.addWidget(lab, r, 2)

    def _music_box(self):
        box = QGroupBox("Music")
        v = QVBoxLayout(box)
        h = QHBoxLayout()
        h.addWidget(self._check("eq_enabled", "10-band EQ"))
        self.eq_combo = QComboBox()
        self.eq_combo.addItems(list(self.store.eq_presets()))
        self.eq_combo.setCurrentText(self.params.get("eq_preset", "Flat"))
        self.eq_combo.activated.connect(lambda _i: self._apply_eq(self.eq_combo.currentText()))
        h.addWidget(self.eq_combo)
        self.eq_name = QLineEdit()
        self.eq_name.setPlaceholderText("Custom EQ name")
        h.addWidget(self.eq_name)
        b = QPushButton("Save EQ")
        b.clicked.connect(self._save_eq)
        h.addWidget(b)
        v.addLayout(h)
        bands = QGridLayout()
        self.eq_sliders = []
        for i, f0 in enumerate(EQ_BANDS):
            s = QSlider(Qt.Orientation.Vertical)
            s.setRange(-12, 12)
            s.setValue(int(self.params["eq_gains"][i]))
            s.setFixedHeight(110)
            s.valueChanged.connect(self._eq_changed)
            self.eq_sliders.append(s)
            bands.addWidget(s, 0, i, alignment=Qt.AlignmentFlag.AlignHCenter)
            bands.addWidget(QLabel(f"{f0 // 1000}k" if f0 >= 1000 else str(f0)), 1, i,
                            alignment=Qt.AlignmentFlag.AlignHCenter)
        v.addLayout(bands)
        g = QGridLayout()
        self._row(g, 0, "Bass (dB)", "bass_db", -12, 12)
        self._row(g, 1, "Treble (dB)", "treble_db", -12, 12)
        self._row(g, 2, "Balance", "balance", -1, 1, 0.05, "{:+.2f}")
        self._row(g, 3, "Stereo width (%)", "width", 0, 2, 0.05, "{:.2f}x")
        g.addWidget(self._check("loudness", "Loudness (follows volume)"), 4, 0)
        g.addWidget(self._check("limiter", "Compressor / soft limiter"), 5, 0)
        self._row(g, 6, "Limiter threshold (dBFS)", "limiter_threshold_db", -24, 0)
        v.addLayout(g)
        return box

    def _ham_box(self):
        box = QGroupBox("Weak signal (HAM)")
        g = QGridLayout(box)
        r = 0
        g.addWidget(self._check("nr", "Spectral noise reduction"), r, 0); r += 1
        self._row(g, r, "NR strength", "nr_strength", 0, 1, 0.05, "{:.2f}"); r += 1
        g.addWidget(self._check("blanker", "Noise blanker"), r, 0); r += 1
        self._row(g, r, "Blanker threshold (x RMS)", "blanker_threshold", 3, 20); r += 1
        g.addWidget(self._check("voice_bp", "Voice bandpass"), r, 0); r += 1
        self._row(g, r, "Low cut (Hz)", "voice_lo", 100, 1000, 10); r += 1
        self._row(g, r, "High cut (Hz)", "voice_hi", 1500, 5000, 50); r += 1
        g.addWidget(self._check("notch", "Auto-notch (removes steady tones)"), r, 0); r += 1
        g.addWidget(QLabel("AGC"), r, 0)
        self.agc_combo = QComboBox()
        self.agc_combo.addItems(["off", "fast", "medium", "slow"])
        self.agc_combo.setCurrentText(self.params["agc"])
        self.agc_combo.currentTextChanged.connect(lambda t: self._set("agc", t))
        self._w["agc"] = self.agc_combo
        g.addWidget(self.agc_combo, r, 1); r += 1
        g.addWidget(self._check("squelch", "SNR squelch"), r, 0); r += 1
        self._row(g, r, "Squelch (dB SNR)", "squelch_db", 3, 40); r += 1
        g.addWidget(self._check("cw", "CW peak filter"), r, 0); r += 1
        self._row(g, r, "CW center (Hz)", "cw_center", 400, 1000, 10); r += 1
        self._row(g, r, "CW width (Hz)", "cw_width", 50, 500, 10); r += 1
        g.addWidget(self._check("stereo_blend", "Weak-FM stereo blend"), r, 0); r += 1
        return box

    # -- state ----------------------------------------------------------------
    def _set(self, key, value) -> None:
        self.params[key] = value
        if not self._building:
            self.profile_combo.setCurrentIndex(0)
            self.params_changed.emit(copy.deepcopy(self.params))

    def _eq_changed(self, _v) -> None:
        self._set("eq_gains", [s.value() for s in self.eq_sliders])

    def _apply_eq(self, name: str) -> None:
        gains = self.store.eq_presets().get(name)
        if gains is None:
            return
        self._building = True
        for s, g in zip(self.eq_sliders, gains):
            s.setValue(int(g))
        self._building = False
        self.params["eq_preset"] = name
        self._set("eq_gains", [int(g) for g in gains])

    def _save_eq(self) -> None:
        name = self.eq_name.text().strip()
        if name:
            self.store.save_eq(name, self.params["eq_gains"])
            if self.eq_combo.findText(name) < 0:
                self.eq_combo.addItem(name)
            self.eq_combo.setCurrentText(name)

    def _save_profile(self) -> None:
        name = self.profile_name.text().strip()
        if name:
            self.store.save_profile(name, self.params)
            if self.profile_combo.findText(name) < 0:
                self.profile_combo.addItem(name)
            self.profile_combo.setCurrentText(name)

    def _apply_profile(self, index: int) -> None:
        if index <= 0:
            return
        name = self.profile_combo.itemText(index)
        params = self.store.profiles().get(name)
        if params is None:
            return
        self.load_params(params)
        self.profile_combo.setCurrentText(name)
        self.params_changed.emit(copy.deepcopy(self.params))

    def load_params(self, params: dict) -> None:
        self._building = True
        self.params = make_params(**params)
        self.bypass.setChecked(self.params["bypass"])
        for key, w in self._w.items():
            val = self.params[key]
            if isinstance(w, QCheckBox):
                w.setChecked(bool(val))
            elif isinstance(w, QComboBox):
                w.setCurrentText(str(val))
        for s, g in zip(self.eq_sliders, self.params["eq_gains"]):
            s.setValue(int(g))
        for key, w in self._w.items():
            if isinstance(w, QSlider):
                w.setValue(int(round(float(self.params[key]) / self._scales[key])))
        self.params = make_params(**params)   # undo slider rounding side effects
        self._building = False

    def set_cost(self, ms: float) -> None:
        self.cost_label.setText(f"Chain cost: {ms:.2f} ms per block")
