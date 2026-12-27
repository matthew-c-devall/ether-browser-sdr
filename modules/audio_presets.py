"""Saved audio profiles and EQ presets (no Qt, so it works anywhere)."""

from __future__ import annotations

import copy

from modules.audio_fx import EQ_PRESETS, PROFILES, make_params

USER_PROFILES_KEY = "audio_user_profiles"
USER_EQ_KEY = "audio_user_eq_presets"
LAST_PARAMS_KEY = "audio_last_params"


class AudioPresetStore:
    """Global presets in ~/.radio_browser/settings.json (via modules.settings.Settings)."""

    def __init__(self, settings) -> None:
        self.settings = settings

    def profiles(self) -> dict:
        out = {name: make_params(**over) for name, over in PROFILES.items()}
        for name, params in (self.settings.get(USER_PROFILES_KEY, {}) or {}).items():
            out[name] = make_params(**params)
        return out

    def save_profile(self, name: str, params: dict) -> bool:
        user = dict(self.settings.get(USER_PROFILES_KEY, {}) or {})
        user[name] = copy.deepcopy(params)
        return self.settings.set(USER_PROFILES_KEY, user)

    def eq_presets(self) -> dict:
        out = {k: list(v) for k, v in EQ_PRESETS.items()}
        out.update(self.settings.get(USER_EQ_KEY, {}) or {})
        return out

    def save_eq(self, name: str, gains: list) -> bool:
        user = dict(self.settings.get(USER_EQ_KEY, {}) or {})
        user[name] = [float(g) for g in gains]
        return self.settings.set(USER_EQ_KEY, user)

    def last_params(self) -> dict:
        return make_params(**(self.settings.get(LAST_PARAMS_KEY, {}) or {}))

    def save_last(self, params: dict) -> bool:
        return self.settings.set(LAST_PARAMS_KEY, copy.deepcopy(params))
