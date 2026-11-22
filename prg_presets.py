"""Permalink (Begrenzen, Einrasten), Presets mit Hervorhebung, ausblendbare Regler (KEPT) und Zufalls-Seed-Button.

Ausblendbare Regler: Im Handbeispiel sind alle Regler der Suche ausgeblendet, bei der Zufallssuche der Schalter „ATC als Startbaum“, mit
Startbaum der Schalter für exp. Streamlit löscht den Zustand eines Reglers, der nicht gezeichnet wird; Permalink und Preset legen den Wert deshalb
nur in KEPT ab, und `seed_widget` holt ihn unmittelbar vor dem Zeichnen zurück (DEMO-PLAYBOOK §3)."""

import random
from dataclasses import dataclass
from typing import Callable, Optional

import streamlit as st

import prg_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: Optional[float] = None
    hi: Optional[float] = None
    step: Optional[int] = None
    choices: Optional[tuple] = None


def _choice(options):
    def cast(value):
        value = str(value)
        if value not in options:
            raise ValueError(value)
        return value
    return cast


def _flag(value) -> bool:
    if isinstance(value, bool):
        return value
    if str(value) in ("1", "true", "True"):
        return True
    if str(value) in ("0", "false", "False"):
        return False
    raise ValueError(value)


SETTING_SPECS = {
    "quelle_radio": SettingSpec("quelle", _choice(C.SOURCES), C.DEFAULT_SOURCE, choices=tuple(C.SOURCES)),
    "fam_select": SettingSpec("fam", _choice(C.FAMILY_LABELS), C.DEFAULT_FAMILY, choices=tuple(C.FAMILY_LABELS)),
    "verfahren_select": SettingSpec("verfahren", _choice(C.METHOD_LABELS), C.DEFAULT_METHOD, choices=tuple(C.METHOD_LABELS)),
    "budget_slider": SettingSpec("budget", int, C.DEFAULT_BUDGET, C.BUDGET_MIN, C.BUDGET_MAX, C.BUDGET_STEP),
    "impf_toggle": SettingSpec("impf", _flag, False, choices=(False, True)),
    "exp_toggle": SettingSpec("exp", _flag, False, choices=(False, True)),
    "tiefe_slider": SettingSpec("tiefe", int, C.DEFAULT_DEPTH, C.DEPTH_MIN, C.DEPTH_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, C.SEED_MIN, C.SEED_MAX),
    "mutanten_slider": SettingSpec("mutanten", int, C.DEFAULT_MUTANTS, C.MUTANTS_MIN, C.MUTANTS_MAX, C.MUTANTS_STEP),
}
PRESET_KEYS = {"quelle": "quelle_radio", "fam": "fam_select", "verfahren": "verfahren_select", "budget": "budget_slider", "impf": "impf_toggle",
               "exp": "exp_toggle", "tiefe": "tiefe_slider", "seed": "seed_input", "mutanten": "mutanten_slider"}
# alle Regler außer der Instanzquelle können ausgeblendet sein
KEPT = {key: f"_kept_{key}" for key in SETTING_SPECS if key != "quelle_radio"}


def current(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade nicht gezeichnet ist: Zustand, sonst KEPT, sonst Standard."""
    spec = SETTING_SPECS[state_key]
    if state_key in st.session_state:
        return st.session_state[state_key]
    if state_key in KEPT:
        return st.session_state.get(KEPT[state_key], spec.default)
    return spec.default


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:       # ausblendbare Regler: siehe seed_widget
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte (oder der Standard-) Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def keep(state_key, value):
    """Nach dem Zeichnen: den Wert des Reglers für Läufe merken, in denen er ausgeblendet ist."""
    st.session_state[KEPT[state_key]] = value
    return value


def stash_kept_widget_state():
    """Permalink und Preset legen den Wert eines ausblendbaren Reglers nur in KEPT ab (der Regler holt ihn sich mit `seed_widget`)."""
    for state_key, kept in KEPT.items():
        if state_key in st.session_state:
            st.session_state[kept] = st.session_state.pop(state_key)


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def clamp(state_key, value):
    """Begrenzen auf die Reglergrenzen und Einrasten auf die Schrittweite."""
    spec = SETTING_SPECS[state_key]
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    if spec.step:
        value = int(spec.lo + round((value - spec.lo) / spec.step) * spec.step)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen (begrenzt und eingerastet); ausblendbare Regler nur nach KEPT."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = clamp(state_key, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError, OverflowError):
                continue
            st.session_state[state_key] = value          # ausblendbare Regler: gleich danach nach KEPT verschoben
    stash_kept_widget_state()
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            if isinstance(value, bool):
                value = int(value)
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name][key]     # ausblendbare Regler: gleich danach nach KEPT verschoben
    stash_kept_widget_state()


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos, über alle Regler aus SETTING_SPECS)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(current(state_key) == preset.get(preset_key_of.get(state_key), spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    value = random.randint(C.SEED_MIN, C.SEED_MAX)
    st.session_state["seed_input"] = value
    st.session_state[KEPT["seed_input"]] = value
