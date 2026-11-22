"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Namen ohne Ergebnisaussage; Permalink begrenzt und rastet ein."""

from streamlit.testing.v1 import AppTest

import prg_constants as C
import prg_presets as P
import prg_search as R
from prg_scenario import FAMILIES


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP) and len(C.PRESETS) == 7
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        assert preset["quelle"] in C.SOURCES and preset["fam"] in FAMILIES and preset["verfahren"] in R.METHODS, name
        assert C.BUDGET_MIN <= preset["budget"] <= C.BUDGET_MAX and (preset["budget"] - C.BUDGET_MIN) % C.BUDGET_STEP == 0
        assert C.DEPTH_MIN <= preset["tiefe"] <= C.DEPTH_MAX and C.SEED_MIN <= preset["seed"] <= C.SEED_MAX
        assert C.MUTANTS_MIN <= preset["mutanten"] <= C.MUTANTS_MAX and (preset["mutanten"] - C.MUTANTS_MIN) % C.MUTANTS_STEP == 0
        assert isinstance(preset["exp"], bool) and isinstance(preset["impf"], bool)


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert first == "Familie M, 1 000 Auswertungen"
    for key, state_key in P.PRESET_KEYS.items():
        assert C.PRESETS[first][key] == P.SETTING_SPECS[state_key].default, key
    assert C.DEFAULT_SEED == 0 and C.DEFAULT_DEPTH == R.DEFAULT_DEPTH == 6 and C.DEFAULT_BUDGET == 1000


def test_preset_names_match_their_settings():
    assert C.PRESETS["Familie M, 4 000 Auswertungen"]["budget"] == 4000 and C.PRESETS["Familie M, 4 000 Auswertungen"]["fam"] == "M"
    assert C.PRESETS["Enge Fristen (Familie E)"]["fam"] == "E" and FAMILIES["E"][0] == max(t for t, _ in FAMILIES.values())     # größte Enge
    assert C.PRESETS["Weite Fristen (Familie W)"]["fam"] == "W" and FAMILIES["W"][0] == min(t for t, _ in FAMILIES.values())    # kleinste Enge
    assert C.PRESETS["Mit exp im Operatorsatz"]["exp"] is True and C.PRESETS["ATC als Startbaum"]["impf"] is True
    assert C.PRESETS["Handbeispiel: vier Aufträge"]["quelle"] == "hand"
    assert sum(len({repr(p[k]) for p in C.PRESETS.values()}) > 1 for k in P.PRESET_KEYS) == 5      # quelle, fam, budget, exp, impf unterscheiden die Presets


def test_setting_specs_cover_every_preset_key_and_kept_all_but_the_source():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert set(P.KEPT) == set(P.SETTING_SPECS) - {"quelle_radio"}
    assert len({s.url_param for s in P.SETTING_SPECS.values()}) == len(P.SETTING_SPECS)


def test_clamp_begrenzt_und_rastet_ein():
    assert P.clamp("budget_slider", 99999) == 4000 and P.clamp("budget_slider", 1) == 500
    assert P.clamp("budget_slider", 1249) == 1000 and P.clamp("budget_slider", 1251) == 1500
    assert P.clamp("tiefe_slider", 2) == 3 and P.clamp("tiefe_slider", 12) == 9 and P.clamp("seed_input", -5) == 0 and P.clamp("seed_input", 5000) == 999
    assert P.clamp("mutanten_slider", 950) == 1000


def _permalink(module):
    import importlib

    import streamlit as st
    P = importlib.import_module(module)
    P.load_permalink_settings()
    P.init_session_state_defaults()
    st.session_state["werte"] = {k: P.current(k) for k in P.SETTING_SPECS}


def test_permalink_uebernimmt_gueltige_und_verwirft_ungueltige_werte():
    at = AppTest.from_function(_permalink, args=("prg_presets",))
    for key, value in {"fam": "W", "verfahren": "ones", "budget": "3740", "exp": "1", "tiefe": "99", "seed": "abc", "quelle": "unsinn", "impf": "ja"}.items():
        at.query_params[key] = value
    at.run()
    assert not at.exception
    werte = at.session_state["werte"]
    assert werte["fam_select"] == "W" and werte["verfahren_select"] == "ones"
    assert werte["budget_slider"] == 3500 and werte["exp_toggle"] is True and werte["tiefe_slider"] == 9
    assert werte["seed_input"] == C.DEFAULT_SEED and werte["quelle_radio"] == C.DEFAULT_SOURCE and werte["impf_toggle"] is False
