"""Ausblendbare Regler (KEPT): Permalink und Preset legen ihren Wert nur in KEPT ab, nie im Zustand des Reglers - sonst zeigt der Regler später
den Mindestwert, während die App mit dem gesetzten Wert rechnet (nur im echten Browser sichtbar, AppTest sieht es nicht; der Zustand ist hier
die prüfbare Invariante). Dazu: welche Regler die App in welchem Modus zeichnet."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import prg_constants as C
import prg_presets as P

MODULE = "prg_presets"
APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _load(module):
    import importlib

    import streamlit as st
    P = importlib.import_module(module)
    P.load_permalink_settings()
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)


def _preset(module, name):
    import importlib

    import streamlit as st
    P = importlib.import_module(module)
    P.apply_preset(name)
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)
    for key in P.KEPT:
        P.seed_widget(key)
    st.session_state["seeded"] = [st.session_state[k] == st.session_state[v] for k, v in P.KEPT.items()]


def test_permalink_writes_only_kept_for_hidden_widgets():
    at = AppTest.from_function(_load, args=(MODULE,))
    for state_key, spec in P.SETTING_SPECS.items():
        if state_key in P.KEPT:
            at.query_params[spec.url_param] = str(int(spec.default) if isinstance(spec.default, bool) else spec.default)
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_writes_only_kept_for_hidden_widgets_and_seed_widget_restores_them(name):
    at = AppTest.from_function(_preset, args=(MODULE, name))
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())
    assert all(at.session_state["seeded"])


def _sidebar_keys(at) -> set:
    arten = ("slider", "number_input", "selectbox", "radio", "toggle")
    return {w.key for art in arten for w in getattr(at.sidebar, art) if w.key}


def test_handbeispiel_blendet_alle_regler_der_suche_aus_und_behaelt_ihre_werte():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert _sidebar_keys(at) == set(P.SETTING_SPECS)                       # Standard: alle neun Regler
    at.sidebar.slider(key="budget_slider").set_value(2500).run()
    at.sidebar.radio(key="quelle_radio").set_value("hand").run()
    assert not at.exception
    assert _sidebar_keys(at) == {"quelle_radio"}
    at.sidebar.radio(key="quelle_radio").set_value("zufall").run()
    assert not at.exception
    assert at.sidebar.slider(key="budget_slider").value == 2500              # der zuletzt gewählte Wert kommt zurück, nicht der Mindestwert


def test_zufallssuche_blendet_den_startbaum_aus_und_startbaum_den_schalter_fuer_exp():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.sidebar.selectbox(key="verfahren_select").set_value("zufall").run()
    assert not at.exception and "impf_toggle" not in _sidebar_keys(at) and "exp_toggle" in _sidebar_keys(at)
    at.sidebar.selectbox(key="verfahren_select").set_value("gp").run()
    at.sidebar.toggle(key="impf_toggle").set_value(True).run()
    assert not at.exception and "exp_toggle" not in _sidebar_keys(at) and "impf_toggle" in _sidebar_keys(at)
