"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# --- Zusatz unter der Vorlage: je Preset die erwartete Verdikt-Zeile (DEMO-PLAYBOOK §11a Punkt 7), Handbeispiel, Schritt-Regler, Permalink ---

import pytest  # noqa: E402

import prg_constants as C  # noqa: E402
import prg_evaluation as ev  # noqa: E402
import prg_measure as M  # noqa: E402


def _meldungen(at) -> list[str]:
    return [e.value for art in ("success", "info", "warning") for e in getattr(at, art)]


@pytest.mark.parametrize("name", [n for n, p in C.PRESETS.items() if p["quelle"] == "zufall"])
def test_preset_zeigt_das_verdikt_seines_laufs(name):
    """Die Verdikt-Zeile zum Lauf ist genau die der reinen Funktion für die Einstellungen des Presets (unabhängig vom Weg durch die App gerechnet)."""
    preset = C.PRESETS[name]
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    run = M.live_run(preset["fam"], preset["seed"], preset["verfahren"], preset["budget"], preset["exp"], preset["impf"], preset["tiefe"])
    last = run["points"][-1]
    erwartet = ev.verdict_lauf(last["train"], run["atc_train"], 100 * last["regret"], 100 * run["atc_regret"], preset["budget"], run["k"], run["m_test"],
                               last["cost_sum"], run["atc_cost_sum"])
    assert erwartet[1] in [e.value for e in getattr(at, erwartet[0])]
    assert ev.verdict_lesen(last["rho"], last["exp_s"])[1] in _meldungen(at)
    assert at.slider(key="stand_slider").value == preset["budget"]              # der Schritt-Regler steht am Ende des Laufs
    if preset["impf"]:
        assert last["train"] <= run["atc_train"]                                 # mit Startbaum nie über ATC(k) auf dem Training


def test_handbeispiel_meldet_keine_suche_und_kein_urteil_ueber_verfahren():
    at = _fresh_app()
    at.sidebar.button(key="preset_Handbeispiel: vier Aufträge").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    texte = _meldungen(at)
    assert not any("In diesem einen Lauf" in t or "erreicht die Regel die Trainingssumme" in t for t in texte)     # kein Lauf-Urteil
    assert sum("Im Handbeispiel" in t for t in texte) >= 4                                                          # die Live-Teile sagen, dass nichts läuft
    hand = M.hand_example()
    assert ev.verdict_hand({n: r["cost"] for n, r in hand["rules"].items()}, hand["optimum"])[1] in texte
    assert not at.slider                                                                                             # kein Regler der Suche, kein Schritt-Regler
    assert [m.label for m in at.metric] == []


def test_handbeispiel_zahlen():
    hand = M.hand_example()
    assert hand["optimum"] == 48 and hand["opt_seq"] == [2, 1, 0, 3]
    kosten = {n: r["cost"] for n, r in hand["rules"].items()}
    assert kosten == {"SPT": 76, "EDD": 54, "WSPT": 55, "MDD": 69, "ATC(k = 1)": 48, "Baum max(p, s) / w": 48}
    assert hand["rules"]["Baum max(p, s) / w"]["seq"] == hand["rules"]["ATC(k = 1)"]["seq"] == [2, 1, 0, 3]
    assert hand["rules"]["EDD"]["regret"] == pytest.approx(0.125)


def test_schritt_regler_zeigt_den_stand_des_laufs():
    at = _fresh_app()
    run = M.live_run(C.DEFAULT_FAMILY, C.DEFAULT_SEED, C.DEFAULT_METHOD, C.DEFAULT_BUDGET)
    at.slider(key="stand_slider").set_value(200).run(timeout=TIMEOUT)
    assert not at.exception
    punkt = next(pt for pt in run["points"] if pt["B"] == 200)
    assert at.metric[0].value == ev.ganz(punkt["train"]) and at.metric[2].value == "200"
    # kleineres Budget: der Regler springt ans neue Ende statt außerhalb der Grenzen zu stehen
    at.sidebar.slider(key="budget_slider").set_value(500).run(timeout=TIMEOUT)
    assert not at.exception and at.slider(key="stand_slider").value == 500


def test_permalink_setzt_die_regler_und_spiegelt_sie_in_der_adresse():
    at = AppTest.from_file(APP_PATH)
    at.query_params["fam"] = "S"
    at.query_params["budget"] = "1500"
    at.query_params["verfahren"] = "ones"
    at.query_params["seed"] = "7"
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.selectbox(key="fam_select").value == "S" and at.sidebar.slider(key="budget_slider").value == 1500
    assert at.sidebar.selectbox(key="verfahren_select").value == "ones" and at.sidebar.number_input(key="seed_input").value == 7
    assert at.query_params["fam"] in ("S", ["S"]) and at.query_params["budget"] in ("1500", ["1500"]) and at.query_params["exp"] in ("0", ["0"])


def test_zufallsknopf_bleibt_in_den_grenzen():
    at = _fresh_app()
    knopf = next(b for b in at.sidebar.button if b.label.startswith("🎲"))
    knopf.click().run(timeout=TIMEOUT)
    assert not at.exception and C.SEED_MIN <= at.sidebar.number_input(key="seed_input").value <= C.SEED_MAX
