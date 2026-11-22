"""Eingefrorene Messreihen: Schema, Vollständigkeit (20 Läufe je Zelle), Konsistenz der gespeicherten Bäume mit ihren Kennzahlen, und die
Zusammenfassung (`prg_frozen`) an handgesetzten Mini-Daten."""

import pytest

import prg_evaluation as ev
import prg_frozen as F
import prg_measure as M
import prg_scenario as S
import prg_tree as T
from prg_algorithm import K_GRID


@pytest.mark.parametrize("regime", F.REGIME_NAMES)
def test_schema_und_vollstaendigkeit(regime):
    data = F.runs(regime)
    assert F.check_runs_schema(data) == []
    meta = data["meta"]
    assert meta["runs"] == 20 and len(data["runs"]) == 4 * 20
    assert meta["budgets"] == [500, 1000, 2000, 4000, 8000, 16000]
    # klein enthält alle fünf Varianten, gross (Rechenlast beim Bau) nur GP und GP mit Startbaum
    assert meta["variants"] == (list(M.VARIANTS) if regime == "klein" else ["gp", "gp_impf"])
    assert meta["n_train"] == S.REGIMES[regime]["n_train"] and meta["m_train"] == 20 and meta["max_depth"] == 6 and meta["pop"] == 50
    assert meta["k_grid"] == list(K_GRID) and meta["families"] == {f: list(v) for f, v in S.FAMILIES.items()}
    assert len(data["fixed_test"]) == 12


def test_schema_pruefung_findet_fehler():
    import copy
    data = copy.deepcopy(F.runs("klein"))
    data["runs"].pop()
    data["runs"][0]["res"].pop()
    del data["runs"][1]["res"][0]["test"]["M|10"]
    errors = F.check_runs_schema(data)
    assert len(errors) >= 3


@pytest.mark.parametrize("regime", F.REGIME_NAMES)
def test_gespeicherte_baeume_passen_zu_text_groesse_und_merkmalen(regime):
    data = F.runs(regime)
    for r in data["runs"][::7]:
        for e in r["res"]:
            tree = T.tree_from_json(e["tree"])
            assert T.tree_text(tree) == e["text"] and T.size(tree) == e["size"] and T.depth(tree) == e["depth"] <= 6
            assert T.has_exp(tree) == e["exp"] and T.has_exp_with_slack(tree) == e["exp_s"]
            if e["v"] in ("gp", "ones", "zufall"):
                assert not e["exp"]                                   # ohne exp im Operatorsatz kann kein exp entstehen


@pytest.mark.parametrize("regime", F.REGIME_NAMES)
def test_monotonie_und_startbaum_in_den_laeufen(regime):
    data = F.runs(regime)
    for r in data["runs"]:
        for v in data["meta"]["variants"]:
            fits = [e["train"] for e in sorted((e for e in r["res"] if e["v"] == v), key=lambda e: e["B"])]
            assert fits == sorted(fits, reverse=True)                 # Bestwert fällt nie über die Kontrollpunkte
            if v == "gp_impf":
                assert fits[0] <= r["atc_train"]                      # mit Startbaum nie schlechter als ATC(k) auf dem Training
        assert all(x >= -1e-9 for x in r["atc_test"].values())        # Reue nie negativ ...
        if regime == "klein":
            assert all(v >= -1e-9 for e in r["res"] for v in e["test"].values())     # ... im Regime klein auch für jede Regel (Referenz = Optimum)


def test_tabellen_der_festen_regeln_und_des_k_gitters():
    data = F.runs("klein")
    for cell, grid in data["atc_grid_test"].items():
        assert len(grid) == 11 and min(grid) >= 0
        k, r = F.best_k_hindsight(data, cell)
        assert r == min(grid) and k in K_GRID
        name, reg = F.best_fixed(data, cell)
        assert reg == min(data["fixed_test"][cell].values()) and name in ("SPT", "EDD", "WSPT", "MDD")
    # ATC(k gelernt) kann auf dem Test nicht besser sein als das im Nachhinein beste k
    for r in data["runs"]:
        for cell, x in r["atc_test"].items():
            assert x >= min(data["atc_grid_test"][cell]) - 1e-9
    assert set(data["opt_zero"]) == set(data["ref_sum"]) and all(0 <= v <= 1 for v in data["opt_zero"].values())


def test_quantil_und_zusammenfassung_an_handwerten():
    assert F.quantile([1, 2, 3, 4, 5], 0.25) == 2 and F.quantile([1, 2, 3, 4, 5], 0.75) == 4
    assert F.quantile([10, 20], 0.25) == 12.5 and F.quantile([], 0.5) == 0.0 and F.quantile([7], 0.9) == 7
    mini = {
        "meta": {"n_train": 10, "k_grid": [1.0, 2.0]},
        "fixed_test": {"M|10": {"SPT": 0.9, "EDD": 0.5, "WSPT": 0.7, "MDD": 0.6}},
        "atc_grid_test": {"M|10": [0.2, 0.1]},
        "runs": [
            {"fam": "M", "lauf": i, "k": 1.0, "atc_train": 100.0, "atc_test": {"M|10": 0.10}, "atc_own": {"inst_med": 0.05},
             "res": [{"v": "gp", "B": 1000, "train": 90.0 + 20 * (i == 3), "size": 5 + i, "depth": 2, "exp": False, "exp_s": False,
                      "test": {"M|10": 0.05 + 0.01 * i}, "own": {"le_atc": 0.5, "inst_med": 0.04, "rho": dict(SPT=0.1, EDD=0.2, WSPT=0.3, MDD=0.4, ATC=0.87 + 0.02 * i)}}]}
            for i in range(4)
        ],
    }
    s = F.cell_summary(mini, "M", "gp", 1000)
    assert s["n"] == 4 and s["regret_med"] == pytest.approx(0.065) and s["atc_med"] == 0.10
    assert (s["fixed_name"], s["fixed"]) == ("EDD", 0.5) and (s["atc_best_k"], s["atc_best"]) == (2.0, 0.1)
    assert s["train_below"] == 3 and s["test_below"] == 4            # Lauf 3 hat die Trainingssumme 110 > 100; Reue 0,05 bis 0,08 < 0,10
    assert s["rho_ge"] == 2 and s["rho"]["ATC"] == pytest.approx(0.90) and s["size_med"] == 6.5 and s["size_max"] == 8
    assert s["d1_atc"]["urteil"] == "gleich" and s["d1_atc"]["share_neg"] == 1.0      # 4 Läufe: p = 2/16 > 0,01
    assert s["d1_fixed"]["median"] == pytest.approx(0.065 - 0.5)


def test_tiefenreihe_und_nachbarschaft_schema():
    g = F.load("groesse")
    assert g["meta"]["depths"] == [3, 6, 9] and g["meta"]["budgets"] == [1000, 4000] and len(g["rows"]) == 3 * 4 * 20 * 2
    assert all(r["depth"] <= r["dmax"] for r in g["rows"])
    # die Zeilen mit Tiefengrenze 6 sind die Hauptläufe (dieselben Zahlen)
    haupt = {(r["fam"], r["lauf"]): r for r in F.runs("klein")["runs"]}
    for row in g["rows"]:
        if row["dmax"] == 6:
            e = next(e for e in haupt[(row["fam"], row["lauf"])]["res"] if e["v"] == "gp" and e["B"] == row["B"])
            assert e["train"] == row["train"] and e["size"] == row["size"]
    ls = F.load("landschaft")
    assert ls["meta"]["mutants"] == 1000 and len(ls["runs"]) == 4 * 20
    for r in ls["runs"]:
        t = r["total"]
        assert t["n"] == 1000 == t["better"] + t["same"] + t["worse"] and t["test_better"] <= t["better"]
        assert sum(c["n"] for c in r["kinds"].values()) == 1000 and set(r["kinds"]) <= set(T.MUTATION_KINDS)
        assert 0 <= r["random_band"] <= r["random_n"] == 1000
    s = F.landscape_summary("M")
    assert s["runs"] == 20 and s["total"]["n"] == 20000 and sum(c["n"] for c in s["kinds"].values()) == 20000


def test_zaehlfunktionen_sind_konsistent():
    b, g, s = F.count_own("gp", 16000)
    assert b + g + s == 8
    rows = F.own_cell_summaries("gp", 16000)
    assert ev.count_verdicts(r["d1_atc"]["urteil"] for r in rows) == (b, g, s)
    assert F.regimes_with("gp", "ones", "zufall") == ("klein",) and F.regimes_with("gp_impf") == ("klein", "gross") and F.regimes_with("gp_exp") == ("klein",)
    assert sum(F.count_compare("gp", "ones", 16000)) == 48 and sum(F.count_compare("gp_impf", "gp", 16000, own_only=True)) == 8
    assert len(F.own_cell_summaries("gp_exp", 16000)) == 4 and len(F.own_cell_summaries("gp_impf", 16000)) == 8
    for regime in F.REGIME_NAMES:
        assert F.train_share("gp", 16000, regime) == pytest.approx(100 * sum(r["train_below"] for r in rows if r["regime"] == regime) / 80)
        assert F.test_share("gp", 16000, regime) == pytest.approx(100 * sum(r["test_below"] for r in rows if r["regime"] == regime) / 80)
