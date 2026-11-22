"""Kennzahlen an Handwerten: Reue, Median der Reue je Instanz, Anteil nicht schlechter, Knotenauswertungen, Größe des Regelraums,
Faktor der Auswertungen, Nachbarschaft des ATC-Baums."""

import numpy as np
import pytest

import prg_algorithm as A
import prg_evaluation as ev
import prg_measure as M
import prg_scenario as S
import prg_tree as T


def test_reue_ist_verhaeltnis_der_summen():
    assert ev.regret([77.0], [75.0]) == pytest.approx(2 / 75)
    assert ev.regret([48, 29], [48, 27]) == pytest.approx(77 / 75 - 1)       # Trainingssumme A und B: ATC 77 gegen Optimum 75
    assert ev.regret([23.0], [17.0]) == pytest.approx(6 / 17) and ev.regret([25.0], [17.0]) == pytest.approx(8 / 17)
    assert ev.regret([10, 30], [10, 10]) == pytest.approx(1.0)               # nicht das Mittel der Verhältnisse (das wäre auch 1,0 hier: (0 + 2) / 2)
    assert ev.regret([10, 12], [10, 2]) == pytest.approx(22 / 12 - 1)        # Mittel der Verhältnisse wäre 2,5; Verhältnis der Summen 0,83


def test_median_der_reue_je_instanz_laesst_referenz_null_aus():
    assert ev.instance_regret_median([10, 12, 5], [10, 2, 0]) == pytest.approx((0 + 5) / 2)
    assert ev.instance_regret_median([3, 4], [0, 0]) == 0.0
    assert ev.instance_regret_median([12], [10]) == pytest.approx(0.2)


def test_anteil_nicht_schlechter_ist_inklusive():
    assert ev.share_not_worse([1, 2, 3, 4], [1, 1, 4, 4]) == 0.75            # gleich zählt mit, 2 > 1 nicht


def test_knotenauswertungen_und_faktoren():
    assert ev.node_evaluations(14, 20, 10) == 14 * 20 * 55 == 15400
    assert ev.ATC_EVALS * ev.node_evaluations(14, 20, 10) == 169400
    assert ev.node_evaluations(14, 20, 40) == 14 * 20 * 820
    assert sum(10 - i for i in range(10)) == 55
    assert [round(ev.cost_factor(b)) for b in (1000, 4000, 16000)] == [91, 364, 1455]
    assert ev.cost_factor(1000) == pytest.approx(90.909, abs=1e-3) and ev.cost_factor(16000) == pytest.approx(1454.545, abs=1e-3)
    assert int(ev.cost_factor(1000)) == 90 and int(ev.cost_factor(16000)) == 1454     # abgerundet 90 und 1 454


def test_groesse_des_regelraums():
    assert ev.count_trees(0) == 7 and ev.count_trees(1) == 301 and ev.count_trees(2) == 543613
    assert ev.count_trees(1, unary=True) == 315
    assert len(str(ev.count_trees(6))) == 104 and len(str(ev.count_trees(6, unary=True))) == 105


def test_zahlen_in_texten():
    assert ev.de(1234.5, 1) == "1 234,5" and ev.de(0.125, 2) == "0,12" and ev.ganz(16000) == "16 000" and ev.ganz(11) == "11"
    assert ev.de(-7.58, 2) == "-7,58"


def test_bewertung_auf_einer_zelle(inst_a):
    p, w, d = inst_a
    res = ev.evaluate_on_cell(A.rule_edd, (p, w, d, np.array([48.0])))
    assert res["costs"].tolist() == [54.0] and res["seq"].tolist() == [[1, 2, 0, 3]] and res["regret"] == pytest.approx(1 / 8)


def test_nachbarschaft_zaehlt_alle_mutanten_und_trennt_die_arten():
    train = S.training_set("M", 10, 0)
    k, f0 = A.learn_atc_k(*train)
    test = M.test_cell("klein", "M", 10)[:3]
    nb = ev.neighbourhood(T.atc_tree(k), train, test, 400, S.stream(6, 1, 10, 0, 0), T.OPS_EXP, 6)
    tot = nb["total"]
    assert nb["base_train"] == f0 and len(nb["ratios"]) == 400
    assert tot["n"] == 400 == tot["better"] + tot["same"] + tot["worse"]
    assert set(nb["kinds"]) <= set(T.MUTATION_KINDS) and "Teilbaum" in nb["kinds"]
    for key in ("n", "better", "same", "worse", "test_better"):
        assert sum(c[key] for c in nb["kinds"].values()) == tot[key]
    assert tot["test_better"] <= tot["better"] < tot["worse"]
    assert sum(r < 1 for r in nb["ratios"]) == tot["better"] and sum(r == 1 for r in nb["ratios"]) == tot["same"]
    # Anteil der Teilbaum-Mutationen nahe 0,6 (Binomial, n = 400: 0,6 +- 4 Standardabweichungen von 0,0245)
    assert 0.50 <= nb["kinds"]["Teilbaum"]["n"] / 400 <= 0.70
    # derselbe Strom, dieselbe Zählung
    nb2 = ev.neighbourhood(T.atc_tree(k), train, test, 400, S.stream(6, 1, 10, 0, 0), T.OPS_EXP, 6)
    assert nb2["total"] == tot


def test_nachbarschaft_ohne_mutanten_und_zufallsband():
    train = S.training_set("M", 10, 0)
    k, f0 = A.learn_atc_k(*train)
    nb = ev.neighbourhood(T.atc_tree(k), train, None, 0, S.stream(1), T.OPS_EXP)
    assert nb["total"] == {"n": 0, "better": 0, "same": 0, "worse": 0, "test_better": 0}
    assert ev.random_band(train, f0, 0, S.stream(1), T.OPS_EXP) == 0
    # ein unendlich weites Band enthält jeden Zufallsbaum, ein Band der Breite 0 (Faktor 0) keinen
    assert ev.random_band(train, f0, 50, S.stream(1), T.OPS_EXP, factor=1e12) == 50
    assert ev.random_band(train, f0, 50, S.stream(1), T.OPS_EXP, factor=0.0) == 0
