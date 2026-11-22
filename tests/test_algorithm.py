"""Kern gegen die Handrechnung des Plans (Instanz A, B, C): Kosten, Einplanen, die fünf Regeln, ATC Schritt für Schritt, k einstellen."""

import math

import numpy as np
import pytest

import prg_algorithm as A
import prg_exact as X
import prg_scenario as S
import prg_tree as T

FOLGEN_A = {"SPT": [3, 0, 1, 2], "EDD": [1, 2, 0, 3], "WSPT": [3, 2, 1, 0], "MDD": [0, 1, 2, 3]}
KOSTEN_A = {"SPT": 76, "EDD": 54, "WSPT": 55, "MDD": 69}


def test_kosten_einer_folge_von_hand(inst_a):
    p, w, d = inst_a
    # Folge (2, 1, 0, 3): C = 5, 9, 13, 14; Kosten 4*5 + 2*9 + 1*10 + 0 = 48
    assert A.cost_of_sequence(p, w, d, np.array([[2, 1, 0, 3]]))[0] == 4 * 5 + 2 * 9 + 1 * 10 + 0
    # SPT-Folge (3, 0, 1, 2): C = 1, 5, 9, 14; Verspätungen 0, 2, 9, 14
    assert A.cost_of_sequence(p, w, d, np.array([[3, 0, 1, 2]]))[0] == 0 + 1 * 2 + 2 * 9 + 4 * 14


@pytest.mark.parametrize("name", list(FOLGEN_A))
def test_feste_regeln_auf_instanz_a(inst_a, name):
    cost, seq = A.dispatch(*inst_a, A.FIXED_RULES[name])
    assert seq[0].tolist() == FOLGEN_A[name] and cost[0] == KOSTEN_A[name]


def test_atc_auf_instanz_a_schritt_fuer_schritt(inst_a):
    p, w, d = inst_a
    # Schritt 1: t = 0, pb = 14/4 = 3,5; Schlupf (-1, -4, -5, 13)
    val = A.rule_atc(1.0)(p, w, d, d - 0 - p, np.zeros((1, 1)), np.array([[3.5]]))
    assert val[0].tolist() == pytest.approx([-0.25, -0.5, -0.8, -math.exp(-13 / 3.5)], abs=1e-15)
    assert 0.0243 < math.exp(-13 / 3.5) < 0.0245
    # Schritt 3: t = 9, pb = 2,5: Auftrag 0 mit 0,25 gegen Auftrag 3 mit exp(-1,6) etwa 0,2019
    assert 0.2018 < math.exp(-(14 - 9 - 1) / 2.5) < 0.2020 < 0.25
    cost, seq = A.dispatch(p, w, d, A.rule_atc(1.0))
    assert seq[0].tolist() == [2, 1, 0, 3] and cost[0] == 48


def test_optimum_und_reue_auf_instanz_a():
    assert X.optimum_dp(*S.HAND_A) == 48 and X.optimum_folge(*S.HAND_A) == (48.0, (2, 1, 0, 3))
    reue = {k: v / 48 - 1 for k, v in dict(KOSTEN_A, ATC=48).items()}
    assert reue["ATC"] == 0 and reue["EDD"] == pytest.approx(1 / 8) and reue["WSPT"] == pytest.approx(7 / 48)
    assert reue["MDD"] == pytest.approx(7 / 16) and reue["SPT"] == pytest.approx(7 / 12)


def test_gleichstand_kleinster_index(inst_a):
    p, w, d = inst_a
    # MDD bei t = 0: Werte 4, 4, 5, 14 -> Auftrag 0 vor Auftrag 1
    assert A.dispatch(p, w, d, A.rule_mdd)[1][0, 0] == 0
    # Baum max(p, s)/w: im dritten Schritt (t = 9) 4 gegen 4 -> Auftrag 0
    assert A.dispatch(p, w, d, T.tree_rule(T.MOTIF_TREE))[1][0].tolist() == [2, 1, 0, 3]
    # konstante Priorität: Indexreihenfolge
    assert A.dispatch(p, w, d, lambda p, w, d, s, t, pb: 1.0)[1][0].tolist() == [0, 1, 2, 3]


def test_training_gewinnt_test_nicht_lehrbeispiel(inst_a, inst_b, inst_c):
    """Instanzen B und C (gesucht, nicht gezogen): Trainingssummen 75 (Optimum), 77 (ATC), 75 (Baum); Test C: 17, 23, 25."""
    motif = T.tree_rule(T.MOTIF_TREE)
    atc = A.rule_atc(1.0)
    tab = {}
    for name, inst, hand in (("A", inst_a, S.HAND_A), ("B", inst_b, S.HAND_B), ("C", inst_c, S.HAND_C)):
        tab[name] = (X.optimum_dp(*hand), A.dispatch(*inst, atc)[0][0], A.dispatch(*inst, motif)[0][0])
    assert tab == {"A": (48, 48, 48), "B": (27, 29, 27), "C": (17, 23, 25)}
    assert A.dispatch(*inst_b, motif)[1][0].tolist() == [3, 0, 2, 1] and A.dispatch(*inst_b, atc)[1][0].tolist() == [3, 2, 0, 1]
    assert A.dispatch(*inst_c, atc)[1][0].tolist() == [2, 1, 0, 3] and A.dispatch(*inst_c, motif)[1][0].tolist() == [2, 0, 1, 3]
    train = [tab["A"][i] + tab["B"][i] for i in range(3)]
    assert train == [75, 77, 75]
    assert 77 / 75 - 1 == pytest.approx(2 / 75) and 23 / 17 - 1 == pytest.approx(6 / 17) and 25 / 17 - 1 == pytest.approx(8 / 17)
    assert train[2] < train[1] and tab["C"][2] > tab["C"][1]          # Baum auf dem Training vorn, auf dem Test hinten


def test_nicht_endliche_werte_zaehlen_als_schlechtester_wert(inst_a):
    p, w, d = inst_a

    def regel(p, w, d, s, t, pb):
        v = p.copy()
        v[:, 3] = np.nan            # Auftrag 3 hätte mit p = 1 den kleinsten Wert
        v[:, 0] = -np.inf           # auch -inf zählt als 1e300
        return v
    assert A.dispatch(p, w, d, regel)[1][0].tolist() == [1, 2, 0, 3]


def test_k_einstellen_nimmt_das_beste_k_des_gitters_und_kostet_11_auswertungen():
    assert len(A.K_GRID) == 11 and list(A.K_GRID) == sorted(A.K_GRID)
    p, w, d = S.training_set("M", 10, 0)
    k, f = A.learn_atc_k(p, w, d)
    sums = [A.train_sum(p, w, d, A.rule_atc(kk)) for kk in A.K_GRID]
    assert f == min(sums) and k == A.K_GRID[sums.index(min(sums))]
    # Gleichstand: kleinstes k (auf Instanz A liefern mehrere k dieselbe Summe 48)
    pa, wa, da = S.hand_instance(S.HAND_A)
    ka, fa = A.learn_atc_k(pa, wa, da)
    gleich = [kk for kk in A.K_GRID if A.train_sum(pa, wa, da, A.rule_atc(kk)) == fa]
    assert ka == gleich[0] and fa == 48


def test_einplanen_mehrerer_instanzen_gleich_einzeln():
    p, w, d = S.training_set("S", 10, 1)
    for rule in list(A.FIXED_RULES.values()) + [A.rule_atc(0.5), T.tree_rule(T.atc_tree(2.0))]:
        cost, seq = A.dispatch(p, w, d, rule)
        for i in (0, 7, 19):
            c1, s1 = A.dispatch(p[i:i + 1], w[i:i + 1], d[i:i + 1], rule)
            assert c1[0] == cost[i] and s1[0].tolist() == seq[i].tolist()
        assert np.array_equal(A.cost_of_sequence(p, w, d, seq), cost)
        assert all(sorted(s) == list(range(10)) for s in seq.tolist())
