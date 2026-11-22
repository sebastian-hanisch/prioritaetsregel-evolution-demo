"""Orakel der Ähnlichkeit der Folgen: die eigene Formel rho = 1 - 6 Summe d^2 / (n (n^2 - 1)) gegen `scipy.stats.spearmanr` (Fremdreferenz)
und gegen die Handwerte des Plans (Instanz A)."""

import random

import numpy as np
import pytest

import prg_algorithm as A
import prg_evaluation as ev
import prg_scenario as S
import prg_tree as T


def _pos(folge):
    pos = [0] * len(folge)
    for platz, j in enumerate(folge, start=1):
        pos[j] = platz
    return pos


def test_handwerte_instanz_a():
    atc = _pos([2, 1, 0, 3])
    assert atc == [3, 2, 1, 4]
    assert _pos([1, 2, 0, 3]) == [3, 1, 2, 4] and _pos([3, 0, 1, 2]) == [2, 3, 4, 1]
    assert ev.spearman_rho(_pos([1, 2, 0, 3]), atc) == pytest.approx(1 - 6 * 2 / (4 * 15)) == pytest.approx(0.8)      # EDD: Summe d^2 = 2
    assert ev.spearman_rho(_pos([3, 0, 1, 2]), atc) == pytest.approx(1 - 6 * 20 / (4 * 15)) == pytest.approx(-1.0)   # SPT: Umkehrung
    assert ev.spearman_rho(atc, atc) == 1.0
    assert ev.spearman_rho([1], [1]) == 1.0                                                                          # n = 1: definiert als 1


def test_positionen_und_mittel_ueber_instanzen(inst_a):
    seq = np.array([[2, 1, 0, 3], [3, 0, 1, 2]])
    assert ev.positions(seq).tolist() == [[3, 2, 1, 4], [2, 3, 4, 1]]
    assert ev.rank_similarity(seq, np.array([[2, 1, 0, 3], [2, 1, 0, 3]])) == pytest.approx((1.0 + -1.0) / 2)
    motif = A.dispatch(*inst_a, T.tree_rule(T.MOTIF_TREE))[1]
    assert ev.rank_similarity(motif, A.dispatch(*inst_a, A.rule_atc(1.0))[1]) == 1.0


def test_gegen_scipy():
    stats = pytest.importorskip("scipy.stats")
    r = random.Random(8)
    for n in (2, 4, 10, 40):
        for _ in range(8):
            a, b = list(range(n)), list(range(n))
            r.shuffle(a)
            r.shuffle(b)
            assert ev.spearman_rho(_pos(a), _pos(b)) == pytest.approx(float(stats.spearmanr(_pos(a), _pos(b)).statistic), abs=1e-12)


def test_chargenfassung_gleich_einzelrechnung_gegen_scipy():
    stats = pytest.importorskip("scipy.stats")
    p, w, d = S.training_set("M", 10, 0)
    s1 = A.dispatch(p, w, d, A.rule_edd)[1]
    s2 = A.dispatch(p, w, d, A.rule_atc(1.0))[1]
    einzeln = [float(stats.spearmanr(_pos(a), _pos(b)).statistic) for a, b in zip(s1.tolist(), s2.tolist())]
    assert ev.rank_similarity(s1, s2) == pytest.approx(sum(einzeln) / len(einzeln), abs=1e-12)
