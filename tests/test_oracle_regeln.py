"""Orakel: das chargenweise Einplanen (numpy) gegen eine skalare Neuimplementierung in reinem Python mit Brüchen.

Geprüft werden SPT, EDD, WSPT, MDD und ATC(k) bei n = 10 und n = 30 (je 60 Instanzen): gleiche Reihenfolge, gleiche Kosten, Gleichstand
kleinster Index. Die skalare Fassung rechnet p/w als Bruch und die mittlere Restdauer als Bruch; nur ATC nutzt `math.exp`."""

import random

import numpy as np
import pytest

import prg_algorithm as A
from helpers_skalar import atc, edd, einplanen, instanz, kosten, mdd, spt, wspt

PAARE = [("SPT", A.rule_spt, spt), ("EDD", A.rule_edd, edd), ("WSPT", A.rule_wspt, wspt), ("MDD", A.rule_mdd, mdd)]


@pytest.mark.parametrize("n", [10, 30])
def test_feste_regeln_gleich_skalar(n):
    r = random.Random(100 + n)
    for i in range(60):
        p, w, d = instanz("EMWS"[i % 4], n, r)
        arr = [np.array([x], dtype=float) for x in (p, w, d)]
        for name, vek, ska in PAARE:
            cost, seq = A.dispatch(*arr, vek)
            folge = einplanen(p, w, d, ska)
            assert seq[0].tolist() == folge, (name, i)
            assert cost[0] == kosten(p, w, d, folge)


@pytest.mark.parametrize("n", [10, 30])
def test_atc_gleich_skalar(n):
    """ATC über das k-Gitter. `np.exp` und `math.exp` dürfen sich in der letzten Stelle unterscheiden: verlangt werden gleiche Folgen in
    mindestens 59 von 60 Instanzen (gemessen: 60 von 60) und nie Kosten unter denen der skalaren Folge bei gleicher Folge."""
    r = random.Random(200 + n)
    gleich = 0
    for i in range(60):
        p, w, d = instanz("EMWS"[i % 4], n, r)
        k = A.K_GRID[i % len(A.K_GRID)]
        arr = [np.array([x], dtype=float) for x in (p, w, d)]
        cost, seq = A.dispatch(*arr, A.rule_atc(k))
        folge = einplanen(p, w, d, atc(k))
        if seq[0].tolist() == folge:
            gleich += 1
            assert cost[0] == kosten(p, w, d, folge)
    assert gleich >= 59


def test_gleichstand_kleinster_index_bei_gleichen_auftraegen():
    p, w, d = [4, 4, 4, 4], [2, 2, 2, 2], [6, 6, 6, 6]
    arr = [np.array([x], dtype=float) for x in (p, w, d)]
    for _, vek, ska in PAARE:
        assert A.dispatch(*arr, vek)[1][0].tolist() == einplanen(p, w, d, ska) == [0, 1, 2, 3]
    assert A.dispatch(*arr, A.rule_atc(1.0))[1][0].tolist() == [0, 1, 2, 3]


def test_randfaelle_n_gleich_1_und_2():
    one = [np.array([[7.0]]), np.array([[2.0]]), np.array([[3.0]])]
    cost, seq = A.dispatch(*one, A.rule_atc(1.0))
    assert seq.tolist() == [[0]] and cost[0] == 2 * 4
    two = [np.array([[5.0, 2.0]]), np.array([[1.0, 1.0]]), np.array([[9.0, 1.0]])]
    assert A.dispatch(*two, A.rule_spt)[1].tolist() == [[1, 0]] and A.dispatch(*two, A.rule_edd)[1].tolist() == [[1, 0]]
    assert A.dispatch(*two, A.rule_spt)[0][0] == 1 * 1 + 0        # Auftrag 1 fertig bei 2 (Frist 1), Auftrag 0 bei 7 (Frist 9)
