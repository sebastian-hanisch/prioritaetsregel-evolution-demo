"""Orakel: Teilmengen-DP (numpy, schichtweise) gegen die Aufzählung aller Reihenfolgen in reinem Python (`itertools.permutations`).

Anderer Rechenweg: die Aufzählung kennt weder Teilmengen noch numpy. Dazu Randfälle und die Rückverfolgung der optimalen Folge."""

import random

import numpy as np
import pytest

import prg_algorithm as A
import prg_exact as X
from helpers_skalar import instanz, kosten, optimum_aufzaehlung


@pytest.mark.parametrize("fam", ["E", "M", "W", "S"])
def test_dp_gleich_aufzaehlung(fam):
    r = random.Random(2026 + ord(fam))
    for _ in range(15):
        n = r.choice([5, 6, 7])
        p, w, d = instanz(fam, n, r)
        assert X.optimum_dp(p, w, d) == optimum_aufzaehlung(p, w, d)


def test_eigene_aufzaehlung_gleich_dp_und_gleich_der_des_tests():
    r = random.Random(11)
    for _ in range(12):
        p, w, d = instanz(r.choice("EMWS"), 6, r)
        wert, folge = X.enumerate_optimum(p, w, d)
        assert wert == optimum_aufzaehlung(p, w, d) == X.optimum_dp(p, w, d)
        assert kosten(p, w, d, folge) == wert


def test_rueckverfolgung_liefert_eine_optimale_folge():
    r = random.Random(5)
    for _ in range(20):
        p, w, d = instanz(r.choice("EMWS"), r.choice([6, 9, 11]), r)
        wert, folge = X.optimum_folge(p, w, d)
        assert sorted(folge) == list(range(len(p))) and kosten(p, w, d, folge) == wert == X.optimum_dp(p, w, d)


def test_randfaelle():
    assert X.optimum_dp([5], [3], [2]) == 3 * 3                    # n = 1: ein Auftrag, 3 Einheiten zu spät
    assert X.optimum_dp([5], [3], [5]) == 0
    assert X.optimum_dp([2, 3], [1, 1], [2, 5]) == 0                # n = 2: EDD ohne Verspätung
    assert X.optimum_dp([2, 3], [1, 4], [0, 0]) == 4 * 3 + 1 * 5    # d = 0: WSPT (Auftrag 1 zuerst): 12 + 5
    assert X.optimum_dp([4, 4, 4], [2, 2, 2], [0, 0, 0]) == 2 * (4 + 8 + 12)   # gleiche Aufträge
    p = [3, 7, 2, 9]
    assert X.optimum_dp(p, [1, 2, 3, 4], [sum(p)] * 4) == 0         # d >= P: nie verspätet
    with pytest.raises(ValueError):
        X.enumerate_optimum(list(range(1, 10)), [1] * 9, [0] * 9)   # Aufzählung nur bis n = 8
    with pytest.raises(ValueError):
        X.optimum_dp([1] * 21, [1] * 21, [0] * 21)                  # DP nur bis n = 20


def test_keine_regel_unter_dem_optimum():
    r = random.Random(3)
    verletzt = 0
    for _ in range(40):
        p, w, d = instanz(r.choice("EMWS"), 8, r)
        opt = X.optimum_dp(p, w, d)
        arr = [np.array([x], dtype=float) for x in (p, w, d)]
        for rule in list(A.FIXED_RULES.values()) + [A.rule_atc(1.0), A.rule_atc(0.3)]:
            verletzt += A.dispatch(*arr, rule)[0][0] < opt
    assert verletzt == 0
