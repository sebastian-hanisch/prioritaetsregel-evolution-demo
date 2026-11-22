"""Orakel: Baum-Auswerter (numpy, mit vorgerechneten festen Teilbäumen) gegen einen rekursiven Skalar-Interpreter in reinem Python (`math`).

Dazu: ATC als Baum (14 Knoten, Tiefe 5) und in der Form der Regel (16 Knoten, Tiefe 7) liefern dieselbe Folge wie `rule_atc`; geschützte
Division; Überlauf von exp liefert gültige Folgen; die beiden Auswertungswege der Demo (mit und ohne Vorrechnen) stimmen überein."""

import random

import numpy as np
import pytest

import prg_algorithm as A
import prg_scenario as S
import prg_tree as T
from helpers_skalar import atc, baum_regel, einplanen, instanz, motiv
from prg_rng import SplitMix64


def _arr(p, w, d):
    return [np.array([x], dtype=float) for x in (p, w, d)]


def test_handbeispiel_baeume():
    assert T.size(T.atc_tree(1.0)) == 14 and T.depth(T.atc_tree(1.0)) == 5
    assert T.size(T.atc_tree_exact(1.0)) == 16 and T.depth(T.atc_tree_exact(1.0)) == 7
    assert T.size(T.MOTIF_TREE) == 5 and T.depth(T.MOTIF_TREE) == 2
    p, w, d = S.HAND_A
    assert A.dispatch(*_arr(p, w, d), T.tree_rule(T.MOTIF_TREE))[1][0].tolist() == einplanen(p, w, d, motiv) == [2, 1, 0, 3]
    assert A.dispatch(*_arr(p, w, d), T.tree_rule(T.atc_tree(1.0)))[1][0].tolist() == [2, 1, 0, 3]


def test_zufallsbaeume_ohne_exp_gleich_skalar_interpreter():
    """60 Zufallsbäume (Rampe, Operatorsatz ohne exp) auf je 4 Instanzen (n = 8): gleiche Reihenfolge wie der Skalar-Interpreter."""
    rng = SplitMix64(S.seed_for(S.PURPOSE_ORACLE, 1))
    r = random.Random(1)
    for i in range(60):
        tree = T.ramp(rng, i, T.OPS_BASE)
        for _ in range(4):
            p, w, d = instanz(r.choice("EMWS"), 8, r)
            assert A.dispatch(*_arr(p, w, d), T.tree_rule(tree))[1][0].tolist() == einplanen(p, w, d, baum_regel(tree)), T.tree_text(tree)


def test_zufallsbaeume_mit_exp_gleich_skalar_interpreter():
    """60 Zufallsbäume mit exp und neg auf je 4 Instanzen. `np.exp` und `math.exp` dürfen in der letzten Stelle abweichen: verlangt sind
    gleiche Folgen in mindestens 228 von 240 Paaren (gemessen: 240 von 240)."""
    rng = SplitMix64(S.seed_for(S.PURPOSE_ORACLE, 2))
    r = random.Random(2)
    gleich = 0
    mit_exp = 0
    for i in range(60):
        tree = T.ramp(rng, i, T.OPS_EXP)
        mit_exp += T.has_exp(tree)
        for _ in range(4):
            p, w, d = instanz(r.choice("EMWS"), 8, r)
            gleich += A.dispatch(*_arr(p, w, d), T.tree_rule(tree))[1][0].tolist() == einplanen(p, w, d, baum_regel(tree))
    assert mit_exp >= 10
    assert gleich >= 228


def test_mit_und_ohne_vorrechnen_gleiche_werte():
    """`TreeRule.bind` (feste Teilbäume einmal gerechnet) gegen den einfachen Interpreter `evaluate_tree` in jedem Schritt."""
    rng = SplitMix64(S.seed_for(S.PURPOSE_ORACLE, 3))
    p, w, d = S.training_set("M", 10, 0)
    for i in range(80):
        tree = T.ramp(rng, i, T.OPS_EXP if i % 2 else T.OPS_BASE)
        rule = T.tree_rule(tree)
        c1, s1 = A.dispatch(p, w, d, rule)
        c2, s2 = A.dispatch(p, w, d, lambda p, w, d, s, t, pb, tree=tree: T.evaluate_tree(tree, p, w, d, s, t, pb))
        assert np.array_equal(s1, s2) and np.array_equal(c1, c2), T.tree_text(tree)


@pytest.mark.parametrize("n", [10, 30])
def test_atc_baeume_liefern_die_folge_der_regel(n):
    """Beide Baumformen gegen `rule_atc` (numpy) und gegen die skalare Formel, über das k-Gitter: gleiche Folgen."""
    r = random.Random(7 + n)
    gleich_regel = gleich_skalar = total = 0
    for i in range(44):
        p, w, d = instanz("EMWS"[i % 4], n, r)
        k = A.K_GRID[i % 11]
        arr = _arr(p, w, d)
        f0 = A.dispatch(*arr, A.rule_atc(k))[1][0].tolist()
        f1 = A.dispatch(*arr, T.tree_rule(T.atc_tree(k)))[1][0].tolist()
        f2 = A.dispatch(*arr, T.tree_rule(T.atc_tree_exact(k)))[1][0].tolist()
        total += 1
        gleich_regel += f0 == f1 == f2
        gleich_skalar += f1 == einplanen(p, w, d, atc(k))
    assert gleich_regel >= total - 1 and gleich_skalar >= total - 1       # gemessen: alle gleich


def test_geschuetzte_division():
    assert T.protected_div(np.array([6.0, 6.0, 6.0, 6.0]), np.array([3.0, 0.0, 1e-7, -2e-6])).tolist() == [2.0, 1.0, 1.0, -3000000.0]
    assert float(T.protected_div(5.0, 1e-6)) == 1.0                     # die Grenze selbst zählt als null (|b| > 1e-6 verlangt)
    tree = ("/", "w", ("-", "p", "p"))                                  # w / 0 = 1 für jeden Auftrag: Indexreihenfolge
    p, w, d = S.hand_instance(S.HAND_A)
    assert A.dispatch(p, w, d, T.tree_rule(tree))[1][0].tolist() == [0, 1, 2, 3]


def test_ueberlauf_von_exp_liefert_gueltige_folge():
    tree = ("exp", ("*", "d", ("*", "p", "p")))                         # exp(d * p^2) läuft über: inf zählt als 1e300
    p, w, d = S.training_set("W", 10, 0)
    cost, seq = A.dispatch(p, w, d, T.tree_rule(tree))
    assert all(sorted(s) == list(range(10)) for s in seq.tolist()) and np.isfinite(cost).all()
    nan_tree = ("-", ("exp", ("*", "d", "d")), ("exp", ("*", "d", "d")))   # inf - inf = nan für alle: Indexreihenfolge
    assert A.dispatch(p, w, d, T.tree_rule(nan_tree))[1][0].tolist() == list(range(10))


def test_kreuzung_und_mutation_halten_die_tiefengrenze():
    rng = SplitMix64(S.seed_for(S.PURPOSE_ORACLE, 4))
    for dmax in (3, 6, 9):
        pool = [T.random_tree(rng, min(dmax, 2 + i % 3), "voll" if i % 2 else "wachsen", T.OPS_EXP) for i in range(30)]
        for i in range(300):
            a, b = pool[rng.below(30)], pool[rng.below(30)]
            for child in (T.crossover(rng, a, b, dmax), T.subtree_mutation(rng, a, dmax, T.OPS_EXP), T.mutate(rng, a, dmax, T.OPS_EXP)[0]):
                assert T.depth(child) <= dmax
                T.tree_from_json(T.tree_to_json(child))                 # bleibt ein gültiger Baum
            pool[rng.below(30)] = child
