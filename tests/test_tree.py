"""Bäume: Größe, Tiefe, Text, JSON, Erzeugung, Kreuzung und Mutation an den Handbeispielen des Plans (ein GP-Schritt von Hand)."""

import pytest

import prg_scenario as S
import prg_tree as T
from prg_rng import SplitMix64


class Fest:
    """Zufallsquelle mit vorgegebenen Zügen (für Handrechnungen)."""

    def __init__(self, below=(), random=(), normal=()):
        self._below, self._random, self._normal = list(below), list(random), list(normal)

    def below(self, n):
        v = self._below.pop(0)
        assert 0 <= v < n
        return v

    def random(self):
        return self._random.pop(0)

    def normal(self):
        return self._normal.pop(0)


def test_groesse_tiefe_text():
    assert T.size("p") == 1 and T.depth("p") == 0 and T.size(2.5) == 1
    assert T.size(T.WSPT_TREE) == 3 and T.depth(T.WSPT_TREE) == 1
    assert T.tree_text(T.MOTIF_TREE) == "(max(p, s) / w)"
    assert T.tree_text(T.atc_tree(1.5)) == "((p / w) * exp((max(s, (p - p)) / (1.5 * pb))))"
    assert T.tree_text(("neg", ("min", "d", 0.25))) == "neg(min(d, 0.25))"
    assert T.terminals_of(T.atc_tree(2.0)) == {"p", "w", "s", "pb", "c"}
    assert [n[0] for n in T.operator_nodes(T.MOTIF_TREE)] == ["/", "max"]


def test_exp_mit_schlupf():
    assert T.has_exp_with_slack(T.atc_tree(1.0)) and T.has_exp(T.atc_tree(1.0))
    assert not T.has_exp_with_slack(("*", "s", ("exp", "p"))) and T.has_exp(("*", "s", ("exp", "p")))
    assert not T.has_exp(T.MOTIF_TREE) and not T.has_exp_with_slack("s")
    assert T.has_exp_with_slack(("exp", ("neg", ("/", "s", "pb"))))


def test_json_hin_und_zurueck():
    for tree in (T.atc_tree(0.75), T.atc_tree_exact(2.0), T.MOTIF_TREE, "p", 3.14):
        assert T.tree_from_json(T.tree_to_json(tree)) == tree
    assert T.tree_to_json(T.MOTIF_TREE) == ["/", ["max", "p", "s"], "w"]
    assert T.tree_from_json(["+", "p", 2]) == ("+", "p", 2.0)            # ganze Zahl aus JSON wird Konstante (float)
    for kaputt in (["exp", "p", "w"], ["+", "p"], ["sin", "p"], "x", ["neg", "q"]):
        with pytest.raises((ValueError, KeyError)):
            T.tree_from_json(kaputt)


def test_graph_enthaelt_jeden_knoten():
    dot = T.tree_dot(T.atc_tree(1.0))
    assert dot.startswith("digraph") and dot.count("->") == 13 and dot.count("label=") == 14


def test_pfade_teilbaum_ersetzen():
    assert T.paths(T.WSPT_TREE) == [(), (1,), (2,)]                      # drei Wahlmöglichkeiten der Kreuzungsstelle
    assert T.paths(T.MOTIF_TREE) == [(), (1,), (1, 1), (1, 2), (2,)]
    assert T.subtree(T.MOTIF_TREE, (1, 2)) == "s"
    assert T.replace(T.WSPT_TREE, (1,), ("max", "p", "s")) == T.MOTIF_TREE
    assert T.replace(T.WSPT_TREE, (), "d") == "d"


def test_ein_gp_schritt_von_hand():
    """Kreuzung: Teilbaum p (Pfad (1,), Index 1 der Pfadliste) in WSPT durch den ganzen Baum max(p, s) (Index 0) ersetzt -> max(p, s) / w."""
    kind = T.crossover(Fest(below=[1, 0]), T.WSPT_TREE, ("max", "p", "s"), 6)
    assert kind == T.MOTIF_TREE and T.depth(kind) == 2 <= 6 and T.size(kind) == T.size(T.WSPT_TREE) + 2


def test_kreuzung_gibt_bei_zu_tiefen_kindern_den_ersten_elternbaum_zurueck():
    a = ("+", ("+", "p", "w"), "d")                                      # Tiefe 2
    b = ("*", ("*", "p", "p"), "p")
    # vier Versuche, jedes Mal Blatt p von a (Pfad (1, 1), Index 2) durch ganz b ersetzen: Tiefe 4 > 3
    assert T.crossover(Fest(below=[2, 0] * 4), a, b, 3) == a
    assert T.depth(T.crossover(Fest(below=[2, 0]), a, b, 4)) == 4


def test_zufallsblatt_und_konstante():
    assert T.random_leaf(Fest(below=[0])) == "p" and T.random_leaf(Fest(below=[5])) == "pb"
    # Konstante: round(0,1 + 4,9 * 0,5, 2) = 2,55
    assert T.random_leaf(Fest(below=[6], random=[0.5])) == 2.55
    assert T.random_leaf(Fest(below=[6], random=[0.0])) == 0.1


def test_wachsen_und_voll():
    # "voll" Tiefe 1: Operator Index 3 ("/"), zwei Blätter p, w
    assert T.random_tree(Fest(below=[3, 0, 1]), 1, "voll") == ("/", "p", "w")
    # "wachsen": u = 0,5 < 7/13 -> sofort Blatt; u = 0,6 >= 7/13 -> Operator
    assert T.random_tree(Fest(below=[2], random=[0.5]), 3, "wachsen") == "d"
    assert T.random_tree(Fest(below=[4, 0, 3], random=[0.6]), 1, "wachsen") == ("min", "p", "s")
    # mit exp und neg: Blattanteil 7/15, u = 0,5 >= 7/15 -> Operator; Index 6 = exp (einstellig)
    assert T.random_tree(Fest(below=[6, 3], random=[0.5]), 1, "wachsen", T.OPS_EXP) == ("exp", "s")


def test_rampe_tiefen_und_operatorsatz():
    rng = SplitMix64(S.seed_for(77))
    for i in range(60):
        t = T.ramp(rng, i, T.OPS_BASE)
        soll = 2 + (i // 2) % 3
        assert T.depth(t) <= soll and (i % 2 == 1 or T.depth(t) == soll)   # "voll" trifft die Tiefe genau
        assert not T.has_exp(t)
    assert any(T.has_exp(T.ramp(rng, i, T.OPS_EXP)) for i in range(60))


def test_punktmutation_je_knotenart():
    # Terminal: Pfad Index 1 (p) in p / w wird neues Blatt (d)
    assert T.point_mutation(Fest(below=[1, 2]), T.WSPT_TREE) == (("/", "d", "w"), "Terminal")
    # Operator: Wurzel wird "max" (Index 5 der zweistelligen)
    assert T.point_mutation(Fest(below=[0, 5]), T.WSPT_TREE) == (("max", "p", "w"), "Operator")
    # Konstante 2,0 mal exp(0,3 * 1) = 2,6997... -> 2,7
    assert T.point_mutation(Fest(below=[2], normal=[1.0]), ("*", "p", 2.0)) == (("*", "p", 2.7), "Konstante")
    # Grenzen 0,05 und 10
    assert T.point_mutation(Fest(below=[0], normal=[10.0]), 9.0)[0] == 10.0
    assert T.point_mutation(Fest(below=[0], normal=[-20.0]), 0.1)[0] == 0.05
    # einstellig bleibt einstellig
    assert T.point_mutation(Fest(below=[0, 1]), ("exp", "s"), T.OPS_EXP) == (("neg", "s"), "Operator")
    # ohne einstellige Operatoren im Satz bleibt ein exp-Knoten, wie er ist
    assert T.point_mutation(Fest(below=[0]), ("exp", "s"), T.OPS_BASE) == (("exp", "s"), "Operator")


def test_mutation_der_eins_plus_eins_suche_nennt_die_art():
    # u = 0,7 >= 0,6 -> Punktmutation; u = 0,1 -> Teilbaum-Mutation (Pfad 0, Tiefe 1 + 0, wachsen: u = 0,9 -> Operator "+", Blätter p, w)
    assert T.mutate(Fest(below=[1, 2], random=[0.7]), T.WSPT_TREE, 6)[1] == "Terminal"
    kind, art = T.mutate(Fest(below=[0, 0, 0, 0, 1], random=[0.1, 0.9]), T.WSPT_TREE, 6)
    assert art == "Teilbaum" and kind == ("+", "p", "w")
    assert set(T.MUTATION_KINDS) == {"Konstante", "Operator", "Terminal", "Teilbaum"}
