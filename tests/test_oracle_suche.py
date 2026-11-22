"""Orakel der Suchverfahren: Zählung der Auswertungen, Kontrollpunkte, Monotonie, Startbaum, und die gemeldete Trainingssumme gegen einen
unabhängigen Rechenweg (Skalar-Interpreter in reinem Python auf jeder Trainingsinstanz).

Die Suche selbst ist eine Heuristik und nicht gegen ein Optimum prüfbar; geprüft werden Definitionen und Invarianten."""

import numpy as np
import pytest

import prg_algorithm as A
import prg_scenario as S
import prg_search as R
import prg_tree as T
from helpers_skalar import baum_regel, einplanen, kosten
from prg_evaluation import evaluations_after, node_evaluations

FAM, N = "M", 10


def _skalar_summe(tree, p, w, d):
    total = 0
    for i in range(len(p)):
        pi, wi, di = (list(map(int, x[i])) for x in (p, w, d))
        total += kosten(pi, wi, di, einplanen(pi, wi, di, baum_regel(tree)))
    return total


@pytest.mark.parametrize("budget", [50, 100, 250, 1000])
def test_gp_zaehlt_50_je_generation(budget):
    run = R.run_configured(FAM, N, 0, "gp", [budget])
    assert run["evaluator"].count == budget and set(run["out"]) == {budget}


def test_auswertungszaehlung_von_hand():
    # Anfangspopulation 50, je Generation 50: 1 000 nach 19, 4 000 nach 79, 16 000 nach 319 Generationen
    assert evaluations_after(0) == 50 and evaluations_after(1) == 100
    assert (evaluations_after(19), evaluations_after(79), evaluations_after(319)) == (1000, 4000, 16000)


@pytest.mark.parametrize("method", ["ones", "zufall"])
@pytest.mark.parametrize("budget", [1, 2, 37, 300])
def test_einfache_suche_zaehlt_genau_das_budget(method, budget):
    run = R.run_configured(FAM, N, 1, method, [budget])
    assert run["evaluator"].count == budget and budget in run["out"]


@pytest.mark.parametrize("method", R.METHODS)
def test_kontrollpunkt_gleich_lauf_mit_kleinerem_budget(method):
    lang = R.run_configured(FAM, N, 2, method, [100, 200, 600])
    kurz = R.run_configured(FAM, N, 2, method, [100])
    mittel = R.run_configured(FAM, N, 2, method, [200])
    assert lang["out"][100] == kurz["out"][100] and lang["out"][200] == mittel["out"][200]
    fits = [lang["out"][b][1] for b in (100, 200, 600)]
    assert fits == sorted(fits, reverse=True)                      # Bestwert fällt nie


@pytest.mark.parametrize("method,exp", [("gp", False), ("ones", False), ("zufall", False), ("gp", True)])
def test_gemeldete_trainingssumme_gleich_skalarer_neurechnung(method, exp):
    """Ohne exp exakt; mit exp darf `np.exp` gegen `math.exp` in der letzten Stelle abweichen, deshalb dort nur, wenn der Baum kein exp enthält."""
    run = R.run_configured(FAM, N, 3, method, [300], exp=exp)
    tree, fit = run["out"][300]
    p, w, d = run["train"]
    assert fit == A.train_sum(p, w, d, T.tree_rule(tree))
    if not T.has_exp(tree):
        assert fit == _skalar_summe(tree, p, w, d)


def test_elite_zaehlt_ohne_neuberechnung_und_knotenauswertungen():
    p, w, d = S.training_set(FAM, N, 4)
    ev = R.Evaluator(p, w, d)
    tree = T.MOTIF_TREE
    assert ev(tree) == ev(tree)                                     # zweite Anforderung: Treffer im Zwischenspeicher, zählt trotzdem
    assert ev.count == 2 and len(ev.cache) == 1
    ev.count_known(tree)
    assert ev.count == 3 and len(ev.cache) == 1
    # 5 Knoten, 20 Instanzen, n = 10: 5 * 20 * 55 = 5 500 je Auswertung
    assert ev.node_evals == 3 * 5 * 20 * 55 == 3 * node_evaluations(5, 20, 10)
    run = R.run_configured(FAM, N, 4, "gp", [500])
    assert len(run["evaluator"].cache) <= 500 - 9                   # 9 Generationen, je eine Elite ohne neue Rechnung


@pytest.mark.parametrize("method", ["gp", "ones"])
@pytest.mark.parametrize("lauf", [0, 1, 2])
def test_startbaum_nie_schlechter_als_atc_auf_dem_training(method, lauf):
    run = R.run_configured(FAM, N, lauf, method, [50, 100, 400], seeded=True)
    for b in (50, 100, 400):
        assert run["out"][b][1] <= run["atc_train"]
    p, w, d = run["train"]
    # der ATC-Baum hat auf dem Training genau die Summe der Regel ATC(k)
    assert A.train_sum(p, w, d, T.tree_rule(T.atc_tree(run["k"]))) == run["atc_train"]


def test_zufallssuche_ist_das_minimum_der_rampe():
    """Unabhängig nachgerechnet: dieselben 120 Rampen-Bäume aus einem frischen Strom, bester nach (Summe, Knotenzahl)."""
    run = R.run_configured(FAM, N, 5, "zufall", [120])
    p, w, d = run["train"]
    rng = R.search_stream("zufall", FAM, N, 5)
    trees = [T.ramp(rng, i, T.OPS_BASE) for i in range(120)]
    best = min(trees, key=lambda t: (A.train_sum(p, w, d, T.tree_rule(t)), T.size(t)))
    assert run["out"][120][1] == A.train_sum(p, w, d, T.tree_rule(best)) and T.size(run["out"][120][0]) == T.size(best)


def test_turnier_waehlt_den_besten_der_gezogenen():
    class Fest:
        def __init__(self, zuege):
            self.zuege = list(zuege)

        def below(self, n):
            return self.zuege.pop(0)

    pop = ["p", ("/", "p", "w"), "d", ("max", "p", "s")]
    fit = [5.0, 3.0, 3.0, 9.0]
    assert R.tournament(Fest([0, 3, 0]), pop, fit) == "p"
    assert R.tournament(Fest([3, 1, 0]), pop, fit) == ("/", "p", "w")
    assert R.tournament(Fest([1, 2, 3]), pop, fit) == "d"            # gleiche Summe 3: der kleinere Baum gewinnt


def test_eins_plus_eins_nimmt_bei_gleicher_summe_nur_den_nicht_groesseren_baum():
    assert R.order_key(3.0, "p") < R.order_key(3.0, ("/", "p", "w")) < R.order_key(4.0, "p")
    assert R.order_key(3.0, ("/", "p", "w")) <= R.order_key(3.0, ("+", "d", "t"))


def test_stroeme_der_varianten_sind_verschieden():
    ids = {R.stream_id(m, e, s) for m, e, s in [("gp", 0, 0), ("ones", 0, 0), ("zufall", 0, 0), ("gp", 1, 0), ("ones", 1, 0), ("zufall", 1, 0),
                                                ("gp", 0, 1), ("ones", 0, 1)]}
    assert ids == {0, 1, 2, 10, 11, 12, 13, 14}
    with pytest.raises(ValueError):
        R.stream_id("zufall", False, True)
    a = R.search_stream("gp", "M", 10, 0).next_u64()
    assert a == R.search_stream("gp", "M", 10, 0).next_u64()
    assert len({a, R.search_stream("gp", "M", 10, 1).next_u64(), R.search_stream("gp", "E", 10, 0).next_u64(),
                R.search_stream("gp", "M", 40, 0).next_u64(), R.search_stream("gp", "M", 10, 0, max_depth=3).next_u64()}) == 5


def test_jede_variante_weicht_von_der_nachbarvariante_ab():
    """Zweig-Test (eine Spalte mit lauter gleichen Werten hieße: die Variante läuft nie): Operatorsatz, Startbaum, Tiefengrenze, Verfahren."""
    def summen(**kw):
        return tuple(R.run_configured(FAM, N, lauf, kw.pop("method", "gp"), [300], **kw)["out"][300][1] for lauf in range(3))
    basis = summen()
    assert summen(exp=True) != basis
    assert summen(seeded=True) != basis
    assert summen(max_depth=3) != basis and summen(max_depth=9) != basis
    assert summen(method="ones") != basis and summen(method="zufall") != basis
    tiefen3 = [T.depth(R.run_configured(FAM, N, lauf, "gp", [300], max_depth=3)["out"][300][0]) for lauf in range(3)]
    assert max(tiefen3) <= 3


def test_operatoren_abschaltbar():
    """Ohne min und max entstehen keine min- oder max-Knoten, und das Ergebnis ändert sich; ohne exp und neg kein exp-Knoten."""
    p, w, d = S.training_set(FAM, N, 0)

    def lauf(ops):
        ev = R.Evaluator(p, w, d)
        out = R.gp(S.stream(99, 1), ev, [300], 6, ops)
        return out[300], ev

    (t_voll, f_voll), ev_voll = lauf(T.OPS_BASE)
    (t_ohne, f_ohne), ev_ohne = lauf(("+", "-", "*", "/"))
    (t_exp, f_exp), ev_exp = lauf(T.OPS_EXP)
    ops_in = lambda ev: {n[0] for t in ev.cache for n in T.operator_nodes(t)}  # noqa: E731
    assert not ops_in(ev_ohne) & {"min", "max"} and ops_in(ev_voll) >= {"min", "max"}
    assert not ops_in(ev_voll) & {"exp", "neg"} and ops_in(ev_exp) >= {"exp", "neg"}
    assert len({f_voll, f_ohne, f_exp}) == 3
    assert np.isfinite([f_voll, f_ohne, f_exp]).all()
