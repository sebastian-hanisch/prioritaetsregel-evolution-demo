"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): n = 1, n = 2, Gleichstand, inklusive Grenzen,
kleinste und größte Reglerwerte der App (als Worst-Case-Lauf mit Timeout statt Zeit-Assertion)."""

import numpy as np
import pytest

import prg_algorithm as A
import prg_constants as C
import prg_evaluation as ev
import prg_exact as X
import prg_measure as M
import prg_search as R
import prg_tree as T


def _one(p, w, d):
    return [np.array([x], dtype=float) for x in (p, w, d)]


def test_exactly_two_elements():
    """n = 2: der kleinste Fall, in dem es etwas zu vergleichen gibt."""
    inst = _one([5, 2], [1, 3], [4, 1])
    # WSPT: 2/3 < 5 -> Auftrag 1 zuerst (fertig 2, Frist 1: 3 * 1), dann 0 (fertig 7, Frist 4: 1 * 3)
    cost, seq = A.dispatch(*inst, A.rule_wspt)
    assert seq.tolist() == [[1, 0]] and cost[0] == 3 * 1 + 1 * 3
    assert X.optimum_dp([5, 2], [1, 3], [4, 1]) == 6 and X.enumerate_optimum([5, 2], [1, 3], [4, 1]) == (6.0, (1, 0))
    assert ev.rank_similarity(np.array([[0, 1]]), np.array([[1, 0]])) == -1.0


def test_single_element():
    """n = 1: kein Vergleich möglich, alles bleibt definiert (keine Division durch null in rho, p-Mittel = p)."""
    inst = _one([7], [2], [3])
    for rule in list(A.FIXED_RULES.values()) + [A.rule_atc(0.1), T.tree_rule(T.atc_tree(1.0)), T.tree_rule("pb")]:
        cost, seq = A.dispatch(*inst, rule)
        assert seq.tolist() == [[0]] and cost[0] == 2 * 4
    assert X.optimum_folge([7], [2], [3]) == (8.0, (0,))
    assert ev.rank_similarity(np.array([[0]]), np.array([[0]])) == 1.0
    assert ev.node_evaluations(14, 20, 1) == 14 * 20 * 1


def test_ties_follow_the_documented_rule():
    """Gleichstände: kleinster Index, nicht die Reihenfolge der Bewertung; bei gleicher Trainingssumme der kleinere Baum."""
    inst = _one([3, 3, 3], [2, 2, 2], [5, 5, 5])
    for rule in list(A.FIXED_RULES.values()) + [A.rule_atc(1.0)]:
        assert A.dispatch(*inst, rule)[1].tolist() == [[0, 1, 2]]
    assert A.learn_atc_k(*inst)[0] == A.K_GRID[0]                    # alle k gleich gut: kleinstes k
    assert min([("d", 5.0), (("/", "p", "w"), 5.0), ("p", 5.0)], key=lambda x: R.order_key(x[1], x[0]))[0] == "d"   # erster der kleinsten


def test_bounds_are_inclusive():
    """Grenzen der Regler gelten inklusive: kleinstes und größtes Budget, Tiefengrenze 3 und 9, Zufalls-Seed 0 und 999."""
    assert (C.BUDGET_MIN, C.BUDGET_MAX, C.DEPTH_MIN, C.DEPTH_MAX, C.SEED_MIN, C.SEED_MAX) == (500, 4000, 3, 9, 0, 999)
    klein = M.live_run("W", 999, "gp", C.BUDGET_MIN, max_depth=C.DEPTH_MIN)
    assert len(klein["points"]) == C.BUDGET_MIN // 50 and klein["evaluations"] == C.BUDGET_MIN
    assert max(pt["depth"] for pt in klein["points"]) <= 3
    assert 0 <= klein["opt_zero"] < 0.10                              # Familie W (tau = 0,3): Optimum 0 in unter 10 % der Testinstanzen
    with pytest.raises(ValueError):
        R.run_search("unbekannt", None, None, [50])


def test_worst_case_am_regler_maximum():
    """Größtes Budget, Tiefengrenze 9, Operatorsatz mit exp, dazu drei Verfahren mit je 2 000 und 2 000 Mutanten: läuft durch (kein Zeitvergleich)."""
    run = M.live_run("M", 0, "gp", C.BUDGET_MAX, exp=True, max_depth=C.DEPTH_MAX)
    assert run["evaluations"] == C.BUDGET_MAX and len(run["points"]) == 80
    fits = [pt["train"] for pt in run["points"]]
    assert fits == sorted(fits, reverse=True) and max(pt["depth"] for pt in run["points"]) <= 9
    for method in R.METHODS:
        assert M.live_run("M", 0, method, C.COMPARE_BUDGET_MAX)["evaluations"] == C.COMPARE_BUDGET_MAX
    ls = M.landscape_run("M", 0, C.MUTANTS_MAX, C.MUTANTS_MAX, with_ratios=True)
    assert ls["total"]["n"] == C.MUTANTS_MAX == len(ls["ratios"]) and 0 <= ls["random_band"] <= C.MUTANTS_MAX
