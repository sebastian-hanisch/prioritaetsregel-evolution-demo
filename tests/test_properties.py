"""Eigenschaftstests (metamorph): Sätze und Invarianzen, die unabhängig vom Code gelten müssen.

Smith (bei d = 0 ist WSPT optimal), SPT bei w = 1 und d = 0, EDD minimiert die größte Verspätung, OPT = 0 genau dann, wenn EDD 0 kostet,
gemeinsame Skalierung von Dauer und Frist, Skalierung der Gewichte, Regeln ohne w ignorieren w."""

import itertools
import random

import numpy as np

import prg_algorithm as A
import prg_exact as X
import prg_tree as T
from helpers_skalar import einplanen, instanz, motiv, wspt

REGELN = [("SPT", A.rule_spt), ("EDD", A.rule_edd), ("WSPT", A.rule_wspt), ("MDD", A.rule_mdd), ("ATC1", A.rule_atc(1.0)), ("ATC2", A.rule_atc(2.0)),
          ("Motiv", T.tree_rule(T.MOTIF_TREE)), ("ATC-Baum", T.tree_rule(T.atc_tree(0.5)))]


def _arr(p, w, d):
    return [np.array([x], dtype=float) for x in (p, w, d)]


def test_smith_bei_d_gleich_null_ist_wspt_optimal():
    r = random.Random(1)
    for _ in range(30):
        p = [r.randint(1, 20) for _ in range(7)]
        w = [r.randint(1, 5) for _ in range(7)]
        assert A.dispatch(*_arr(p, w, [0] * 7), A.rule_wspt)[0][0] == X.optimum_dp(p, w, [0] * 7)


def test_spt_optimal_bei_w_gleich_1_und_d_gleich_null():
    r = random.Random(2)
    for _ in range(30):
        p = [r.randint(1, 20) for _ in range(7)]
        assert A.dispatch(*_arr(p, [1] * 7, [0] * 7), A.rule_spt)[0][0] == X.optimum_dp(p, [1] * 7, [0] * 7)


def test_edd_minimiert_die_groesste_verspaetung():
    """Jackson: gegen die Aufzählung aller Reihenfolgen (n = 6), Zielgröße max T."""
    r = random.Random(3)
    for _ in range(20):
        p, w, d = instanz(r.choice("EMWS"), 6, r)
        seq = A.dispatch(*_arr(p, w, d), A.rule_edd)[1][0].tolist()
        t = 0
        tmax_edd = 0
        for j in seq:
            t += p[j]
            tmax_edd = max(tmax_edd, t - d[j], 0)
        best = None
        for folge in itertools.permutations(range(6)):
            t = 0
            tm = 0
            for j in folge:
                t += p[j]
                tm = max(tm, t - d[j])
            best = tm if best is None else min(best, tm)
        assert tmax_edd == max(best, 0)


def test_optimum_null_genau_dann_wenn_edd_null_kostet():
    r = random.Random(4)
    gleich = nullen = 0
    for _ in range(120):
        p, w, d = instanz(r.choice("EMWS"), 6, r)
        if r.random() < 0.3:
            d = [x + sum(p) // 2 for x in d]                       # lockerere Fristen, damit OPT = 0 vorkommt
        edd0 = A.dispatch(*_arr(p, w, d), A.rule_edd)[0][0] == 0
        opt0 = X.optimum_dp(p, w, d) == 0
        gleich += edd0 == opt0
        nullen += opt0
    assert gleich == 120 and nullen >= 5


def test_gemeinsame_skalierung_von_dauer_und_frist():
    """Faktor 4 (Zweierpotenz: in Gleitkomma exakt): keine Regel ändert ihre Folge, die Kosten vervierfachen sich. 40 Instanzen, 8 Regeln."""
    r = random.Random(5)
    for _ in range(40):
        p, w, d = instanz(r.choice("EMWS"), 9, r)
        p4, d4 = [4 * x for x in p], [4 * x for x in d]
        for name, rule in REGELN:
            c1, s1 = A.dispatch(*_arr(p, w, d), rule)
            c4, s4 = A.dispatch(*_arr(p4, w, d4), rule)
            assert s1.tolist() == s4.tolist() and c4[0] == 4 * c1[0], name


def test_skalierung_der_gewichte_aendert_wspt_atc_und_das_motiv_nicht():
    """Alle Gewichte mal 4 (exakt in Gleitkomma) für die numpy-Regeln; mal 5 für die Bruchfassungen von WSPT und Motiv. 40 Instanzen."""
    r = random.Random(6)
    for _ in range(40):
        p, w, d = instanz(r.choice("EMWS"), 9, r)
        w4, w5 = [4 * x for x in w], [5 * x for x in w]
        for name, rule in REGELN:
            if name in ("WSPT", "ATC1", "ATC2", "Motiv", "ATC-Baum"):
                assert A.dispatch(*_arr(p, w, d), rule)[1].tolist() == A.dispatch(*_arr(p, w4, d), rule)[1].tolist(), name
        assert einplanen(p, w, d, wspt) == einplanen(p, w5, d, wspt) and einplanen(p, w, d, motiv) == einplanen(p, w5, d, motiv)


def test_spt_edd_mdd_ignorieren_die_gewichte():
    r = random.Random(7)
    for _ in range(20):
        p, w, d = instanz(r.choice("EMWS"), 9, r)
        w2 = [r.randint(1, 10) for _ in w]
        for rule in (A.rule_spt, A.rule_edd, A.rule_mdd):
            assert A.dispatch(*_arr(p, w, d), rule)[1].tolist() == A.dispatch(*_arr(p, w2, d), rule)[1].tolist()


def test_kosten_haengen_nicht_von_der_nummerierung_ab_wenn_es_keine_gleichstaende_gibt():
    """Umnummerieren der Aufträge ändert die Kosten von WSPT nicht, wenn alle p/w verschieden sind (sonst entscheidet der Index)."""
    r = random.Random(8)
    geprueft = 0
    for _ in range(40):
        p, w, d = instanz(r.choice("EMWS"), 8, r)
        if len({a / b for a, b in zip(p, w)}) < 8:
            continue
        perm = list(range(8))
        r.shuffle(perm)
        p2, w2, d2 = ([x[i] for i in perm] for x in (p, w, d))
        assert A.dispatch(*_arr(p, w, d), A.rule_wspt)[0][0] == A.dispatch(*_arr(p2, w2, d2), A.rule_wspt)[0][0]
        geprueft += 1
    assert geprueft >= 20
