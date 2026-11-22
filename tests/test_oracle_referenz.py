"""Orakel der Referenzen: die beste bekannte Folge (für große n) liegt nie unter dem exakten Optimum und trifft es bei kleinen n fast immer;
die eingefrorenen Referenzen der kleinen Zellen sind das DP-Optimum, die der großen liegen nie über der besten Regel."""

import json
from pathlib import Path

import numpy as np

import prg_algorithm as A
import prg_exact as X
import prg_measure as M
import prg_scenario as S
from helpers_skalar import kosten

DATA = Path(__file__).resolve().parent.parent / "data"


def test_referenz_nie_unter_dem_optimum_und_trifft_bei_n_12():
    treffer = total = 0
    for fam in S.FAMILIES:
        p, w, d = S.generate_instances(fam, 12, 6, S.seed_for(S.PURPOSE_ORACLE, S.FAMILY_ID[fam], 12, 7))
        for i in range(6):
            opt = X.optimum_dp(p[i], w[i], d[i])
            ref, folge = X.reference_ils(p[i], w[i], d[i], S.stream(S.PURPOSE_REFERENCE, 0, 12, i))
            assert ref >= opt
            assert sorted(folge.tolist()) == list(range(12))
            assert kosten(p[i].tolist(), w[i].tolist(), d[i].tolist(), folge.tolist()) == ref     # Kosten der Folge unabhängig nachgerechnet
            treffer += ref == opt
            total += 1
    assert treffer >= total - 1                                     # gemessen bei der Eichung: 100 von 100 bei n = 12


def test_abstieg_verschlechtert_nie_und_endet_im_lokalen_optimum():
    p, w, d = S.generate_instances("M", 9, 5, S.seed_for(S.PURPOSE_ORACLE, 1, 9, 3))
    for i in range(5):
        start = np.arange(9)
        c0 = kosten(p[i].tolist(), w[i].tolist(), d[i].tolist(), start.tolist())
        seq, c = X.local_descent(p[i], w[i], d[i], start)
        assert c <= c0 and kosten(p[i].tolist(), w[i].tolist(), d[i].tolist(), seq.tolist()) == c
        # kein Tausch zweier Positionen verbessert noch (von Hand nachgezählt)
        for a in range(9):
            for b in range(a + 1, 9):
                s2 = seq.tolist()
                s2[a], s2[b] = s2[b], s2[a]
                assert kosten(p[i].tolist(), w[i].tolist(), d[i].tolist(), s2) >= c


def test_eichung_im_json_mindestens_95_von_100_bei_n_20():
    meta = json.loads((DATA / "prg_referenz.json").read_text(encoding="utf-8"))["meta"]["eichung"]
    n20 = [v for k, v in meta.items() if k.endswith("|20")]
    n12 = [v for k, v in meta.items() if k.endswith("|12")]
    assert sum(v["instances"] for v in n20) == 100 and sum(v["hits"] for v in n20) >= 95
    assert sum(v["hits"] for v in n12) == sum(v["instances"] for v in n12) == 100
    assert all(v["sum_gap"] >= 0 for v in meta.values())


def test_eingefrorene_referenz_klein_ist_das_dp_optimum():
    p, w, d = S.test_set("W", 8)
    assert X.reference_costs("klein", "W", 8).tolist() == X.optimum_batch(p, w, d).tolist()
    p, w, d = S.test_set("E", 10)
    assert X.reference_costs("klein", "E", 10)[:40].tolist() == X.optimum_batch(p[:40], w[:40], d[:40]).tolist()


def test_eingefrorene_referenz_gross_liegt_nie_ueber_einer_regel():
    for fam in S.FAMILIES:
        for n in S.REGIMES["gross"]["n_tests"]:
            ref = X.reference_costs("gross", fam, n)
            assert ref.shape == (80,) and np.array_equal(ref, np.rint(ref)) and (ref >= 0).all()
            known = M.known_on_cell("gross", fam, n)
            for costs, _ in list(known["fixed"].values()) + list(known["atc"].values()):
                assert (ref <= costs).all()


def test_zellen_und_groessen_der_referenzdatei():
    cells = json.loads((DATA / "prg_referenz.json").read_text(encoding="utf-8"))["cells"]
    assert set(cells) == {f"{r}|{f}|{n}" for r, cfg in S.REGIMES.items() for f in S.FAMILIES for n in cfg["n_tests"]}
    assert all(len(v) == (200 if k.startswith("klein") else 80) and all(isinstance(x, int) for x in v) for k, v in cells.items())
    p, w, d = S.test_set("M", 10)
    assert A.dispatch(p, w, d, A.rule_edd)[0].sum() >= sum(cells["klein|M|10"])
