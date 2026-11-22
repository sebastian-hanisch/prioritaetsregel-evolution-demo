"""Eingefrorene Reihen neu rechnen, als Band (nicht bytegleich über Plattformen: `np.exp` und Gleichstände können in der letzten Stelle
abweichen). Je Regime eine Zelle mit drei Läufen bei 1 000 Auswertungen; ist der Endbaum derselbe, muss die Trainingssumme mit rel = 1e-9
stimmen, sonst die Reue innerhalb eines Prozentpunkts. Die Referenzen (Ganzzahlen) werden exakt neu gerechnet."""

import json
from pathlib import Path

import pytest

import prg_frozen as F
import prg_measure as M
import prg_make_groesse
import prg_make_referenz

DATA = Path(__file__).resolve().parent.parent / "data"


def _vergleiche(regime, fam, lauf, variants, budget):
    new = M.compute_run(regime, fam, lauf, variants=variants, budgets=(budget,))
    old = next(r for r in F.runs(regime)["runs"] if r["fam"] == fam and r["lauf"] == lauf)
    assert new["k"] == old["k"] and new["atc_train"] == old["atc_train"]
    assert new["atc_test"] == pytest.approx(old["atc_test"], abs=1e-9)
    cell = M.own_cell(regime, fam)
    for n in new["res"]:
        o = next(e for e in old["res"] if e["v"] == n["v"] and e["B"] == budget)
        if n["tree"] == o["tree"]:
            assert n["train"] == pytest.approx(o["train"], rel=1e-9)
            assert n["test"][cell] == pytest.approx(o["test"][cell], abs=1e-9)
        else:
            assert abs(n["test"][cell] - o["test"][cell]) <= 0.01, (regime, fam, lauf, n["v"])


@pytest.mark.parametrize("lauf", [0, 1, 2])
def test_klein_drei_laeufe_bei_1000_auswertungen(lauf):
    _vergleiche("klein", "M", lauf, ("gp", "ones", "zufall", "gp_impf"), 1000)


@pytest.mark.parametrize("lauf", [0, 1, 2])
def test_gross_drei_laeufe_bei_1000_auswertungen(lauf):
    _vergleiche("gross", "E", lauf, ("gp",), 1000)


def test_referenzen_exakt_neu_gerechnet():
    cells = json.loads((DATA / "prg_referenz.json").read_text(encoding="utf-8"))["cells"]
    assert prg_make_referenz.reference_cell("klein", "S", 8) == cells["klein|S|8"]
    assert prg_make_referenz.reference_cell("klein", "M", 10) == cells["klein|M|10"]


def test_tiefenreihe_ein_lauf_als_band():
    new = prg_make_groesse.compute_rows("W", 0, 3)
    old = [r for r in F.load("groesse")["rows"] if r["fam"] == "W" and r["lauf"] == 0 and r["dmax"] == 3]
    assert len(new) == len(old) == 2
    for a, b in zip(new, old):
        assert a["B"] == b["B"] and (a["train"] == pytest.approx(b["train"], rel=1e-9) or abs(a["test"] - b["test"]) <= 0.01)


def test_nachbarschaft_ein_lauf_als_band():
    new = M.landscape_run("M", 0, 1000, 1000)
    old = next(r for r in F.load("landschaft")["runs"] if r["fam"] == "M" and r["lauf"] == 0)
    assert new["k"] == old["k"] and new["base_train"] == old["base_train"]
    assert abs(new["total"]["better"] - old["total"]["better"]) <= 10 and abs(new["total"]["worse"] - old["total"]["worse"]) <= 30
    assert abs(new["random_band"] - old["random_band"]) <= 5
