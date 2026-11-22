"""Jede Zahl der README, neu zusammengefasst aus den eingefrorenen Einzelwerten in `data/` (Zählungen exakt, Mediane auf die gedruckte Stelle).

Die Läufe selbst rechnet `test_frozen_band.py` als Ausschnitt neu; hier geht es darum, dass die README die Messung richtig wiedergibt."""

from pathlib import Path
from statistics import median

import pytest

import prg_evaluation as ev
import prg_frozen as F
from prg_scenario import FAMILIES

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
FAMS = list(FAMILIES)


def _med(variant, budget, regime, key="regret_med"):
    return [round(100 * F.cell_summary(F.runs(regime), f, variant, budget)[key], 2) for f in FAMS]


def test_d1_zellen():
    assert F.count_own("gp", 16000) == (2, 3, 3) and F.count_own("gp", 4000) == (1, 3, 4) and F.count_own("gp", 1000) == (0, 2, 6)
    assert F.count_own("gp", 16000, regimes=("klein",)) == (0, 1, 3) and F.count_own("gp", 16000, regimes=("gross",)) == (2, 2, 0)
    urteile = {(r["regime"], r["fam"]): r["d1_atc"] for r in F.own_cell_summaries("gp", 16000)}
    assert [k for k, v in urteile.items() if v["urteil"] == "besser"] == [("gross", "E"), ("gross", "M")]
    assert [k for k, v in urteile.items() if v["urteil"] == "schlechter"] == [("klein", "M"), ("klein", "W"), ("klein", "S")]
    e, m = urteile[("gross", "E")], urteile[("gross", "M")]
    assert round(100 * e["median"], 2) == -1.16 and round(e["share_neg"] * 20) == 19
    assert round(100 * m["median"], 2) == -8.74 and round(m["share_neg"] * 20) == 19
    for teil in ("**2 / 3 / 3**", "1 / 3 / 4", "0 / 2 / 6", "−1,16", "−8,74"):
        assert teil in README


def test_d1_gegen_scipy():
    """Die p-Werte und Urteile der acht Zellen, aus den gespeicherten Einzelwerten mit scipy neu gerechnet (Fremdreferenz)."""
    stats = pytest.importorskip("scipy.stats")
    for regime in F.REGIME_NAMES:
        data = F.runs(regime)
        for fam in FAMS:
            cell = f"{fam}|{data['meta']['n_train']}"
            deltas = [e["test"][cell] - r["atc_test"][cell] for r, e in F.entries(data, fam, "gp", 16000)]
            mine = ev.d1_verdict(deltas)
            nz = [x for x in deltas if x != 0]
            if len(set(abs(x) for x in nz)) == len(nz):                  # ohne Bindungen rechnet scipy exakt
                assert mine["p"] == pytest.approx(float(stats.wilcoxon(nz, method="exact").pvalue), rel=1e-12)
            assert mine["median"] == pytest.approx(median(deltas)) and mine["n"] == 20


def test_faktoren():
    assert [round(ev.cost_factor(b)) for b in (1000, 4000, 16000)] == [91, 364, 1455] and ev.ATC_EVALS == 11
    assert "das 91-, 364- und 1 455-Fache" in README


def test_feste_regeln():
    assert [F.count_own("gp", b, "d1_fixed")[0] for b in (16000, 4000, 1000)] == [8, 7, 3]
    assert "bei 16 000 Auswertungen in 8 von 8 Zellen besser, bei 4 000 in 7, bei 1 000 in 3" in README


def test_trainingsanteil():
    klein = [F.train_share("gp", b, "klein") for b in (1000, 4000, 16000)]
    gross = [F.train_share("gp", b, "gross") for b in (1000, 4000, 16000)]
    assert klein == pytest.approx([7.5, 55.0, 83.75]) and gross == pytest.approx([26.25, 58.75, 88.75])
    assert F.test_share("gp", 16000, "klein") == pytest.approx(28.75) and F.test_share("gp", 16000, "gross") == pytest.approx(78.75)
    assert "klein 8 / 55 / 84 % und groß 26 / 59 / 89 %" in README and "klein 29 %, groß 79 %" in README
    assert "in 84 % (klein) und 89 % (groß)" in README and "in 29 % (klein) und 79 % (groß)" in README


def test_regret_tabelle():
    assert _med("gp", 16000, "klein") == [1.21, 9.47, 29.65, 8.75] and _med("gp", 16000, "klein", "atc_med") == [1.23, 7.28, 18.87, 7.30]
    assert _med("gp", 16000, "gross") == [0.79, 9.43, 33.41, 14.98] and _med("gp", 16000, "gross", "atc_med") == [1.90, 17.94, 34.21, 16.71]
    fest = {regime: [(F.cell_summary(F.runs(regime), f, "gp", 16000)["fixed_name"], round(100 * F.cell_summary(F.runs(regime), f, "gp", 16000)["fixed"], 2)) for f in FAMS]
            for regime in F.REGIME_NAMES}
    assert fest["klein"] == [("WSPT", 3.99), ("MDD", 70.30), ("MDD", 54.41), ("MDD", 40.56)]
    assert fest["gross"] == [("WSPT", 7.84), ("MDD", 100.97), ("MDD", 95.29), ("MDD", 90.08)]
    for teil in ("GP 1,21 / 9,47 / 29,65 / 8,75 %", "ATC(k) 1,23 / 7,28 / 18,87 / 7,30 %", "GP 0,79 / 9,43 / 33,41 / 14,98 %", "ATC(k) 1,90 / 17,94 / 34,21 / 16,71 %",
                 "WSPT 3,99 %, MDD 70,30 %, MDD 54,41 %, MDD 40,56 %", "WSPT 7,84 %, MDD 100,97 %, MDD 95,29 %, MDD 90,08 %"):
        assert teil in README
    # ATC(k gelernt) ist in allen acht Zellen besser als die im Nachhinein beste feste Regel
    assert all(r["atc_med"] < r["fixed"] for r in F.own_cell_summaries("gp", 16000))


def test_lesbarkeit():
    assert F.similar_cells("gp", 16000) == 6
    rho = {(r["regime"], r["fam"]): r["rho"] for r in F.own_cell_summaries("gp", 16000)}
    assert round(rho[("klein", "M")]["ATC"], 3) == 0.888 and round(rho[("klein", "W")]["ATC"], 3) == 0.888
    nicht = [k for k, v in rho.items() if not (v["ATC"] >= 0.9 and v["ATC"] > max(x for n, x in v.items() if n != "ATC"))]
    assert nicht == [("klein", "M"), ("klein", "W")]
    w = rho[("gross", "W")]
    assert round(w["ATC"], 3) == 0.984 and round(w["EDD"], 3) == round(w["MDD"], 3) == 0.977 and 0 < w["ATC"] - max(w["EDD"], w["MDD"]) < 0.01
    assert "**6 von 8 Zellen**" in README and "(je 0,888)" in README and "(0,984) weniger als 0,01" in README and "(je 0,977)" in README


def test_exp_schlupf():
    rows = F.own_cell_summaries("gp_exp", 16000)
    assert [r["regime"] for r in rows] == ["klein"] * 4                 # mit exp ist nur das Regime klein gemessen
    assert sum(r["exp"] for r in rows) == 15 and [r["exp_s"] for r in rows] == [1, 0, 2, 1] and sum(r["n"] for r in rows) == 80
    assert F.count_own("gp_exp", 16000) == (0, 3, 1) and F.count_compare("gp_exp", "gp", 16000, own_only=True) == (0, 4, 0)
    assert all(r["exp"] == 0 for r in F.own_cell_summaries("gp", 16000))
    for teil in ("15 von 80 Endbäumen enthalten exp", "**4 von 80**", "1, 0, 2, 1 von 20", "0 besser / 3 gleich / 1 schlechter"):
        assert teil in README


def test_einfache_suche():
    for b in (1000, 4000, 16000):
        assert F.count_compare("gp", "ones", b) == (0, 48, 0)
    assert [F.count_compare("gp", "zufall", b) for b in (1000, 4000, 16000)] == [(16, 32, 0), (22, 26, 0), (27, 21, 0)]
    assert "0 besser / 48 gleich / 0 schlechter" in README and "16, 22, 27 von 48 Zellen besser, nie schlechter" in README and "27 von 48 Zellen" in README


def test_impfung():
    rows = F.own_cell_summaries("gp_impf", 16000)
    assert len(rows) == 8 and sum(r["train_below"] for r in rows) == 160 == sum(r["n"] for r in rows)
    assert [(r["regime"], r["fam"]) for r in rows if r["d1_atc"]["urteil"] == "besser"] == [("gross", "E"), ("gross", "M"), ("gross", "S")]
    assert F.count_own("gp_impf", 16000) == (3, 5, 0) and F.count_own("gp_impf", 16000, regimes=("klein",)) == (0, 4, 0)
    assert [F.count_compare("gp_impf", "gp", b, own_only=True)[0] for b in (16000, 4000, 1000)] == [1, 5, 7]
    assert sum(r["exp_s"] for r in rows) == 122
    for teil in ("in 160 von 160 Läufen", "**3 von 8 Zellen**", "1 von 8 Zellen bei 16 000, 5 von 8 bei 4 000, 7 von 8 bei 1 000", "122 von 160 Endbäumen"):
        assert teil in README


def test_landschaft():
    summen = [F.landscape_summary(f) for f in FAMS]
    tot = {k: sum(s["total"][k] for s in summen) for k in ("n", "better", "same", "worse", "test_better")}
    assert tot == {"n": 80000, "better": 865, "same": 8332, "worse": 70803, "test_better": 456}
    anteile = [100 * s["total"]["better"] / s["total"]["n"] for s in summen]
    assert round(min(anteile), 2) == 0.97 and round(max(anteile), 2) == 1.20 and round(100 * 865 / 80000, 1) == 1.1
    konst = (sum(s["kinds"]["Konstante"]["better"] for s in summen), sum(s["kinds"]["Konstante"]["n"] for s in summen))
    assert konst == (452, 2324) and round(100 * 456 / 865) == 53
    assert [s["random_band"] for s in summen] == [60, 1, 0, 0] and sum(s["random_n"] for s in summen) == 80000
    for teil in ("Von 80 000 Mutanten verbessern 865 (1,1 %)", "8 332 lassen sie gleich, 70 803 verschlechtern", "0,97 bis 1,20 %", "452 der 865", "von 2 324",
                 "456 der 865", "liegen 61 höchstens 10 %", "davon 60 in Familie E", "53 % auch die Testsumme"):
        assert teil in README


def test_groesse():
    table = F.depth_table(4000)
    nach = {d: [t for t in table if t["dmax"] == d] for d in (3, 6, 9)}
    assert [(min(t["size_med"] for t in nach[d]), max(t["size_med"] for t in nach[d])) for d in (3, 6, 9)] == [(7, 11), (23, 31), (31, 41)]
    q = [(round(min(t["q_test"] for t in nach[d]), 3), round(max(t["q_test"] for t in nach[d]), 3)) for d in (3, 6, 9)]
    assert q == [(1.007, 1.167), (1.005, 1.215), (1.009, 1.111)]
    assert [round(next(t["over"] for t in nach[d] if t["fam"] == "W"), 3) for d in (3, 6, 9)] == [0.116, 0.170, 0.135]
    for d in (3, 6, 9):
        assert [t["d1"]["urteil"] for t in nach[d]] == ["gleich", "schlechter", "schlechter", "schlechter"]
    assert all(r["depth"] <= r["dmax"] for r in F.load("groesse")["rows"])
    for teil in ("7 bis 11 / 23 bis 31 / 31 bis 41", "1,007 bis 1,167 / 1,005 bis 1,215 / 1,009 bis 1,111", "+0,116 / +0,170 / +0,135"):
        assert teil in README


def test_familien():
    klein, gross = F.runs("klein"), F.runs("gross")
    assert [round(100 * klein["opt_zero"][f"{f}|10"], 1) for f in FAMS] == [0.0, 0.0, 0.5, 0.5]
    assert [round(100 * gross["opt_zero"][f"{f}|40"], 2) for f in FAMS] == [0.0, 0.0, 1.25, 0.0]
    assert gross["ref_sum"]["W|40"] == 28922
    eich = F.load("referenz")["meta"]["eichung"]
    assert sum(v["hits"] for k, v in eich.items() if k.endswith("|12")) == 100 and sum(v["hits"] for k, v in eich.items() if k.endswith("|20")) == 99
    k_med = {regime: [median(r["k"] for r in F.runs(regime)["runs"] if r["fam"] == f) for f in FAMS] for regime in F.REGIME_NAMES}
    assert k_med == {"klein": [1.0, 1.0, 0.75, 0.75], "gross": [2.0, 2.0, 1.0, 1.0]}
    for teil in ("klein W und S je 0,5 %, groß W 1,2 %", "100 von 100", "99 von 100", "nur 28 922", "1 / 1 / 0,75 / 0,75", "2 / 2 / 1 / 1"):
        assert teil in README


def test_umfang_und_einstellungen_der_readme():
    for regime in F.REGIME_NAMES:
        meta = F.runs(regime)["meta"]
        assert (meta["runs"], meta["m_train"], meta["pop"], meta["max_depth"]) == (20, 20, 50, 6)
    assert F.runs("gross")["meta"]["variants"] == ["gp", "gp_impf"] and len(F.runs("klein")["meta"]["variants"]) == 5
    assert "Population 50" in README and "Turnier der Größe 3" in README and "500, 1 000, 2 000, 4 000, 8 000 und 16 000" in README
    assert sum(r["dmax"] == 3 for r in F.load("groesse")["rows"]) == 160


def test_lesart_gleich_heisst_nicht_entschieden():
    """Die Sätze der Lesart und die Einschränkung zu „gleich“ (Aussagenprüfung): Mediane, Gleichstände, Startbaum gegen exp."""
    d1 = {(r["regime"], r["fam"]): r["d1_atc"] for r in F.own_cell_summaries("gp", 16000)}
    assert d1[("klein", "E")]["urteil"] == "gleich" and round(100 * d1[("klein", "E")]["median"], 2) == -0.03
    assert d1[("gross", "S")]["urteil"] == "gleich" and round(100 * d1[("gross", "S")]["median"], 2) == -2.28
    assert d1[("gross", "W")]["urteil"] == "gleich"
    # groß S: Bedingung 1 (15 von 20 Läufen vorn) und 2 (Median höchstens -1 Prozentpunkt) erfüllt, Bedingung 3 (Wilcoxon p < 0,01) nicht
    gs = d1[("gross", "S")]
    assert round(gs["share_neg"] * 20) == 15 and gs["median"] <= -0.01 and round(gs["p"], 1) == 0.5
    assert [k for k, v in d1.items() if v["urteil"] == "schlechter"] == [("klein", "M"), ("klein", "W"), ("klein", "S")]
    k_med = {regime: [median(r["k"] for r in F.runs(regime)["runs"] if r["fam"] == f) for f in FAMS] for regime in F.REGIME_NAMES}
    assert all(g > k for k, g in zip(k_med["klein"], k_med["gross"]))
    # (1+1)-Suche: „gleich“ in allen 48 Zellen, aber die Mediane sind nicht null
    meds = {}
    for b in (1000, 4000, 16000):
        zellen = F.compare_variants("klein", "gp", "ones", b)
        assert all(v["urteil"] == "gleich" for v in zellen.values())
        meds[b] = [100 * v["median"] for v in zellen.values()]
    assert sum(m > 0 for m in meds[1000]) == 41 and round(max(meds[1000]), 2) == 17.81
    assert round(min(meds[16000]), 2) == -8.43 and round(max(meds[16000]), 2) == 5.73
    # Startbaum und exp sind vermengt: die Startbaum-Variante rechnet mit dem exp-Operatorsatz
    assert [F.count_compare("gp_exp", "gp", b, own_only=True) for b in (1000, 4000, 16000)] == [(0, 4, 0)] * 3
    assert [F.count_compare("gp_impf", "gp_exp", b, own_only=True)[0] for b in (1000, 4000, 16000)] == [4, 4, 1]
    assert F.regimes_with("gp_impf") == ("klein", "gross") and F.regimes_with("gp_exp") == ("klein",)
    for teil in ("in 41 von 48 Zellen positiv (bis +17,81 Punkte)", "zwischen −8,43 und +5,73 Punkten", "Median −0,03 Punkte", "−2,28 Punkten",
                 "klein 84 gegen 29 %, groß 89 gegen 79 %", "in 15 von 20 Läufen vorn", "Wilcoxon-Test trennt nicht, p ≈ 0,5", "nicht entschieden, nicht gleich gut", "Startbaum und exp sind in ihr nicht getrennt",
                 "bei 1 000 und 4 000 in 4 von 4 Zellen besser, bei 16 000 in 1 von 4", "dort ist beides nicht getrennt"):
        assert teil in README, teil
