"""Orakel der Entscheidungsregel D1: der eigene exakte Wilcoxon-Vorzeichen-Rang-Test gegen `scipy.stats.wilcoxon` (Fremdreferenz), gegen die
Aufzählung aller Vorzeichenmuster (auch mit Bindungen) und gegen die geschlossenen Grenzwerte 2/2^n; dazu die Schwellen von D1."""

import itertools
import random

import pytest

import prg_evaluation as ev


def _aufzaehlung(deltas):
    """Zweiseitiger p-Wert durch Aufzählen aller 2^n Vorzeichenmuster (mittlere Ränge bei Bindungen), unabhängig vom DP der Demo."""
    nz = [x for x in deltas if x != 0]
    n = len(nz)
    betraege = sorted(abs(x) for x in nz)
    rang = {}
    for b in set(betraege):
        pos = [i + 1 for i, v in enumerate(betraege) if v == b]
        rang[b] = sum(pos) / len(pos)
    r = [rang[abs(x)] for x in nz]
    w = sum(ri for ri, x in zip(r, nz) if x > 0)
    kleiner = groesser = 0
    for muster in itertools.product((0, 1), repeat=n):
        s = sum(ri for ri, m in zip(r, muster) if m)
        kleiner += s <= w + 1e-12
        groesser += s >= w - 1e-12
    return min(1.0, 2 * min(kleiner, groesser) / 2 ** n)


def test_gleiche_vorzeichen_geben_zwei_durch_zwei_hoch_n():
    assert ev.wilcoxon_exact([-(i + 1) * 0.1 for i in range(20)]) == 2 / 2 ** 20       # 1,907e-06
    assert ev.wilcoxon_exact([(i + 1) * 0.1 for i in range(20)]) == 2 / 2 ** 20
    p10 = ev.wilcoxon_exact([-(i + 1) * 0.1 for i in range(10)])
    assert p10 == 2 / 2 ** 10 and 0.00195 < p10 < 0.00196                             # 10 Läufe können p < 0,01 erreichen, nicht p < 0,001
    assert ev.wilcoxon_exact([]) == 1.0 and ev.wilcoxon_exact([0.0, 0.0]) == 1.0
    assert ev.wilcoxon_exact([0.5]) == 1.0 and ev.wilcoxon_exact([0.5, -0.5]) == 1.0


def test_gegen_scipy_ohne_bindungen():
    stats = pytest.importorskip("scipy.stats")
    r = random.Random(4)
    for n in (5, 8, 12, 20):
        for _ in range(8):
            x = [r.gauss(0.3, 1.0) for _ in range(n)]
            assert ev.wilcoxon_exact(x) == pytest.approx(float(stats.wilcoxon(x, method="exact").pvalue), rel=1e-12)


def test_gegen_aufzaehlung_mit_bindungen_und_nullen():
    r = random.Random(9)
    for _ in range(25):
        n = r.choice([4, 7, 10])
        x = [r.choice([-3, -2, -1, 0, 1, 2, 3, 4]) * 0.5 for _ in range(n)]
        assert ev.wilcoxon_exact(x) == pytest.approx(_aufzaehlung(x), rel=1e-12)


def test_d1_an_gesetzten_beispielen():
    assert ev.d1_verdict([-0.02 - 0.001 * i for i in range(20)])["urteil"] == "besser"
    assert ev.d1_verdict([0.02 + 0.001 * i for i in range(20)])["urteil"] == "schlechter"
    assert ev.d1_verdict([-0.005 - 0.0001 * i for i in range(20)])["urteil"] == "gleich"          # Median unter einem Prozentpunkt
    gemischt = [-0.03 - 0.001 * i for i in range(14)] + [0.03 + 0.001 * i for i in range(6)]
    assert ev.d1_verdict(gemischt)["urteil"] == "gleich"                                         # 14 von 20 = 70 % < 75 %
    v = ev.d1_verdict([-0.03 - 0.001 * i for i in range(15)] + [0.03 + 0.001 * i for i in range(5)])
    assert v["share_neg"] == 0.75 and v["urteil"] == ("besser" if v["p"] < 0.01 else "gleich")
    assert ev.d1_verdict([])["urteil"] == "keine Daten"
    assert ev.d1_verdict([0.0] * 20)["urteil"] == "gleich" and ev.d1_verdict([0.0] * 20)["p"] == 1.0


def test_d1_schwellen_inklusive():
    """Median genau -0,01 zählt (<=); Anteil genau 0,75 zählt (>=); p muss echt unter 0,01 liegen."""
    genau = [-0.01] * 20
    assert ev.d1_verdict(genau)["median"] == -0.01 and ev.d1_verdict(genau)["urteil"] == "besser"
    knapp = [-0.0099] * 20
    assert ev.d1_verdict(knapp)["urteil"] == "gleich"
    # 7 Läufe mit gleichem Vorzeichen: p = 2/128 = 0,0156 > 0,01 -> trotz Anteil 1 und großem Median "gleich"
    v7 = ev.d1_verdict([-0.5 - 0.01 * i for i in range(7)])
    assert v7["p"] == 2 / 2 ** 7 and v7["urteil"] == "gleich"
    # 8 Läufe: p = 2/256 = 0,0078 < 0,01 -> "besser"
    assert ev.d1_verdict([-0.5 - 0.01 * i for i in range(8)])["urteil"] == "besser"
    assert ev.count_verdicts(["besser", "gleich", "gleich", "schlechter"]) == (1, 2, 1)
