"""Instanzerzeuger: Bereiche, Reihenfolge der Züge, Zufallsströme, Familien (Anteil Instanzen mit Optimum 0)."""

import numpy as np
import pytest

import prg_exact as X
import prg_scenario as S
from prg_rng import SplitMix64


def _eine(p, w, d):
    return S.share_optimum_zero(np.array([p], float), np.array([w], float), np.array([d], float))


@pytest.mark.parametrize("fam", list(S.FAMILIES))
def test_bereiche_der_familie(fam):
    tau, beta = S.FAMILIES[fam]
    p, w, d = S.generate_instances(fam, 12, 60, S.seed_for(9, S.FAMILY_ID[fam]))
    assert p.shape == w.shape == d.shape == (60, 12)
    assert p.min() >= 1 and p.max() <= 100 and w.min() >= 1 and w.max() <= 10 and d.min() >= 0
    assert np.array_equal(p, np.rint(p)) and np.array_equal(w, np.rint(w)) and np.array_equal(d, np.rint(d))
    for i in range(60):
        lo, hi = S.due_date_range(int(p[i].sum()), tau, beta)
        assert lo <= d[i].min() and d[i].max() <= hi


def test_fristenbereich_von_hand():
    # P = 200: E (0,8; 0,2): rd(200 * 0,1) = 20 bis rd(200 * 0,3) = 60; S (0,5; 1,0): untere Grenze 0, obere 200
    assert S.due_date_range(200, 0.8, 0.2) == (20, 60)
    assert S.due_date_range(200, 0.5, 1.0) == (0, 200)
    assert S.due_date_range(200, 0.5, 0.6) == (40, 160)
    assert S.due_date_range(200, 0.3, 0.6) == (80, 200)
    assert S.due_date_range(10, 0.9, 0.6) == (0, 4)          # negative untere Grenze wird 0


def test_reihenfolge_der_zuege_erst_p_dann_w_dann_d():
    seed = S.seed_for(1, 1, 5, 0)
    p, w, d = S.generate_instances("M", 5, 2, seed)
    r = SplitMix64(seed)
    for i in range(2):
        pi = [1 + r.below(100) for _ in range(5)]
        wi = [1 + r.below(10) for _ in range(5)]
        lo, hi = S.due_date_range(sum(pi), 0.5, 0.6)
        di = [lo + r.below(hi - lo + 1) for _ in range(5)]
        assert list(p[i]) == pi and list(w[i]) == wi and list(d[i]) == di


def test_gleicher_seed_gleiche_instanz_und_getrennte_stroeme():
    a = S.training_set("M", 10, 3)
    b = S.training_set("M", 10, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], S.training_set("M", 10, 4)[0])
    assert not np.array_equal(a[0], S.training_set("E", 10, 3)[0])
    assert a[0].shape == (S.M_TRAIN, 10)
    assert S.test_set("M", 10)[0].shape == (200, 10) and S.test_set("M", 40)[0].shape == (80, 40)
    assert not np.array_equal(S.test_set("M", 10)[0][:20], S.training_set("M", 10, 0)[0])


def test_regime_und_handbeispiele():
    assert S.REGIMES["klein"] == {"n_train": 10, "n_tests": (8, 10, 12), "m_test": 200}
    assert S.REGIMES["gross"] == {"n_train": 40, "n_tests": (30, 40, 60), "m_test": 80}
    p, w, d = S.hand_instance(S.HAND_A)
    assert p.tolist() == [[4, 4, 5, 1]] and w.tolist() == [[1, 2, 4, 1]] and d.tolist() == [[3, 0, 0, 14]]


def test_anteil_optimum_null_stimmt_mit_dem_dp_ueberein():
    """OPT = 0 genau dann, wenn EDD keinen Auftrag verspätet: die Kennzahl gegen das exakte Optimum, 4 Familien je 30 Instanzen (n = 6)."""
    for fam in S.FAMILIES:
        p, w, d = S.generate_instances(fam, 6, 30, S.seed_for(3, S.FAMILY_ID[fam], 6, 1))
        exakt = float(np.mean(X.optimum_batch(p, w, d) == 0))
        assert S.share_optimum_zero(p, w, d) == pytest.approx(exakt)


def test_familien_entarten_nicht_ausser_bei_tau_0_2():
    """Testzellen n = 10 (200 Instanzen): Optimum 0 in E und M nie, in W und S unter 10 %; mit tau = 0,2 (verworfene Fassung von W) in über der Hälfte."""
    anteile = {fam: S.share_optimum_zero(*S.test_set(fam, 10)) for fam in S.FAMILIES}
    assert anteile["E"] == 0.0 and anteile["M"] == 0.0
    assert anteile["W"] < 0.10 and anteile["S"] < 0.10
    S.FAMILIES["W02"] = (0.2, 0.6)
    try:
        p, w, d = S.generate_instances("W02", 10, 200, S.seed_for(1, 2, 10, 0))
    finally:
        del S.FAMILIES["W02"]
    assert 0.55 <= S.share_optimum_zero(p, w, d) <= 0.85


def test_optimum_null_einzelfaelle():
    assert _eine([2, 3], [1, 1], [2, 5]) == 1.0        # EDD: C = 2 <= 2, C = 5 <= 5
    assert _eine([2, 3], [1, 1], [2, 4]) == 0.0        # zweiter Auftrag eine Einheit zu spät
    assert _eine([3], [1], [3]) == 1.0 and _eine([3], [1], [2]) == 0.0


def test_kleinere_trainingsmenge_ist_der_anfang_der_groesseren():
    """Der Erzeuger zieht Instanz für Instanz: die ersten 5 von 20 Trainingsinstanzen sind die 5 Instanzen des Laufs mit m = 5 (für Stück 7)."""
    gross = S.training_set("W", 10, 2, m=20)
    klein = S.training_set("W", 10, 2, m=5)
    achtzig = S.training_set("W", 10, 2, m=80)
    assert all(np.array_equal(g[:5], k) for g, k in zip(gross, klein))
    assert all(np.array_equal(a[:20], g) for a, g in zip(achtzig, gross))
