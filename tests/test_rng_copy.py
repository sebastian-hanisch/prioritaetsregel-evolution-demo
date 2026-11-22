"""Kopier-Test: `prg_rng.py` ist die wörtliche Kopie der Vorlage im Website-Repo (falls vorhanden), und der Generator liefert feste Folgen."""

from pathlib import Path

import pytest

import prg_rng
import prg_scenario as S

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _norm(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def test_kopie_stimmt_mit_der_quelle_ueberein_falls_vorhanden():
    if not TEMPLATE.exists():
        pytest.skip("Vorlage nicht vorhanden (CI ohne Website-Repo)")
    assert _norm(ROOT / "prg_rng.py") == _norm(TEMPLATE)


def test_splitmix64_bekannte_werte():
    """Referenzwerte von SplitMix64 mit Zufalls-Seed 0 (erste drei Ausgaben der veröffentlichten Referenzimplementierung)."""
    r = prg_rng.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_gleicher_seed_gleiche_folge_und_bereiche():
    a, b = prg_rng.SplitMix64(42), prg_rng.SplitMix64(42)
    assert [a.next_u64() for _ in range(20)] == [b.next_u64() for _ in range(20)]
    r = prg_rng.SplitMix64(7)
    assert all(0 <= r.below(100) <= 99 for _ in range(2000))
    assert all(0.0 <= r.random() < 1.0 for _ in range(2000))
    assert all(0.1 <= S.uniform(r, 0.1, 5.0) < 5.0 for _ in range(2000))


def test_seed_for_ist_fest_und_trennt_die_teile():
    assert S.seed_for(1, 2, 10, 0) == S.seed_for(1, 2, 10, 0)
    seeds = {S.seed_for(z, f, n, lauf) for z in (1, 2, 4) for f in range(4) for n in (10, 40) for lauf in range(20)}
    assert len(seeds) == 3 * 4 * 2 * 20
    assert S.seed_for(1, 2) != S.seed_for(2, 1) and S.seed_for(1) != S.seed_for(1, 0)
    assert 0 <= S.seed_for(4, 0, 1, 10, 3) < 2 ** 64
