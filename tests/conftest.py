"""Gemeinsame Fixtures: die Handbeispiele (Instanz A, B, C aus dem Plan), an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import prg_scenario as S  # noqa: E402


@pytest.fixture
def inst_a():
    """p = (4, 4, 5, 1), w = (1, 2, 4, 1), d = (3, 0, 0, 14). Von Hand: SPT 76, EDD 54, WSPT 55, MDD 69, ATC(1) 48 = Optimum, Folge (2, 1, 0, 3)."""
    return S.hand_instance(S.HAND_A)


@pytest.fixture
def inst_b():
    """Optimum 27; ATC(1) 29; Baum max(p, s)/w 27."""
    return S.hand_instance(S.HAND_B)


@pytest.fixture
def inst_c():
    """Optimum 17; ATC(1) 23; Baum max(p, s)/w 25."""
    return S.hand_instance(S.HAND_C)
