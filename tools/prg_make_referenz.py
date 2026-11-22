"""Referenzkosten je Testinstanz -> data/prg_referenz.json (Ganzzahlen).

klein (n = 8, 10, 12; je 200 Instanzen): exaktes Optimum per Teilmengen-DP.
gross (n = 30, 40, 60; je 80 Instanzen): beste bekannte Folge (Abstieg über Einfügen und Tauschen von drei Regel-Folgen, 30 Störungen);
nicht bewiesen optimal. Dazu die Eichung: dasselbe Verfahren gegen den DP bei n = 12 und n = 20 (je 25 Instanzen je Familie).

Aufruf (im Demo-Ordner):  python tools/prg_make_referenz.py            schreibt die Datei
                          python tools/prg_make_referenz.py --check    rechnet die Zellen klein und eine Zelle gross neu und vergleicht exakt"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prg_exact as X  # noqa: E402
import prg_scenario as S  # noqa: E402

OUT = ROOT / "data" / "prg_referenz.json"
CALIBRATION = ((12, 25), (20, 25))


def reference_cell(regime: str, fam: str, n: int) -> list[int]:
    p, w, d = S.test_set(fam, n, S.REGIMES[regime]["m_test"])
    if regime == "klein":
        return [int(round(v)) for v in X.optimum_batch(p, w, d)]
    out = []
    for i in range(len(p)):
        rng = S.stream(S.PURPOSE_REFERENCE, S.FAMILY_ID[fam], n, i)
        out.append(int(round(X.reference_ils(p[i], w[i], d[i], rng)[0])))
    return out


def calibration() -> dict:
    """Treffer der Referenz für große n gegen das exakte Optimum, je Familie und n."""
    res = {}
    for n, m in CALIBRATION:
        for fam in S.FAMILIES:
            p, w, d = S.generate_instances(fam, n, m, S.seed_for(S.PURPOSE_ORACLE, S.FAMILY_ID[fam], n, 0))
            hits = 0
            gap_num = gap_den = 0.0
            for i in range(m):
                opt = X.optimum_dp(p[i], w[i], d[i])
                ref = X.reference_ils(p[i], w[i], d[i], S.stream(S.PURPOSE_REFERENCE, S.FAMILY_ID[fam], n, i))[0]
                hits += abs(ref - opt) < 1e-9
                gap_num += ref - opt
                gap_den += opt
            res[f"{fam}|{n}"] = {"instances": m, "hits": int(hits), "sum_gap": gap_num / gap_den if gap_den else 0.0}
    return res


def main():
    check = "--check" in sys.argv
    if check:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        cells = [("klein", f, n) for f in S.FAMILIES for n in S.REGIMES["klein"]["n_tests"]] + [("gross", "M", 30)]
        bad = 0
        for regime, fam, n in cells:
            ok = reference_cell(regime, fam, n) == data["cells"][f"{regime}|{fam}|{n}"]
            bad += not ok
            print(f"{regime} {fam} n={n}: {'gleich' if ok else 'ABWEICHUNG'}")
        print(f"GESAMT: {len(cells)} Zellen, {bad} Abweichungen")
        sys.exit(1 if bad else 0)
    t0 = time.time()
    cells = {}
    for regime, cfg in S.REGIMES.items():
        for fam in S.FAMILIES:
            for n in cfg["n_tests"]:
                cells[f"{regime}|{fam}|{n}"] = reference_cell(regime, fam, n)
                print(f"{regime} {fam} n={n} fertig ({time.time() - t0:.0f} s)", flush=True)
    cal = calibration()
    meta = {
        "inhalt": "Referenzkosten je Testinstanz (Summe w*T), Ganzzahlen",
        "klein": "exaktes Optimum (Teilmengen-DP)",
        "gross": f"beste bekannte Folge (Abstieg Einfügen/Tauschen von {X.ILS_STARTS} Regel-Folgen, {X.ILS_KICKS} Störungen), nicht bewiesen optimal",
        "zufall": "SplitMix64; Testinstanzen Seed-Tupel (1, Familie, n, 0), Störungen (5, Familie, n, Instanz)",
        "eichung": cal,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "cells": cells}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"geschrieben: {OUT} ({time.time() - t0:.0f} s)")
    for key, v in cal.items():
        print("Eichung", key, v)


if __name__ == "__main__":
    main()
