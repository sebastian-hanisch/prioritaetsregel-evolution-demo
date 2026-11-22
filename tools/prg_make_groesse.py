"""Tiefenreihe -> data/prg_groesse.json: GP mit Tiefengrenze 3 und 9 (Regime klein, 4 Familien, 20 Läufe, Kontrollpunkte 1 000 und 4 000
Auswertungen), dazu die Läufe mit Tiefengrenze 6 aus data/prg_laeufe_klein.json (dieselben Trainingsmengen, eigene Testzelle).

Aufruf (im Demo-Ordner):  python tools/prg_make_groesse.py          (braucht data/prg_laeufe_klein.json)
                          python tools/prg_make_groesse.py --check  rechnet zwei Läufe neu (Band)"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prg_measure as M  # noqa: E402
import prg_scenario as S  # noqa: E402

OUT = ROOT / "data" / "prg_groesse.json"
REGIME = "klein"
DEPTHS = (3, 6, 9)
BUDGETS = (1000, 4000)
RUNS = 20


def rows_from_run(run: dict, dmax: int) -> list[dict]:
    """Zeilen (eine je Kontrollpunkt) aus einem Lauf-Datensatz: Knoten, Tiefe, Trainingssumme, Reue auf der eigenen Zelle, je mit ATC(k)."""
    key = M.own_cell(REGIME, run["fam"])
    out = []
    for e in run["res"]:
        if e["v"] == "gp" and e["B"] in BUDGETS:
            out.append({"fam": run["fam"], "lauf": run["lauf"], "dmax": dmax, "B": e["B"], "size": e["size"], "depth": e["depth"],
                        "train": e["train"], "atc_train": run["atc_train"], "test": e["test"][key], "atc_test": run["atc_test"][key]})
    return out


def compute_rows(fam: str, lauf: int, dmax: int) -> list[dict]:
    return rows_from_run(M.compute_run(REGIME, fam, lauf, variants=("gp",), budgets=BUDGETS, max_depth=dmax, all_cells=False), dmax)


def main():
    if "--check" in sys.argv:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        bad = 0
        for dmax in (3, 9):
            new = compute_rows("W", 0, dmax)
            old = [r for r in data["rows"] if r["fam"] == "W" and r["lauf"] == 0 and r["dmax"] == dmax]
            ok = all(abs(a["train"] - b["train"]) <= 1e-9 * max(1.0, b["train"]) or abs(a["test"] - b["test"]) <= 0.01 for a, b in zip(new, old))
            bad += not ok
            print(f"W Lauf 0 Tiefengrenze {dmax}: {'ok' if ok else 'ABWEICHUNG'}")
        print(f"GESAMT: 2 Läufe, {bad} Abweichungen")
        sys.exit(1 if bad else 0)
    base = json.loads((ROOT / "data" / "prg_laeufe_klein.json").read_text(encoding="utf-8"))
    rows = []
    for run in base["runs"]:
        rows += rows_from_run(run, 6)
    t0 = time.time()
    for dmax in (3, 9):
        for fam in S.FAMILIES:
            for lauf in range(RUNS):
                rows += compute_rows(fam, lauf, dmax)
            print(f"Tiefengrenze {dmax} Familie {fam} fertig ({time.time() - t0:.0f} s)", flush=True)
    meta = {"regime": REGIME, "depths": list(DEPTHS), "budgets": list(BUDGETS), "runs": RUNS, "m_train": S.M_TRAIN,
            "zufall": "SplitMix64; Suche (4, 0, Familie, n, Lauf) bei Tiefengrenze 6, sonst (4, 0, Familie, n, Lauf, Tiefengrenze)",
            "groessen": "Q = Kosten(GP) / Kosten(ATC(k)); Training: train / atc_train; Test: (1 + test) / (1 + atc_test)"}
    OUT.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"geschrieben: {OUT} ({len(rows)} Zeilen)")


if __name__ == "__main__":
    main()
