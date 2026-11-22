"""Nachbarschaft des ATC-Baums -> data/prg_landschaft.json: je Familie 20 Trainingsmengen (Regime klein, n = 10), je 1 000 Mutanten des auf dem
Training eingestellten ATC-Baums (erzeugt wie in der (1+1)-Suche, Operatorsatz mit exp und neg, Tiefengrenze 6), getrennt nach Mutationsart,
und je 1 000 Zufallsbäume aus der Rampe im 10-%-Band.

Aufruf (im Demo-Ordner):  python tools/prg_make_landschaft.py          python tools/prg_make_landschaft.py --check"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prg_measure as M  # noqa: E402
import prg_scenario as S  # noqa: E402

OUT = ROOT / "data" / "prg_landschaft.json"
RUNS, MUTANTS, RANDOM = 20, 1000, 1000


def main():
    if "--check" in sys.argv:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        new = M.landscape_run("M", 0, MUTANTS, RANDOM)
        old = next(r for r in data["runs"] if r["fam"] == "M" and r["lauf"] == 0)
        ok = abs(new["total"]["better"] - old["total"]["better"]) <= 10 and abs(new["total"]["worse"] - old["total"]["worse"]) <= 30
        print(f"M Lauf 0: besser {new['total']['better']} gegen {old['total']['better']}, schlechter {new['total']['worse']} gegen {old['total']['worse']}: "
              f"{'ok' if ok else 'ABWEICHUNG'}")
        print(f"GESAMT: 1 Lauf, {0 if ok else 1} Abweichungen")
        sys.exit(0 if ok else 1)
    t0 = time.time()
    runs = []
    for fam in S.FAMILIES:
        for lauf in range(RUNS):
            runs.append(M.landscape_run(fam, lauf, MUTANTS, RANDOM))
        print(f"Familie {fam} fertig ({time.time() - t0:.0f} s)", flush=True)
    meta = {"regime": "klein", "runs": RUNS, "mutants": MUTANTS, "random_trees": RANDOM, "band_factor": 1.10,
            "zufall": "SplitMix64; Mutanten (6, Familie, n, Lauf, 0), Zufallsbäume (6, Familie, n, Lauf, 1)",
            "arten": "Teilbaum (Wahrscheinlichkeit 0,6), sonst Punktmutation eines zufälligen Knotens: Terminal, Konstante oder Operator"}
    OUT.write_text(json.dumps({"meta": meta, "runs": runs}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"geschrieben: {OUT}")


if __name__ == "__main__":
    main()
