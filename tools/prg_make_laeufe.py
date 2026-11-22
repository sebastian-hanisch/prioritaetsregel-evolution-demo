"""Suchläufe je Regime, Familie und Variante -> data/prg_laeufe_<regime>.json.

Je (Regime, Trainingsfamilie) 20 Läufe; Kontrollpunkte 500, 1 000, 2 000, 4 000, 8 000, 16 000 Auswertungen; je Kontrollpunkt die Reue auf den
12 Testzellen des Regimes. Varianten: GP, (1+1)-Suche, Zufallssuche, GP mit exp und neg im Operatorsatz, GP mit ATC als Startbaum. Welche
Varianten ein Regime enthält, steht in `meta.variants` der Datei (beim Bau: klein alle fünf, gross nur gp und gp_impf; siehe README).

Aufruf (im Demo-Ordner):
    python tools/prg_make_laeufe.py klein EMWS                      alle Varianten, Läufe 0 bis 19 (Zwischenstand in tools/_work/, wird fortgesetzt)
    python tools/prg_make_laeufe.py gross S 0-9 --variants gp       nur die Läufe 0 bis 9 und nur GP (eigene Zwischendatei; ein zweiter Prozess rechnet 10-19)
    python tools/prg_make_laeufe.py gross EMWS --variants gp_impf   eine Variante nachträglich ergänzen
    python tools/prg_make_laeufe.py --merge klein                   fasst die Zwischenstände zur JSON-Datei zusammen (Varianten, die in allen 80 Läufen vorliegen)
    python tools/prg_make_laeufe.py --check klein                   rechnet drei Läufe einer Zelle bei 1 000 Auswertungen neu (Band)"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prg_measure as M  # noqa: E402
import prg_scenario as S  # noqa: E402
import prg_search as R  # noqa: E402
from prg_algorithm import K_GRID  # noqa: E402

WORK = ROOT / "tools" / "_work"
RUNS = 20


def read_part(regime: str, fam: str) -> dict:
    """Alle Zwischendateien der Familie: {Lauf: Datensatz}; Einträge desselben Laufs aus mehreren Dateien werden je Variante zusammengeführt."""
    rows = {}
    for fn in sorted(WORK.glob(f"laeufe_{regime}_{fam}*.jsonl")):
        for line in fn.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            old = rows.get(row["lauf"])
            if old is None:
                rows[row["lauf"]] = row
            else:
                assert (old["k"], old["atc_train"], old["atc_test"]) == (row["k"], row["atc_train"], row["atc_test"]), (regime, fam, row["lauf"])
                have = {(e["v"], e["B"]) for e in old["res"]}
                old["res"] += [e for e in row["res"] if (e["v"], e["B"]) not in have]
    return rows


def variants_of(row: dict) -> set:
    """Varianten, die im Datensatz an allen Kontrollpunkten vorliegen."""
    return {v for v in M.VARIANTS if {e["B"] for e in row["res"] if e["v"] == v} == set(M.BUDGETS)}


def compute(regime: str, fams: str, first: int, last: int, variants: tuple) -> None:
    """Rechnet die fehlenden Varianten der Läufe first bis last (einschließlich); je Aufrufform eine eigene Zwischendatei."""
    WORK.mkdir(exist_ok=True)
    tag = ("" if (first, last) == (0, RUNS - 1) else f"_{first}-{last}") + ("" if variants == tuple(M.VARIANTS) else "_" + "+".join(variants))
    for fam in fams:
        done = read_part(regime, fam)
        t0 = time.time()
        for lauf in range(first, last + 1):
            todo = tuple(v for v in variants if lauf not in done or v not in variants_of(done[lauf]))
            if not todo:
                continue
            row = M.compute_run(regime, fam, lauf, variants=todo)
            with open(WORK / f"laeufe_{regime}_{fam}{tag}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(f"{regime} {fam} Lauf {lauf} {'+'.join(todo)} fertig ({time.time() - t0:.0f} s seit Start der Familie)", flush=True)


def merge(regime: str) -> None:
    runs = []
    for fam in S.FAMILIES:
        rows = read_part(regime, fam)
        if sorted(rows) != list(range(RUNS)):
            raise SystemExit(f"{regime} {fam}: Läufe {sorted(rows)} statt 0 bis {RUNS - 1}")
        runs += [rows[i] for i in range(RUNS)]
    complete = [v for v in M.VARIANTS if all(v in variants_of(r) for r in runs)]
    if "gp" not in complete:
        raise SystemExit(f"{regime}: GP liegt nicht in allen Läufen vor")
    order = {(v, b): i for i, (v, b) in enumerate((v, b) for v in complete for b in M.BUDGETS)}
    for r in runs:
        r["res"] = sorted((e for e in r["res"] if e["v"] in complete), key=lambda e: order[(e["v"], e["B"])])
    cfg = S.REGIMES[regime]
    meta = {
        "regime": regime, "n_train": cfg["n_train"], "m_train": S.M_TRAIN, "n_tests": list(cfg["n_tests"]), "m_test": cfg["m_test"],
        "runs": RUNS, "budgets": list(M.BUDGETS), "variants": complete, "max_depth": R.DEFAULT_DEPTH, "pop": R.POP_SIZE,
        "k_grid": list(K_GRID), "families": {f: list(v) for f, v in S.FAMILIES.items()},
        "zufall": "SplitMix64; Training (2, Familie, n, Lauf), Test (1, Familie, n, 0), Suche (4, Kennzahl, Familie, n, Lauf); "
                  "Kennzahl: gp 0, ones 1, zufall 2, gp_exp 10, gp_impf 13; Familie E 0, M 1, W 2, S 3",
        "reue": "Summe der Kosten / Summe der Referenz - 1 je Testzelle 'Familie|n'",
    }
    out = {"meta": meta, **M.fixed_tables(regime), "runs": runs}
    fn = ROOT / "data" / f"prg_laeufe_{regime}.json"
    fn.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"geschrieben: {fn} ({fn.stat().st_size / 1e6:.2f} MB, {len(runs)} Läufe, Varianten {complete})")


def check(regime: str) -> None:
    data = json.loads((ROOT / "data" / f"prg_laeufe_{regime}.json").read_text(encoding="utf-8"))
    bad = 0
    cell = M.own_cell(regime, "M")
    for lauf in range(3):
        new = M.compute_run(regime, "M", lauf, variants=("gp",), budgets=(1000,))
        old = next(r for r in data["runs"] if r["fam"] == "M" and r["lauf"] == lauf)
        o = next(e for e in old["res"] if e["v"] == "gp" and e["B"] == 1000)
        n = new["res"][0]
        same_tree = n["tree"] == o["tree"]
        ok = (same_tree and abs(n["train"] - o["train"]) <= 1e-9 * max(1.0, abs(o["train"]))) or abs(n["test"][cell] - o["test"][cell]) <= 0.01
        bad += not ok
        print(f"{regime} M Lauf {lauf}: Baum {'gleich' if same_tree else 'anders'}, Trainingssumme {n['train']} gegen {o['train']}: {'ok' if ok else 'ABWEICHUNG'}")
    print(f"GESAMT: 3 Läufe, {bad} Abweichungen")
    sys.exit(1 if bad else 0)


def main():
    args = sys.argv[1:]
    variants = tuple(M.VARIANTS)
    if "--variants" in args:
        i = args.index("--variants")
        variants = tuple(args[i + 1].split(","))
        assert all(v in M.VARIANTS for v in variants), variants
        del args[i:i + 2]
    if args and args[0] == "--merge":
        merge(args[1])
    elif args and args[0] == "--check":
        check(args[1])
    else:
        first, last = (int(x) for x in args[2].split("-")) if len(args) > 2 else (0, RUNS - 1)
        compute(args[0], args[1], first, last, variants)


if __name__ == "__main__":
    main()
