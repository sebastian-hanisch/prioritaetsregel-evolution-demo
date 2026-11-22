"""Eingefrorene Messreihen (`data/prg_*.json`): laden, Schema prüfen, zu Tabellen und Zählungen zusammenfassen.

Alle Zählungen (D1-Urteile, Anteile, Mediane) werden hier aus den gespeicherten Einzelwerten der Läufe gerechnet, nicht fertig gelesen."""

import json
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

import prg_evaluation as ev
from prg_algorithm import K_GRID
from prg_scenario import FAMILIES, REGIMES

DATA_DIR = Path(__file__).resolve().parent / "data"
REGIME_NAMES = ("klein", "gross")
REGIME_LABEL = {"klein": "klein", "gross": "groß"}       # Anzeigename; "gross" ist nur der Schlüssel in Dateinamen und Daten
RUN_KEYS = {"fam", "lauf", "k", "atc_train", "atc_test", "atc_own", "res"}
RES_KEYS = {"v", "B", "tree", "text", "size", "depth", "train", "exp", "exp_s", "test", "own"}


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """Liest `data/prg_<name>.json` (laeufe_klein, laeufe_gross, groesse, landschaft, referenz)."""
    with open(DATA_DIR / f"prg_{name}.json", encoding="utf-8") as fh:
        return json.load(fh)


def runs(regime: str) -> dict:
    return load(f"laeufe_{regime}")


def check_runs_schema(data: dict) -> list[str]:
    """Fehlerliste (leer = in Ordnung): je Familie die Läufe 0 bis runs - 1, je Lauf jede Variante an jedem Kontrollpunkt, alle Testzellen."""
    errors = []
    meta = data["meta"]
    cells = {f"{f}|{n}" for f in FAMILIES for n in meta["n_tests"]}
    expected = {(v, b) for v in meta["variants"] for b in meta["budgets"]}
    for fam in FAMILIES:
        got = sorted(r["lauf"] for r in data["runs"] if r["fam"] == fam)
        if got != list(range(meta["runs"])):
            errors.append(f"Familie {fam}: Läufe {got}")
    for r in data["runs"]:
        if set(r) != RUN_KEYS:
            errors.append(f"Lauf {r.get('fam')} {r.get('lauf')}: Schlüssel {sorted(r)}")
            continue
        if {(e["v"], e["B"]) for e in r["res"]} != expected or len(r["res"]) != len(expected):
            errors.append(f"Lauf {r['fam']} {r['lauf']}: Varianten und Kontrollpunkte unvollständig")
        if set(r["atc_test"]) != cells or r["k"] not in K_GRID:
            errors.append(f"Lauf {r['fam']} {r['lauf']}: ATC-Angaben")
        for e in r["res"]:
            if set(e) != RES_KEYS or set(e["test"]) != cells:
                errors.append(f"Lauf {r['fam']} {r['lauf']} {e.get('v')} {e.get('B')}: Eintrag unvollständig")
    for key in ("fixed_test", "atc_grid_test", "opt_zero", "ref_sum"):
        if set(data[key]) != cells:
            errors.append(f"{key}: Zellen")
    return errors


def entries(data: dict, fam: str, variant: str, budget: int) -> list[tuple[dict, dict]]:
    """(Lauf, Eintrag) für alle Läufe der Trainingsfamilie, nach Lauf geordnet."""
    out = []
    for r in sorted((r for r in data["runs"] if r["fam"] == fam), key=lambda r: r["lauf"]):
        for e in r["res"]:
            if e["v"] == variant and e["B"] == budget:
                out.append((r, e))
    return out


def quantile(values, q: float) -> float:
    """Quantil mit linearer Interpolation zwischen den Ordnungsstatistiken."""
    xs = sorted(values)
    if not xs:
        return 0.0
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def best_fixed(data: dict, cell: str) -> tuple[str, float]:
    """Beste der vier festen Regeln auf der Testzelle im Nachhinein: (Name, Regret)."""
    name = min(data["fixed_test"][cell], key=lambda k: (data["fixed_test"][cell][k], k))
    return name, data["fixed_test"][cell][name]


def best_k_hindsight(data: dict, cell: str) -> tuple[float, float]:
    """ATC mit dem im Nachhinein besten k des Gitters auf der Testzelle: (k, Regret)."""
    grid = data["atc_grid_test"][cell]
    i = min(range(len(grid)), key=lambda j: (grid[j], j))
    return data["meta"]["k_grid"][i], grid[i]


def cell_summary(data: dict, fam: str, variant: str, budget: int) -> dict:
    """Eigene Zelle (Trainingsfamilie, n = Trainings-n) einer Variante bei einem Kontrollpunkt: Mediane, Quartile, D1-Urteile, Anteile."""
    cell = f"{fam}|{data['meta']['n_train']}"
    pairs = entries(data, fam, variant, budget)
    reg = [e["test"][cell] for _, e in pairs]
    atc = [r["atc_test"][cell] for r, _ in pairs]
    fixed_name, fixed_reg = best_fixed(data, cell)
    k_best, atc_best = best_k_hindsight(data, cell)
    d_atc = ev.d1_verdict([a - b for a, b in zip(reg, atc)])
    d_fix = ev.d1_verdict([a - fixed_reg for a in reg])
    n = len(pairs)
    rho = {name: mean(e["own"]["rho"][name] for _, e in pairs) for name in ev.KNOWN_RULE_NAMES} if n else {}
    return {
        "fam": fam, "cell": cell, "variant": variant, "B": budget, "n": n,
        "regret_med": median(reg) if n else 0.0, "regret_q25": quantile(reg, 0.25), "regret_q75": quantile(reg, 0.75), "regret_mean": mean(reg) if n else 0.0,
        "atc_med": median(atc) if n else 0.0, "atc_best_k": k_best, "atc_best": atc_best,
        "fixed_name": fixed_name, "fixed": fixed_reg,
        "d1_atc": d_atc, "d1_fixed": d_fix,
        "train_below": sum(e["train"] < r["atc_train"] for r, e in pairs), "test_below": sum(a < b for a, b in zip(reg, atc)),
        "le_atc_med": median(e["own"]["le_atc"] for _, e in pairs) if n else 0.0,
        "inst_med": median(e["own"]["inst_med"] for _, e in pairs) if n else 0.0,
        "atc_inst_med": median(r["atc_own"]["inst_med"] for r, _ in pairs) if n else 0.0,
        "rho": rho, "rho_ge": sum(e["own"]["rho"]["ATC"] >= ev.RHO_THRESHOLD for _, e in pairs),
        "exp": sum(bool(e["exp"]) for _, e in pairs), "exp_s": sum(bool(e["exp_s"]) for _, e in pairs),
        "size_med": median(e["size"] for _, e in pairs) if n else 0, "size_max": max((e["size"] for _, e in pairs), default=0),
        "depth_med": median(e["depth"] for _, e in pairs) if n else 0,
        "k_values": sorted({r["k"] for r, _ in pairs}),
    }


def has_variant(regime: str, variant: str) -> bool:
    """Ist die Variante im Regime gemessen? (Im Regime gross liegen nicht alle Varianten vor, siehe `meta.variants`.)"""
    return variant in runs(regime)["meta"]["variants"]


def regimes_with(*variants: str, regimes=REGIME_NAMES) -> tuple:
    """Die Regime, in denen alle genannten Varianten gemessen sind."""
    return tuple(r for r in regimes if all(has_variant(r, v) for v in variants))


def own_cell_summaries(variant: str, budget: int, regimes=REGIME_NAMES) -> list[dict]:
    """Die eigenen Zellen (Regime × Familie) einer Variante, über die Regime, in denen sie gemessen ist (höchstens acht)."""
    out = []
    for regime in regimes_with(variant, regimes=regimes):
        for fam in FAMILIES:
            s = cell_summary(runs(regime), fam, variant, budget)
            s["regime"] = regime
            out.append(s)
    return out


def count_own(variant: str, budget: int, against: str = "d1_atc", regimes=REGIME_NAMES) -> tuple[int, int, int]:
    """(besser, gleich, schlechter) der Variante gegen ATC(k) ("d1_atc") oder gegen die beste feste Regel ("d1_fixed") über die eigenen Zellen."""
    return ev.count_verdicts(s[against]["urteil"] for s in own_cell_summaries(variant, budget, regimes))


def similar_cells(variant: str, budget: int, regimes=REGIME_NAMES) -> int:
    """Zellen, in denen das mittlere rho gegen ATC mindestens 0,9 beträgt und höher ist als gegen jede andere bekannte Regel."""
    hits = 0
    for s in own_cell_summaries(variant, budget, regimes):
        andere = max(v for k, v in s["rho"].items() if k != "ATC")
        hits += s["rho"]["ATC"] >= ev.RHO_THRESHOLD and s["rho"]["ATC"] > andere
    return hits


def train_share(variant: str, budget: int, regime: str) -> float:
    """Anteil der Läufe (alle vier Familien des Regimes), in denen die Trainingssumme der Endregel unter der von ATC(k) liegt, in Prozent."""
    data = runs(regime)
    pairs = [x for fam in FAMILIES for x in entries(data, fam, variant, budget)]
    return 100.0 * sum(e["train"] < r["atc_train"] for r, e in pairs) / len(pairs)


def test_share(variant: str, budget: int, regime: str) -> float:
    """Anteil der Läufe des Regimes, in denen die Endregel auf der eigenen Testzelle einen kleineren Regret hat als ATC(k), in Prozent."""
    data = runs(regime)
    hits = total = 0
    for fam in FAMILIES:
        cell = f"{fam}|{data['meta']['n_train']}"
        for r, e in entries(data, fam, variant, budget):
            hits += e["test"][cell] < r["atc_test"][cell]
            total += 1
    return 100.0 * hits / total


def compare_variants(regime: str, variant_a: str, variant_b: str, budget: int, own_only: bool = False) -> dict:
    """D1 von Variante a gegen Variante b je Zelle (Trainingsfamilie × Testzelle; 48 je Regime, mit `own_only` die 4 eigenen)."""
    data = runs(regime)
    out = {}
    for fam in FAMILIES:
        ea = entries(data, fam, variant_a, budget)
        eb = entries(data, fam, variant_b, budget)
        cells = [f"{fam}|{data['meta']['n_train']}"] if own_only else sorted(data["fixed_test"])
        for cell in cells:
            out[(fam, cell)] = ev.d1_verdict([a["test"][cell] - b["test"][cell] for (_, a), (_, b) in zip(ea, eb)])
    return out


def count_compare(variant_a: str, variant_b: str, budget: int, regimes=REGIME_NAMES, own_only: bool = False) -> tuple[int, int, int]:
    """(besser, gleich, schlechter) von a gegen b über alle Zellen der Regime, in denen beide Varianten gemessen sind."""
    urteile = []
    for regime in regimes_with(variant_a, variant_b, regimes=regimes):
        urteile += [v["urteil"] for v in compare_variants(regime, variant_a, variant_b, budget, own_only).values()]
    return ev.count_verdicts(urteile)


# ---------------------------------------------------------------- Tiefenreihe
def depth_table(budget: int) -> list[dict]:
    """Je Tiefengrenze und Familie: Knoten im Median, Q auf Training und Test (Median), Überanpassung = Q(Test) - Q(Training) (Median), D1 gegen ATC(k)."""
    data = load("groesse")
    out = []
    for dmax in data["meta"]["depths"]:
        for fam in FAMILIES:
            rows = [r for r in data["rows"] if r["dmax"] == dmax and r["fam"] == fam and r["B"] == budget]
            q_train = [r["train"] / r["atc_train"] for r in rows]
            q_test = [(1 + r["test"]) / (1 + r["atc_test"]) for r in rows]
            out.append({"dmax": dmax, "fam": fam, "n": len(rows), "size_med": median(r["size"] for r in rows),
                        "q_train": median(q_train), "q_test": median(q_test), "over": median(b - a for a, b in zip(q_train, q_test)),
                        "d1": ev.d1_verdict([r["test"] - r["atc_test"] for r in rows])})
    return out


def depth_rows_for_verdict(budget: int) -> list[dict]:
    table = depth_table(budget)
    rows = []
    for dmax in load("groesse")["meta"]["depths"]:
        sel = [t for t in table if t["dmax"] == dmax]
        rows.append({"dmax": dmax, "nodes": [t["size_med"] for t in sel], "q_test": [t["q_test"] for t in sel],
                     "over_w": next(t["over"] for t in sel if t["fam"] == "W")})
    return rows


# ---------------------------------------------------------------- Nachbarschaft
def landscape_summary(fam: str) -> dict:
    """Summen über die 20 Trainingsmengen der Familie: gesamt und je Mutationsart, dazu die Zufallsbäume im 10-%-Band."""
    data = load("landschaft")
    rows = [r for r in data["runs"] if r["fam"] == fam]
    total = {k: sum(r["total"][k] for r in rows) for k in ("n", "better", "same", "worse", "test_better")}
    kinds = {}
    for r in rows:
        for kind, c in r["kinds"].items():
            agg = kinds.setdefault(kind, {k: 0 for k in ("n", "better", "same", "worse", "test_better")})
            for k in agg:
                agg[k] += c[k]
    return {"fam": fam, "runs": len(rows), "total": total, "kinds": kinds, "random_n": sum(r["random_n"] for r in rows),
            "random_band": sum(r["random_band"] for r in rows)}


def regime_text(regime: str) -> str:
    cfg = REGIMES[regime]
    return f"{REGIME_LABEL[regime]} (n = {cfg['n_train']}, {cfg['m_test']} Testinstanzen)"
