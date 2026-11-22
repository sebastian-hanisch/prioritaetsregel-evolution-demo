"""Messbericht aus den eingefrorenen Reihen: druckt jede Zählung und jeden Median, den README und App nennen (nichts wird neu gerechnet).

Aufruf (im Demo-Ordner):  python tools/prg_bericht.py"""

import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prg_evaluation as ev  # noqa: E402
import prg_frozen as F  # noqa: E402
from prg_scenario import FAMILIES  # noqa: E402

BUDGETS = (500, 1000, 2000, 4000, 8000, 16000)
HAUPT = (1000, 4000, 16000)


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def main():
    zeilen = 0

    def out(text=""):
        nonlocal zeilen
        zeilen += 1
        print(text)

    out("== Referenz, Eichung ==")
    for key, v in F.load("referenz")["meta"]["eichung"].items():
        out(f"  {key}: {v['hits']} von {v['instances']} Treffer, Summenlücke {100 * v['sum_gap']:.4f} %")
    for regime in F.REGIME_NAMES:
        data = F.runs(regime)
        n = data["meta"]["n_train"]
        out(f"\n== Regime {regime} (n = {n}) ==")
        out("  Anteil Testinstanzen mit Referenz 0: " + ", ".join(f"{f} {pct(data['opt_zero'][f'{f}|{n}'], 1)} %" for f in FAMILIES))
        out("  Summe der Referenz: " + ", ".join(f"{f} {data['ref_sum'][f'{f}|{n}']}" for f in FAMILIES))
        out("  k (Median, Bereich) je Familie: " + ", ".join(
            f"{f} {median(r['k'] for r in data['runs'] if r['fam'] == f)} ({min(r['k'] for r in data['runs'] if r['fam'] == f)} bis {max(r['k'] for r in data['runs'] if r['fam'] == f)})"
            for f in FAMILIES))
        out("  bestes k im Nachhinein je Familie: " + ", ".join(f"{f} k={F.best_k_hindsight(data, f'{f}|{n}')[0]} ({pct(F.best_k_hindsight(data, f'{f}|{n}')[1])} %)" for f in FAMILIES))
        out("  feste Regeln, Reue in %: " + "; ".join(f"{f}: " + ", ".join(f"{k} {pct(v)}" for k, v in data["fixed_test"][f"{f}|{n}"].items()) for f in FAMILIES))
        for variant in data["meta"]["variants"]:
            out(f"  -- {variant} --")
            for b in BUDGETS:
                rows = [F.cell_summary(data, f, variant, b) for f in FAMILIES]
                out(f"    B={b:5d} Reue Median %: " + " / ".join(pct(r["regret_med"]) for r in rows)
                    + " | ATC(k): " + " / ".join(pct(r["atc_med"]) for r in rows)
                    + " | D1 gegen ATC: " + " / ".join(r["d1_atc"]["urteil"] for r in rows)
                    + " | Median Delta (Punkte): " + " / ".join(f"{100 * r['d1_atc']['median']:+.2f}" for r in rows)
                    + " | vorn: " + " / ".join(str(round(r["d1_atc"]["share_neg"] * r["n"])) for r in rows)
                    + " | p: " + " / ".join(f"{r['d1_atc']['p']:.2g}" for r in rows)
                    + " | gegen feste: " + " / ".join(r["d1_fixed"]["urteil"] for r in rows)
                    + " | Training unter ATC: " + " / ".join(str(r["train_below"]) for r in rows)
                    + " | Test unter ATC: " + " / ".join(str(r["test_below"]) for r in rows)
                    + " | Knoten Median: " + " / ".join(str(r["size_med"]) for r in rows) + f" | Knoten Max: {max(r['size_max'] for r in rows)}"
                    + " | Tiefe Median: " + " / ".join(str(r["depth_med"]) for r in rows))
            rows = [F.cell_summary(data, f, variant, 16000) for f in FAMILIES]
            out("    B=16000 Q25 bis Q75 %: " + " / ".join(f"{pct(r['regret_q25'])} bis {pct(r['regret_q75'])}" for r in rows))
            out("    B=16000 rho: " + "; ".join(f"{r['fam']}: " + ", ".join(f"{k} {v:.3f}" for k, v in r["rho"].items()) + f" (rho>=0,9 in {r['rho_ge']})" for r in rows))
            out("    B=16000 exp / exp mit Schlupf: " + " / ".join(f"{r['exp']}|{r['exp_s']}" for r in rows))
            out("    B=16000 le_atc Median %: " + " / ".join(pct(r["le_atc_med"], 1) for r in rows) + " | Reue je Instanz Median %: "
                + " / ".join(pct(r["inst_med"]) for r in rows) + " | ATC: " + " / ".join(pct(r["atc_inst_med"]) for r in rows))
    out("\n== Zählungen über beide Regime ==")
    for b in BUDGETS:
        out(f"  B={b:5d} GP gegen ATC(k) (8 Zellen) b/g/s: {F.count_own('gp', b)} klein {F.count_own('gp', b, regimes=('klein',))} gross {F.count_own('gp', b, regimes=('gross',))}"
            f" | gegen beste feste Regel: {F.count_own('gp', b, 'd1_fixed')} klein {F.count_own('gp', b, 'd1_fixed', ('klein',))} gross {F.count_own('gp', b, 'd1_fixed', ('gross',))}"
            f" | Training unter ATC %: klein {F.train_share('gp', b, 'klein'):.1f} gross {F.train_share('gp', b, 'gross'):.1f}"
            f" | Test unter ATC %: klein {F.test_share('gp', b, 'klein'):.1f} gross {F.test_share('gp', b, 'gross'):.1f}")
    for b in HAUPT:
        out(f"  B={b:5d} GP gegen (1+1) ({sum(F.count_compare('gp', 'ones', b))} Zellen, Regime {F.regimes_with('gp', 'ones')}): {F.count_compare('gp', 'ones', b)}"
            f" | GP gegen Zufall: {F.count_compare('gp', 'zufall', b)}")
        out(f"           eigene Zellen: GP gegen (1+1) {F.count_compare('gp', 'ones', b, own_only=True)}, GP gegen Zufall {F.count_compare('gp', 'zufall', b, own_only=True)}")
        out(f"           GP mit exp gegen ATC: {F.count_own('gp_exp', b)}; gegen GP ohne exp (eigene Zellen): {F.count_compare('gp_exp', 'gp', b, own_only=True)}")
        out(f"           mit Startbaum gegen ATC: {F.count_own('gp_impf', b)} klein {F.count_own('gp_impf', b, regimes=('klein',))} gross {F.count_own('gp_impf', b, regimes=('gross',))}"
            f"; gegen GP ohne Startbaum (eigene Zellen): {F.count_compare('gp_impf', 'gp', b, own_only=True)}"
            f"; Training unter ATC %: " + " ".join(f"{r} {F.train_share('gp_impf', b, r):.1f}" for r in F.regimes_with('gp_impf')))
        for regime in F.regimes_with("gp_impf"):
            besser = [f"{fam}" for (fam, cell), v in F.compare_variants(regime, "gp_impf", "gp", b, own_only=True).items() if v["urteil"] == "besser"]
            out(f"           Startbaum besser als ohne ({regime}): {besser}")
    out(f"  Zellen mit rho gegen ATC >= 0,9 und höher als gegen jede andere Regel (GP, 16000): {F.similar_cells('gp', 16000)}; mit exp: {F.similar_cells('gp_exp', 16000)}; "
        f"mit Startbaum: {F.similar_cells('gp_impf', 16000)}")
    exp_rows = F.own_cell_summaries("gp_exp", 16000)
    out(f"  GP mit exp, 16000: Endbäume mit exp {sum(r['exp'] for r in exp_rows)} von {sum(r['n'] for r in exp_rows)}, mit exp und Schlupf {sum(r['exp_s'] for r in exp_rows)}")
    impf_rows = F.own_cell_summaries("gp_impf", 16000)
    out(f"  mit Startbaum, 16000: Endbäume mit exp und Schlupf {sum(r['exp_s'] for r in impf_rows)} von {sum(r['n'] for r in impf_rows)}")
    out("\n== Tiefenreihe (klein) ==")
    for b in (1000, 4000):
        for t in F.depth_table(b):
            out(f"  B={b} Tiefe {t['dmax']} {t['fam']}: Knoten {t['size_med']}, Q Training {t['q_train']:.3f}, Q Test {t['q_test']:.3f}, Überanpassung {t['over']:+.3f}, D1 {t['d1']['urteil']}")
    out("\n== Nachbarschaft des ATC-Baums (klein, 20 Trainingsmengen je Familie) ==")
    gesamt = {k: 0 for k in ("n", "better", "same", "worse", "test_better")}
    for fam in FAMILIES:
        s = F.landscape_summary(fam)
        t = s["total"]
        for k in gesamt:
            gesamt[k] += t[k]
        out(f"  {fam}: n {t['n']}, besser {t['better']} ({100 * t['better'] / t['n']:.2f} %), unverändert {t['same']} ({100 * t['same'] / t['n']:.2f} %), "
            f"schlechter {t['worse']} ({100 * t['worse'] / t['n']:.2f} %), besser auch im Test {t['test_better']}; Zufallsbäume im Band {s['random_band']} von {s['random_n']}")
        for kind, c in sorted(s["kinds"].items()):
            out(f"      {kind}: n {c['n']}, besser {c['better']}, unverändert {c['same']}, schlechter {c['worse']}, besser auch im Test {c['test_better']}")
    out(f"  gesamt: {gesamt}")
    out(f"\n{ev.verdict_kosten(*F.count_own('gp', 16000), 8, 16000, F.count_own('gp', 16000, 'd1_fixed')[0], 8)[1]}")
    print(f"\nGESAMT: {zeilen} Zeilen")


if __name__ == "__main__":
    main()
