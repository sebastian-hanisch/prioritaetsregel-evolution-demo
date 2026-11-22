"""Konstanten der App: Regler-Grenzen, Auswahllisten, Farben und Presets. Die Modellkonstanten stehen bei ihren Modulen
(`prg_scenario.py`: Familien, Regime; `prg_search.py`: Population, Turnier; `prg_algorithm.py`: k-Gitter)."""

from prg_scenario import FAMILIES, FAMILY_TEXT

SOURCES = {"zufall": "Zufallsfamilie", "hand": "Handbeispiel (vier Aufträge)"}
DEFAULT_SOURCE = "zufall"
FAMILY_LABELS = {f: f"{f}: {FAMILY_TEXT[f]} (τ = {str(t).replace('.', ',')}, β = {str(b).replace('.', ',')})" for f, (t, b) in FAMILIES.items()}
DEFAULT_FAMILY = "M"
METHOD_LABELS = {"gp": "Genetische Programmierung (GP)", "ones": "(1+1)-Suche", "zufall": "Zufallssuche"}
DEFAULT_METHOD = "gp"

# Budget der Suche in Auswertungen. Rechenaufwand am Maximum: 4 000 Auswertungen, je Auswertung 20 Instanzen mal 10 Schritte (O(B * m * n * Knoten)).
BUDGET_MIN, BUDGET_MAX, BUDGET_STEP, DEFAULT_BUDGET = 500, 4000, 500, 1000
DEPTH_MIN, DEPTH_MAX, DEFAULT_DEPTH = 3, 9, 6           # Tiefengrenze: ein voller Baum der Tiefe 9 hat 1 023 Knoten, die Rampe erzeugt höchstens Tiefe 4
SEED_MIN, SEED_MAX, DEFAULT_SEED = 0, 999, 0
MUTANTS_MIN, MUTANTS_MAX, MUTANTS_STEP, DEFAULT_MUTANTS = 200, 2000, 200, 1000   # Mutanten des ATC-Baums: je einer eine Auswertung
COMPARE_BUDGET_MAX = 2000                                 # Vergleich der drei Verfahren: je Verfahren höchstens so viele Auswertungen
GENERATION_STEP = 50                                      # Kontrollpunkte der Kurve: alle 50 Auswertungen (eine Generation des GP)
LIVE_REGIME = "klein"                                     # in der App wird nur das Regime klein gerechnet (n = 10, 20 Trainingsinstanzen)
FROZEN_BUDGETS = (500, 1000, 2000, 4000, 8000, 16000)
DEFAULT_FROZEN_BUDGET = 16000
DEPTH_BUDGETS = (1000, 4000)

COLOR_RULE = "#2F6B65"
COLOR_ATC = "#C0392B"
COLOR_FIXED = {"SPT": "#8e8e8e", "EDD": "#5b7fa6", "WSPT": "#b08a3c", "MDD": "#7a5fa0"}
COLOR_METHOD = {"gp": "#2F6B65", "ones": "#4c78a8", "zufall": "#b08a3c"}
COLOR_JOBS = ("#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2", "#eeca3b", "#9d755d", "#bab0ac", "#ff9da6")
COLOR_LATE = "#C0392B"

_BASE = {"quelle": DEFAULT_SOURCE, "fam": DEFAULT_FAMILY, "verfahren": DEFAULT_METHOD, "budget": DEFAULT_BUDGET, "exp": False, "impf": False,
         "tiefe": DEFAULT_DEPTH, "seed": DEFAULT_SEED, "mutanten": DEFAULT_MUTANTS}


def _preset(**overrides) -> dict:
    return {**_BASE, **overrides}


PRESETS = {
    "Familie M, 1 000 Auswertungen": _preset(),
    "Familie M, 4 000 Auswertungen": _preset(budget=4000),
    "Enge Fristen (Familie E)": _preset(fam="E"),
    "Weite Fristen (Familie W)": _preset(fam="W"),
    "Mit exp im Operatorsatz": _preset(exp=True),
    "ATC als Startbaum": _preset(impf=True),
    "Handbeispiel: vier Aufträge": _preset(quelle="hand"),
}
PRESET_HELP = {
    "Familie M, 1 000 Auswertungen": "Voreinstellung: mittlere Enge der Fristen, GP mit 1 000 Auswertungen, Tiefengrenze 6, Zufalls-Seed 0.",
    "Familie M, 4 000 Auswertungen": "Dieselbe Trainingsmenge, das größte Budget der App: 4 000 Auswertungen.",
    "Enge Fristen (Familie E)": "Fast alle Aufträge sind verspätet; die Fristen liegen eng beieinander.",
    "Weite Fristen (Familie W)": "Die Fristen liegen spät; ein Teil der Aufträge lässt sich ohne Verspätung einplanen.",
    "Mit exp im Operatorsatz": "Der Operatorsatz enthält zusätzlich exp und den Vorzeichenwechsel; damit ist ATC als Baum darstellbar.",
    "ATC als Startbaum": "Der auf dem Training eingestellte ATC-Baum steht in der Anfangspopulation; der Operatorsatz enthält exp und den Vorzeichenwechsel.",
    "Handbeispiel: vier Aufträge": "Instanz A mit vier Aufträgen zum Nachrechnen: fünf Regeln und ein Baum von Hand, keine Suche.",
}
