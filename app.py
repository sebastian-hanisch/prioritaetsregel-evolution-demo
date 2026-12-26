"""Prioritätsregeln erzeugen: Genetische Programmierung gegen ATC(k) - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine Maschine, gewichtete Verspätung. Ein Suchverfahren baut eine Prioritätsregel als Rechenbaum; der Gegner ist ATC mit einem eingestellten
Parameter k. Gezählt wird in Auswertungen (eine Regel auf den 20 Trainingsinstanzen), gemessen auf zurückgehaltenen Instanzen.

Lauffähig mit: streamlit run app.py
"""

from statistics import median

import streamlit as st

import prg_constants as C
import prg_evaluation as ev
import prg_frozen as F
import prg_measure as M
import prg_tree as T
import prg_visualization as V
from prg_layout import dunkles_design, kopf_css
from prg_presets import (
    bounds,
    current,
    init_session_state_defaults,
    keep,
    load_permalink_settings,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
)
from prg_scenario import FAMILIES

st.set_page_config(page_title="Prioritätsregeln erzeugen – Sebastian Hanisch", layout="wide")

PCT = st.column_config.NumberColumn(format="%.2f %%")
PCT1 = st.column_config.NumberColumn(format="%.1f %%")


@st.cache_data(show_spinner=False)
def _live(fam, seed, method, budget, exp, impf, depth):
    return M.live_run(fam, seed, method, budget, exp, impf, depth, step=C.GENERATION_STEP)


@st.cache_data(show_spinner=False)
def _landscape(fam, seed, mutants):
    return M.landscape_run(fam, seed, mutants, mutants, with_ratios=True)


@st.cache_data(show_spinner=False)
def _hand():
    return M.hand_example()


@st.cache_data(show_spinner=False)
def _cells(variant, budget):
    return F.own_cell_summaries(variant, budget)


@st.cache_data(show_spinner=False)
def _count_own(variant, budget, against):
    return F.count_own(variant, budget, against)


@st.cache_data(show_spinner=False)
def _count_compare(a, b, budget, own_only=False):
    return F.count_compare(a, b, budget, own_only=own_only)


@st.cache_data(show_spinner=False)
def _train_share(variant, budget, regime):
    return F.train_share(variant, budget, regime)


@st.cache_data(show_spinner=False)
def _test_share(variant, budget, regime):
    return F.test_share(variant, budget, regime)


@st.cache_data(show_spinner=False)
def _depth_table(budget):
    return F.depth_table(budget), F.depth_rows_for_verdict(budget)


@st.cache_data(show_spinner=False)
def _landscape_frozen():
    return [F.landscape_summary(fam) for fam in FAMILIES]


@st.cache_data(show_spinner=False)
def _k_medians():
    return {regime: {fam: median(r["k"] for r in F.runs(regime)["runs"] if r["fam"] == fam) for fam in FAMILIES} for regime in F.REGIME_NAMES}


def _show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


def _k(x):
    return str(x).replace(".", ",")


def _p(p):
    """p-Wert als Text: kleine Werte in Zehnerpotenzen."""
    return f"{p:.1e}".replace(".", ",") if p < 0.001 else ev.de(p, 3)


URTEIL = {"besser": "besser", "gleich": "gleich", "schlechter": "schlechter", "keine Daten": "keine Daten"}

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in prg_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧬 Prioritätsregeln erzeugen: Genetische Programmierung gegen ATC(k)")
st.markdown(
    """
Eine Maschine, n Aufträge mit Dauer, Gewicht und Frist; gesucht ist die Reihenfolge mit der kleinsten **gewichteten Verspätung** Σ wⱼTⱼ. Statt die
Reihenfolge zu suchen, sucht die **Genetische Programmierung** eine **Prioritätsregel**: einen Rechenbaum, der jedem wartenden Auftrag eine Zahl gibt;
der kleinste Wert kommt als Nächster dran. Der Gegner ist **ATC** mit einem einzigen Parameter k, eingestellt auf denselben Trainingsinstanzen in
11 Auswertungen; gezählt wird in **Auswertungen** (eine Regel auf den 20 Trainingsinstanzen), gemessen auf zurückgehaltenen Instanzen. In der Linie
„Hyperheuristiken erklärt“ ist dies die erste Demo, die eine Heuristik **erzeugt**, statt aus gegebenen Heuristiken auszuwählen. Die Instanzen sind
erzeugte Modelle. Wer zuerst ohne Fachbegriffe lesen will, öffnet „💬 In einfachen Worten“; unter **🚧 Wo die Annahmen enden** stehen die Grenzen, unter **📐 Mathematische Formulierung** das Modell.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/prioritaetsregel-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine Maschine bearbeitet Aufträge nacheinander. Jedes Mal, wenn sie frei wird, entscheidet eine **Prioritätsregel**, welcher wartende Auftrag als Nächster drankommt, zum Beispiel der kürzeste oder der mit der frühesten Frist. Ziel ist eine kleine **gewichtete Verspätung**: Jede Stunde, die ein Auftrag zu spät fertig wird, kostet je nach Gewicht mehr oder weniger.

Hier wird die Regel nicht von Hand gewählt. Eine **Genetische Programmierung** baut sie aus Bausteinen wie Dauer, Gewicht, Frist und einfachen Rechenschritten zusammen, kombiniert die besseren Kandidaten und verändert sie zufällig. Als Gegner dient **ATC**, eine bekannte Regel mit einem einzigen Einstellwert. Die Demo zählt, wie viele Auswertungen die Suche braucht, und prüft die Regel an neuen Aufträgen, die beim Suchen nicht dabei waren.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/prioritaetsregel-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Regelsuche", expanded=True):
    st.markdown(
        """
1. **Zustand beim Einplanen:** die aktuelle Zeit t und die Menge der noch wartenden Aufträge. Je Auftrag sind bekannt: Dauer p, Gewicht w, Frist d,
   **Schlupf** s = d − t − p, dazu t und die mittlere Dauer p̄ der wartenden Aufträge.
2. **Regel als Baum:** Blätter sind p, w, d, s, t, p̄ oder eine Konstante; innere Knoten sind +, −, ×, ÷ (geschützt), min, max, wahlweise exp und
   Vorzeichenwechsel. Der Baum liefert je wartendem Auftrag eine Zahl; der **kleinste Wert kommt zuerst**, bei Gleichstand der kleinste Index.
3. **Eine Auswertung:** die Regel plant alle 20 Trainingsinstanzen ein; die Summe der Kosten Σ wⱼTⱼ ist ihre Trainingssumme. Jede angeforderte
   Bewertung zählt als eine Auswertung.
4. **Suche:** siehe Tabelle. Die Tiefengrenze begrenzt die Bäume; bei gleicher Trainingssumme gewinnt der kleinere Baum.
5. **Gegner:** ATC(k) probiert k aus 11 festen Werten auf denselben 20 Trainingsinstanzen und behält das beste: 11 Auswertungen.
6. **Urteil:** Regret auf zurückgehaltenen Instanzen derselben Familie (Kosten der Regel im Verhältnis zum Optimum, minus 1).

| Name | Was es tut |
|---|---|
| **SPT** (Shortest Processing Time) | kleinste Dauer p zuerst |
| **EDD** (Earliest Due Date) | früheste Frist d zuerst |
| **WSPT** (Weighted Shortest Processing Time) | kleinstes p/w zuerst |
| **MDD** (Modified Due Date) | kleinstes max(d, t + p) zuerst |
| **ATC** (Apparent Tardiness Cost) | größtes (w/p)·exp(−max(s, 0)/(k·p̄)) zuerst; k stellt ein, wie stark der Schlupf zählt |
| **Genetische Programmierung (GP)** | Population von 50 Bäumen; Turnier der Größe 3, Kreuzung (0,8), Teilbaum-Mutation (0,15), Kopie (0,05), der beste Baum bleibt erhalten; 50 Auswertungen je Generation |
| **(1+1)-Suche** | ein Baum; je Schritt eine Mutation (Teilbaum 0,6, einzelner Knoten 0,4); das Kind ersetzt den Baum, wenn es nicht schlechter ist |
| **Zufallssuche** | jeder Schritt ein neuer Zufallsbaum; der beste bleibt |

Zum Nachrechnen von Hand: das Preset **Handbeispiel: vier Aufträge**.
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    quelle = st.radio("Instanzquelle", list(C.SOURCES), format_func=C.SOURCES.get, key="quelle_radio",
                      help="Zufallsfamilie: 20 Trainingsinstanzen mit je 10 Aufträgen und eine Suche. Handbeispiel: eine feste Instanz mit vier Aufträgen, ohne Suche.")
    if quelle == "zufall":
        st.markdown("**Instanzen**")
        seed_widget("fam_select")
        fam = keep("fam_select", st.selectbox("Familie", list(C.FAMILY_LABELS), format_func=C.FAMILY_LABELS.get, key="fam_select",
                                              help="τ ist die Enge der Fristen (groß = die meisten Aufträge werden verspätet), β ihre Spanne."))
        st.markdown("**Suche**")
        seed_widget("verfahren_select")
        verfahren = keep("verfahren_select", st.selectbox("Verfahren", list(C.METHOD_LABELS), format_func=C.METHOD_LABELS.get, key="verfahren_select",
                                                          help="Alle drei Verfahren bekommen dasselbe Budget an Auswertungen."))
        seed_widget("budget_slider")
        budget = keep("budget_slider", st.slider("Budget B (Auswertungen)", *bounds("budget_slider"), step=C.BUDGET_STEP, key="budget_slider",
                                                 help="Eine Auswertung = eine Regel auf den 20 Trainingsinstanzen. ATC(k) braucht 11."))
        if verfahren != "zufall":
            seed_widget("impf_toggle")
            impf = keep("impf_toggle", st.toggle("ATC als Startbaum", key="impf_toggle",
                                                 help="Der auf dem Training eingestellte ATC-Baum steht in der Anfangspopulation (GP) bzw. ist der Startpunkt ((1+1)-Suche)."))
        else:
            impf = False
            st.caption("Die Zufallssuche hat keinen Startbaum.")
        if not impf:
            seed_widget("exp_toggle")
            exp = keep("exp_toggle", st.toggle("Operatorsatz mit exp und Vorzeichenwechsel", key="exp_toggle",
                                               help="Mit exp ist ATC als Baum mit 14 Knoten und Tiefe 5 darstellbar."))
        else:
            exp = bool(current("exp_toggle"))
            st.caption("Mit ATC als Startbaum gehören exp und der Vorzeichenwechsel zum Operatorsatz.")
        seed_widget("tiefe_slider")
        tiefe = keep("tiefe_slider", st.slider("Tiefengrenze der Bäume", *bounds("tiefe_slider"), key="tiefe_slider",
                                               help="Größte erlaubte Tiefe eines Baums. Die eingefrorenen Reihen nutzen 6."))
        seed_widget("seed_input")
        seed = keep("seed_input", st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1,
                                                  help="Legt die 20 Trainingsinstanzen und den Zufallsstrom der Suche fest. Die Testinstanzen sind fest."))
        st.markdown("**Nachbarschaft des ATC-Baums**")
        seed_widget("mutanten_slider")
        mutanten = keep("mutanten_slider", st.slider("Anzahl Mutanten", *bounds("mutanten_slider"), step=C.MUTANTS_STEP, key="mutanten_slider",
                                                     help="So viele einzelne Veränderungen des ATC-Baums werden im Abschnitt zur Nachbarschaft bewertet."))
        st.button("🎲 Neue Trainingsinstanzen generieren", width="stretch", on_click=randomize_seed)
    else:
        fam, verfahren, budget = current("fam_select"), current("verfahren_select"), int(current("budget_slider"))
        impf, exp, tiefe = bool(current("impf_toggle")), bool(current("exp_toggle")), int(current("tiefe_slider"))
        seed, mutanten = int(current("seed_input")), int(current("mutanten_slider"))
        st.caption("Das Handbeispiel ist fest: vier Aufträge, keine Suche. Familie, Verfahren, Budget, Tiefengrenze und Zufalls-Seed gehören zur Zufallsfamilie.")

sync_query_params({"quelle_radio": quelle, "fam_select": fam, "verfahren_select": verfahren, "budget_slider": int(budget), "impf_toggle": bool(impf),
                   "exp_toggle": bool(exp), "tiefe_slider": int(tiefe), "seed_input": int(seed), "mutanten_slider": int(mutanten)})

live = quelle == "zufall"
seeded = bool(impf) and verfahren != "zufall"
budget, tiefe, seed, mutanten = int(budget), int(tiefe), int(seed), int(mutanten)

# --- Primäransicht ------------------------------------------------------------------------------------------------------------------------

if live:
    st.markdown("## 🎯 Ein Lauf, Schritt für Schritt")
    with st.spinner(f"Suche läuft: {ev.ganz(budget)} Auswertungen …"):
        run = _live(fam, seed, verfahren, budget, bool(exp), seeded, tiefe)
    if st.session_state.get("_stand_for") != (budget,) or "stand_slider" not in st.session_state:   # neues Budget oder Regler war ausgeblendet: ans Ende
        st.session_state["stand_slider"] = budget
        st.session_state["_stand_for"] = (budget,)
    stand = st.slider("Stand nach so vielen Auswertungen (beim GP eine Generation je 50)", C.GENERATION_STEP, budget, step=C.GENERATION_STEP, key="stand_slider")
    point = next(pt for pt in run["points"] if pt["B"] == stand)
    last = run["points"][-1]
    m1, m2, m3, m4 = st.columns(4)
    # Delta immer als „mein Wert minus Referenz“; die Farbe regelt delta_color="inverse".
    m1.metric("Trainingssumme der Regel", ev.ganz(point["train"]), delta=f"{ev.ganz(point['train'] - run['atc_train'])} gegen ATC(k)", delta_color="inverse")
    m2.metric(f"Regret auf {run['m_test']} Testinstanzen", f"{ev.de(100 * point['regret'], 2)} %",
              delta=f"{ev.de(100 * (point['regret'] - run['atc_regret']), 2)} Prozentpunkte gegen ATC(k)", delta_color="inverse")
    m3.metric("Auswertungen bis hier", ev.ganz(stand), delta=f"das {ev.de(ev.cost_factor(stand), 1)}-Fache von ATC(k)", delta_color="off")
    m4.metric("Testinstanzen, höchstens so teuer wie ATC(k)", f"{ev.de(100 * point['le_atc'], 1)} %", delta="zweites Maß", delta_color="off")
    st.plotly_chart(V.build_curve(run["points"], run["atc_train"], run["k"], run["fixed_train"], marked_b=stand), width="stretch", key="curve_chart")
    st.caption(
        f"Beste Trainingssumme nach B Auswertungen ({C.METHOD_LABELS[verfahren]}, Familie {fam}, Zufalls-Seed {seed}, Tiefengrenze {tiefe}). "
        f"Gestrichelt: ATC mit dem auf denselben 20 Instanzen eingestellten k = {_k(run['k'])} (Trainingssumme {ev.ganz(run['atc_train'])}, 11 Auswertungen); "
        "gepunktet: SPT, EDD, WSPT, MDD. Linien oberhalb des Bildausschnitts sind abgeschnitten."
    )
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"**Beste Regel nach {ev.ganz(stand)} Auswertungen** ({point['size']} Knoten, Tiefe {point['depth']}; kleinster Wert zuerst):")
        st.code(point["text"], language=None)
        st.markdown(
            f"- Regret der Regel: **{ev.de(100 * point['regret'], 2)} %**, von ATC(k): **{ev.de(100 * run['atc_regret'], 2)} %** (Verhältnis der Summen über {run['m_test']} feste Testinstanzen, n = {run['n']}).\n"
            f"- Median des Regrets je Instanz: Regel {ev.de(100 * point['inst_med'], 2)} %, ATC(k) {ev.de(100 * run['atc_inst_med'], 2)} %.\n"
            f"- Testinstanzen mit Optimum 0: {ev.de(100 * run['opt_zero'], 1)} % (dort ist kein Regret je Instanz definiert).\n"
            f"- Knotenauswertungen der Suche: {ev.ganz(run['node_evals'])}; ATC(k) als Baum mit 14 Knoten: {ev.ganz(run['atc_node_evals'])}."
        )
    with c2:
        st.graphviz_chart(T.tree_dot(T.tree_from_json(point["tree"])), width="stretch")
    st.caption("Gleiche Auswertungszahl heißt nicht gleiche Rechenzeit (Branke u. a. 2016): ein großer Baum hat mehr Knoten als ATC, je Auswertung sind das mehr Knotenauswertungen; Rechenzeiten sind nicht gemessen. "
               "Die Knotenauswertungen (Knoten × Instanzen × n(n+1)/2 je Auswertung) sind die zweite Zähleinheit; sie werden als Formel gezählt, nicht gemessen.")
else:
    st.markdown("## 🎯 Das Handbeispiel: vier Aufträge, fünf Regeln, ein Baum")
    hand = _hand()
    st.markdown(
        f"Instanz A: Dauern p = {tuple(hand['p'])}, Gewichte w = {tuple(hand['w'])}, Fristen d = {tuple(hand['d'])}; Aufträge 0 bis 3. "
        "Kosten Σ wⱼTⱼ mit Tⱼ = max(0, Cⱼ − dⱼ). Hier läuft keine Suche: die Regeln werden nur angewandt."
    )
    st.plotly_chart(V.build_gantt(hand["p"], hand["d"], {name: r["seq"] for name, r in hand["rules"].items()}), width="stretch", key="gantt_chart")
    st.caption("Eine Zeile je Regel; die Zahl im Balken ist der Auftrag, roter Rand = verspätet.")
    st.dataframe(
        [{"Regel": name, "Reihenfolge": ", ".join(str(j) for j in r["seq"]), "Kosten": int(r["cost"]), "Regret": 100 * r["regret"]} for name, r in hand["rules"].items()],
        column_config={"Regret": PCT1}, hide_index=True, width="stretch",
    )
    st.markdown(
        """
**ATC(k = 1) von Hand.** Schritt 1 (t = 0, p̄ = 14/4 = 3,5): Schlupf (−1, −4, −5, 13); die Aufträge 0, 1, 2 haben keinen Schlupf, ihre Werte w/p sind
0,25; 0,5; 0,8; Auftrag 3: 1·exp(−13/3,5) ≈ 0,024. Auftrag 2 kommt zuerst. Schritt 2 (t = 5, p̄ = 3): 0,25; 0,5; exp(−8/3) ≈ 0,069: Auftrag 1.
Schritt 3 (t = 9, p̄ = 2,5): 0,25 gegen exp(−1,6) ≈ 0,202: Auftrag 0, dann 3. Folge (2, 1, 0, 3), Kosten 4·5 + 2·9 + 1·10 + 0 = 48.

**Der Baum max(p, s) / w** (WSPT, bei der der Schlupf als Untergrenze der Dauer wirkt, 5 Knoten, Tiefe 2): Schritt 1: 4; 2; 1,25; 13, also Auftrag 2. Schritt 2 (t = 5): 4; 2; 8,
also Auftrag 1. Schritt 3 (t = 9): Auftrag 0 mit max(4, −8)/1 = 4 gegen Auftrag 3 mit max(1, 4)/1 = 4: Gleichstand, der kleinste Index gewinnt.
Dieselbe Folge wie ATC.

**Ein GP-Schritt von Hand.** Elternbaum a = p / w (WSPT, 3 Knoten), Elternbaum b = max(p, s). Die Kreuzung ersetzt das Blatt p in a durch den
ganzen Baum b: Kind = max(p, s) / w.
"""
    )
    _show(ev.verdict_hand({name: r["cost"] for name, r in hand["rules"].items()}, hand["optimum"]))

st.markdown("---")

# --- Kernfragen ----------------------------------------------------------------------------------------------------------------------------

B_HAUPT = C.DEFAULT_FROZEN_BUDGET
st.markdown("## ❓ Kernfragen")
st.markdown("**1. Gewinnt die gefundene Regel gegen ATC(k)?** (eingefrorene Läufe, 8 Zellen)")
b_, g_, s_ = _count_own("gp", B_HAUPT, "d1_atc")
bf_, _, _ = _count_own("gp", B_HAUPT, "d1_fixed")
_show(ev.verdict_kosten(b_, g_, s_, 8, B_HAUPT, bf_, 8))
st.markdown("**2. Was hat es gekostet?**")
if live:
    _show(ev.verdict_lauf(last["train"], run["atc_train"], 100 * last["regret"], 100 * run["atc_regret"], budget, run["k"], run["m_test"],
                          last["cost_sum"], run["atc_cost_sum"]))
else:
    st.info("Im Handbeispiel läuft keine Suche, also fallen keine Auswertungen an. Mit der Instanzquelle „Zufallsfamilie“ steht hier das Urteil über einen Lauf.")
st.markdown("**3. Liest sich die Regel wie ATC?**")
if live:
    _show(ev.verdict_lesen(last["rho"], last["exp_s"]))
else:
    st.info("Im Handbeispiel hat der Baum max(p, s) / w auf Instanz A dieselbe Folge wie ATC(k = 1) (ρ = 1). Eine Instanz ist kein Befund; die Zählung über 20 Läufe steht im Abschnitt zur Lesbarkeit.")
c11 = _count_compare("gp", "ones", B_HAUPT)
czu = _count_compare("gp", "zufall", B_HAUPT)
REG_SUCHE = F.regimes_with("gp", "ones", "zufall")
ZELLEN_SUCHE = ("Zelle = Trainingsfamilie × Testzelle im Regime klein" if REG_SUCHE == ("klein",) else "Zelle = Regime × Trainingsfamilie × Testzelle")
st.markdown(f"**4. Hilft die Population gegenüber einfacher Suche?** (eingefrorene Läufe, {sum(c11)} Zellen)")
_show(ev.verdict_suche(*c11, *czu, sum(c11), B_HAUPT, zellen_text=ZELLEN_SUCHE))

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was die Suche kostet und was sie bringt")
st.caption("Eingefrorene Messreihe: 2 Regime (klein: n = 10, 200 Testinstanzen; groß: n = 40, 80 Testinstanzen) × 4 Familien × 20 Läufe. "
           "Jeder Lauf hat eigene 20 Trainingsinstanzen; getestet wird auf festen, zurückgehaltenen Instanzen derselben Familie.")
stufe = st.select_slider("Stufe B (Auswertungen der Suche)", options=list(C.FROZEN_BUDGETS), value=C.DEFAULT_FROZEN_BUDGET, key="stufe_slider")
rows = _cells("gp", stufe)
st.dataframe(
    [{
        "Regime": F.REGIME_LABEL[r["regime"]], "Familie": r["fam"],
        "GP: Regret (Median)": 100 * r["regret_med"], "Q25": 100 * r["regret_q25"], "Q75": 100 * r["regret_q75"],
        "ATC(k gelernt)": 100 * r["atc_med"], "ATC(bestes k im Nachhinein)": 100 * r["atc_best"],
        "beste feste Regel": f"{r['fixed_name']}", "ihr Regret": 100 * r["fixed"],
        "gegen ATC(k)": URTEIL[r["d1_atc"]["urteil"]], "Median Δ (Punkte)": 100 * r["d1_atc"]["median"],
        "Läufe vorn": f"{round(r['d1_atc']['share_neg'] * r['n'])} von {r['n']}", "p": _p(r["d1_atc"]["p"]),
        "gegen feste Regel": URTEIL[r["d1_fixed"]["urteil"]],
    } for r in rows],
    column_config={k: PCT for k in ("GP: Regret (Median)", "Q25", "Q75", "ATC(k gelernt)", "ATC(bestes k im Nachhinein)", "ihr Regret")}
    | {"Median Δ (Punkte)": st.column_config.NumberColumn(format="%.2f")},
    hide_index=True, width="stretch",
)
st.plotly_chart(V.build_cells(rows, stufe), width="stretch", key="cells_chart")
st.dataframe(
    [{
        "Regime": F.REGIME_LABEL[r["regime"]], "Familie": r["fam"],
        "Trainingssumme unter ATC(k)": f"{r['train_below']} von {r['n']}", "Regret auf dem Test unter ATC(k)": f"{r['test_below']} von {r['n']}",
        "Testinstanzen höchstens so teuer wie ATC(k) (Median)": 100 * r["le_atc_med"],
        "Regret je Instanz, Median: GP": 100 * r["inst_med"], "Regret je Instanz, Median: ATC(k)": 100 * r["atc_inst_med"],
        "Knoten (Median)": r["size_med"],
    } for r in rows],
    column_config={"Testinstanzen höchstens so teuer wie ATC(k) (Median)": PCT1, "Regret je Instanz, Median: GP": PCT, "Regret je Instanz, Median: ATC(k)": PCT},
    hide_index=True, width="stretch",
)
st.caption(
    f"Auswertungen: {ev.ganz(stufe)} gegen 11, das {ev.ganz(round(ev.cost_factor(stufe)))}-Fache. Trainingssumme der Endregel unter der von ATC(k): "
    f"klein in {ev.de(_train_share('gp', stufe, 'klein'), 0)} %, groß in {ev.de(_train_share('gp', stufe, 'gross'), 0)} % der 80 Läufe je Regime; "
    f"kleinerer Regret auf der Testzelle: klein in {ev.de(_test_share('gp', stufe, 'klein'), 0)} %, groß in {ev.de(_test_share('gp', stufe, 'gross'), 0)} %. "
    "Der Regret ist ein Verhältnis von Summen; einzelne teure Instanzen können ihn bestimmen, deshalb stehen der Median des Regrets je Instanz und der Anteil "
    "der Testinstanzen daneben. Im Regime groß ist die Referenz die beste bekannte Folge, nicht bewiesen optimal."
)
b2, g2, s2 = ev.count_verdicts(r["d1_atc"]["urteil"] for r in rows)
bf2 = ev.count_verdicts(r["d1_fixed"]["urteil"] for r in rows)[0]
_show(ev.verdict_kosten(b2, g2, s2, len(rows), stufe, bf2, len(rows)))

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Liest sich die Regel wie ATC?")
if live:
    st.markdown(f"**Der Lauf von oben** (Stand nach {ev.ganz(stand)} Auswertungen): mittleres Spearman-ρ der Positionsfolgen auf den {run['m_test']} Testinstanzen.")
    r1, r2 = st.columns([2, 3])
    with r1:
        st.dataframe([{"gegen": name, "ρ": point["rho"][name]} for name in ev.KNOWN_RULE_NAMES],
                     column_config={"ρ": st.column_config.NumberColumn(format="%.3f")}, hide_index=True, width="stretch")
        _show(ev.verdict_lesen(point["rho"], point["exp_s"]))
    with r2:
        st.markdown(f"Zum Vergleich: **ATC(k = {_k(run['k'])}) als Baum** (14 Knoten, Tiefe 5), rangäquivalent zu ATC:")
        st.code(T.tree_text(T.atc_tree(run["k"])), language=None)
        st.graphviz_chart(T.tree_dot(T.atc_tree(run["k"])), width="stretch")
else:
    st.info("Im Handbeispiel gibt es keinen Lauf; die eingefrorene Zählung über 20 Läufe je Zelle steht darunter.")
st.markdown(f"**Eingefroren, {ev.ganz(B_HAUPT)} Auswertungen, 20 Läufe je Zelle.** ρ gegen ATC(k) der Endregel des GP ohne exp; Endbäume des GP mit exp im Operatorsatz "
            "(mit exp ist nur das Regime klein gemessen).")
rows_gp = _cells("gp", B_HAUPT)
rows_exp = _cells("gp_exp", B_HAUPT)
exp_by = {(b["regime"], b["fam"]): b for b in rows_exp}
NG = "nicht gemessen"
st.dataframe(
    [{
        "Regime": F.REGIME_LABEL[a["regime"]], "Familie": a["fam"],
        "ρ gegen ATC (Mittel)": a["rho"]["ATC"],
        "höchstes ρ gegen andere": max((v, k) for k, v in a["rho"].items() if k != "ATC")[0],
        "andere Regel": max((v, k) for k, v in a["rho"].items() if k != "ATC")[1],
        "Läufe mit ρ ≥ 0,9": f"{a['rho_ge']} von {a['n']}",
        "mit exp: Endbäume mit exp": f"{b['exp']} von {b['n']}" if b else NG, "mit exp und Schlupf darunter": f"{b['exp_s']} von {b['n']}" if b else NG,
        "mit exp: gegen ATC(k)": URTEIL[b["d1_atc"]["urteil"]] if b else NG,
    } for a, b in ((a, exp_by.get((a["regime"], a["fam"]))) for a in rows_gp)],
    column_config={"ρ gegen ATC (Mittel)": st.column_config.NumberColumn(format="%.3f"), "höchstes ρ gegen andere": st.column_config.NumberColumn(format="%.3f")},
    hide_index=True, width="stretch",
)
aehnlich = F.similar_cells("gp", B_HAUPT)
knapp = [f"{F.REGIME_LABEL[a['regime']]} {a['fam']}" for a in rows_gp if abs(a["rho"]["ATC"] - max(v for k, v in a["rho"].items() if k != "ATC")) < 0.01]
st.caption(
    f"Nach der Vorabregel (mittleres ρ gegen ATC mindestens 0,9 und höher als gegen jede andere der vier Regeln) ähneln die Folgen in {aehnlich} von 8 Zellen ATC. "
    + (f"In {', '.join(knapp)} liegt das ρ gegen ATC weniger als 0,01 vom ρ gegen eine andere Regel entfernt: dort sind die Regeln an den Folgen nicht zu unterscheiden. " if knapp else "")
    + "„Ähneln“ meint die Reihenfolgen, nicht die Formel."
)
_show(ev.verdict_exp_form(sum(b["exp_s"] for b in rows_exp), sum(b["n"] for b in rows_exp),
                          f"{len(rows_exp)} Zellen im Regime klein, je 20 Läufe, {ev.ganz(B_HAUPT)} Auswertungen"))
with st.expander("Beispielbäume: Endregel von Lauf 0 je Zelle (GP ohne exp)"):
    for regime in F.REGIME_NAMES:
        for f in FAMILIES:
            e = F.entries(F.runs(regime), f, "gp", B_HAUPT)[0][1]
            st.markdown(f"**{F.REGIME_LABEL[regime]} {f}** ({e['size']} Knoten):")
            st.code(e["text"], language=None)

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Einfache Suche gegen Population")
if live:
    b4 = min(budget, C.COMPARE_BUDGET_MAX)
    with st.spinner(f"Drei Verfahren mit je {ev.ganz(b4)} Auswertungen …"):
        trio = {m: _live(fam, seed, m, b4, bool(exp), False, tiefe) for m in ("zufall", "ones", "gp")}
    st.plotly_chart(V.build_methods({m: r["points"] for m, r in trio.items()}, run["atc_train"], run["k"]), width="stretch", key="methods_chart")
    st.dataframe(
        [{"Verfahren": C.METHOD_LABELS[m], "Trainingssumme": int(r["points"][-1]["train"]), "Regret auf dem Test": 100 * r["points"][-1]["regret"],
          "Knoten": r["points"][-1]["size"]} for m, r in trio.items()]
        + [{"Verfahren": f"ATC(k = {_k(run['k'])}), 11 Auswertungen", "Trainingssumme": int(run["atc_train"]), "Regret auf dem Test": 100 * run["atc_regret"], "Knoten": 14}],
        column_config={"Regret auf dem Test": PCT}, hide_index=True, width="stretch",
    )
    st.caption(f"Ein Lauf je Verfahren mit denselben Trainingsinstanzen (Familie {fam}, Zufalls-Seed {seed}), je {ev.ganz(b4)} Auswertungen "
               f"(Budget der Seitenleiste, höchstens {ev.ganz(C.COMPARE_BUDGET_MAX)}), ohne Startbaum. Ein Lauf ist kein Urteil; die Zählung über 20 Läufe folgt.")
else:
    st.info("Im Handbeispiel läuft keine Suche; die eingefrorene Zählung steht darunter.")
st.dataframe(
    [{"Auswertungen": b, "GP gegen (1+1): besser / gleich / schlechter": " / ".join(map(str, _count_compare("gp", "ones", b))),
      "GP gegen Zufallssuche: besser / gleich / schlechter": " / ".join(map(str, _count_compare("gp", "zufall", b)))} for b in (1000, 4000, 16000)],
    hide_index=True, width="stretch",
)
st.caption(f"Je Zeile {sum(c11)} Zellen: 4 Trainingsfamilien × 12 Testzellen (4 Familien × 3 Auftragszahlen) im Regime klein, je 20 Läufe, Entscheidungsregel wie oben; „gleich“ heißt nicht entschieden, nicht gleich gut. "
           "Im Regime groß sind (1+1)-Suche und Zufallssuche nicht gemessen.")
_show(ev.verdict_suche(*c11, *czu, sum(c11), B_HAUPT, zellen_text=ZELLEN_SUCHE))

st.markdown("---")

# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 ATC als Startbaum und die Nachbarschaft um ihn")
st.markdown("**ATC als Startbaum (eingefroren).** Die Anfangspopulation des GP enthält den auf dem Training eingestellten ATC-Baum und 49 Zufallsbäume; die 11 Auswertungen für k sind nicht abgezogen. "
            "Diese Variante rechnet zugleich mit dem Operatorsatz mit exp und Vorzeichenwechsel; „GP ohne Startbaum“ rechnet mit dem Basissatz.")
rows_impf = _cells("gp_impf", B_HAUPT)
cmp_own = {b: {regime: F.compare_variants(regime, "gp_impf", "gp", b, own_only=True) for regime in F.regimes_with("gp_impf")} for b in (4000, B_HAUPT)}
st.dataframe(
    [{
        "Regime": F.REGIME_LABEL[a["regime"]], "Familie": a["fam"], "mit Startbaum": 100 * a["regret_med"], "ohne Startbaum": 100 * g["regret_med"], "ATC(k)": 100 * a["atc_med"],
        "mit Startbaum gegen ATC(k)": URTEIL[a["d1_atc"]["urteil"]],
        "mit gegen ohne Startbaum": URTEIL[cmp_own[B_HAUPT][a["regime"]][(a["fam"], a["cell"])]["urteil"]],
        "Trainingssumme unter ATC(k)": f"{a['train_below']} von {a['n']}", "Endbäume mit exp und Schlupf": f"{a['exp_s']} von {a['n']}",
    } for a, g in ((a, next(g for g in rows_gp if (g["regime"], g["fam"]) == (a["regime"], a["fam"]))) for a in rows_impf)],
    column_config={k: PCT for k in ("mit Startbaum", "ohne Startbaum", "ATC(k)")}, hide_index=True, width="stretch",
)
bi, gi, si = ev.count_verdicts(a["d1_atc"]["urteil"] for a in rows_impf)
start16 = _count_compare("gp_impf", "gp", B_HAUPT, own_only=True)[0]
start4 = _count_compare("gp_impf", "gp", 4000, own_only=True)[0]
anteil_tr = sum(a["train_below"] for a in rows_impf) / sum(a["n"] for a in rows_impf) * 100
st.caption(f"Median des Regrets über 20 Läufe bei {ev.ganz(B_HAUPT)} Auswertungen. Besser als GP ohne Startbaum (eigene Zelle): {start16} von {len(rows_impf)} Zellen bei "
           f"{ev.ganz(B_HAUPT)}, {start4} von {len(rows_impf)} bei 4 000 Auswertungen. Die Startbaum-Variante rechnet zugleich mit dem Operatorsatz mit exp und Vorzeichenwechsel, "
           "GP ohne Startbaum mit dem Basissatz: Startbaum und exp sind in diesem Vergleich vermengt; im Regime groß gibt es keine Variante mit exp ohne Startbaum, dort ist beides nicht trennbar.")
_show(ev.verdict_impfung(anteil_tr, bi, len(rows_impf), start16, B_HAUPT))

st.markdown("**Die Nachbarschaft um den ATC-Baum.** Mutanten entstehen wie in der (1+1)-Suche: mit Wahrscheinlichkeit 0,6 wird ein Teilbaum ersetzt, sonst ein einzelner Knoten geändert (Terminal, Konstante oder Operator).")
if live:
    with st.spinner(f"{ev.ganz(mutanten)} Mutanten und {ev.ganz(mutanten)} Zufallsbäume werden bewertet …"):
        ls = _landscape(fam, seed, mutanten)
    tot = ls["total"]
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("verbessern die Trainingssumme", f"{ev.de(100 * tot['better'] / tot['n'], 1)} %", delta=f"{tot['better']} von {ev.ganz(tot['n'])}", delta_color="off")
    n2.metric("unverändert", f"{ev.de(100 * tot['same'] / tot['n'], 1)} %", delta=f"{tot['same']} von {ev.ganz(tot['n'])}", delta_color="off")
    n3.metric("verschlechtern", f"{ev.de(100 * tot['worse'] / tot['n'], 1)} %", delta=f"{tot['worse']} von {ev.ganz(tot['n'])}", delta_color="off")
    n4.metric("Zufallsbäume im 10-%-Band", f"{ls['random_band']} von {ev.ganz(ls['random_n'])}", delta="Trainingssumme ≤ 1,10 × ATC", delta_color="off")
    st.plotly_chart(V.build_histogram(ls["ratios"]), width="stretch", key="hist_chart")
    st.dataframe(
        [{"Art der Mutation": kind, "Mutanten": c["n"], "besser": c["better"], "unverändert": c["same"], "schlechter": c["worse"], "davon auch auf dem Test besser": c["test_better"]}
         for kind, c in sorted(ls["kinds"].items())],
        hide_index=True, width="stretch",
    )
    st.caption(f"ATC-Baum mit k = {_k(ls['k'])} (auf den 20 Trainingsinstanzen eingestellt, Familie {fam}, Zufalls-Seed {seed}), Operatorsatz mit exp und Vorzeichenwechsel, Tiefengrenze 6. "
               "Eine Mutation der Konstante verschiebt nur k; sie ist eine Feineinstellung, keine neue Form.")
    _show(ev.verdict_nachbarschaft(tot["n"], tot["better"], tot["same"], tot["worse"], tot["test_better"]))
else:
    st.info("Im Handbeispiel gibt es keine Trainingsmenge; die eingefrorene Zählung steht darunter.")
lsf = _landscape_frozen()
st.markdown("**Eingefroren: 20 Trainingsmengen je Familie, je 1 000 Mutanten und 1 000 Zufallsbäume (Regime klein).**")
st.dataframe(
    [{
        "Familie": x["fam"], "Mutanten": x["total"]["n"], "besser": 100 * x["total"]["better"] / x["total"]["n"], "unverändert": 100 * x["total"]["same"] / x["total"]["n"],
        "schlechter": 100 * x["total"]["worse"] / x["total"]["n"],
        "besser, auch auf dem Test": f"{x['total']['test_better']} von {x['total']['better']}",
        "besser durch Konstante": f"{x['kinds'].get('Konstante', {}).get('better', 0)} von {x['kinds'].get('Konstante', {}).get('n', 0)}",
        "besser durch Terminal, Operator, Teilbaum": f"{sum(x['kinds'].get(k, {}).get('better', 0) for k in ('Terminal', 'Operator', 'Teilbaum'))} von "
                                                     f"{sum(x['kinds'].get(k, {}).get('n', 0) for k in ('Terminal', 'Operator', 'Teilbaum'))}",
        "Zufallsbäume im 10-%-Band": f"{x['random_band']} von {x['random_n']}",
    } for x in lsf],
    column_config={k: PCT1 for k in ("besser", "unverändert", "schlechter")}, hide_index=True, width="stretch",
)
gesamt = {k: sum(x["total"][k] for x in lsf) for k in ("n", "better", "same", "worse", "test_better")}
_show(ev.verdict_nachbarschaft(gesamt["n"], gesamt["better"], gesamt["same"], gesamt["worse"], gesamt["test_better"]))

st.markdown("---")

# --- Experiment 6 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Baumgröße: kleine Bäume, tiefe Bäume")
st.caption("Eingefroren: GP mit Tiefengrenze 3, 6 und 9, Regime klein, 20 Läufe je Familie. Q = Kosten(GP) / Kosten(ATC(k)); Überanpassung = Q(Test) − Q(Training). "
           "Den Regler „Tiefengrenze“ der Seitenleiste wendet der Lauf oben an.")
b6 = st.radio("Auswertungen", list(C.DEPTH_BUDGETS), index=1, horizontal=True, key="tiefe_budget_radio", format_func=ev.ganz)
table6, rows6 = _depth_table(int(b6))
st.dataframe(
    [{"Tiefengrenze": t["dmax"], "Familie": t["fam"], "Knoten (Median)": t["size_med"], "Q Training (Median)": t["q_train"], "Q Test (Median)": t["q_test"],
      "Überanpassung (Median)": t["over"], "gegen ATC(k)": URTEIL[t["d1"]["urteil"]]} for t in table6],
    column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Q Training (Median)", "Q Test (Median)", "Überanpassung (Median)")},
    hide_index=True, width="stretch",
)
_show(ev.verdict_tiefe(rows6))
st.caption("Nicht gemessen: das Vereinfachen der Bäume nach der Suche (Branke u. a. 2016 berichten, dass es oft ohne Leistungsverlust möglich ist).")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
km = _k_medians()
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Eine Aufgabe:** eine Maschine, keine Freigabezeiten, Gewichte 1 bis 10, vier erzeugte Familien | Andere Aufgaben, mehrere Maschinen, Freigabezeiten und Stochastik sind nicht gemessen. | - |
| **Eigene GP-Umsetzung:** Population 50, Tiefengrenze 6, 20 Trainingsinstanzen, ein Operatorsatz | Größere Populationen, andere Operatoren, ATC als fertiger Baustein, andere Fitness: nicht gemessen. Kein Urteil über GP als Verfahrensklasse. | - |
| **ATC mit k aus 11 Werten** | Ein feineres Gitter könnte ATC verbessern. Das Training wählt im Median bei n = 10 k = {_k(km['klein']['E'])} / {_k(km['klein']['M'])} / {_k(km['klein']['W'])} / {_k(km['klein']['S'])} (E / M / W / S), bei n = 40 k = {_k(km['gross']['E'])} / {_k(km['gross']['M'])} / {_k(km['gross']['W'])} / {_k(km['gross']['S'])}. | Stück „Auf fremden Instanzen“ der Linie |
| **Referenz für n ≥ 30** ist die beste bekannte Folge | Sie ist nicht bewiesen optimal; der Regret ist dort eine Untergrenze. | - |
| **Regret als Verhältnis der Summen** | Einzelne teure Instanzen können die Zahl bestimmen; deshalb stehen Median je Instanz und Anteil der Instanzen daneben. | - |
| **Auswertungen als Zähleinheit** | Gleiche Zahl heißt nicht gleiche Rechenzeit (Branke u. a. 2016); die Knotenauswertungen sind eine Formel, keine Messung. | - |
| **20 Läufe, gleiche Testinstanzen, kein Ausgleich für Mehrfachvergleiche, Schwellen vorab gesetzt** | Ein Urteil je Zelle kann zufällig sein; „gleich“ heißt nicht entschieden, nicht gleich gut; die Streuung der Testinstanzen steckt nicht in den Läufen. | - |
| **Test auf derselben Verteilung** | Ob eine Regel auf einer anderen Familie oder Auftragszahl hält, zeigt diese Demo nicht; nur der Vergleich GP gegen einfache Suche testet auch auf anderen Familien und Auftragszahlen. | Stück „Auf fremden Instanzen“ der Linie |
| **Nicht irace, nicht HyFlex, kein Sprachmodell** | Die Basislinien Zufallssuche und (1+1)-Suche sind ein Analogon zu Zhang u. a. 2024, keine Wiederholung. | - |
| **Erzeugte Modelle** | Ein Nutzen in Logistik, Lager oder Fertigung ist damit nicht belegt. | - |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/prioritaetsregel-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Aufträge mit Dauer, Gewicht und Frist auf einer Maschine. Gesucht ist eine Reihenfolge mit kleiner gewichteter Verspätung. Die Demo sucht nicht die Reihenfolge, sondern eine Funktion $\varphi$, die beim Einplanen jedem wartenden Auftrag eine Zahl gibt.

| Symbol | Bedeutung |
|---|---|
| $p_j, w_j, d_j$ | Dauer, Gewicht, Frist des Auftrags $j$ |
| $C_j, T_j$ | Fertigstellung, Verspätung $\max(0, C_j - d_j)$ |
| $s_j$ | Schlupf $d_j - t - p_j$ |
| $t$, $U$ | aktuelle Zeit, Menge der noch wartenden Aufträge |
| $\bar p$ | mittlere Dauer der Aufträge in $U$ |
| $k$ | Parameter von ATC (auf dem Training eingestellt) |
| $\varphi$ | Priorität, eine Zahl je wartendem Auftrag; der kleinste Wert kommt zuerst |
| $m$, $F$ | Zahl der Trainingsinstanzen, Fitness (Summe der Kosten auf den $m$ Instanzen) |
| $B$ | Budget in Auswertungen (eine Auswertung = ein Aufruf von $F$) |
| $R$ | Regret (Verhältnis der Summen minus 1) |
| $\tau, \beta$ | Enge und Spanne der Fristen (Familie) |
| $\rho$ | Spearman-Korrelation der Positionsfolgen |
| $\Delta$ | Differenz des Regrets, Regel minus Gegner, gepaart je Lauf |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/prioritaetsregel-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Aufgabe.** $p_j \in \mathbb{N}$, $w_j \in \mathbb{N}$, $d_j \in \mathbb{N}_0$; für eine Reihenfolge $\pi$ ist $C_{\pi(i)} = \sum_{l \le i} p_{\pi(l)}$ und $T_j = \max(0, C_j - d_j)$:
"""
    )
    st.markdown(r"$$\min_{\pi \in S_n}\ \sum_{j=1}^{n} w_j\, T_j$$")
    st.markdown(
        r"""
**Einplanen mit Regel.** Zustand $(t, U)$ mit $s_j = d_j - t - p_j$ und $\bar p = \tfrac{1}{|U|}\sum_{i \in U} p_i$. Als Nächster kommt
$\arg\min_{j \in U} \varphi(p_j, w_j, d_j, s_j, t, \bar p)$ (Gleichstand: kleinster Index); danach $t \leftarrow t + p_j$, $U \leftarrow U \setminus \{j\}$.

**Bekannte Regeln.** $\varphi_{\mathrm{SPT}} = p$, $\varphi_{\mathrm{EDD}} = d$, $\varphi_{\mathrm{WSPT}} = p/w$, $\varphi_{\mathrm{MDD}} = \max(d, t + p)$ und
"""
    )
    st.markdown(r"$$\varphi_{\mathrm{ATC}(k)} = -\frac{w}{p}\,\exp\!\Big(-\frac{\max(s, 0)}{k\,\bar p}\Big)$$")
    st.markdown(
        r"""
mit $k \in \{0{,}1;\ 0{,}2;\ 0{,}3;\ 0{,}5;\ 0{,}75;\ 1;\ 1{,}5;\ 2;\ 3;\ 4;\ 6\}$; gelernt wird das $k$ mit der kleinsten Trainingssumme (Gleichstand: kleinstes $k$).
Als Baum (rangäquivalent, 14 Knoten, Tiefe 5): $(p/w)\cdot\exp\big(\max(s,\ p - p)/(k\,\bar p)\big)$.

**Baum.** Blätter: $p, w, d, s, t, \bar p$ oder eine Konstante (neu erzeugt in $[0{,}1;\ 5]$ mit zwei Nachkommastellen). Operatoren: $+, -, \times, \oslash, \min, \max$
mit $a \oslash b = a/b$ für $|b| > 10^{-6}$, sonst $1$; wahlweise $\exp$ und Vorzeichenwechsel. Nicht endliche Werte zählen als $10^{300}$.

**Fitness und Zähleinheit.** Bei $m = 20$ Trainingsinstanzen:
"""
    )
    st.markdown(r"$$F(\varphi) = \sum_{i=1}^{m}\ \sum_{j} w_j\, T_j^{(i)}(\varphi)$$")
    st.markdown(
        r"""
Eine Auswertung ist ein Aufruf von $F$ (auch bei einem Treffer im Zwischenspeicher; die Elite des GP zählt je Generation mit). Knotenauswertungen
einer Auswertung: Knoten $\cdot\, m \cdot n(n+1)/2$.

**Regret** auf den Testinstanzen, Ref = exaktes Optimum (Regime klein) bzw. beste bekannte Folge (Regime groß):
"""
    )
    st.markdown(r"$$R(\varphi) = \frac{\sum_{i \in \text{Test}} \text{Kosten}_i(\varphi)}{\sum_{i \in \text{Test}} \text{Kosten}_i(\text{Ref})} - 1$$")
    st.markdown(r"**Exaktes Optimum** (Teilmengen-Rekursion über $S \subseteq \{1,\dots,n\}$, $C(S) = \sum_{i \in S} p_i$, $\mathrm{dp}(\emptyset) = 0$):")
    st.markdown(r"$$\mathrm{dp}(S) = \min_{j \in S}\ \Big(\mathrm{dp}(S \setminus \{j\}) + w_j \max\big(0,\ C(S) - d_j\big)\Big)$$")
    st.markdown(
        r"""
**Instanzfamilie** $(\tau, \beta)$: $p_j \sim U\{1,\dots,100\}$, $w_j \sim U\{1,\dots,10\}$, $P = \sum_j p_j$ und
$d_j \sim U\{\max(0, \mathrm{rd}(P(1-\tau-\beta/2))),\dots,\mathrm{rd}(P(1-\tau+\beta/2))\}$ ($\mathrm{rd}$ rundet auf eine ganze Zahl).
E: $(0{,}8;\ 0{,}2)$, M: $(0{,}5;\ 0{,}6)$, W: $(0{,}3;\ 0{,}6)$, S: $(0{,}5;\ 1{,}0)$.

**Ähnlichkeit** zweier Reihenfolgen mit Positionen $a_j, b_j$ des Auftrags $j$, gemittelt über die Testinstanzen:
"""
    )
    st.markdown(r"$$\rho = 1 - \frac{6 \sum_j (a_j - b_j)^2}{n\,(n^2 - 1)}$$")
    st.markdown(
        r"""
**Entscheidungsregel** (vorab gesetzt): „besser“, wenn in mindestens 15 von 20 Läufen $\Delta < 0$, der Median von $\Delta$ höchstens $-0{,}01$
(ein Prozentpunkt) und der zweiseitige Wilcoxon-Vorzeichen-Rang-Test $p < 0{,}01$ liefert; „schlechter“ spiegelbildlich; sonst „gleich“ (nicht entschieden, nicht gleich gut).
Ohne Ausgleich für Mehrfachvergleiche.

**Die Suchverfahren stehen hier nur als Skizze** (Parameter in der Tabelle unter „So funktioniert die Regelsuche“): Anfangsbäume aus einer Rampe
(Tiefe 2 bis 4, abwechselnd voll und wachsend), Kreuzung und Mutation mit bis zu vier Versuchen, die Tiefengrenze einzuhalten. Die genaue Abfolge
der Zufallszüge steht im Quelltext (`prg_tree.py`, `prg_search.py`).

**Literatur.** Burke u. a. (2013), Hyper-heuristics: a survey of the state of the art, Journal of the Operational Research Society 64(12), 1695–1724
(Einordnung: Erzeugung, konstruktiv, offline). Branke, Nguyen, Pickardt, Zhang (2016), Automated design of production scheduling heuristics: a review,
IEEE Transactions on Evolutionary Computation 20(1), 110–124 (Training und Test trennen; begrenzte Gültigkeit gleicher Auswertungszahlen). Die
ATC-Regel wird Vepsalainen und Morton (1987) zugeschrieben (zitiert nach A. S. M. Martins, Masterarbeit 2023; der Aufsatz von 1987 ist nicht selbst
gelesen). Eine exponentielle Form mit einem Einstellwert k und der mittleren Dauer steht schon bei Morton und Rachamadugu (1982), Myopic Heuristics
for the Single Machine Weighted Tardiness Problem, CMU-RI-TR-83-9 (dort Variante H3, mit k im Zähler statt wie hier im Nenner).
Zhang u. a. (2024), arXiv 2407.10873 (Basislinien bei der Heuristiksuche mit Sprachmodellen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Hyperheuristiken: Auswählen und Erzeugen](https://sebastianhanisch.net/konzepte-hyperheuristiken.html)."
)
