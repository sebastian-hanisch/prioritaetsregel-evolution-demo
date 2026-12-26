# Prioritätsregeln erzeugen: Genetische Programmierung gegen ATC(k) – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-prioritaetsregel-evolution-demo.streamlit.app/)**

Stück der Linie „Hyperheuristiken erklärt“ unter den „Konzepten“ der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Linie beginnt mit Verfahren, die während der Suche aus gegebenen Heuristiken **auswählen** (Stück „Hyperheuristik“, an einer Rundtour). Dieses Stück ist ein Kontrast dazu und die erste Demo der Linie, die eine Heuristik **erzeugt**: Ein Suchverfahren baut aus Bausteinen eine Prioritätsregel, vorab auf Trainingsinstanzen, und wendet sie danach ohne Suche an (nach Burke u. a. 2013: Erzeugung, konstruktiv, offline).

Das Vehikel ist die Einplanung auf einer Maschine mit gewichteter Verspätung (1‖ΣwⱼTⱼ). Alle Instanzen sind erzeugte Modelle, keine reale Datenquelle; ein Nutzen in Logistik, Lager oder Fertigung ist damit nicht belegt.

## Kernfrage

Was kostet es, die Regel zu **suchen**, wenn es eine Regel mit einem einzigen Einstellwert schon gibt, und gewinnt die gesuchte Regel auf neuen Instanzen? Der Gegner ist ATC(k) (Apparent Tardiness Cost), dessen k auf denselben 20 Trainingsinstanzen aus 11 Werten gewählt wird: 11 Auswertungen. Die Genetische Programmierung (GP) bekommt 500 bis 16 000 Auswertungen. Zähleinheit ist die **Auswertung** (eine Regel auf den 20 Trainingsinstanzen); gleiche Auswertungszahl heißt nicht gleiche Rechenzeit (Branke u. a. 2016), darum weist die App zusätzlich Knotenauswertungen aus.

## Befunde und Korrekturen gegenüber der Vormessung

Die Planung beruhte auf einer Vormessung mit einem anderen Zufallsgenerator (numpy) und anderen Instanzen. Die Zahlen dieser README stammen aus der Messung dieser Demo (SplitMix64). Die Vormessung selbst liegt nicht vor; ihre Zahlen stammen aus der Planung und sind nicht nachprüfbar. Verschoben hat sich:

- **Mehr Zellen mit Gewinn gegen ATC(k).** Vormessung bei 16 000 Auswertungen: besser / gleich / schlechter 1 / 4 / 3 über 8 Zellen; hier **2 / 3 / 3**. Die Zelle „groß, Familie E“ lag in der Vormessung mit −0,997 Prozentpunkten knapp unter der Schwelle, hier mit −1,16 knapp darüber. Bei 4 000 Auswertungen 1 / 3 / 4 statt 0 / 3 / 5; bei 1 000 unverändert 0 / 2 / 6.
- **Trainingssumme unter ATC(k):** klein 8 / 55 / 84 % und groß 26 / 59 / 89 % der Läufe bei 1 000 / 4 000 / 16 000 Auswertungen (Vormessung 7 / 42 / 89 % und 21 / 62 / 88 %). Kleinerer Regret auf dem Test bei 16 000: klein 29 %, groß 79 % der Läufe (Vormessung 31 % und 59 %).
- **Zufallssuche:** GP ist im Regime klein bei 16 000 Auswertungen in 27 von 48 Zellen besser als die Zufallssuche (Vormessung 37 von 48).
- **ATC als Startbaum:** bei 16 000 Auswertungen in 3 von 8 Zellen besser als ATC(k) (Vormessung 2 von 8); besser als GP ohne Startbaum nur in 1 von 8 Zellen (Vormessung 3 von 8); die Startbaum-Variante rechnet zugleich mit dem Operatorsatz mit exp, Startbaum und exp sind dabei nicht getrennt.
- **Nachbarschaft des ATC-Baums**, in der Planung nur als Pilot: jetzt mit 80 000 Mutanten gemessen und nach Mutationsart getrennt. 1,1 % verbessern die Trainingssumme (Pilot 0,8 bis 1,1 %); davon verbessern 53 % auch die Testsumme (Pilot 36 bis 45 %).
- **Baumtiefe:** die Überanpassung in Familie W ist mit +0,116 / +0,170 / +0,135 (Tiefengrenze 3 / 6 / 9) nicht monoton in der Tiefe (Vormessung +0,016 / +0,112 / +0,173).
- **Kleinerer Umfang im Regime groß.** Geplant waren fünf Varianten in beiden Regimen. Gemessen sind im Regime groß nur GP und GP mit ATC als Startbaum; (1+1)-Suche, Zufallssuche und GP mit exp liegen nur im Regime klein vor (Rechenlast beim Bau). Aussagen zu diesen drei Varianten gelten deshalb nur für n = 10.
- **Fehler im Bau gefunden und behoben:** Die Anfangsbäume (Tiefe 2 bis 4) hielten eine Tiefengrenze von 3 nicht ein; 3 von 160 Zeilen der Tiefenreihe lagen darüber (Zahl aus dem früheren Stand, die alte Reihe liegt nicht mehr vor). Die Anfangsbäume sind jetzt auf die Tiefengrenze begrenzt, die Tiefenreihe ist neu gerechnet; in allen ihren Zeilen ist die Tiefe höchstens die Tiefengrenze. Die Läufe mit Tiefengrenze 6 und 9 sind davon nicht berührt.
- **Rundungen der Planung:** das Verhältnis der Auswertungen ist 91 bis 1 455 (1 000 / 11 und 16 000 / 11), nicht „90 bis 1 450“. „GP schlägt die festen Regeln in 8 von 8 Zellen“ gilt nur bei 16 000 Auswertungen.

## Modell

- **Aufgabe:** n Aufträge mit Dauer pⱼ, Gewicht wⱼ, Frist dⱼ auf einer Maschine, keine Freigabezeiten. Kosten einer Reihenfolge: Σ wⱼ·max(0, Cⱼ − dⱼ).
- **Einplanen mit Regel:** Zur Zeit t bekommt jeder wartende Auftrag eine Zahl aus p, w, d, dem Schlupf s = d − t − p, t und der mittleren Dauer p̄ der wartenden Aufträge. Der kleinste Wert kommt zuerst, bei Gleichstand der kleinste Index.
- **Bekannte Regeln:** SPT (p), EDD (d), WSPT (p/w), MDD (max(d, t + p)) und ATC(k): größtes (w/p)·exp(−max(s, 0)/(k·p̄)) zuerst, k aus {0,1; 0,2; 0,3; 0,5; 0,75; 1; 1,5; 2; 3; 4; 6}.
- **Regel als Baum:** Blätter p, w, d, s, t, p̄ oder eine Konstante; Operatoren +, −, ×, geschützte Division, min, max; wahlweise exp und Vorzeichenwechsel. Mit exp ist ATC als Baum darstellbar: rangäquivalent (dieselben Reihenfolgen) mit 14 Knoten und Tiefe 5, in der wörtlichen Form der Regel mit 16 Knoten und Tiefe 7.
- **Instanzen:** p gleichverteilt in 1 bis 100, w in 1 bis 10, Fristen gleichverteilt zwischen P(1 − τ − β/2) und P(1 − τ + β/2) (P = Summe der Dauern, untere Grenze mindestens 0). Vier Familien (τ; β): E (0,8; 0,2), M (0,5; 0,6), W (0,3; 0,6), S (0,5; 1,0).
- **Zwei Regime:** klein (Training und Test n = 10, 200 Testinstanzen, Referenz = exaktes Optimum per Teilmengen-Rekursion) und groß (n = 40, 80 Testinstanzen, Referenz = beste bekannte Folge, nicht bewiesen optimal). Je Lauf 20 eigene Trainingsinstanzen; die Testinstanzen einer Familie sind fest und nie Teil des Trainings.
- **Regret:** Summe der Kosten der Regel über die Testinstanzen, geteilt durch die Summe der Referenz, minus 1.

Die Formeln stehen in der App im Expander „📐 Mathematische Formulierung“.

## Methodik

- **GP:** Population 50, Anfangsbäume der Tiefe 2 bis 4, Turnier der Größe 3, Kreuzung 0,8, Teilbaum-Mutation 0,15, Kopie 0,05, der beste Baum bleibt erhalten, Tiefengrenze 6; bei gleicher Trainingssumme gewinnt der kleinere Baum. 50 Auswertungen je Generation.
- **Basislinien bei gleichem Budget:** (1+1)-Suche (eine Mutation je Schritt) und Zufallssuche (jeder Schritt ein neuer Zufallsbaum). Beide ohne Sprachmodell: ein Analogon zu Zhang u. a. 2024, keine Wiederholung ihrer Messung.
- **Varianten:** Operatorsatz mit exp und Vorzeichenwechsel; ATC als Startbaum (der eingestellte ATC-Baum steht in der Anfangspopulation, die 11 Auswertungen für k sind nicht abgezogen); diese Variante rechnet im Code zugleich mit dem Operatorsatz mit exp und Vorzeichenwechsel, die Vergleichsvariante „GP ohne Startbaum“ mit dem Basissatz: Startbaum und exp sind in ihr nicht getrennt.
- **Entscheidungsregel (vor der Messung festgelegt):** „besser“ heißt: in mindestens 15 von 20 Läufen vorn, Median der Differenz des Regrets höchstens −1 Prozentpunkt, Wilcoxon-Vorzeichen-Rang-Test zweiseitig p < 0,01; „schlechter“ spiegelbildlich, sonst „gleich“. „Gleich“ heißt hier: nach dieser Regel nicht entschieden, nicht gleich gut; bei 20 Läufen fehlt die Trennschärfe. Gepaart je Lauf, ohne Ausgleich für Mehrfachvergleiche.
- **Umfang:** je Zelle (Regime × Familie) 20 Läufe mit den Zufalls-Seeds 0 bis 19, Kontrollpunkte bei 500, 1 000, 2 000, 4 000, 8 000 und 16 000 Auswertungen. Die Reihen liegen eingefroren in `data/`; die App rechnet live nur das Regime klein bis 4 000 Auswertungen.

## Befunde (gemessen, keine Behauptungen)

Für alle Zeilen gilt: eigene Umsetzung, 20 Trainingsinstanzen, 20 Läufe je Zelle. Tiefengrenze 6 und Test auf Instanzen derselben Familie und Auftragszahl gelten, soweit eine Zeile nichts anderes sagt; Ausnahmen sind „Population gegen einfache Suche“ (48 Zellen aus Trainingsfamilie × Testzelle, also auch andere Familien und Auftragszahlen als im Training) und „Baumgröße“ (Tiefengrenze 3, 6 und 9). Tests in `tests/test_claims.py`.

| Frage | Befund | Test |
|---|---|---|
| Gewinnt die GP-Regel gegen ATC(k)? | Bei 16 000 Auswertungen in **2 von 8 Zellen** besser (groß E: Median −1,16 Prozentpunkte, 19 von 20 Läufen; groß M: −8,74, 19 von 20), in 3 gleich, in 3 schlechter (klein M, W, S). Im Regime klein in keiner der 4 Zellen besser. Bei 4 000: 1 / 3 / 4, bei 1 000: 0 / 2 / 6. | `test_d1_zellen` |
| Was kostet die Suche? | 1 000, 4 000, 16 000 gegen 11 Auswertungen: das 91-, 364- und 1 455-Fache. | `test_faktoren` |
| Gewinnt sie gegen die festen Regeln? | Gegen die im Nachhinein beste aus SPT, EDD, WSPT, MDD: bei 16 000 Auswertungen in 8 von 8 Zellen besser, bei 4 000 in 7, bei 1 000 in 3. | `test_feste_regeln` |
| Training gegen Test | Die Endregel unterbietet die Trainingssumme von ATC(k) bei 16 000 Auswertungen in 84 % (klein) und 89 % (groß) der je 80 Läufe; einen kleineren Regret auf dem Test hat sie in 29 % (klein) und 79 % (groß). | `test_trainingsanteil` |
| Median des Regrets, 16 000 Auswertungen (E / M / W / S) | klein: GP 1,21 / 9,47 / 29,65 / 8,75 %, ATC(k) 1,23 / 7,28 / 18,87 / 7,30 %. groß: GP 0,79 / 9,43 / 33,41 / 14,98 %, ATC(k) 1,90 / 17,94 / 34,21 / 16,71 %. | `test_regret_tabelle` |
| Beste feste Regel im Nachhinein (E / M / W / S) | klein: WSPT 3,99 %, MDD 70,30 %, MDD 54,41 %, MDD 40,56 %. groß: WSPT 7,84 %, MDD 100,97 %, MDD 95,29 %, MDD 90,08 %. | `test_regret_tabelle` |
| Liest sich die Regel wie ATC? | Das mittlere Spearman-ρ der Folgen gegen ATC(k) ist in **6 von 8 Zellen** mindestens 0,9 und höher als gegen jede feste Regel; nicht in klein M und klein W (je 0,888). In groß W liegt ρ gegen ATC (0,984) weniger als 0,01 über dem gegen EDD und MDD (je 0,977): dort sind die drei an den Folgen kaum zu unterscheiden. | `test_lesbarkeit` |
| Findet GP die Form von ATC, wenn exp erlaubt ist? (nur klein) | 15 von 80 Endbäumen enthalten exp, **4 von 80** exp mit dem Schlupf darunter (je Familie 1, 0, 2, 1 von 20). Gegen ATC(k): 0 besser / 3 gleich / 1 schlechter; gegen GP ohne exp in 4 von 4 Zellen „gleich“, also nicht entschieden. | `test_exp_schlupf` |
| Population gegen einfache Suche (nur klein, 48 Zellen aus Trainingsfamilie × Testzelle) | GP gegen (1+1)-Suche: 0 besser / 48 gleich / 0 schlechter bei 1 000, 4 000 und 16 000 Auswertungen; „gleich“ heißt hier nicht entschieden, nicht gleich gut: Die Median-Differenz GP minus (1+1) ist bei 1 000 Auswertungen in 41 von 48 Zellen positiv (bis +17,81 Punkte), bei 16 000 liegt sie zwischen −8,43 und +5,73 Punkten, und bei 20 Läufen fehlt die Trennschärfe. GP gegen Zufallssuche: 16, 22, 27 von 48 Zellen besser, nie schlechter. | `test_einfache_suche` |
| Hilft ATC als Startbaum? | Bei 16 000 Auswertungen unterbietet die Endregel die Trainingssumme von ATC(k) in 160 von 160 Läufen (zum Teil strukturell: der ATC-Baum steht in der Anfangspopulation und der beste Baum bleibt erhalten); auf dem Test ist sie in **3 von 8 Zellen** besser als ATC(k) (groß E, M, S), im Regime klein in keiner. Besser als GP ohne Startbaum: 1 von 8 Zellen bei 16 000, 5 von 8 bei 4 000, 7 von 8 bei 1 000 Auswertungen. Die Variante „mit Startbaum“ benutzt zugleich den Operatorsatz mit exp und Vorzeichenwechsel, „GP ohne Startbaum“ den Basissatz: beides ist vermengt. Im Regime klein ist GP mit exp gegen GP ohne exp bei 1 000, 4 000 und 16 000 Auswertungen in 4 von 4 Zellen nicht entschieden, die Startbaum-Variante gegen GP mit exp bei 1 000 und 4 000 in 4 von 4 Zellen besser, bei 16 000 in 1 von 4; das spricht gegen exp als alleinige Ursache. Im Regime groß gibt es keine Variante mit exp ohne Startbaum, dort ist beides nicht getrennt. 122 von 160 Endbäumen enthalten noch exp mit Schlupf. | `test_impfung` |
| Wie sieht die Nachbarschaft des ATC-Baums aus? (klein, 20 Trainingsmengen je Familie, je 1 000 Mutanten) | Von 80 000 Mutanten verbessern 865 (1,1 %) die Trainingssumme, 8 332 lassen sie gleich, 70 803 verschlechtern sie; je Familie verbessern 0,97 bis 1,20 % der Mutanten. 452 der 865 Verbesserungen sind Änderungen der Konstante (von 2 324 solchen Mutanten), also Feineinstellungen von k. 456 der 865 verbessern auch die Testsumme. Von 80 000 Zufallsbäumen liegen 61 höchstens 10 % über der Trainingssumme von ATC(k), davon 60 in Familie E. | `test_landschaft` |
| Baumgröße (klein, 4 000 Auswertungen) | Tiefengrenze 3 / 6 / 9: Knoten im Median 7 bis 11 / 23 bis 31 / 31 bis 41 (je Familie). Kosten auf dem Test im Verhältnis zu ATC(k), Median: 1,007 bis 1,167 / 1,005 bis 1,215 / 1,009 bis 1,111. Gegen ATC(k) bei jeder Tiefe: E gleich, M, W, S schlechter. | `test_groesse` |
| Entarten die Familien? | Anteil der Testinstanzen mit Optimum 0 (dort ist kein Regret je Instanz definiert): klein W und S je 0,5 %, groß W 1,2 %, sonst 0. | `test_familien` |
| Wie gut ist die Referenz für große n? | Dasselbe Verfahren trifft das exakte Optimum bei n = 12 in 100 von 100 und bei n = 20 in 99 von 100 Instanzen; für n = 30 bis 60 ist es nicht geeicht. | `test_familien` |

**Lesart.** In dieser Messung ist die gesuchte Regel im Regime klein in drei von vier Familien schlechter als ATC(k) (M, W, S) und in E nicht entschieden („gleich“, Median −0,03 Punkte); im Regime groß gewinnt sie in zwei Familien (E, M), in W und S ist es nicht entschieden (in groß S liegt der Median bei −2,28 Punkten, also nicht gleich gut: die Regel ist dort in 15 von 20 Läufen vorn und der Median erreicht die Schwelle von einem Prozentpunkt, aber der Wilcoxon-Test trennt nicht, p ≈ 0,5). Das gelernte k von ATC ist bei n = 40 in allen vier Familien im Median größer als bei n = 10 (Median des gelernten k für E / M / W / S: bei n = 10 gleich 1 / 1 / 0,75 / 0,75, bei n = 40 gleich 2 / 2 / 1 / 1); gemessen sind nur zwei Auftragszahlen mit einem Gitter aus 11 Werten, ein Verlauf ist das nicht. Warum GP im Regime groß gewinnt, ist nicht gemessen. Auf dem Training gewinnt die Suche häufiger als auf dem Test (klein 84 gegen 29 %, groß 89 gegen 79 % der Läufe). Die Zahlen gelten für diese Umsetzung und diese vier Familien; sie sind kein Urteil über Genetische Programmierung oder Hyperheuristiken allgemein.

### Welche Zahl prüft welcher Test

| Zahl | Test | Art |
|---|---|---|
| Zählungen besser / gleich / schlechter, Anteile, Mediane, ρ, exp-Zählungen, Nachbarschaft, Tiefenreihe | `tests/test_claims.py` | exakt aus den eingefrorenen Einzelwerten in `data/` neu zusammengefasst |
| p-Werte der Entscheidungsregel | `tests/test_oracle_wilcoxon.py`, `test_claims.py::test_d1_gegen_scipy` | eigener exakter Test gegen scipy |
| Eingefrorene Läufe selbst | `tests/test_frozen_band.py` | drei Läufe je Regime bei 1 000 Auswertungen neu gerechnet, als Band (gleicher Baum: Trainingssumme auf 1e-9; sonst Regret innerhalb eines Prozentpunkts) |
| Referenzen im Regime klein | `tests/test_frozen_band.py`, `test_oracle_referenz.py` | exakt neu gerechnet (Ganzzahlen) |
| Handbeispiel (48, 54, 55, 69, 76; ATC-Baum 14 Knoten, Tiefe 5; Faktoren 91, 364, 1 455) | `tests/test_algorithm.py`, `test_oracle_baum.py`, `test_evaluation.py` | exakt |
| Messung dieser README, nicht im Test | die vollständigen Reihen bei 16 000 Auswertungen (ein Test rechnet nur den Ausschnitt bei 1 000 neu); die Eichung der Referenz bei n = 20 (im Test nur aus der Datei gelesen) | – |

## Ehrliche Grenzen

- **Eine Aufgabe, vier erzeugte Familien, zwei Auftragszahlen.** Mehrere Maschinen, Freigabezeiten, Stochastik und andere Gewichte sind nicht gemessen.
- **Eigene GP-Umsetzung** mit festen Einstellungen (Population 50, Tiefengrenze 6, 20 Trainingsinstanzen). Größere Populationen, andere Operatoren, ATC als fertiger Baustein, andere Fitness, das Vereinfachen der Bäume nach der Suche: nicht gemessen. Kein Vergleich mit irace, HyFlex oder einer GP-Bibliothek, kein Sprachmodell.
- **Test auf derselben Verteilung.** Ob eine Regel auf einer anderen Familie oder Auftragszahl hält, zeigt diese Demo nicht; nur die Zeile „Population gegen einfache Suche“ testet auch auf anderen Familien und Auftragszahlen, dort aber GP gegen die einfache Suche, nicht gegen ATC(k) (die Daten dafür liegen in den JSON-Dateien; das Stück „Auf fremden Instanzen“ der Linie wertet sie aus).
- **Regime groß:** die Referenz ist nicht bewiesen optimal, der Regret dort eine Untergrenze; (1+1)-Suche, Zufallssuche und GP mit exp sind dort nicht gemessen.
- **Regret als Verhältnis der Summen:** einzelne teure Instanzen können ihn bestimmen (in groß W ist die Summe der Referenz über 80 Instanzen nur 28 922). Die App zeigt deshalb zusätzlich den Median des Regrets je Instanz und den Anteil der Testinstanzen, auf denen die Regel höchstens so viel kostet wie ATC(k).
- **Statistik:** 20 Läufe je Zelle teilen sich dieselben Testinstanzen; die Streuung der Testinstanzen steckt nicht in den Läufen. Kein Ausgleich für Mehrfachvergleiche; „gleich“ heißt nicht entschieden, nicht gleich gut; das Urteil für groß E liegt mit −1,16 Prozentpunkten nahe an der Schwelle von einem Prozentpunkt.
- **ATC mit k aus 11 Werten.** Ein feineres Gitter ist nicht gemessen. Die ATC-Formel ist die Einmaschinenform der Regel, die Vepsalainen und Morton (1987) zugeschrieben wird (zitiert nach Martins 2023; der Aufsatz von 1987 ist nicht selbst gelesen).
- **Auswertungen als Zähleinheit:** Knotenauswertungen sind eine Formel (Knoten × Instanzen × n(n+1)/2), keine Messung; Rechenzeiten nennt die Demo nicht.

## Quellen

Burke, Gendreau, Hyde, Kendall, Ochoa, Özcan, Qu (2013), „Hyper-heuristics: a survey of the state of the art“, Journal of the Operational Research Society 64(12), S. 1695 bis 1724 (Einordnung: Erzeugung, konstruktiv, offline). Branke, Nguyen, Pickardt, Zhang (2016), „Automated design of production scheduling heuristics: a review“, IEEE Transactions on Evolutionary Computation 20(1), S. 110 bis 124 (Training und Test trennen; begrenzte Gültigkeit gleicher Auswertungszahlen). Die ATC-Regel wird Vepsalainen und Morton (1987), „Priority rules for job shops with weighted tardiness costs“, Management Science 33(8), S. 1035 bis 1047, zugeschrieben (zitiert nach A. S. M. Martins, „Backward Scheduling Constructive Heuristics for the Single Machine Weighted Tardiness Scheduling Problem“, Masterarbeit 2023; der Aufsatz von 1987 ist nicht selbst gelesen). T. E. Morton und R. M. V. Rachamadugu (1982), „Myopic Heuristics for the Single Machine Weighted Tardiness Problem“, CMU-RI-TR-83-9, Carnegie-Mellon University, beschreiben schon eine exponentielle Form mit einem Einstellwert k und der mittleren Dauer (dort Variante H3, mit k im Zähler statt wie hier im Nenner). Zhang u. a. (2024), arXiv 2407.10873 (Basislinien bei der Heuristiksuche mit Sprachmodellen). Titel und Seitenangaben stehen auch im Expander „📐 Mathematische Formulierung“ der App.

## Tests

235 Tests (`pytest tests/`): Handbeispiel und Kern (`test_algorithm.py`, `test_tree.py`, `test_scenario.py`, `test_evaluation.py`), sieben Orakel mit unabhängigem Rechenweg (`test_oracle_*.py`: Teilmengen-Rekursion gegen Aufzählung, Einplanen gegen eine skalare Fassung mit Brüchen, Baum-Auswerter gegen einen Skalar-Interpreter, Zählung und Invarianten der Suche, Referenz gegen Optimum, Wilcoxon und Spearman gegen scipy), Eigenschaften (`test_properties.py`: Smith, Jackson, Skalierung), Verdikte mit jeder Schwelle (`test_verdicts.py`), eingefrorene Reihen (`test_frozen.py`, `test_frozen_band.py`), README-Zahlen (`test_claims.py`), Oberfläche (`test_app.py`, `test_layout.py`, `test_presets.py`, `test_hidden_widget_state.py`, `test_footer.py`), Randfälle, Kopier-Test des Zufallsgenerators und Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `prg_rng.py` | Zufallsgenerator SplitMix64 (wörtliche Kopie der Portfolio-Vorlage) |
| `prg_scenario.py` | Familien, Regime, Zufallsströme, Instanzerzeuger, Handbeispiele |
| `prg_algorithm.py` | Kosten, Einplanen mit Regel, SPT, EDD, WSPT, MDD, ATC(k), k einstellen |
| `prg_tree.py` | Rechenbäume: Auswertung, Text, Erzeugung, Kreuzung, Mutation, ATC als Baum |
| `prg_search.py` | Bewerter mit Zählung, Zufallssuche, (1+1)-Suche, GP |
| `prg_exact.py` | exaktes Optimum, Aufzählung, Referenz für große n |
| `prg_evaluation.py` | Regret, Ähnlichkeit, Entscheidungsregel, Nachbarschaft, Verdikte |
| `prg_measure.py` | ein Lauf als Datensatz (für eingefrorene Reihen, Tests und App) |
| `prg_frozen.py` | eingefrorene Reihen laden, prüfen, zusammenfassen |
| `prg_constants.py`, `prg_presets.py`, `prg_layout.py`, `prg_visualization.py` | Regler-Grenzen und Presets, Permalink, fester Kopf, Plotly-Abbildungen |
| `data/prg_*.json` | Referenzen, Läufe (klein, groß), Tiefenreihe, Nachbarschaft |
| `tools/prg_make_*.py`, `tools/prg_bericht.py` | erzeugen die Dateien in `data/` bzw. drucken alle Zählungen daraus |
| `tests/` | siehe oben |

## Bewusst nicht enthalten

- Eine zweite parametrische Regel (in der Vormessung geprüft, ohne Gewinn; die Formel war nicht aus der Quelle gelesen).
- Vereinfachen der Bäume nach der Suche, Abstimmen der GP-Einstellungen, GP-Bibliotheken.
- Wechsel der Verteilung und der Trainingsmenge (eigenes Stück der Linie), Sprachmodelle als Erzeuger (eigenes Stück der Linie).
- Mehrere Maschinen, Freigabezeiten, dynamische Einplanung, Simulation als Fitness, mehrere Ziele.
- PDF-Export.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Hyperheuristiken: Auswählen und Erzeugen](https://sebastianhanisch.net/konzepte-hyperheuristiken.html).
