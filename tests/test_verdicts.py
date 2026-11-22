"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, keine Seeds. Geprüft werden die Grenzen inklusiv und exklusiv,
die Nenner-0-Zweige und jede genannte Zahl."""

import prg_evaluation as ev


# ---------------------------------------------------------------- verdict_lauf
def test_lauf_success_nennt_alle_zahlen():
    kind, text = ev.verdict_lauf(22091.0, 22911.0, 5.0, 10.52, 1000, 1.5, 200)
    assert kind == "success"
    for teil in ("1 000 Auswertungen", "ATC(k = 1,50)", "22 091 gegen 22 911", "200 zurückgehaltenen Instanzen", "Regret 5,00 % gegen 10,52 %",
                 "das 90,9-Fache", "(1 000 gegen 11)", "Ein Lauf ist kein Urteil"):
        assert teil in text, teil


def test_lauf_schwellen_plus_minus_ein_prozentpunkt_inklusive():
    assert ev.verdict_lauf(90.0, 100.0, 4.0, 5.0, 1000, 1.0)[0] == "success"          # Delta = -1,0 genau
    assert ev.verdict_lauf(90.0, 100.0, 4.01, 5.0, 1000, 1.0)[0] == "info"            # Delta = -0,99
    kind, text = ev.verdict_lauf(90.0, 100.0, 6.0, 5.0, 4000, 1.0)                    # Delta = +1,0 genau
    assert kind == "warning" and "aber nicht (Regret 6,00 % gegen 5,00 %)" in text and "das 363,6-Fache" in text
    kind, text = ev.verdict_lauf(90.0, 100.0, 5.99, 5.0, 1000, 1.0)                   # Delta = +0,99
    assert kind == "info" and "kein Unterschied von mindestens einem Prozentpunkt" in text


def test_lauf_trainingssumme_nicht_unterboten():
    kind, text = ev.verdict_lauf(100.0, 100.0, 1.0, 5.0, 500, 2.0)                    # gleich ist nicht "unter"
    assert kind == "info" and "erreicht die Regel die Trainingssumme von ATC(k = 2,00) nicht (100 gegen 100)" in text and "500 Auswertungen" in text
    assert "ATC(k) kostet 11 Auswertungen" in text
    assert ev.verdict_lauf(101.0, 100.0, 1.0, 5.0, 500, 2.0)[0] == "info"
    assert ev.verdict_lauf(99.0, 100.0, 1.0, 5.0, 500, 2.0)[0] == "success"


def test_lauf_nenner_null_zweige():
    assert ev.verdict_lauf(90.0, 100.0, 1.0, 5.0, 0, 1.0) == ev.NO_DATA
    # Reue von ATC = 0: keine Prozentangabe gegen ATC, sondern die Differenz der Kosten
    kind, text = ev.verdict_lauf(90.0, 100.0, 2.0, 0.0, 1000, 1.0, 200, 1234.0, 1200.0)
    assert kind == "info" and "trifft ATC(k) die Referenz genau" in text and "kostet dort 34 mehr (Summe 1 234 gegen 1 200)" in text


# ---------------------------------------------------------------- verdict_kosten
def test_kosten_arten_und_zahlen():
    kind, text = ev.verdict_kosten(1, 4, 3, 8, 16000, 8, 8)
    assert kind == "info"                                                             # 2 * 1 < 8
    for teil in ("16 000 Auswertungen", "das 1 455-Fache der 11", "in 1 von 8 Zellen besser", "in 4 gleich", "in 3 schlechter", "je 20 Läufe",
                 "mindestens 15 von 20 Läufen", "in 8 von 8 Zellen besser", "Tiefengrenze 6, 20 Trainingsinstanzen"):
        assert teil in text, teil
    assert ev.verdict_kosten(0, 2, 6, 8, 1000, 3, 8)[0] == "warning" and "das 91-Fache" in ev.verdict_kosten(0, 2, 6, 8, 1000, 3, 8)[1]
    assert "das 364-Fache" in ev.verdict_kosten(0, 3, 5, 8, 4000, 6, 8)[1]
    assert ev.verdict_kosten(4, 2, 2, 8, 16000, 8, 8)[0] == "success"                 # 2 * 4 = 8: nicht mehr "info"
    assert ev.verdict_kosten(3, 3, 2, 8, 16000, 8, 8)[0] == "info"                    # 2 * 3 < 8
    assert ev.verdict_kosten(0, 0, 0, 0, 16000, 0, 0) == ev.NO_DATA and ev.verdict_kosten(1, 0, 0, 1, 0, 0, 1) == ev.NO_DATA


# ---------------------------------------------------------------- verdict_lesen
def test_lesen_drei_zweige():
    rhos = {"SPT": 0.41, "EDD": 0.47, "WSPT": 0.69, "MDD": 0.52, "ATC": 0.93}
    kind, text = ev.verdict_lesen(rhos, False)
    assert kind == "info" and "ähneln ATC (ρ = 0,930, höher als gegen WSPT mit 0,690)" in text and "enthält der Baum nicht" in text
    kind, text = ev.verdict_lesen(rhos, True)
    assert kind == "success" and "enthält exp mit dem Schlupf darunter" in text
    kind, text = ev.verdict_lesen(dict(rhos, ATC=0.89), True)                         # unter der Schwelle 0,9
    assert kind == "info" and "ähnelt die Regel ATC nicht" in text and "ρ gegen ATC = 0,890" in text and "größtes ρ = 0,890 gegen ATC" in text
    assert ev.verdict_lesen(dict(rhos, ATC=0.9), False)[1].startswith("Die Folgen der Regel ähneln ATC")       # 0,9 zählt (>=)
    kind, text = ev.verdict_lesen(dict(rhos, ATC=0.95, EDD=0.96), False)             # eine andere Regel liegt näher
    assert "ähnelt die Regel ATC nicht" in text and "größtes ρ = 0,960 gegen EDD" in text
    assert "ähnelt die Regel ATC nicht" in ev.verdict_lesen(dict(rhos, ATC=0.95, EDD=0.95), False)[1]          # Gleichstand reicht nicht (>)
    assert ev.verdict_lesen({}, False) == ev.NO_DATA


def test_exp_form():
    kind, text = ev.verdict_exp_form(7, 160, "alle 8 Zellen")
    assert kind == "info" and "enthalten 7 von 160 Endbäumen exp mit dem Schlupf darunter (alle 8 Zellen)" in text
    assert ev.verdict_exp_form(0, 0, "x") == ev.NO_DATA


# ---------------------------------------------------------------- verdict_suche
def test_suche_beide_zweige_und_zahlen():
    kind, text = ev.verdict_suche(0, 96, 0, 51, 45, 0, 96, 16000)
    assert kind == "info" and "in 0 von 96 Zellen besser, 96 gleich, 0 schlechter" in text and "gegen die Zufallssuche in 51 besser, 45 gleich, 0 schlechter" in text
    assert "kein Unterschied zu sehen" in text and "kein Sprachmodell" in text and "16 000 Auswertungen" in text
    kind, text = ev.verdict_suche(2, 93, 1, 51, 45, 0, 96, 4000)
    assert "zeigt sich in 3 von 96 Zellen ein Unterschied" in text and "kein Unterschied zu sehen" not in text
    assert ev.verdict_suche(0, 0, 0, 0, 0, 0, 0, 1000) == ev.NO_DATA


# ---------------------------------------------------------------- verdict_nachbarschaft, verdict_impfung, verdict_tiefe, verdict_hand
def test_nachbarschaft_zahlen():
    kind, text = ev.verdict_nachbarschaft(10000, 82, 1050, 8868, 37)
    assert kind == "info" and "Von 10 000 Mutanten" in text and "verbessern 82 (0,8 %)" in text and "1 050 lassen sie unverändert" in text
    assert "8 868 verschlechtern sie" in text and "verbessern 37 auch die Testsumme" in text
    assert ev.verdict_nachbarschaft(0, 0, 0, 0, 0) == ev.NO_DATA


def test_impfung_zahlen():
    kind, text = ev.verdict_impfung(99.4, 2, 8, 3, 16000)
    assert kind == "info" and "in 99 % der Läufe" in text and "in 2 von 8 Zellen besser als ATC(k)" in text and "in 3 von 8 besser als GP ohne Startbaum" in text
    assert "16 000 Auswertungen" in text
    assert ev.verdict_impfung(50.0, 0, 0, 0, 16000) == ev.NO_DATA


def test_tiefe_zahlen():
    zeilen = [{"dmax": 3, "nodes": [9, 11, 9, 10], "q_test": [1.013, 1.095, 1.19, 1.111], "over_w": 0.016},
              {"dmax": 6, "nodes": [19, 25, 21, 27], "q_test": [0.998, 1.038, 1.132, 1.076], "over_w": 0.112},
              {"dmax": 9, "nodes": [34, 43, 34, 40], "q_test": [1.004, 1.022, 1.181, 1.036], "over_w": 0.173}]
    kind, text = ev.verdict_tiefe(zeilen)
    assert kind == "info"
    for teil in ("Tiefengrenze 3", "9 bis 11 Knoten", "von 1,013 bis 1,190", "Tiefengrenze 9 34 bis 43 Knoten", "1,004 bis 1,181", "+0,016, +0,112, +0,173 bei Tiefe 3, 6, 9"):
        assert teil in text, teil
    assert ev.verdict_tiefe(zeilen[:1]) == ev.NO_DATA


def test_hand_nennt_kosten_und_optimum_und_keine_suche():
    kind, text = ev.verdict_hand({"SPT": 76.0, "EDD": 54.0, "WSPT": 55.0, "MDD": 69.0, "ATC(k = 1)": 48.0}, 48.0)
    assert kind == "info" and "ATC(k = 1) 48, EDD 54, WSPT 55, MDD 69, SPT 76" in text and "das Optimum ist 48 (erreicht von ATC(k = 1))" in text
    assert "keine Suche" in text and "kein Befund" in text
    assert "von keiner der Regeln erreicht" in ev.verdict_hand({"SPT": 76.0}, 48.0)[1]
    assert ev.verdict_hand({}, 48.0) == ev.NO_DATA
