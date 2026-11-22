"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import plotly.graph_objects as go

import prg_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _steps(points, key="train"):
    """Treppenkurve: bester Wert nach B Auswertungen."""
    return [pt["B"] for pt in points], [pt[key] for pt in points]


def build_curve(points, atc_train: float, k: float, fixed_train: dict, marked_b: int | None = None, name: str = "gefundene Regel"):
    """Beste Trainingssumme über den Auswertungen, mit waagerechten Linien für ATC(k) und die vier festen Regeln."""
    xs, ys = _steps(points)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_RULE, width=3, shape="hv"), name=name,
                             hovertemplate="%{x} Auswertungen: Trainingssumme %{y:.0f}<extra></extra>"))
    x0, x1 = 0, xs[-1]
    fig.add_trace(go.Scatter(x=[x0, x1], y=[atc_train, atc_train], mode="lines", line=dict(color=C.COLOR_ATC, width=2, dash="dash"),
                             name=f"ATC(k = {str(k).replace('.', ',')}), 11 Auswertungen", hovertemplate="ATC(k): %{y:.0f}<extra></extra>"))
    top = max(max(ys), atc_train)
    for rule, value in fixed_train.items():
        fig.add_trace(go.Scatter(x=[x0, x1], y=[value, value], mode="lines", line=dict(color=C.COLOR_FIXED[rule], width=1.5, dash="dot"), name=rule,
                                 hovertemplate=rule + ": %{y:.0f}<extra></extra>"))
    if marked_b is not None:
        y = next(pt["train"] for pt in points if pt["B"] == marked_b)
        fig.add_trace(go.Scatter(x=[marked_b], y=[y], mode="markers", marker=dict(color=C.COLOR_RULE, size=12, symbol="diamond", line=dict(color="white", width=1)),
                                 name="gewählte Generation", hovertemplate="%{x} Auswertungen: %{y:.0f}<extra></extra>"))
    low = min(min(ys), atc_train)
    fig.update_yaxes(title_text="beste Trainingssumme Σ wT (20 Instanzen)", range=[low * 0.95, min(top * 1.08, low * 2.6)])
    fig.update_xaxes(title_text="Auswertungen", range=[0, x1 * 1.02])
    return _base(fig, 420)


def build_methods(runs: dict, atc_train: float, k: float):
    """Drei Verfahren mit demselben Zufalls-Seed: beste Trainingssumme über den Auswertungen."""
    fig = go.Figure()
    lows, x1 = [atc_train], 0
    for method, points in runs.items():
        xs, ys = _steps(points)
        x1 = max(x1, xs[-1])
        lows.append(min(ys))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_METHOD[method], width=3, shape="hv"), name=C.METHOD_LABELS[method],
                                 hovertemplate="%{x} Auswertungen: %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, x1], y=[atc_train, atc_train], mode="lines", line=dict(color=C.COLOR_ATC, width=2, dash="dash"),
                             name=f"ATC(k = {str(k).replace('.', ',')})", hovertemplate="ATC(k): %{y:.0f}<extra></extra>"))
    low = min(lows)
    fig.update_yaxes(title_text="beste Trainingssumme Σ wT", range=[low * 0.95, low * 2.6])
    fig.update_xaxes(title_text="Auswertungen", range=[0, x1 * 1.02])
    return _base(fig, 380)


def build_gantt(p, d, sequences: dict):
    """Reihenfolgen als Balken über der Zeit, eine Zeile je Regel; verspätete Aufträge haben einen roten Rand. `sequences`: Name -> Folge."""
    fig = go.Figure()
    names = list(sequences)
    for row, name in enumerate(names):
        t = 0
        for j in sequences[name]:
            late = t + p[j] > d[j]
            fig.add_trace(go.Bar(
                x=[p[j]], y=[name], base=[t], orientation="h", marker=dict(color=C.COLOR_JOBS[j % len(C.COLOR_JOBS)], line=dict(color=C.COLOR_LATE if late else "white", width=3 if late else 1)),
                text=[f"{j}"], textposition="inside", insidetextanchor="middle", showlegend=False,
                hovertemplate=f"Auftrag {j}: Start {t}, Ende {t + p[j]}, Frist {d[j]}" + (f", Verspätung {t + p[j] - d[j]}" if late else ", pünktlich") + "<extra></extra>"))
            t += p[j]
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Zeit", range=[0, sum(p) * 1.02])
    fig.update_yaxes(autorange="reversed")
    return _base(fig, 60 + 46 * len(names))


def log_histogram(ratios, lo: float = 0.8, hi: float = 20.0, bins: int = 28):
    """Zählung der Verhältnisse in logarithmischen Klassen zwischen lo und hi; Werte außerhalb zählen in die Randklassen. Rückgabe (Mitten, Zahlen, Kanten)."""
    edges = [lo * (hi / lo) ** (i / bins) for i in range(bins + 1)]
    counts = [0] * bins
    llo, span = math.log(lo), math.log(hi / lo)
    for r in ratios:
        i = int((math.log(max(r, 1e-12)) - llo) / span * bins) if r > 0 else 0
        counts[min(max(i, 0), bins - 1)] += 1
    mids = [math.sqrt(edges[i] * edges[i + 1]) for i in range(bins)]
    return mids, counts, edges


def build_histogram(ratios):
    """Verhältnis Trainingssumme Mutant / ATC-Baum, logarithmische Achse; links von 1 liegen die verbessernden Mutanten."""
    mids, counts, edges = log_histogram(ratios)
    colors = [C.COLOR_RULE if edges[i + 1] <= 1.0 else (C.COLOR_FIXED["SPT"] if edges[i] < 1.0 else C.COLOR_ATC) for i in range(len(mids))]
    fig = go.Figure(go.Bar(x=mids, y=counts, width=[edges[i + 1] - edges[i] for i in range(len(mids))], marker_color=colors,
                           hovertemplate="Verhältnis um %{x:.2f}: %{y} Mutanten<extra></extra>"))
    fig.add_vline(x=1.0, line=dict(color="black", width=1, dash="dash"))
    fig.update_xaxes(type="log", title_text="Trainingssumme Mutant / ATC-Baum (Klassen; über 20 in der letzten Klasse)", range=[math.log10(0.8), math.log10(20.0)])
    fig.update_yaxes(title_text="Mutanten")
    return _base(fig, 340)


def build_cells(rows, budget: int):
    """Median des Regrets je Zelle: gefundene Regel, ATC(k), beste feste Regel (logarithmische Achse, Prozent)."""
    labels = [f"{'groß' if r['regime'] == 'gross' else r['regime']} {r['fam']}" for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[max(100 * r["regret_med"], 0.01) for r in rows], name=f"GP, {budget} Auswertungen", marker_color=C.COLOR_RULE,
                         hovertemplate="%{x}: %{y:.2f} %<extra></extra>"))
    fig.add_trace(go.Bar(x=labels, y=[max(100 * r["atc_med"], 0.01) for r in rows], name="ATC(k), 11 Auswertungen", marker_color=C.COLOR_ATC,
                         hovertemplate="%{x}: %{y:.2f} %<extra></extra>"))
    fig.add_trace(go.Bar(x=labels, y=[max(100 * r["fixed"], 0.01) for r in rows], name="beste feste Regel im Nachhinein", marker_color=C.COLOR_FIXED["SPT"],
                         hovertemplate="%{x}: %{y:.2f} %<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(type="log", title_text="Regret in % (Median über 20 Läufe)")
    fig.update_xaxes(title_text="Zelle (Regime, Familie)")
    return _base(fig, 380)
