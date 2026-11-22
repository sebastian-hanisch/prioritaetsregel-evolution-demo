"""Unabhängige Rechenwege für die Orakel-Tests: reines Python mit Brüchen (`fractions`), ohne numpy und ohne Code der Demo."""

import itertools
import math
import random
from fractions import Fraction as Fr

FAMILIEN = {"E": (0.8, 0.2), "M": (0.5, 0.6), "W": (0.3, 0.6), "S": (0.5, 1.0)}


def kosten(p, w, d, folge):
    t = 0
    summe = 0
    for j in folge:
        t += p[j]
        summe += w[j] * max(0, t - d[j])
    return summe


def einplanen(p, w, d, prio):
    """prio(p, w, d, s, t, pb) -> Zahl; kleinster Wert zuerst, Gleichstand kleinster Index; pb = mittlere Dauer der Restmenge als Bruch."""
    rest = list(range(len(p)))
    t = 0
    folge = []
    while rest:
        pb = Fr(sum(p[j] for j in rest), len(rest))
        _, j = min(((prio(p[j], w[j], d[j], d[j] - t - p[j], t, pb), j) for j in rest), key=lambda x: (x[0], x[1]))
        folge.append(j)
        rest.remove(j)
        t += p[j]
    return folge


def optimum_aufzaehlung(p, w, d):
    return min(kosten(p, w, d, f) for f in itertools.permutations(range(len(p))))


def spt(p, w, d, s, t, pb):
    return p


def edd(p, w, d, s, t, pb):
    return d


def wspt(p, w, d, s, t, pb):
    return Fr(p, w)


def mdd(p, w, d, s, t, pb):
    return max(d, t + p)


def motiv(p, w, d, s, t, pb):
    return Fr(max(p, s), w)


def atc(k):
    def f(p, w, d, s, t, pb):
        return -(w / p) * math.exp(-max(s, 0) / (k * float(pb)))
    return f


def baum_wert(node, env):
    """Rekursiver Skalar-Interpreter (math): Blatt str oder Zahl, einstellig (op, kind), zweistellig (op, links, rechts)."""
    if isinstance(node, str):
        return env[node]
    if isinstance(node, (int, float)):
        return node
    op = node[0]
    if len(node) == 2:
        x = baum_wert(node[1], env)
        if op == "exp":
            try:
                return math.exp(x)
            except OverflowError:
                return math.inf
        if op == "neg":
            return -x
        raise ValueError(op)
    x, y = baum_wert(node[1], env), baum_wert(node[2], env)
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "/":
        return x / y if abs(y) > 1e-6 else 1.0
    if op in ("min", "max"):
        if x != x or y != y:          # nan bleibt nan (wie np.minimum und np.maximum)
            return math.nan
        return min(x, y) if op == "min" else max(x, y)
    raise ValueError(op)


def baum_regel(node):
    def f(p, w, d, s, t, pb):
        try:
            v = baum_wert(node, dict(p=float(p), w=float(w), d=float(d), s=float(s), t=float(t), pb=float(pb)))
        except OverflowError:
            v = math.inf
        return v if math.isfinite(v) else 1e300
    return f


def instanz(fam, n, r: random.Random):
    tau, beta = FAMILIEN[fam]
    p = [r.randint(1, 100) for _ in range(n)]
    w = [r.randint(1, 10) for _ in range(n)]
    total = sum(p)
    lo = max(round(total * (1 - tau - beta / 2)), 0)
    hi = round(total * (1 - tau + beta / 2))
    d = [r.randint(lo, hi) for _ in range(n)]
    return p, w, d
