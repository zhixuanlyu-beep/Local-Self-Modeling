"""Geometric check of common histories without using a proposed analytic boundary.

Backward search gives nature a stronger requirement: choose both latent states
on line, before seeing any future controls. All vertices are rational.
"""
from fractions import Fraction as F
from itertools import product

from .cross_mechanism_holdout import clip, hull


def cut(poly, u, v, level):
    """Intersect with u*x+v*y <= level, including points and line segments."""
    if not poly:
        return []
    values = [u*x+v*y-level for x, y in poly]
    if max(values) <= 0:
        return poly
    if min(values) > 0:
        return []
    points = []
    for i, value in enumerate(values):
        if value <= 0:
            points.append(poly[i])
        other = values[i-1]
        if (other < 0 < value) or (value < 0 < other):
            fraction = F(value, value-other)
            points.append(tuple(x+(y-x)*fraction for x, y in zip(poly[i], poly[i-1])))
    return hull(points)


def halfplanes(poly):
    """Closed convex hull as half spaces, with an explicit degenerate case."""
    if not poly:
        raise ValueError("cannot form halfplanes of empty hull")
    if len(poly) <= 2:
        for u, v in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yield u, v, max(u*x+v*y for x, y in poly)
    if len(poly) >= 2:
        for i, (x, y) in enumerate(poly):
            x0, y0 = poly[i-1]
            u, v = y-y0, x0-x
            yield u, v, u*x+v*y


def expand(poly, p):
    if not p:
        return poly
    return hull((x+w, y+v) for x, y in poly for w, v in product((-p, p), repeat=2))


def forward(laws, word, p, s):
    """Propagate all latent state pairs consistent with one common output prefix."""
    (a, b), (c, d) = laws
    poly = [(F(0), F(0))]
    for control in word:
        poly = expand([(a*x+b*control, c*y+d*control) for x, y in poly], p)
        # A zero slope can collapse a full polygon to a line.
        if not p:
            poly = hull(poly)
        poly = clip(clip(poly, 1, s), -1, s)
        if not poly:
            break
    return poly


def backward(laws, h, p, s):
    """Return one common-history viability polygon per time, or [] at failure."""
    (a, b), (c, d) = laws
    mx = my = F(0)
    layers = []
    for _ in range(h+1):
        # The two coordinate bounds contain every path from zero. They also make
        # the reverse computation finite when the plant slopes are identical.
        poly = hull(product((-mx, mx), (-my, my)))
        layers.append(cut(cut(poly, 1, -1, 2*s), -1, 1, 2*s))
        mx, my = abs(a)*mx+abs(b)+p, abs(c)*my+abs(d)+p
    for t in reversed(range(h)):
        poly = layers[t]
        # Disturbances may be chosen AFTER an input. For each half space of the
        # expanded future set intersect its preimages under both extreme inputs.
        for u, v, level in halfplanes(expand(layers[t+1], p)):
            poly = cut(poly, a*u, c*v, level-abs(b*u+d*v))
            if not poly:
                return []
        layers[t] = poly
    return layers


def shared_history(laws, layers, p, s, policy):
    """Drive an adaptive controller through a common tape, checking the original laws."""
    if not layers or (0, 0) not in layers[0]:
        raise ValueError("initial pair not viable")
    x, y = F(0), F(0)
    reports, rows = [], []
    for viable in layers[1:]:
        u = policy(tuple(reports))
        if abs(u) > 1:
            raise ValueError("control out of bounds")
        tx, ty = [a*z+b*u for (a, b), z in zip(laws, (x, y))]
        possible = viable
        for ax, ay, level in ((1, 0, tx+p), (-1, 0, p-tx), (0, 1, ty+p), (0, -1, p-ty)):
            possible = cut(possible, ax, ay, level)
        if not possible:
            raise ValueError("missing common continuation")
        x, y = min(possible)
        reported = (x+y)/2
        if abs(x-tx) > p or abs(y-ty) > p or max(abs(reported-x), abs(reported-y)) > s:
            raise ValueError("illegal disturbance")
        reports.append(reported)
        rows.append((u, x, y, reported))
    return rows
