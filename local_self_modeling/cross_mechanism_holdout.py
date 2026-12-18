"""Exact rational set propagation for the structural holdout."""
from fractions import Fraction as F
from itertools import product
from random import Random
from hashlib import sha256
from pathlib import Path

from .composition_delivery_feedback import game
from .irreversible_certification import certificate

A, B = (F(1, 3), F(1, 4)), (F(2, 3), F(3, 4))


def hull(points):
    def turn(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

    def chain(seq):
        out = []
        for p in seq:
            while len(out) > 1 and turn(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out

    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    return chain(pts)[:-1] + chain(reversed(pts))[:-1]


def clip(poly, sign, radius):
    """Intersect a closed polygon (possibly a segment) with sign*(x-y) <= 2r."""
    cut = []
    for i, p in enumerate(poly):
        q = poly[i-1]
        d = sign*(p[0]-p[1])-2*radius
        e = sign*(q[0]-q[1])-2*radius
        if d <= 0:
            cut.append(p)
        if d*e < 0:
            cut.append(tuple(x+d*(y-x)/(d-e) for x, y in zip(p, q)))
    return hull(cut)


def compatible(word, process, sensor):
    poly = [(F(0), F(0))]
    for u in word:
        poly = hull((A[0]*x + A[1]*u + w, B[0]*y + B[1]*u + v)
                    for x, y in poly for w, v in product((-process, process), repeat=2))
        for sign in (-1, 1):
            poly = clip(poly, sign, sensor)
        if not poly:
            return False
    return True


def threshold(h, process, sensor):
    a, b = [sum(gain**j for j in range(h)) for gain, _ in (A, B)]
    return (B[1]*b - A[1]*a)/(process*(a+b)+2*sensor)


def path_edge(h):
    a, b = A
    c, d = B
    t = sum(c**j for j in range(h-1))
    return (d-b+(c-a)*d*t)/(2+(c-a)*t)


def continuous(repair=False):
    records = []
    for h in range(1, 9 if repair else 6):
        for process, sensor in ((1, 0), (0, 1), (1, 1)):
            if repair and sensor:
                continue
            edge = path_edge(h) if repair else threshold(h, process, sensor)
            counts = []
            for delta in (-1, 0, 1):
                e = edge + F(delta, 10**6)
                winners = [word for word in product((-1, 1), repeat=h)
                           if not compatible(word, process*e, sensor*e)]
                counts.append(len(winners))
            records.append(dict(h=h, process=process, sensor=sensor, edge=str(edge),
                                below_at_above=counts, agrees=counts[0] > 0 and counts[1:] == [0, 0]))
    return records


def structural():
    rng = Random(47021)

    def draw(n):
        return tuple(rng.randrange(n) for _ in range(2*n)), tuple(
            rng.randrange(2) for _ in range(2*n)), 0

    menu = ((0, 0, 1), (1, 1, 0))
    panel = [(draw(3), draw(4)) for _ in range(64)]
    predicted = [[certificate(pair, menu, f)["depth"] for f in range(3)] for pair in panel]
    observed = [[game(pair, menu, f)[0] for f in range(3)] for pair in panel]
    return dict(menu=menu, laws=panel, predicted=predicted, observed=observed,
                disagreements=sum(a != b for x, y in zip(predicted, observed) for a,b in zip(x,y)))


def study(plan, **_):
    protocol = Path(__file__).resolve().parents[1] / "experiments/process-history-repair.json"
    return dict(finite=structural(), continuous=continuous(), process_repair=continuous(True),
                repair_sha256=sha256(protocol.read_bytes()).hexdigest())
