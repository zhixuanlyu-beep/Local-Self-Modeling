"""Sharp mixed-noise identification radius for two ordered scalar laws."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from itertools import combinations_with_replacement, product

from .paired_viability import backward, forward, shared_history

BASE = ((F(1, 3), F(1, 4)), (F(2, 3), F(3, 4)))


def boundary(laws, h, process, sensor):
    """Return critical radius, first maximizing cut (0 for endpoint), endpoint only."""
    (a, b), (c, d) = laws
    if not (0 <= a <= c and 0 <= b <= d and d > 0 and type(h) is int and h > 0
            and min(process, sensor) >= 0 and process+sensor > 0):
        raise ValueError("need ordered positive-response laws, horizon and a nonzero noise scale")
    sa, sc = F(0), F(0)
    terms = []
    for _ in range(h):
        sa, sc = 1+a*sa, 1+c*sc
        terms.append((d*sc-b*sa, sa+sc))
    gap, noise = terms[-1]
    ratios = [gap/(process*noise+2*sensor)]
    for t, (early_gap, early_noise) in enumerate(terms[:-1], 1):
        r = a**(h-t)
        ratios.append((gap-r*early_gap) / (process*(noise-r*early_noise)+2*sensor*(1+r)))
    edge = max(ratios)
    return edge, ratios.index(edge), ratios[0]


def radii(edge, offset):
    if edge > 0:
        yield max(F(0), edge-offset)
    yield edge
    yield edge+offset


def scalar_checks(item):
    laws, scales, horizons, offset = item
    rows = []
    for (process, sensor), h in product(scales, horizons):
        edge, cut, endpoint = boundary(laws, h, process, sensor)
        history = []
        for radius in radii(edge, offset):
            p, s = process*radius, sensor*radius
            fixed = bool(forward(laws, [1]*h, p, s))
            viable = bool(backward(laws, h, p, s))
            history.append([int(fixed), int(viable)])
        rows.append([str(edge), cut, str(endpoint), history])
    return rows


def all_words(scales, offset):
    result = []
    for (process, sensor), h in product(scales, range(1, 8)):
        edge, _, _ = boundary(BASE, h, process, sensor)
        counts = []
        for e in radii(edge, offset):
            count = sum(not forward(BASE, word, process*e, sensor*e)
                        for word in product((-1, 1), repeat=h))
            counts.append(count)
        result.append([h, str(process), str(sensor), str(edge), counts])
    return result


def illustrative():
    edge, _, _ = boundary(BASE, 2, F(1), F(1, 64))
    p, s = edge, edge/64
    layers = backward(BASE, 2, p, s)
    same = shared_history(BASE, layers, p, s, lambda _: 1)
    flip = shared_history(BASE, layers, p, s, lambda r: 1 if not r else -1 if r[-1] > 0 else 1)
    crossing = ((F(0), F(1)), (F(1, 2), F(3, 4)))
    outside = [bool(forward(crossing, (1, u), F(1, 32), F(3, 16))) for u in (1, -1)]
    return dict(same=[list(map(str, v)) for v in same], flip=[list(map(str, v)) for v in flip],
                crossing_compatible=outside)


def study(plan, **_):
    slopes, gains = [list(map(F, plan[key])) for key in ("slopes", "gains")]
    scales = [tuple(map(F, row)) for row in plan["scales"]]
    horizons, offset = plan["horizons"], F(plan["offset"])
    laws = [((a, b), (c, d)) for a, c in combinations_with_replacement(slopes, 2)
            for b, d in combinations_with_replacement(gains, 2) if d]
    inputs = [(pair, scales, horizons, offset) for pair in laws]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(scalar_checks, inputs))
    checked = missed = different = 0
    for group in rows:
        for edge, cut, endpoint, checks in group:
            checked += len(checks)
            missed += int(F(edge) > F(endpoint))
            different += sum((a, b) != (i >= len(checks)-2,)*2 for i, (a, b) in enumerate(checks))
    return dict(ordered_laws=[[[str(a), str(b)] for a, b in pair] for pair in laws],
                rows=rows, endpoint_underestimates=missed, disagreements=different,
                radius_tests=checked, exhaustive_words=all_words(scales, offset),
                illustration=illustrative())
