"""Independent exact elimination and covers for frozen-action. No project imports."""
from argparse import ArgumentParser
from fractions import Fraction as F
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from math import gcd, lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/frozen-action.json.gz"


def demand(condition, why):
    if not condition:
        raise ValueError(why)


def insert(pool, raw, intercept, slope):
    """Store a dot product bound <= intercept + slope*e, with e nonnegative."""
    scale = gcd(*raw, intercept, slope) or 1
    lhs = tuple(x//scale for x in raw)
    intercept //= scale
    slope //= scale
    # Canonical orientation. Compare rhs/weight by exact integer products.
    weight = gcd(*lhs) or 1
    key = tuple(x//weight for x in lhs)
    old = pool.setdefault(key, [])
    if not any(key):
        if intercept < 0 and (not old or -old[0][0]*slope < -intercept*old[0][1]):
            old[:] = [(intercept, slope, weight)]
        return
    if any(u*weight <= intercept*w and v*weight <= slope*w for u, v, w in old):
        return
    old[:] = [(u, v, w) for u, v, w in old
              if not (u*weight >= intercept*w and v*weight >= slope*w)]
    old.append((intercept, slope, weight))


def report_system(laws, h, p, q):
    pool = {}
    for a, b in laws:
        for t in range(1, h+1):
            power, size = F(1), F(0)
            for s in reversed(range(t)):
                power *= a
                size += a**(t-1-s)
                value = b*size
                error = p*size + q*(1+(power if s else 0))
                multiple = lcm(power.denominator, value.denominator, error.denominator)
                row = [0]*h
                row[t-1] = multiple
                if s:
                    row[s-1] = -int(power*multiple)
                for sign in (1, -1):
                    insert(pool, [sign*v for v in row], sign*int(value*multiple), int(error*multiple))
    return pool


def eliminate(pool):
    """Fourier-Motzkin elimination of the last report, retaining the radius variable."""
    new = {}
    lower, upper = [], []
    for row, constraints in pool.items():
        for u, v, weight in constraints:
            lhs = tuple(x*weight for x in row[:-1])
            coeff = row[-1]*weight
            if coeff:
                (lower if coeff < 0 else upper).append((lhs, u, v, abs(coeff)))
            else:
                insert(new, lhs, u, v)
    for (x, a, b, c), (y, d, e, f) in product(lower, upper):
        insert(new, [f*r+c*s for r, s in zip(x, y)], f*a+c*d, f*b+c*e)
    return new


@lru_cache(maxsize=4096)
def critical(pair, h, p, q):
    pool = report_system(pair, h, p, q)
    for _ in range(h):
        pool = eliminate(pool)
    terms = pool.get((), [])
    demand(all(v > 0 or u >= 0 for u, v, w in terms), "infeasible at every radius")
    return max([F(0)]+[F(-u, v) for u, v, w in terms if v > 0])


def certify_curve(beta, pairs, case):
    """A cover and the same number of disjoint mandatory intervals prove optimality."""
    n = len(beta)
    indices = range(n)
    errors = {(y-x)/(x+y) for x, y in combinations_with_replacement(beta, 2)}
    errors |= {max(F(0), 1-x) for x in beta} | {F(1)}
    demand([F(row[0]) for row in case["thresholds"]] == sorted(errors), "thresholds")
    optima = [None]*n
    perfect = [None]*n
    for raw, points, packing in case["thresholds"]:
        t = F(raw)
        left = [(1-t)/x for x in beta]
        right = [min(F(1), (1+t)/x) for x in beta]
        demand(all(tuple(key) in pairs for key in packing), "pair outside the domain")
        if min(left) >= 0 and max(left) <= 1:
            # Perfect pre-cut identification. Cover the ordered singletons directly.
            first, used = 0, 0
            while first < n:
                value = left[first]
                while first < n and value <= right[first]:
                    first += 1
                used += 1
            for m in range(used, n+1):
                if perfect[m-1] is None:
                    perfect[m-1] = t
        if points is None:
            demand(len(packing) == 1, "empty-interval certificate")
            i, j = packing[0]
            demand(left[i] > right[j], "incorrect impossibility")
            continue
        code = list(map(F, points))
        demand(len(packing) == len(code) and all(0 <= u <= 1 for u in code), "code size")
        for i, j in pairs:
            demand(any(left[i] <= u <= right[j] for u in code), "missed history")
        disjoint = sorted((left[i], right[j]) for i, j in packing)
        demand(all(x[1] < y[0] for x, y in zip(disjoint, disjoint[1:])), "packing overlaps")
        for m in range(len(code), n+1):
            if optima[m-1] is None:
                optima[m-1] = t
    demand(optima == list(map(F, case["optimal"])), "optimal costs")
    strict = [m+1 for m in indices if optima[m] > max(perfect[m], optima[-1])]
    demand(strict == case["strict"], "incorrect penalty classification")
    for actual, reference in zip(optima, perfect):
        floor = optima[-1]
        demand(max(reference, floor) <= actual and
               actual*(1+reference*floor) <= reference+floor, "combined loss bound")


def finite(plan, data):
    panels = iter(data["panels"])
    totals = dict(pair_tests=0, finite_curves=0, thresholds=0, budgets=0, excess=0)
    for plants, h, scale in product(plan["finite_panels"], plan["probe_horizons"], plan["scales"]):
        laws = tuple(tuple(map(F, row)) for row in plants)
        saved = next(panels)
        demand(h == saved["horizon"] and scale == saved["scales"], "panel identity")
        p, q = map(F, scale)
        edges = {(i, j): critical((laws[i], laws[j]), h, p, q)
                 for i, j in combinations_with_replacement(range(len(laws)), 2)}
        knots = sorted(set(edges.values()))
        radii = sorted(knots+[(x+y)/2 for x, y in zip(knots, knots[1:])])
        demand(radii == [F(row["e"]) for row in saved["radii"]], "incomplete radii")
        for e, row in zip(radii, saved["radii"]):
            pairs = [key for key, minimum in edges.items() if minimum <= e]
            demand([tuple(v) for v in row["pairs"]] == pairs, "common histories")
            totals["pair_tests"] += len(edges)
            for length, case in zip(plan["response_lengths"], row["curves"], strict=True):
                beta = [b*sum(a**i for i in range(length)) for a, b in laws]
                certify_curve(beta, pairs, case)
                totals["finite_curves"] += 1
                totals["thresholds"] += len(case["thresholds"])
                totals["budgets"] += len(beta)
                totals["excess"] += len(case["strict"])
    demand(next(panels, None) is None and all(data[k] == v for k, v in totals.items()), "totals")
    return totals


def grid_ok(beta, distance, budget, t, strict):
    first, top = 0, len(beta)-1
    for _ in range(budget):
        lo, hi = first-1, top+1
        while hi > lo+1:
            mid = (lo+hi)//2
            slack = (1+t)*beta[first] - (1-t)*beta[mid]
            if slack > 0 or (not strict and slack == 0):
                lo = mid
            else:
                hi = mid
        if lo < first+distance:
            return False
        if lo == top:
            return True
        first = lo-distance+1
    return False


def reach(low, span, m, t):
    """Build an actual sequence of overlapping gain intervals."""
    x = low
    for _ in range(m):
        action = (1-t)/x
        end = (1+t)/action
        if end <= x+span:
            return end
        x = end-span
    return end


def continuum(plan, results):
    count = 0
    for inputs, row in zip(plan["continuous_panels"], results, strict=True):
        low, high, span = map(F, inputs)
        floor = span/(2*low+span)
        demand(inputs == row["interval"] and floor == F(row["floor"]), "continuum panel")
        for m, bounds in zip(plan["budgets"], row["brackets"], strict=True):
            left, right = map(F, bounds)
            demand(floor <= left <= right < 1 and right-left <= F(1, 2**plan["precision_bits"]),
                   "continuum precision")
            demand(reach(low, span, m, left) <= high <= reach(low, span, m, right), "bracket")
        for size, grid in zip(plan["grid_divisions"], row["grids"], strict=True):
            demand(size == grid[0], "grid size")
            step = (high-low)/size
            gains = [low+i*step for i in range(size+1)]
            for m, t, (l, r) in zip(plan["budgets"], map(F, grid[1]), row["brackets"], strict=True):
                demand(grid_ok(gains, span//step, m, t, False) and
                       not grid_ok(gains, span//step, m, t, True), "nonoptimal grid error")
                demand(t <= F(r) and t+step >= F(l), "projection bound")
                count += 1
    return count


def audit(path, protocol):
    with gzip.open(path) as stream:
        report = json.load(stream)
    raw = protocol.read_bytes()
    plan = json.loads(raw)
    demand(report["study"] == "frozen-action" and plan == report["protocol"]
           and report["sha256"] == sha256(raw).hexdigest(), "protocol")
    data = report["result"]
    totals = finite(plan, data["finite"])
    grids = continuum(plan, data["continuum"])
    return totals, grids


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA)
    summary, grid_count = audit(parser.parse_args().archive, ROOT/"experiments/frozen-action.json")
    print("Verified", summary, "and", grid_count, "grid optima")
