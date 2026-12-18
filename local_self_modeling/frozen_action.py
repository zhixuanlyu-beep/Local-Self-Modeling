"""Exact action loss with a finite post-calibration memory.

All public solvers use rational arithmetic. Before the memory cut the filter may
track a whole interval per candidate. The cut retains only a codebook index.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement

from .mixed_probe_horizon import boundary


def horizon_sum(slope, steps):
    value = F(0)
    for _ in range(steps):
        value = 1 + value*slope
    return value


def responses(laws, length):
    if not laws or type(length) is not int or length < 1:
        raise ValueError("nonempty plant family and positive response length required")
    previous = (F(0), F(0))
    values = []
    for a, b in laws:
        a, b = F(a), F(b)
        if a < previous[0] or b < previous[1] or b <= 0:
            raise ValueError("ordered nonnegative slopes and positive gains required")
        values.append(b*horizon_sum(a, length))
        previous = (a, b)
    return tuple(values)


def critical(laws, horizon, process, sensor):
    """Pairwise radii including duplicates and diagonal entries."""
    process, sensor = F(process), F(sensor)
    if type(horizon) is not int or horizon < 0 or min(process, sensor) < 0 or process+sensor <= 0:
        raise ValueError("invalid probe horizon or noise scale")
    responses(laws, 1)
    return {(i, j): boundary((laws[i], laws[j]), horizon, process, sensor)[0]
            if horizon else F(0) for i, j in combinations_with_replacement(range(len(laws)), 2)}


def intervals(beta, pairs, tolerance):
    """Intersect the actuator range with both unit-goal response constraints."""
    if not 0 <= tolerance <= 1:
        raise ValueError("tolerance outside [0,1]")
    return [((1-tolerance)/beta[i], min(F(1), (1+tolerance)/beta[j]), (i, j))
            for i, j in pairs]


def stab(ranges):
    """Return a minimum piercing set and a matching packing, or one empty range."""
    for lo, hi, pair in ranges:
        if lo > hi:
            return None, [pair]
    points, separated = [], []
    for lo, hi, pair in sorted(ranges, key=lambda r: (r[1], r[0], r[2])):
        if not points or points[-1] < lo:
            points.append(hi)
            separated.append(pair)
    return points, separated


def gap(x, y):
    return F(y-x, y+x)


def candidates(beta):
    return sorted({F(0), F(1)} | {1-x for x in beta if x < 1} |
                  {gap(x, y) for x, y in combinations_with_replacement(beta, 2)})


def curve(beta, pairs):
    """Optimal errors for budgets 1..n, including primal and dual threshold witnesses."""
    return [(t, *stab(intervals(beta, pairs, t))) for t in candidates(beta)]


def best(curve_rows, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError("positive memory budget required")
    return next((t, code) for t, code, _ in curve_rows if code is not None and len(code) <= budget)


def solve(laws, horizon, process_bound, sensor_bound, length, budget):
    """Return optimal tolerance and frozen gains to multiply by any late goal."""
    laws = tuple((F(a), F(b)) for a, b in laws)
    beta = responses(laws, length)
    p, q = F(process_bound), F(sensor_bound)
    if min(p, q) < 0:
        raise ValueError("negative uncertainty")
    # At zero disturbance use a positive reference scale with radius zero.
    edges = critical(laws, horizon, p, q) if p+q else critical(laws, horizon, 1, 0)
    pairs = [pair for pair, edge in edges.items() if edge <= int(p+q > 0)]
    return best(curve(beta, pairs), budget)


def compatible(laws, reports, p, q):
    """Exact filter for the constant +1 calibration experiment."""
    p, q = F(p), F(q)
    if p < 0 or q < 0:
        raise ValueError("negative uncertainty")
    reports = tuple(map(F, reports))
    support = []
    for i, (a, b) in enumerate(laws):
        a, b = F(a), F(b)
        lo = hi = F(0)
        for reading in reports:
            lo = max(a*lo + b - p, reading - q)
            hi = min(a*hi + b + p, reading + q)
            if lo > hi:
                break
        else:
            support.append(i)
    if not support:
        raise ValueError("no plant explains these reports")
    return support


def freeze(laws, reports, p, q, length, tolerance, code):
    """Map a complete tape to its sole retained index before the goal is supplied."""
    beta = responses(laws, length)
    support = compatible(laws, reports, p, q)
    for k, value in enumerate(code):
        if 0 <= value <= 1 and all(abs(beta[i]*value - 1) <= tolerance for i in support):
            return k
    raise ValueError("no feasible code point for the surviving plants")


def deploy(code, index, goal):
    if not 0 <= index < len(code) or abs(goal) > 1:
        raise ValueError("invalid code index or goal")
    return code[index]*goal


def study(plan, **_):
    from .frozen_action_audit import finite, strict_example, terminal_failure
    from .response_continuum import continuum

    return dict(finite=finite(plan), continuum=continuum(plan),
                illustration=strict_example(), tracking=terminal_failure())
