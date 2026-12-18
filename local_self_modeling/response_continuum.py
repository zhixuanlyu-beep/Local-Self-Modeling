"""Continuum calibration with a known slope, exact brackets and discrete challenges."""
from fractions import Fraction as F

from .frozen_action import gap, horizon_sum


def continuum_parameters(a, low, high, p, q, h, length):
    a, low, high, p, q = map(F, (a, low, high, p, q))
    if (min(a, p, q) < 0 or low <= 0 or high < low or type(h) is not int or h < 0
            or type(length) is not int or length < 1):
        raise ValueError("invalid common-slope calibration")
    factor = horizon_sum(a, length)
    span = min(high-low, 2*(p+q/horizon_sum(a, h))) if h else high-low
    return low*factor, high*factor, span*factor


def feasible_ratio(low, high, span, budget, ratio):
    excess = low*(ratio-1) - span
    if excess < 0:
        return False
    total = (ratio**budget - 1)/(ratio-1) if ratio != 1 else budget
    return excess*total >= high-low-span


def bracket(low, high, span, budget, bits):
    """Two rational tolerances bracketing the infimum to at most 2**(-bits)."""
    low, high, span = F(low), F(high), F(span)
    if not (1 <= low <= high and 0 <= span <= high-low and type(bits) is int
            and bits > 0 and type(budget) is int and budget > 0):
        raise ValueError("invalid continuum or precision")
    left, right = 1+span/low, high/low
    while right-left > F(1, 1 << bits):
        mid = (left+right)/2
        if feasible_ratio(low, high, span, budget, mid):
            right = mid
        else:
            left = mid
    return gap(F(1), left), gap(F(1), right)


def codebook(low, high, span, budget, tolerance):
    """Produce constants for an attainable error bound, with a checked end condition."""
    low, high, span, tolerance = map(F, (low, high, span, tolerance))
    if not (1 <= low <= high and 0 <= span <= high-low and 0 <= tolerance < 1
            and type(budget) is int and budget > 0):
        raise ValueError("invalid continuum or tolerance")
    ratio = (1+tolerance)/(1-tolerance)
    start, points = low, []
    for _ in range(budget):
        points.append((1-tolerance)/start)
        end = ratio*start
        if end >= high:
            return points
        if end <= start+span:
            break
        start = end-span
    raise ValueError("tolerance cannot cover this continuum")


def grid_optima(low, high, span, divisions, budgets):
    """A separate contiguous partition DP over the maximal required grid pairs."""
    step = (high-low)/divisions
    distance = min(divisions, span//step)
    count = divisions-distance+1
    values = [low+i*step for i in range(divisions+1)]
    costs = [[gap(values[i], values[j+distance]) for i in range(j+1)] for j in range(count)]
    previous = [F(0)]+[F(1)]*count
    optima = []
    for _ in range(max(budgets)):
        previous = [F(0)]+[min(max(previous[i], cost) for i, cost in enumerate(row))
                            for row in costs]
        optima.append(previous[-1])
    return [optima[m-1] for m in budgets]


def continuum(plan):
    panels = []
    budgets = plan["budgets"]
    for data in plan["continuous_panels"]:
        low, high, span = map(F, data)
        brackets = [bracket(low, high, span, m, plan["precision_bits"]) for m in budgets]
        for m, (lo, hi) in zip(budgets, brackets):
            codebook(low, high, span, m, hi)
            if lo != hi and feasible_ratio(low, high, span, m, (1+lo)/(1-lo)):
                raise ValueError("lower error bracket attainable")
        grids = []
        for divisions in plan["grid_divisions"]:
            grid = grid_optima(low, high, span, divisions, budgets)
            step = (high-low)/divisions
            for m, value, (lo, hi) in zip(budgets, grid, brackets):
                if value > hi or value+step < lo:
                    raise ValueError("grid and continuum disagree")
                if value+step < 1 and not feasible_ratio(low, high, span, m,
                                                         (1+value+step)/(1-value-step)):
                    raise ValueError("grid cover does not extend")
            grids.append([divisions, list(map(str, grid))])
        panels.append(dict(interval=data, brackets=[list(map(str, v)) for v in brackets],
                           grids=grids, floor=str(gap(low, low+span))))
    return panels


def gain_interval(a, low, high, p, q, reports):
    """Exact projection to b of the entire unit-probe tape, without discretizing b."""
    a, low, high, p, q = map(F, (a, low, high, p, q))
    if min(a, p, q) < 0 or not 0 < low <= high:
        raise ValueError("invalid common-slope calibration")
    estimates = [(F(0), F(0))]
    for z in map(F, reports):
        power, scale = F(1), F(0)
        for left, right in reversed(estimates):
            power, scale = a*power, 1+a*scale
            low = max(low, (z-q-power*right)/scale-p)
            high = min(high, (z+q-power*left)/scale+p)
        if low > high:
            raise ValueError("no gain explains this history")
        estimates.append((z-q, z+q))
    return low, high


def compress(a, low, high, p, q, reports, length, tolerance, code):
    """Discard the tape and the feasible interval after selecting one constant."""
    support = gain_interval(a, low, high, p, q, reports)
    if type(length) is not int or length <= 0:
        raise ValueError("positive response length required")
    scale = horizon_sum(F(a), length)
    for i, u in enumerate(code):
        if 0 <= u <= 1 and all(abs(b*scale*u-1) <= tolerance for b in support):
            return i
    raise ValueError("code cannot serve the complete support")
