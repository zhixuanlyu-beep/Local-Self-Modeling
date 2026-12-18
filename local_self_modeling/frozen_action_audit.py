"""Exhaustive endpoint search, paired viability and certified frozen controllers."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, product

from .evidence import check_replay
from .frozen_action import best, critical, curve, deploy, freeze, gap, responses, solve
from .paired_viability import forward, backward


def exhaustive(beta, pairs, t):
    """Try every subset of right endpoints. Score the two actual responses directly."""
    endpoints = sorted({min(F(1), (1+t)/b) for b in beta})
    all_pairs = (1 << len(pairs))-1
    hits = []
    for u in endpoints:
        valid = {i for i, b in enumerate(beta) if abs(u*b-1) <= t}
        hits.append(sum(1 << k for k, (i, j) in enumerate(pairs) if {i, j} <= valid))
    sets = [0]
    for mask in hits:
        sets += [other | mask for other in sets]
    return min((s.bit_count() for s, covered in enumerate(sets) if covered == all_pairs),
               default=None)


def certify(beta, pairs, t, code, pack):
    count = exhaustive(beta, pairs, t)
    check_replay(None if code is None else len(code), count, "exhaustive code size")
    if not set(pack) <= set(pairs):
        raise ValueError("packing involves impossible pair")
    if code is None:
        i, j = pack[0]
        if max(1-beta[i], gap(beta[i], beta[j])) <= t:
            raise ValueError("wrong infeasibility certificate")
    else:
        if len(pack) != count or not all(0 <= u <= 1 for u in code):
            raise ValueError("wrong dual size or action")
        previous = F(-1)
        for i, j in pack:
            lo, hi = (1-t)/beta[i], min(F(1), (1+t)/beta[j])
            if previous >= lo or hi < lo:
                raise ValueError("dual intervals must be nonempty and strictly separated")
            previous = hi
        if not all(any(abs(u*beta[i]-1) <= t and abs(u*beta[j]-1) <= t for u in code)
                   for i, j in pairs):
            raise ValueError("code misses a feasible pair")


def thresholds(edges):
    knots = sorted(set(edges.values()))
    return sorted(knots+[(x+y)/2 for x, y in zip(knots, knots[1:])])


@lru_cache(maxsize=8192)
def geometric(pair, h, p, s):
    f = bool(forward(pair, (1,)*h, p, s))
    b = bool(backward(pair, h, p, s))
    if f != b:
        raise ValueError(f"constant probe and viability differ: {pair}, {h}, {p}, {s}")
    return f


@lru_cache(maxsize=1024)
def verify_curve(beta, pairs):
    values = curve(beta, pairs)
    for row in values:
        certify(beta, pairs, *row)
    n = len(beta)
    perfect = curve(beta, tuple((i, i) for i in range(n)))
    floor = max([F(0), 1-beta[0]] + [gap(beta[i], beta[j]) for i, j in pairs])
    answers, penalties = [], []
    for m in range(1, n+1):
        t, _ = best(values, m)
        own = best(perfect, m)[0]
        if not max(floor, own) <= t <= (floor+own)/(1+floor*own):
            raise ValueError("combined bound violated")
        if t > max(floor, own):
            penalties.append(m)
        answers.append(str(t))
    check_replay(answers[-1], str(floor), "full budget reaches noise floor")
    return dict(optimal=answers, strict=penalties,
                thresholds=[[str(t), None if code is None else list(map(str, code)), pack]
                            for t, code, pack in values])


def panel(arg):
    laws, h, scales, lengths = arg
    edges = critical(laws, h, *scales)
    radii, n = [], len(laws)
    for e in thresholds(edges):
        p, s = (a*e for a in scales)
        pairs = tuple(ij for ij in edges if e >= edges[ij])
        from_geometry = tuple((i, j) for i, j in combinations_with_replacement(range(n), 2)
                              if geometric((laws[i], laws[j]), h, p, s))
        check_replay(pairs, from_geometry, f"history graph at {e}")
        radii.append(dict(e=str(e), pairs=pairs,
                          curves=[verify_curve(responses(laws, length), pairs) for length in lengths]))
    return dict(horizon=h, scales=list(map(str, scales)), radii=radii)


def finite(plan):
    inputs = []
    for data in plan["finite_panels"]:
        laws = tuple(tuple(map(F, row)) for row in data)
        for h, scales in product(plan["probe_horizons"], plan["scales"]):
            inputs.append((laws, h, tuple(map(F, scales)), plan["response_lengths"]))
    with ProcessPoolExecutor(max_workers=3) as pool:
        panels = list(pool.map(panel, inputs))
    all_curves = [v for case in panels for r in case["radii"] for v in r["curves"]]
    pair_tests = sum(len(case["radii"])*len(laws)*(len(laws)+1)//2
                     for case, (laws, *_) in zip(panels, inputs))
    return dict(panels=panels, pair_tests=pair_tests, finite_curves=len(all_curves),
                thresholds=sum(len(v["thresholds"]) for v in all_curves),
                budgets=sum(len(v["optimal"]) for v in all_curves),
                excess=sum(len(v["strict"]) for v in all_curves))


def strict_example():
    laws = tuple((F(0), F(3, 2)**i) for i in range(4))
    p = q = F(9, 32)
    t, code = solve(laws, 1, p, q, 1, 2)
    floor = solve(laws, 1, p, q, 1, 4)[0]
    perfect = solve(laws, 1, 0, 0, 1, 2)[0]
    check_replay((str(t), str(floor), str(perfect)), ("5/13", "1/5", "1/5"), "strict example")
    traces = []
    for i in range(3):
        shared = (laws[i][1]+laws[i+1][1])/2
        index = freeze(laws, [shared], p, q, 1, t, code)
        for g in [F(-1), F(-2, 3), F(0), F(1, 4), F(1)]:
            u = deploy(code, index, g)
            losses = [abs(g - laws[j][1]*u) for j in (i, i+1)]
            if abs(u) > 1 or max(losses) > t:
                raise ValueError("late action failed")
            traces.append([i, str(shared), index, str(g), str(u), *map(str, losses)])
    return dict(optimal=str(t), noise_only=str(floor), memory_only=str(perfect),
                code=list(map(str, code)), traces=traces)


def terminal_failure():
    """Two integrators, a single exact observation, then track absolute state."""
    traces = []
    for probe in (F(0), F(1), F(1, 2), F(1, 10), F(1, 100)):
        losses = []
        for b, g in product((1, 2), (-1, 1)):
            u = max(F(-1), min(F(1), F(g, b)-probe)) if probe else F(2*g, 3)
            losses.append(abs(b*(probe+u)-g))
        traces.append([str(probe), str(max(losses))])
    return traces
