"""Exercise physical positions and the actual memory cut of the tracking policy."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement, product

from .terminal_tracking import Controller, policies, windows
from .validation import canonical_json


def simulate(controller, plant, signal, *, save=False):
    """The plant sees commands and emits noisy observations, never the goal or label."""
    x = F(0)
    steps = []

    def sensor(step, u):
        nonlocal x
        if abs(u) > 1:
            raise ValueError("illegal probe")
        x += plant*u
        y = signal(step, x)
        if abs(y-x) > controller.q:
            raise ValueError("illegal sensor error")
        steps.append((u, y))
        return y

    label = controller.learn(sensor)
    if len(steps) != controller.h:
        raise ValueError("wrong horizon")
    tested = []
    for g in (-1, 0, 1):
        command = controller.deliver(label, g)
        actual = x+plant*command
        if abs(command) > 1 or abs(actual-g) > controller.loss:
            raise ValueError(f"missed delivery for {plant} at {g}, frozen label {label}")
        tested.append([g, str(command), str(actual)])
    if save:
        return dict(probes=[list(map(str, row)) for row in steps], label=label,
                    position=str(x), goals=tested)
    return steps, label


def trials(gains, h, q, policy):
    controller = Controller(gains, h, q, policy)
    m = h//2
    digest = sha256()
    cases, paired = 0, 0

    def record(data):
        nonlocal cases
        steps, label = data
        digest.update(canonical_json([[[str(u), str(y)] for u, y in steps], label]))
        cases += 1

    for b, sign in product(gains, (-1, 0, 1)):
        record(simulate(controller, b, lambda t, x: x+(-1)**t*sign*q))

    for index, group in enumerate(windows(gains, m, q)):
        v = controller.peaks[index if controller.adaptive else 0]
        center = (gains[group[0]]+gains[group[-1]])/2
        for i, j in combinations_with_replacement(group, 2):
            if (gains[j]-gains[i])*(m+v) > 2*q:
                continue
            common = (gains[i]+gains[j])/2

            def run(b):
                return simulate(controller, b, lambda t, x: x*(center if t <= m else common)/b)

            a = run(gains[i])
            if i != j:
                if a != run(gains[j]):
                    raise ValueError("distinguishes identical common histories")
                paired += 1
            record(a)
    return dict(rows=cases, paired=paired, sha256=digest.hexdigest())


def compare(gains, h, q, offset):
    result = {}
    for name in ("fixed", "adaptive"):
        series = policies(gains, h, q, name == "adaptive", offset)
        previous, observed = None, None
        for row in series:
            if row != previous:
                observed = trials(gains, h, q, row)
                previous = row.copy()
            row["traces"] = observed
        result[name] = series
    return result


def experiment(plan):
    panels, counts, benefits = [], Counter(), Counter()
    offset = F(plan["offset"])
    for data, h, radius in product(plan["gains"], plan["horizons"], plan["noise"]):
        gains, q = tuple(map(F, data)), F(radius)
        case = compare(gains, h, q, offset)
        panels.append(dict(gains=data, h=h, q=radius, **case))
        for a, f in zip(case["adaptive"], case["fixed"]):
            counts["budgets"] += 1
            counts["adaptive_open"] += int(not a["attained"])
            counts["fixed_open"] += int(not f["attained"])
            counts["positive_noise_open"] += int(q > 0 and not a["attained"])
            va, vf = F(a["infimum"]), F(f["infimum"])
            if va > vf or (va == vf and f["attained"] and not a["attained"]):
                raise ValueError("adaptive policy lost to a fixed word")
            if va < vf:
                counts["strict"] += 1
                benefits[str(h)] += 1
            elif a["attained"] and not f["attained"]:
                counts["attainment_only"] += 1
            if (h % 2 == 0 or h == 1 or len(gains) <= 2) and (va, a["attained"]) != (vf, f["attained"]):
                raise ValueError("parity or minimality prediction contradicted")
    example = []
    for h in (3, 5):
        gains, q = (F(1), F(3), F(4)), F(h, 4)
        case = compare(gains, h, q, offset)
        a, f = case["adaptive"][-1], case["fixed"][-1]
        if a["loss"] != "0" or f["loss"] != "1/7":
            raise ValueError("odd horizon prediction contradicted")
        controller = Controller(gains, h, q, a)
        example.append(dict(h=h, q=str(q), policy=a,
                            sample=[simulate(controller, b, lambda t, x: x, save=True) for b in gains]))
    return dict(counts=dict(counts), strict_by_horizon=dict(benefits), panels=panels,
                illustration=example)
