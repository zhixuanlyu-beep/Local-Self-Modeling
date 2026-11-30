"""Audit time-normalized certification under drifting conditional episode laws."""

import argparse
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product
from math import comb, log
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments" / "imperfect-regeneration-rate.json"


def inner(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def kl(alternative, null):
    return sum(float(q) * log(q / p) for q, p in zip(alternative, null, strict=True))


def interval(center, radius, floor):
    return max(floor, center - radius), min(1 - floor, center + radius)


def binary_law(p):
    return 1 - p, p


def pair_at_binary_worst(null, restored):
    left = max(null[0], restored[0])
    if left <= min(null[1], restored[1]):
        return left, left
    if null[1] < restored[0]:
        return null[1], restored[0]
    return null[0], restored[1]


def check_factor(factor, null_vertices, restored_vertices, ticks, rate):
    for p in null_vertices:
        expectation = inner(p, factor)
        if isinstance(expectation, Fraction):
            if expectation > 1:
                raise ValueError("factor fails the null expectation constraint")
        elif expectation > 1 + 1e-12:
            raise ValueError("factor fails the null expectation constraint")
    for q in restored_vertices:
        drift = inner(q, tuple(log(x) for x in factor)) - rate * float(inner(q, ticks))
        if drift < -1e-12:
            raise ValueError("factor fails the alternative time-adjusted growth constraint")


def binary_case(null, restored, ticks, audit_grid=True):
    p, q = pair_at_binary_worst(null, restored)
    failed, other = binary_law(p), binary_law(q)
    factor = tuple(a / b for a, b in zip(other, failed, strict=True))
    divergence = kl(other, failed)
    duration = inner(other, ticks)
    rate = divergence / float(duration)
    check_factor(factor, [binary_law(x) for x in null], [binary_law(x) for x in restored], ticks, rate)
    if audit_grid:
        def grid(bounds):
            first, last = bounds
            return [binary_law(first + (last - first) * Fraction(i, 16)) for i in range(17)]

        grid_minimum = min(kl(b, a) / float(inner(b, ticks)) for a, b in product(grid(null), grid(restored)))
        if not rate <= grid_minimum + 1e-12:
            raise ValueError("a grid law improves on the certified minimum")
        if p != q and abs(rate - grid_minimum) > 1e-12:
            raise ValueError("disjoint intervals must attain the grid minimum at the nearest endpoints")
    return {"null_interval": list(map(str, null)), "restored_interval": list(map(str, restored)),
            "least_favorable_probability": [str(p), str(q)], "ticks": list(ticks),
            "e_factor": list(map(str, factor)), "mean_ticks": str(duration), "rate_nats_per_tick": round(rate, 12),
            "overlap": p == q}


def variable_deadline(null, restored, ticks, factor, alpha, deadlines):
    @cache
    def evidence(empty, success):
        return factor[0]**empty * factor[1]**success

    def extremum(bounds, chooser):
        @cache
        def probability(remaining, empty, success):
            if evidence(empty, success) * alpha >= 1:
                return Fraction(1)
            if remaining < min(ticks):
                return Fraction()
            short = probability(remaining - ticks[0], empty + 1, success) if remaining >= ticks[0] else Fraction()
            long = probability(remaining - ticks[1], empty, success + 1) if remaining >= ticks[1] else Fraction()
            return chooser((1 - p) * short + p * long for p in bounds)
        return probability

    false = extremum(null, max)
    power = extremum(restored, min)
    evidence_by_time = {}
    for n in deadlines:
        false_rate, power_rate = false(n, 0, 0), power(n, 0, 0)
        if false_rate > alpha:
            raise ValueError("adversarial finite deadline false probability exceeds registered budget")
        evidence_by_time[str(n)] = {"worst_false": str(false_rate), "worst_power": str(power_rate)}
    return evidence_by_time


def switch_experiment(plan, floor):
    design = plan["switch_example"]
    p0, p1 = Fraction(*design["p_failed"]), Fraction(*design["p_restored"])
    alpha = Fraction(*plan["round_false_budget"])
    rows = []
    for pair in plan["drift_radii"]:
        radius = Fraction(*pair)
        arms = {}
        for name, option in design["actions"].items():
            width = radius * Fraction(*option["drift_multiplier"])
            null, alternative = interval(p0, width, floor), interval(p1, width, floor)
            ticks = option["empty_ticks"], option["success_ticks"]
            scored = binary_case(null, alternative, ticks, audit_grid=False)
            factor = tuple(map(Fraction, scored["e_factor"]))
            arms[name] = {**scored, "at_deadline":
                          variable_deadline(null, alternative, ticks, factor, alpha, plan["deadlines"])}
        chosen = max(arms, key=lambda key: arms[key]["rate_nats_per_tick"])
        rows.append({"radius": str(radius), "best": chosen, "arms": arms})
    check_replay([result["best"] for result in rows], design["expected_best"], "preregistered best action changes")
    return rows


def minimize_convex_derivative(derivative):
    left, right = 0.0, 1.0
    if derivative(left) >= 0:
        return left
    if derivative(right) <= 0:
        return right
    for _ in range(64):
        middle = (left + right) / 2
        if derivative(middle) < 0:
            left = middle
        else:
            right = middle
    return (left + right) / 2


def ternary_experiment(design):
    failed, origin, end = (tuple(float(Fraction(*p)) for p in design[key])
                           for key in ("null", "alternative_start", "alternative_end"))
    tick = design["physical_ticks"]
    slope = tuple(b - a for a, b in zip(origin, end, strict=True))

    def law(weight):
        return tuple(x + weight * dx for x, dx in zip(origin, slope, strict=True))

    def stats(weight):
        q = law(weight)
        d = kl(q, failed)
        t = inner(q, tick)
        derivative = inner(slope, tuple(log(x / y) for x, y in zip(q, failed, strict=True)))
        return d, t, derivative

    def ratio_derivative(weight):
        d, t, d_prime = stats(weight)
        return d_prime * t - d * inner(slope, tick)

    min_kl = minimize_convex_derivative(lambda weight: stats(weight)[2])
    min_rate = minimize_convex_derivative(ratio_derivative)
    check_replay(int(min_kl), design["least_information_mixture"], "minimum KL endpoint")
    if min_kl != design["least_information_mixture"]:
        raise ValueError("minimum KL is not the registered endpoint")
    lower, upper = design["least_information_rate_mixture_range"]
    if not lower <= min_rate <= upper:
        raise ValueError("time-sensitive minimizer outside registered range")
    d, t, _ = stats(min_rate)
    factor = tuple(q / p for q, p in zip(law(min_rate), failed, strict=True))
    check_factor(factor, [failed], [origin, end], tick, d / t)
    grid = [stats(i / 4096) for i in range(4097)]
    gap = min(info / cost for info, cost, _ in grid) - d / t
    if not -1e-12 <= gap <= 1e-7:
        raise ValueError("independent grid failed to confirm the time-normalized optimum")
    first_d, first_t, _ = stats(min_kl)
    return {
        "min_kl_weight": min_kl, "min_rate_weight": round(min_rate, 10),
        "min_kl_nats": round(first_d, 12), "rate_at_min_kl": round(first_d / first_t, 12),
        "min_rate_nats_per_tick": round(d / t, 12),
        "duration_at_min_rate": round(t, 10),
    }


def negative_controls(deadlines):
    # The incomplete long branch displays no factor at physical tick one.
    display_at_one = (Fraction(3, 2) + 1) / 2
    check_replay(display_at_one, Fraction(5, 4), "censored product is not an e-value")
    lower, upper = Fraction(1, 4), Fraction(3, 4)
    target = Fraction(1, 2)
    check_replay((lower + upper) / 2, target, "rectangular null mixture reproduces restoration")
    distance = kl(binary_law(target), binary_law(lower))
    results = {}
    for n in deadlines:
        first, last = (3 * n + 7) // 8, (5 * n) // 8

        def accepts(p):
            return sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(first, last + 1))

        results[str(n)] = {"false_for_fixed_null": str(max(accepts(lower), accepts(upper))),
                           "power_under_restored": str(accepts(target))}
    return {"expected_censored_product_under_null": str(display_at_one),
            "isolated_pairwise_kl_nats": round(distance, 12), "rectangular_convex_null_rate": 0,
            "persistent_parameter_control": results}


def generate(raw):
    plan = read_json(raw)
    floor = Fraction(*plan["support_floor"])
    families = []
    for p, q, drift, t0, t1 in product(plan["null_nominal"], plan["restored_nominal"],
                                        plan["drift_radii"], plan["times"], plan["times"]):
        radius = Fraction(*drift)
        case = binary_case(interval(Fraction(*p), radius, floor), interval(Fraction(*q), radius, floor), (t0, t1))
        families.append({"radius": str(radius), **case})
    return {
        "protocol_sha256": sha256(raw).hexdigest(), "families": families,
        "probe_switch": switch_experiment(plan, floor),
        "ternary": ternary_experiment(plan["three_outcomes"]),
        "negative_controls": negative_controls(plan["deadlines"]),
        "summary": {"binary_configurations": len(families), "overlap_count": sum(row["overlap"] for row in families)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "imperfect-regeneration-rate.json.gz")
    args = parser.parse_args()
    result = generate(PLAN.read_bytes())
    if args.stage == "run":
        write_validation(args.output, result)
    else:
        check_replay(read_validation(args.output), result, "imperfect regeneration rate")
    print(result["summary"], [row["best"] for row in result["probe_switch"]], result["ternary"])


if __name__ == "__main__":
    main()
