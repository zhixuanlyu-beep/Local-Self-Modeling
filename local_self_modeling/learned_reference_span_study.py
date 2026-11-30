"""Rebuild exact identification controls for a learned affine reference."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, isqrt, prod
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/learned-reference-span.json"
REPORT = ROOT / "results/learned-reference-span.json.gz"


def lerp(p, q, weight):
    return tuple((1 - weight) * x + weight * y for x, y in zip(p, q, strict=True))


def minus(p, q):
    return tuple(x - y for x, y in zip(p, q, strict=True))


def length_squared(p):
    return sum(x*x for x in p)


def line_distance_squared(x, anchor, other):
    u0, u1 = minus(other, anchor)
    v0, v1 = minus(x, anchor)
    return (u0 * v1 - u1 * v0)**2 / (u0*u0 + u1*u1)


def posterior(failed, observed, epsilon):
    return epsilon * min(min(q / p, (1 - q) / (1 - p)) for q, p in zip(failed, observed, strict=True))


def chi2_independent(first, second, repeats):
    return prod((1 + (p - q)**2 / (q * (1 - q)))**repeats
                for p, q in zip(first, second, strict=True)) - 1


def ordered_chi2(first, second):
    total = Fraction()
    for obs in product((0, 1), repeat=len(first)):
        p = prod(a if x else 1 - a for x, a in zip(obs, first, strict=True))
        q = prod(b if x else 1 - b for x, b in zip(obs, second, strict=True))
        total += (p - q)**2 / q
    return total


def single_context(plan, anchor, nominal, failed, beta):
    epsilon = Fraction(*plan["single_anchor_failure_rate"])
    comparator = lerp(nominal, failed, epsilon)
    support = lerp(anchor, comparator, Fraction(2))
    distances = [line_distance_squared(failed, anchor, point) for point in (nominal, support)]
    check_replay(line_distance_squared(comparator, anchor, support), Fraction(), "matched law on the rotated line")
    check_replay(line_distance_squared(comparator, anchor, nominal) > 0, True, "distinct recovered lines")
    value = (1 - beta) * posterior(failed, comparator, epsilon)
    return {"common_calibration": list(map(str, anchor)), "first_reference_line": list(map(str, nominal)),
            "second_reference_line": list(map(str, support)), "matched_operating_law": list(map(str, comparator)),
            "failed_distances_squared": list(map(str, distances)), "constant_false_floor": str(value),
            "gates": {"both_planes_separate": min(distances) > 0, "indefinite_single_context_floor": value > 0}}


def spanning_contexts(plan, anchor, second, nominal, failed, beta):
    coefficient = Fraction(*plan["local_mixture_coefficient"])
    tv_budget = Fraction(*plan["tv_budget"])
    result = []
    for count in plan["training_counts"]:
        root = isqrt(count)
        check_replay(root**2, count, "training size has an integer square root")
        check_replay(count % 4, 0, "same sample count per calibration cell")
        epsilon = coefficient / root
        comparator = lerp(nominal, failed, epsilon)
        offset = minus(comparator, nominal)
        shifted = tuple(tuple(p + e for p, e in zip(context, offset, strict=True)) for context in (anchor, second))
        first = anchor + second
        second_world = shifted[0] + shifted[1]
        check_replay(line_distance_squared(comparator, *shifted), Fraction(), "shifted operating comparator")
        check_replay(min(first + second_world) > 0 and max(first + second_world) < 1, True, "common support")
        chi2 = chi2_independent(first, second_world, count // 4)
        if count == 4:
            check_replay(chi2, ordered_chi2(first, second_world), "ordered calibration-path chi-square")
        false_floor = (1 - beta - tv_budget) * posterior(failed, comparator, epsilon)
        distance = line_distance_squared(failed, *shifted)
        rank = length_squared(minus(*shifted))
        result.append({
            "observations": count, "failure_prob": str(epsilon),
            "tv_squared_upper_outward_rounded": str(Fraction(ceil(chi2 / 4 * 10**12), 10**12)),
            "calibration_span_squared": str(rank), "failed_distance_squared": str(distance),
            "false_floor": str(false_floor),
            "gates": {"small_calibration_tv": chi2 / 4 <= tv_budget**2, "positive_risk_floor": false_floor > 0,
                      "spanning_well_conditioned": rank == length_squared(minus(anchor, second)),
                      "uniform_positive_failure_gap": distance >= line_distance_squared(failed, anchor, second) / 2},
        })
    return result


def generate(raw):
    plan = read_json(raw)
    failed, anchor, nominal, second = [tuple(Fraction(*p) for p in plan[key]) for key in (
        "failed", "fixed_anchor", "nominal_restored", "second_calibration_context")]
    beta = Fraction(*plan["miss_budget"])
    check_replay(line_distance_squared(nominal, anchor, second), Fraction(), "nominal law belongs to first line")
    return {"protocol_sha256": sha256(raw).hexdigest(),
            "single_context_control": single_context(plan, anchor, nominal, failed, beta),
            "spanning_context_control": spanning_contexts(plan, anchor, second, nominal, failed, beta),
            "ordered_calibration_paths": 16}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    result = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(read_validation(args.output), result, "learned reference span replay")
    else:
        write_validation(args.output, result)
    print("single reference floor", result["single_context_control"]["constant_false_floor"])
    for row in result["spanning_context_control"]:
        print(row["observations"], row["false_floor"], row["gates"])


if __name__ == "__main__":
    main()
