"""Exact hidden-failure comparisons for coherent and independent-coordinate drift."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/reference-invariance-tolerance.json"
REPORT = ROOT / "results/reference-invariance-tolerance.json.gz"


def mode_laws(vector):
    mode_zero, high_one, low_one = vector
    laws = ((1 - mode_zero, mode_zero), (1 - low_one, low_one - high_one, high_one))
    check_replay(all(p > 0 for law in laws for p in law), True, "positive nested categorical support")
    return laws


def join(stable, failed, frequency):
    return tuple(p + frequency * (q - p) for p, q in zip(stable, failed, strict=True))


def difference(first, second):
    return max(abs(p - q) for p, q in zip(first, second, strict=True))


def observable_paths(length, action=0, previous=()):
    if len(previous) == length:
        yield previous
        return
    for outcome in range(2 + action):
        yield from observable_paths(length, int(outcome > 0), previous + ((action, outcome),))


def audit_adaptive_paths(length, healthy, failed, comparator, frequency):
    states = list(product((0, 1), repeat=length))
    worlds = healthy, failed
    latent = 1 - frequency, frequency
    checks = 0
    for path in observable_paths(length):
        pure = prod(comparator[a][x] for a, x in path)
        probability = Fraction()
        marked = [Fraction()] * length
        for trace in states:
            weight = prod(latent[s] * worlds[s][a][x] for (a, x), s in zip(path, trace, strict=True))
            probability += weight
            for index, flag in enumerate(trace):
                if flag:
                    marked[index] += weight
        check_replay(probability, pure, "same probability for every adaptive observation path")
        conditional = [pure * frequency * failed[a][x] / comparator[a][x] for a, x in path]
        check_replay(marked, conditional, "marked current-state posterior in adaptive path")
        checks += 1 + length
    return checks


def coherent_control(healthy, failed, tolerance, rates):
    coherent = [tuple(p + drift for p in healthy) for drift in (-tolerance, Fraction(), tolerance)]
    for point in coherent:
        mode_laws(point)
        check_replay(point[0], point[2], "common drift preserves the healthy contrast")
    gap = abs(failed[0] - failed[2])
    controls = []
    for rate in rates:
        lower = rate * gap / 2
        finite_check = min(difference(join(p, failed, rate), q) for p, q in product(coherent, repeat=2))
        controls.append({"rate": str(rate), "affine_distance_lower_bound": str(lower),
                         "endpoint_and_center_minimum": str(finite_check),
                         "passed": 0 < lower <= finite_check})
    return controls


def generate(raw):
    plan = read_json(raw)
    nominal = tuple(Fraction(*p) for p in plan["nominal"])
    failed = tuple(Fraction(*p) for p in plan["failed"])
    beta = Fraction(*plan["miss_budget"])
    rates = [Fraction(*p) for p in plan["check_rates"]]
    restored_laws, failed_laws = mode_laws(nominal), mode_laws(failed)
    full_gap = difference(nominal, failed)
    result = []
    for value in plan["tolerances"]:
        tolerance = Fraction(*value)
        frequency = tolerance / full_gap
        comparator = join(nominal, failed, frequency)
        truth_laws = mode_laws(comparator)
        check_replay(difference(nominal, comparator), tolerance, "pure comparator lies in the registered box")
        for restored, fail, truth in zip(restored_laws, failed_laws, truth_laws, strict=True):
            check_replay(join(restored, fail, frequency), truth, "full categorical match")
        path_checks = audit_adaptive_paths(plan["path_length"], restored_laws, failed_laws, truth_laws, frequency)
        minimum = frequency * min(q / r for fail, truth in zip(failed_laws, truth_laws, strict=True)
                                  for q, r in zip(fail, truth, strict=True))
        result.append({"tolerance": str(tolerance), "matched_failure_rate": str(frequency),
                       "observationally_equivalent_restored_vector": list(map(str, comparator)),
                       "runtime_path_checks": path_checks,
                       "forced_false_risk": str((1 - beta) * minimum),
                       "coherent_geometry": coherent_control(nominal, failed, tolerance, rates),
                       "gates": {"positive_floor_iff_positive_tolerance": (minimum > 0) == (tolerance > 0)}})
    return {"protocol_sha256": sha256(raw).hexdigest(), "tolerance_cases": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    evidence = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(read_validation(args.output), evidence, "invariance tolerance")
    else:
        write_validation(args.output, evidence)
    for case in evidence["tolerance_cases"]:
        print(case["tolerance"], case["forced_false_risk"], case["runtime_path_checks"])


if __name__ == "__main__":
    main()
