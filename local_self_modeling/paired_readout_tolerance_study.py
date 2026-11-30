"""Check exact paired laws under marginal drift and within-pair covariance."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .evidence import check_replay
from .paired_readout_reference_study import bernoulli_law, false_floor, mix, positive_rate
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-tolerance.json"
REPORT = ROOT / "results/paired-readout-tolerance.json.gz"


def matched_world(midpoint, failed, beta, interval, excess, pure_law):
    gap = midpoint - failed
    restored = midpoint + excess / gap
    epsilon = excess / (excess + gap**2)
    check_replay(interval[0] <= restored <= interval[1], True, "mixed-world restored rate is admissible")
    check_replay(min(pure_law.values()) > 0 and sum(pure_law.values()) == 1, True, "pure law has full support")
    failed_law = bernoulli_law(failed, 2)
    mixed_law = mix([(1 - epsilon, bernoulli_law(restored, 2)), (epsilon, failed_law)])
    check_replay(mixed_law, pure_law, "exact equality for all four ordered pairs")
    check_replay([positive_rate(mixed_law, index) for index in (0, 1)], [midpoint]*2, "common marginal")
    check_replay(mixed_law[(1, 1)] - midpoint**2, excess, "correct moment excess")
    floor = false_floor({word: epsilon * probability for word, probability in failed_law.items()}, mixed_law, beta)
    check_replay(floor > 0, True, "strictly positive false-certification floor")
    return {
        "cross_moment_excess": str(excess),
        "mixed_world_restored_rate": str(restored),
        "failure_probability": str(epsilon),
        "common_pair_law": list(map(str, mixed_law.values())),
        "false_floor": str(floor),
    }


def add_floor_ratios(rows):
    for previous, current in zip(rows, rows[1:]):
        current["previous_floor_over_current"] = str(Fraction(previous["false_floor"]) / Fraction(current["false_floor"]))


def generate(raw):
    plan = read_json(raw)
    interval = tuple(Fraction(*value) for value in plan["restored_interval"])
    midpoint, failed, beta = (Fraction(*plan[key]) for key in ("reference_midpoint", "failed_rate", "miss_budget"))
    drift = []
    for value in plan["drift_diameters"]:
        diameter = Fraction(*value)
        low, high = midpoint - diameter / 2, midpoint + diameter / 2
        check_replay(interval[0] <= low <= high <= interval[1], True, "drift endpoints are admissible")
        half = Fraction(1, 2)
        law = mix([(half, bernoulli_law(low, 2)), (half, bernoulli_law(high, 2))])
        drift.append({"diameter": str(diameter), "pure_restored_rates": [str(low), str(high)],
                      **matched_world(midpoint, failed, beta, interval, diameter**2 / 4, law)})
    covariance = []
    for value in plan["conditional_covariance_budgets"]:
        bound = Fraction(*value)
        law = {word: probability + (bound if word[0] == word[1] else -bound)
               for word, probability in bernoulli_law(midpoint, 2).items()}
        covariance.append({"covariance_bound": str(bound),
                           **matched_world(midpoint, failed, beta, interval, bound, law)})
    for rows in (drift, covariance):
        add_floor_ratios(rows)
    return {"protocol_sha256": sha256(raw).hexdigest(), "drift": drift, "covariance": covariance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    result = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(read_validation(args.output), result, "paired readout tolerance replay")
    else:
        write_validation(args.output, result)
    for arm in ("drift", "covariance"):
        print(arm, [(row["cross_moment_excess"], row["false_floor"]) for row in result[arm]])


if __name__ == "__main__":
    main()
