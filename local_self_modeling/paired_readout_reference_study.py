"""Rebuild exact controls for certifying recovery from grouped readouts."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-reference.json"
REPORT = ROOT / "results/paired-readout-reference.json.gz"


def bernoulli_law(rate, reads):
    return {word: prod(rate if bit else 1 - rate for bit in word)
            for word in product((0, 1), repeat=reads)}


def mix(components):
    return {word: sum(weight * law[word] for weight, law in components)
            for word in components[0][1]}


def positive_rate(law, index):
    return sum(probability for word, probability in law.items() if word[index])


def false_floor(failed_joint, observed, beta):
    # failed_joint includes the probability of the hidden failure itself.
    return (1 - beta) * min(failed_joint[word] / probability
                             for word, probability in observed.items())


def timing_controls(restored, failed, epsilon, beta, interval):
    rates = restored, failed
    weights = 1 - epsilon, epsilon
    single = mix([(weight, bernoulli_law(rate, 1))
                  for weight, rate in zip(weights, rates, strict=True)])
    marginal = single[(1,)]
    check_replay(interval[0] <= marginal <= interval[1], True, "pure comparator is admissible")
    check_replay(single, bernoulli_law(marginal, 1), "one-readout ambiguity")

    nominal_pair = bernoulli_law(marginal, 2)
    protected_pair = mix([(weight, bernoulli_law(rate, 2))
                          for weight, rate in zip(weights, rates, strict=True)])
    protected_marginals = [positive_rate(protected_pair, index) for index in (0, 1)]
    check_replay(protected_marginals, [marginal, marginal], "protected-pair marginals")
    covariance = protected_pair[(1, 1)] - marginal**2
    tv = sum(abs(protected_pair[word] - value) for word, value in nominal_pair.items()) / 2
    check_replay(covariance, Fraction(3, 64), "protected-pair covariance")
    check_replay(tv, Fraction(3, 32), "protected-pair total variation")

    split = dict.fromkeys(nominal_pair, Fraction())
    failed_on_second = dict.fromkeys(nominal_pair, Fraction())
    singles = [bernoulli_law(rate, 1) for rate in rates]
    for first_state, second_state in product((0, 1), repeat=2):
        hidden_weight = weights[first_state] * weights[second_state]
        for first, second in split:
            joint = hidden_weight * singles[first_state][(first,)] * singles[second_state][(second,)]
            split[first, second] += joint
            if second_state == 1:
                failed_on_second[first, second] += joint
    check_replay(split, nominal_pair, "within-pair switching matches pure independent readouts")
    split_floor = false_floor(failed_on_second, split, beta)
    one_read_floor = false_floor({word: epsilon * value for word, value in singles[1].items()}, single, beta)
    check_replay(split_floor, one_read_floor, "first read gives no information about independently redrawn state")
    check_replay(split_floor, Fraction(9, 100), "false floor at 90 percent power")

    failed_joint = {word: epsilon * value for word, value in bernoulli_law(failed, 2).items()}
    correlated_floor = false_floor(failed_joint, protected_pair, beta)
    check_replay(correlated_floor, Fraction(9, 280), "correlated recovered comparator false floor")
    return {
        "word_order": ["".join(map(str, word)) for word in nominal_pair],
        "common_positive_marginal": str(marginal),
        "pure_independent_law": list(map(str, nominal_pair.values())),
        "protected_pair_law": list(map(str, protected_pair.values())),
        "protected_covariance": str(covariance),
        "protected_total_variation": str(tv),
        "one_readout_false_floor": str(one_read_floor),
        "within_pair_switching_false_floor": str(split_floor),
        "correlated_recovered_false_floor": str(correlated_floor),
    }


def drift_control(reads, interval, failed, beta):
    low, high = interval
    knots = [low + (high - low) * Fraction(index, reads) for index in range(reads + 1)]
    interpolation = [prod((failed - other) / (point - other)
                          for other in knots if other != point) for point in knots]
    for degree in range(reads + 1):
        matched_moment = sum(weight * point**degree
                             for weight, point in zip(interpolation, knots, strict=True))
        check_replay(matched_moment, failed**degree, f"interpolation at degree {degree}")

    count = len(knots)
    epsilon = 1 / (2 * (1 + count * max(map(abs, interpolation))))
    comparator_weights = [(1 - epsilon) / count + epsilon * weight for weight in interpolation]
    check_replay(sum(comparator_weights), Fraction(1), "pure comparator normalizes")
    check_replay(all(weight > 0 for weight in comparator_weights), True, "all pure weights positive")
    laws = [bernoulli_law(point, reads) for point in knots]
    failed_law = bernoulli_law(failed, reads)
    pure_law = mix(list(zip(comparator_weights, laws, strict=True)))
    operating_law = mix([((1 - epsilon) / count, law) for law in laws] + [(epsilon, failed_law)])
    check_replay(operating_law, pure_law, "all ordered readout laws match under drift")
    floor = false_floor({word: epsilon * value for word, value in failed_law.items()}, operating_law, beta)
    check_replay(floor > 0, True, "drift yields a positive false-at-issuance floor")
    return {
        "readouts_per_block": reads,
        "ordered_paths_checked": len(pure_law),
        "restored_rates": list(map(str, knots)),
        "pure_comparator_weights": list(map(str, comparator_weights)),
        "failure_probability": str(epsilon),
        "false_floor": str(floor),
    }


def generate(raw):
    plan = read_json(raw)
    interval = tuple(Fraction(*value) for value in plan["restored_interval"])
    restored, failed, epsilon, beta = (Fraction(*plan[key]) for key in (
        "example_restored", "example_failed", "example_failure_probability", "miss_budget"))
    return {
        "protocol_sha256": sha256(raw).hexdigest(),
        "timing_controls": timing_controls(restored, failed, epsilon, beta, interval),
        "restored_drift_controls": [drift_control(reads, interval, failed, beta)
                                    for reads in plan["fixed_block_read_counts"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    result = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(read_validation(args.output), result, "paired readout reference replay")
    else:
        write_validation(args.output, result)
    print("paired readout controls", result["timing_controls"])
    for row in result["restored_drift_controls"]:
        print(row["readouts_per_block"], row["ordered_paths_checked"], row["false_floor"])


if __name__ == "__main__":
    main()
