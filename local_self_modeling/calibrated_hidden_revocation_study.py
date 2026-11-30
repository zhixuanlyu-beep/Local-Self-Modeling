"""Rebuild exact calibrated-reference and private-probe counterexamples."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb, isqrt, lcm, prod
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/calibrated-hidden-revocation.json"
REPORT = ROOT / "results/calibrated-hidden-revocation.json.gz"


def bernoulli(p):
    return 1 - p, p


def mix(live, failed, chance):
    return (1 - chance) * live + chance * failed


def failure_posterior(failed, marginal, chance):
    return tuple(chance * q / m for q, m in zip(bernoulli(failed), bernoulli(marginal), strict=True))


def calibration_tv(count, p, q):
    # Binomial count is sufficient; use one common denominator before summing.
    denominator = lcm(p.denominator, q.denominator)
    a, b = int(p * denominator), int(q * denominator)
    distance = sum(
        comb(count, k) * abs(a**k * (denominator - a)**(count - k)
                             - b**k * (denominator - b)**(count - k))
        for k in range(count + 1)
    )
    return Fraction(distance, 2 * denominator**count)


def direct_tv(count, p, q):
    return Fraction(1, 2) * sum(
        abs(prod(bernoulli(p)[x] for x in obs) - prod(bernoulli(q)[x] for x in obs))
        for obs in product((0, 1), repeat=count)
    )


def audit_runtime_identity(length, live, failed, pure, chance):
    states = list(product((0, 1), repeat=length))
    laws = (bernoulli(live), bernoulli(failed))
    latent = bernoulli(chance)
    pure_law = bernoulli(pure)
    posterior = failure_posterior(failed, pure, chance)
    comparisons = 0
    for observations in product((0, 1), repeat=length):
        total = Fraction()
        failed_at = [Fraction()] * length
        for state in states:
            mass = prod(latent[s] * laws[s][x] for s, x in zip(state, observations, strict=True))
            total += mass
            for tick, failed_here in enumerate(state):
                if failed_here:
                    failed_at[tick] += mass
        pure_mass = prod(pure_law[x] for x in observations)
        check_replay(total, pure_mass, "full runtime distribution")
        check_replay(failed_at, [pure_mass * posterior[x] for x in observations], "failure posterior per tick")
        comparisons += 1 + length
    return comparisons


def exact_calibration_rows(plan, live, failed, low, beta):
    width = live - low
    coefficient = Fraction(*plan["local_shift_sqrt_coefficient"])
    max_tv = Fraction(*plan["maximum_local_calibration_tv"])
    rows = []
    for count in plan["trusted_counts"]:
        root = isqrt(count)
        check_replay(root**2, count, "registered sample size has integral square root")
        shift = min(width, coefficient / root) if count else width
        comparator = live - shift
        chance = shift / (live - failed)
        check_replay(mix(live, failed, chance), comparator, "identical runtime observation law")
        distance = calibration_tv(count, live, comparator)
        if count in plan["enumerated_counts"]:
            check_replay(distance, direct_tv(count, live, comparator), "binomial TV against all ordered paths")
        minimum = min(failure_posterior(failed, comparator, chance))
        forced_risk = minimum * max(Fraction(0), 1 - beta - distance)
        rows.append({
            "calibration_count": count, "comparator": str(comparator), "proposal_probability": str(chance),
            "total_variation": str(distance), "minimum_runtime_failure_posterior": str(minimum),
            "false_risk_floor": str(forced_risk),
            "gates": {"small_joint_total_variation": distance <= max_tv, "strict_risk_floor": forced_risk > 0},
        })
    return rows


def active_control(plan, live, low, beta):
    failed = [Fraction(*pair) for pair in plan["active_failed_positive"]]
    post_action = [(live - low) / (live - q) for q in failed]
    before = [mix(live, q, post_action[0]) for q in failed]
    after = [mix(live, q, e) for q, e in zip(failed, post_action, strict=True)]
    check_replay(after, [low] * len(failed), "post-action controls hide both laws")
    # Under the common failure proposal, the expected signed contrast equals
    # the observed mode difference divided by two.
    contrast = (before[0] - before[1]) / 2
    check_replay(contrast, post_action[0] * (failed[0] - failed[1]) / 2, "private-action contrast")
    minimum = min(min(failure_posterior(q, p, e))
                  for q, p, e in zip(failed, after, post_action, strict=True))
    return {
        "common_failure_proposal": str(post_action[0]), "before_action_marginals": list(map(str, before)),
        "expected_signed_contrast": str(contrast), "after_action_proposals": list(map(str, post_action)),
        "after_action_marginals": list(map(str, after)), "after_action_posterior_floor": str(minimum),
        "after_action_false_risk_floor": str(minimum * (1 - beta)),
        "gates": {"private_common_proposal_visible": before[0] != before[1], "revealed_probe_erases_contrast": contrast < 0
                  and after[0] == after[1]},
    }


def generate(raw):
    plan = read_json(raw)
    failed, low, live, beta = [Fraction(*plan[key]) for key in (
        "known_failed_positive", "restored_minimum", "restored_maximum", "miss_budget")]
    check_replay(0 < failed < low < live < 1, True, "separated positive-support probabilities")
    rows = exact_calibration_rows(plan, live, failed, low, beta)
    chance = (live - low) / (live - failed)
    checks = audit_runtime_identity(plan["direct_runtime_length"], live, failed, low, chance)
    return {"protocol_sha256": sha256(raw).hexdigest(), "runtime_identity_audits": checks,
            "trusted_calibration": rows, "active_control": active_control(plan, live, low, beta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    report = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(report, read_validation(args.output), "calibrated hidden revocation")
    else:
        write_validation(args.output, report)
    for row in report["trusted_calibration"]:
        print(row["calibration_count"], float(Fraction(row["total_variation"])), float(Fraction(row["false_risk_floor"])))
    print(report["active_control"])


if __name__ == "__main__":
    main()
