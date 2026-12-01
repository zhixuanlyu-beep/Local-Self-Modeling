"""Calibrate the finite-horizon risk of a rare binary intent hint."""

import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from hashlib import sha256
from itertools import product
from math import exp, expm1, log, log1p
from pathlib import Path

from scipy.stats import binom

from .evidence import check_replay
from .external_feedback_study import round_report
from .noisy_action_intent_minimax_study import likelihood_order, one_fault_value
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/intent-leakage-identification.json"
REPORT = ROOT / "results/intent-leakage-identification.json.gz"


def count_test(n, high_risk_rate, low_risk_rate, error):
    """Report low risk above the threshold and sometimes at the threshold."""
    threshold = int(binom.isf(error, n, high_risk_rate))
    type_i_above = binom.sf(threshold, n, high_risk_rate)
    type_i_at = binom.pmf(threshold, n, high_risk_rate)
    tie = min(1.0, max(0.0, (error - type_i_above) / type_i_at))
    type_ii = binom.cdf(threshold - 1, n, low_risk_rate) + (1 - tie) * binom.pmf(threshold, n, low_risk_rate)
    return {"threshold": threshold, "tie_low_risk": float(tie), "false_high_risk": float(type_ii)}


def minimum_composite_sample(high_risk_rate, low_risk_rate, error):
    low, high = 0, 1
    while count_test(high, high_risk_rate, low_risk_rate, error)["false_high_risk"] > error:
        low, high = high, high * 2
    while high - low > 1:
        n = (low + high) // 2
        if count_test(n, high_risk_rate, low_risk_rate, error)["false_high_risk"] > error:
            low = n
        else:
            high = n
    return high


def lower_tail(n, threshold, p):
    """Return the probabilities strictly below and at an integer threshold."""
    mass = exp(n * log1p(-p))
    total = 0.0
    odds = p / (1 - p)
    for k in range(threshold):
        total += mass
        mass *= (n - k) / (k + 1) * odds
    return total, mass


def independently_check(n, test, high_risk_rate, low_risk_rate, error):
    threshold, tie = test["threshold"], test["tie_low_risk"]
    left_below, left_equal = lower_tail(n, threshold, high_risk_rate)
    right_below, right_equal = lower_tail(n, threshold, low_risk_rate)
    check_replay(abs(1 - left_below - (1 - tie) * left_equal - error) < 1e-10,
                 True, "exact type-I target is recovered")
    type_ii = right_below + (1 - tie) * right_equal
    check_replay(abs(type_ii - test["false_high_risk"]) < 1e-10, True, "independent type-II probability")
    return type_ii


def minimum_structural_sample(delta, error):
    with localcontext() as context:
        context.prec = 40
        p = Decimal(str(delta))
        beta = Decimal(str(error))
        log_target = (beta / (1 - beta)).ln()
        return int((log_target / (1 - p).ln()).to_integral_value(rounding=ROUND_CEILING))


def structural_error(n, delta):
    no_hits = exp(n * log1p(-delta))
    return no_hits / (1 + no_hits)


def run(plan):
    power, cap, b, beta = (plan[name] for name in ("alpha", "rho", "intent_hint_rate", "error"))
    c, k = (plan[name] for name in ("high_risk_rate_multiplier", "low_risk_rate_multiplier"))
    anchor = power * cap * b
    cases = []
    for h, j in product(plan["horizons"], plan["budgets"]):
        u = j / (cap * h)
        left, right = c * u, k * u
        check_replay(0 < left < right <= b, True, "registered rates belong to the monotone channel family")
        high_risk_lower, low_risk_upper = (1 - c) * anchor, anchor / k
        n_exact = minimum_structural_sample(right, beta)
        check_replay(structural_error(n_exact, right) <= beta < structural_error(n_exact - 1, right),
                     True, "structural sample size is sharp")
        n_composite = minimum_composite_sample(left, right, beta)
        at_min = count_test(n_composite, left, right, beta)
        before_min = count_test(n_composite - 1, left, right, beta)
        check_replay(n_composite >= n_exact, True, "the structural comparison is a subproblem")
        check_replay(
            independently_check(n_composite, at_min, left, right, beta) <= beta
            < independently_check(n_composite - 1, before_min, left, right, beta),
            True, "count-test sample size is sharp",
        )
        exact_risks = {}
        if j == 1:
            for name, rate in (("high_risk_edge", left), ("low_risk_edge", right)):
                tiers = likelihood_order((1 - rate, rate), (1 - b, b))
                exact_risks[name] = power * one_fault_value(h, cap, tiers)
            check_replay(exact_risks["high_risk_edge"] >= high_risk_lower
                         and exact_risks["low_risk_edge"] <= low_risk_upper,
                         True, "finite-horizon separation holds at the exact one-fault value")
        cases.append({
            "horizon": h, "budget": j, "u": u, "background_rates": [left, right],
            "uniform_risk_bounds": [high_risk_lower, low_risk_upper], "boundary_risks": exact_risks,
            "minimum_structural_samples": n_exact, "minimum_composite_samples": n_composite,
            "optimal_at_minimum": at_min, "optimal_at_predecessor": before_min,
        })
    zero_hit_limits = {str(n): -expm1(log(beta) / n) for n in plan["observations_per_zero_hit_example"]}
    return {"cases": cases, "zero_hit_upper_limits": zero_hit_limits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    report = round_report({"protocol_sha256": sha256(raw).hexdigest(), **run(read_json(raw))})
    if args.stage == "verify":
        check_replay(read_validation(args.output), report, "intent leakage calibration replay")
    else:
        write_validation(args.output, report)
    for row in report["cases"]:
        print(row["horizon"], row["budget"], row["minimum_structural_samples"],
              row["minimum_composite_samples"], row["boundary_risks"],
              row["optimal_at_minimum"], row["optimal_at_predecessor"]["false_high_risk"])
    print("95% upper bounds after zero hits", report["zero_hit_upper_limits"])


if __name__ == "__main__":
    main()
