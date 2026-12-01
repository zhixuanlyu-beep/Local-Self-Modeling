"""Quantify late-action risk for overlapping and singular intent signals."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .evidence import check_replay
from .external_feedback_study import round_report
from .silent_action_gap_minimax_study import channel_minimax, one_gap
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/noisy-action-intent-minimax.json"
REPORT = ROOT / "results/noisy-action-intent-minimax.json.gz"


def likelihood_order(no_intent, intent):
    return sorted(((p0, p1) for p0, p1 in zip(no_intent, intent, strict=True) if p1),
                  key=lambda pair: pair[0] / pair[1])


def roc(tiers, budget):
    success = 0.0
    for p0, p1 in tiers:
        use = min(1.0, budget / p0) if p0 else 1.0
        success += use * p1
        budget -= use * p0
        budget = max(budget, 0)
    return success


def one_fault_value(horizon, cap, tiers):
    """Greedily preserve survival at each slot, then find the largest common risk."""
    def feasible(target):
        mass = 1.0
        for t in range(horizon):
            maximum = cap * mass
            if target > maximum:
                return False
            if t == horizon - 1:
                return True
            remaining = target
            for p0, p1 in tiers:
                take = min(maximum, remaining / p1)
                mass -= take * p0
                remaining -= take * p1
                if remaining <= 0:
                    break
        return True

    low, high = 0.0, cap
    for _ in range(46):
        midpoint = (low + high) / 2
        if feasible(midpoint):
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2


def general_bounds(curve, horizon, budget, cap, power):
    u = min(1, budget / (cap * horizon))
    u_low = min(1, budget / (2 * cap * horizon))
    floor = power * cap * curve(0)
    return {"floor": floor, "lower": max(floor, power * cap * curve(u_low) / 2),
            "upper": power * cap * curve(u)}


def exact_short(plan):
    settings = plan["short"]
    h = settings["horizon"]
    cap = Fraction(*settings["cap"])
    left, right = ([Fraction(*part) for part in settings[key]] for key in ("no_intent", "intent"))
    check_replay(settings["budget"], 1, "rational short case has a single fault")
    responses = []
    for choices in product((0, 1), repeat=h * len(left)):
        remaining = Fraction(1)
        risks = []
        for t in range(h):
            picks = choices[t * len(left):(t + 1) * len(left)]
            risks.append(cap * remaining * sum(k * p for k, p in zip(picks, right, strict=True)))
            remaining *= 1 - cap * sum(k * p for k, p in zip(picks, left, strict=True))
        responses.append(risks)
    rows = np.column_stack((np.array(responses, dtype=float), -np.ones(len(responses))))
    result = linprog([0] * h + [1], A_ub=rows, b_ub=np.zeros(len(rows)),
                     A_eq=[[1] * h + [0]], b_eq=[1], bounds=(0, None), method="highs")
    check_replay(bool(result.success), True, "short ordered response game")
    weights = [Fraction(float(x)).limit_denominator(10**6) for x in result.x[:-1]]
    check_replay(sum(weights), Fraction(1), "rational action mixture")
    mixture = [(Fraction(float(-weight)).limit_denominator(10**6), row)
               for weight, row in zip(result.ineqlin.marginals, responses, strict=True) if weight < -1e-10]
    check_replay(sum(weight for weight, _ in mixture), Fraction(1), "rational fault mixture")
    lower = min(sum(weight * row[t] for weight, row in mixture) for t in range(h))
    upper = max(sum(w * value for w, value in zip(weights, row, strict=True)) for row in responses)
    check_replay(lower, upper, "short game solved exactly on both sides")
    actual = channel_minimax(h, 1, float(cap), list(map(float, left)), list(map(float, right)), plan["tolerance"])
    check_replay(abs(actual["lower"] - float(lower)) <= plan["tolerance"], True,
                 "flow solution matches enumerated exact response game")
    return {"value": str(lower), "extreme_responses": len(responses), "weights": list(map(str, weights)),
            "attaining_fault_mixture": [{"weight": str(w), "risks": list(map(str, row))} for w, row in mixture]}


def run(plan):
    cap, power, tolerance = plan["rho"], plan["power"], plan["tolerance"]
    all_channels = {}
    for name, data in plan["channels"].items():
        p0, p1 = data["no_intent"], data["intent"]
        tiers = likelihood_order(p0, p1)
        finite = {}
        for h, j in product(plan["horizons"], plan["budgets"]):
            result = channel_minimax(h, j, cap, p0, p1, tolerance)
            expected = general_bounds(lambda u: roc(tiers, u), h, j, cap, power)
            value = power * result["lower"]
            check_replay(expected["lower"] - tolerance <= value <= expected["upper"] + tolerance,
                         True, "finite value lies within the ROC bounds")
            check_replay(power * result["uniform"] <= expected["upper"] + tolerance,
                         True, "uniform private scheduling has the ROC guarantee")
            if j == 1:
                check_replay(abs(result["lower"] - one_fault_value(h, cap, tiers)) <= tolerance, True,
                             "independent inverse-ROC recursion")
                if name == "singular":
                    check_replay(abs(result["lower"] - one_gap(h, cap, roc(tiers, 0))) <= tolerance,
                                 True, "known erasure-channel formula")
            finite[f"{h}/{j}"] = {"risk": value, "roc_bounds": expected, "uniform": power * result["uniform"]}
        long = {str(h): power * one_fault_value(h, cap, tiers) for h in plan["long_horizons"]}
        total_variation = sum(abs(a - b) for a, b in zip(p0, p1, strict=True)) / 2
        all_channels[name] = {"total_variation": total_variation, "long_limit": power * cap * roc(tiers, 0),
                              "finite": finite, "one_fault_long_horizons": long}
    for name in ("singular", "rare_false_hint", "overlap"):
        check_replay(abs(all_channels[name]["total_variation"] - 0.2) < tolerance, True, "same single-slot information control")
    example = plan["continuous_example"]
    exponent = float(Fraction(*example["roc_exponent"]))
    continuous = {str(h): general_bounds(lambda u: u**exponent, h, example["budget"], cap, power)
                  for h in plan["long_horizons"]}
    return {"channels": all_channels, "continuous_example": continuous,
            "exact_short": exact_short(plan)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    report = round_report({"protocol_sha256": sha256(raw).hexdigest(), **run(read_json(raw))})
    if args.stage == "verify":
        check_replay(read_validation(args.output), report, "noisy action intent replay")
    else:
        write_validation(args.output, report)
    for name, channel in report["channels"].items():
        print(name, channel["total_variation"], channel["long_limit"], channel["one_fault_long_horizons"])
    print(report["exact_short"], report["continuous_example"])


if __name__ == "__main__":
    main()
