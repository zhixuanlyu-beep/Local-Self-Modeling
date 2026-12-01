"""Check the controlled-variance information limit at a physical deadline."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import log2, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .evidence import check_replay
from .external_feedback_study import round_report
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/second-order-controlled-certification.json"
REPORT = ROOT / "results/second-order-controlled-certification.json"
NORMAL = NormalDist()
POLICIES = ("optimal", "low", "high", "variance_feedback")


def models(raw, information):
    actions = []
    dispersions = []
    for entries in raw.values():
        rows = [(s, t, Fraction(num, den), Fraction(num, den)*Fraction(2)**(-s))
                for s, t, num, den in entries]
        check_replay(sum(row[2] for row in rows) == sum(row[3] for row in rows) == 1,
                     True, "each action is a normalized likelihood experiment")
        duration = sum(t*p for _,t,p,_ in rows)
        check_replay(sum(s*p for s,_,p,_ in rows) == information*duration,
                     True, "equal mean information per physical tick")
        dispersions.append(sum(p*(s-information*t)**2 for s,t,p,_ in rows)/duration)
        actions.append(rows)
    check_replay(dispersions[0] < dispersions[1], True, "ordered effective dispersions")
    return actions, dispersions


def limit_probability(z, low, high):
    if z >= 0:
        return 2*high/(low+high)*NORMAL.cdf(-z/high)
    return 1 - 2*low/(low+high)*NORMAL.cdf(z/low)


def optimized_tail(actions, information, horizon, cutoff, policy):
    max_step = max(abs(s) for action in actions for s,_,_,_ in action)
    end = np.arange(-max_step*horizon, max_step*horizon+1)
    values = [(end >= cutoff).astype(float)]
    for remaining in range(1, horizon+1):
        bound = max_step*(horizon-remaining)
        scores = np.arange(-bound, bound+1)
        outcomes = []
        for action in actions:
            prediction = np.zeros(len(scores))
            pending_h = pending_f = 0
            for s, t, restored, failed in action:
                if t <= remaining:
                    start = max_step*t+s
                    prediction += float(restored)*values[remaining-t][start:start+len(scores)]
                else:
                    pending_h += restored
                    pending_f += failed
            if pending_h:
                prefix = log2(float(pending_h/pending_f))
                prediction += float(pending_h)*(scores+prefix >= cutoff)
            outcomes.append(prediction)
        low, high = outcomes
        if policy == "optimal":
            values.append(np.maximum(low, high))
        elif policy == "variance_feedback":
            boundary = cutoff-float(information)*remaining
            values.append(np.where(scores < boundary, high, low))
        else:
            values.append(low if policy == "low" else high)
    return float(values[-1][0])


def exact_short(actions, horizon, threshold):
    def recurrence(remaining, score, bank, tail):
        if remaining == 0:
            return Fraction(score >= threshold)
        total = sum(p*tail(remaining-t, score+s) for s,t,p,_ in bank if t <= remaining)
        pending_h = sum(p for _,t,p,_ in bank if t > remaining)
        pending_f = sum(q for _,t,_,q in bank if t > remaining)
        if pending_h and pending_h*Fraction(2)**(score-threshold) >= pending_f:
            total += pending_h
        return total

    @lru_cache(maxsize=None)
    def optimal(t, s):
        return max(recurrence(t, s, a, optimal) for a in actions)

    @lru_cache(maxsize=None)
    def fixed(t, s, schedule):
        if not t:
            return Fraction(s >= threshold)
        return recurrence(t, s, actions[schedule[0]], lambda remaining, score: fixed(remaining, score, schedule[1:]))

    best_fixed, sequence = max((fixed(horizon, 0, schedule), schedule)
                               for schedule in product(range(len(actions)), repeat=horizon))
    return {"optimal": str(optimal(horizon, 0)), "best_fixed": str(best_fixed), "best_sequence": list(sequence)}


def build(plan, digest):
    rate = Fraction(*plan["common_information_bits_per_tick"])
    beta = plan["miss_probability"]
    all_models = {}
    for name, specifications in plan["models"].items():
        actions, variance = models(specifications, rate)
        low, high = map(sqrt, variance)
        z_act = low*NORMAL.inv_cdf(beta*(low+high)/(2*low))
        z_preassigned = low*NORMAL.inv_cdf(beta)
        check_replay(beta < low/(low+high), True, "normal limit inverted in positive protection branch")
        summary = {}
        for horizon in plan["physical_horizons"]:
            row = {}
            for z in plan["normalized_thresholds_bits"]:
                cutoff = float(rate)*horizon+z*sqrt(horizon)
                records = {key: optimized_tail(actions, rate, horizon, cutoff, key) for key in POLICIES}
                limits = {"optimal": limit_probability(z, low, high), "low": NORMAL.cdf(-z/low), "high": NORMAL.cdf(-z/high)}
                row[str(z)] = {"cutoff_bits": cutoff, "probabilities": records, "limits": limits}
            summary[str(horizon)] = row
        end = summary[str(max(plan["physical_horizons"]))]
        tolerance = plan["largest_horizon_normal_limit_tolerance"]
        exact = exact_short(actions, plan["exact_short_horizon"], plan["exact_short_likelihood_threshold_bits"])
        finite_dp = optimized_tail(actions, rate, plan["exact_short_horizon"], plan["exact_short_likelihood_threshold_bits"], "optimal")
        check_replay(abs(finite_dp-float(Fraction(exact["optimal"]))) < 1e-12, True, "exact short physical-time recurrence")
        all_models[name] = {"variance_bits_squared_per_tick": list(map(str, variance)),
                            "causal_exponent_second_coefficient_bits": z_act,
                            "preassigned_exponent_second_coefficient_bits": z_preassigned,
                            "exact_short": exact, "horizons": summary, "gates": {
                                "largest_matches_limit": all(abs(row["probabilities"][key]-value) <= tolerance
                                                            for row in end.values() for key, value in row["limits"].items()),
                                "adaptive_strictly_beats_both_homogeneous": any(
                                    row["probabilities"]["optimal"] > max(row["probabilities"]["low"], row["probabilities"]["high"])
                                    for row in end.values()),
                            }}
    return round_report({"protocol_sha256": digest, "models": all_models})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    result = build(read_json(raw), sha256(raw).hexdigest())
    if args.stage == "verify":
        check_replay(result, read_json(REPORT.read_bytes()), "second-order controlled certification")
    else:
        write_frozen(REPORT, result)
    for name, row in result["models"].items():
        print(name, row["gates"], row["exact_short"],
              row["preassigned_exponent_second_coefficient_bits"], row["causal_exponent_second_coefficient_bits"])


if __name__ == "__main__":
    main()
