"""Check how partial history changes achievable silent-gap risk."""

import argparse
from fractions import Fraction
from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import round_report
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/observed-history-action-limit.json"
REPORT = ROOT / "results/observed-history-action-limit.json.gz"


def row_times_matrix(row, matrix):
    return tuple(sum(value * transition for value, transition in zip(row, column, strict=True))
                 for column in zip(*matrix, strict=True))


def exclusive_mass(no_intent, intent):
    return tuple(sum(p1 for p0, p1 in zip(row0, row1, strict=True) if p0 == 0)
                 for row0, row1 in zip(no_intent, intent, strict=True))


def minimal_posterior_by_word(stationary, transition, costs, observation, max_length):
    """Enumerate all feasible prefixes, retaining each prefix's exact mass."""
    pending = [((), stationary)]
    minima = {}
    for length in range(1, max_length + 1):
        children = []
        for word, mass in pending:
            for symbol in sorted(set(observation)):
                restricted = tuple(value if obs == symbol else 0
                                   for value, obs in zip(mass, observation, strict=True))
                if sum(restricted):
                    children.append((word + (symbol,), restricted))
        scored = [(sum(value * cost for value, cost in zip(mass, costs, strict=True)) / sum(mass), word)
                  for word, mass in children]
        minima[length] = min(scored)
        pending = [(word, row_times_matrix(mass, transition)) for word, mass in children]
    return minima


def consecutive_zero_posterior(stationary, transition, n):
    left, right = stationary[:2]
    for _ in range(n - 1):
        left, right = left * transition[0][0] + right * transition[1][0], left * transition[0][1] + right * transition[1][1]
    return right / (left + right)


def run_rule_forward(stationary, transition, costs, qualifies, length, block):
    live = np.zeros((length, len(stationary)))
    live[0] = stationary
    hits, hit_cost = 0.0, 0.0
    for _ in range(block):
        selected = live[-1, qualifies]
        hits += selected.sum()
        hit_cost += selected @ costs[qualifies]
        remaining = np.zeros_like(live)
        remaining[0, ~qualifies] = live[:, ~qualifies].sum(axis=0)
        remaining[1:, qualifies] = live[:-1, qualifies]
        live = remaining @ transition
    check_replay(abs(float(hits + live.sum()) - 1) < 1e-11, True, "run-rule mass conservation")
    return float(hits), float(hit_cost)


def run_rule_matrix(stationary, transition, costs, qualifies, length, block):
    n = len(stationary)
    last = length * n
    kernel = np.zeros((last + 2, last + 2))
    kernel[-2:, -2:] = np.eye(2)
    for run in range(length):
        for x in range(n):
            nxt = run + 1 if qualifies[x] else 0
            if nxt == length:
                kernel[run * n + x, -2:] = (1 - costs[x], costs[x])
            else:
                kernel[run * n + x, nxt * n:(nxt + 1) * n] = transition[x]
    final = stationary @ np.linalg.matrix_power(kernel, block)[:n, -2:]
    return float(final.sum()), float(final[1])


def analytic_odds_limit(kind, transition):
    if kind == "zero":
        check_replay(transition[0][1] == transition[1][0] == 0
                     and transition[0][0] > transition[1][1], True, "diagonal persistence model")
        return 0.0
    check_replay(kind, "sqrt(5)-2", "registered positive filter fixed point")
    check_replay(transition[0][:2] == (Fraction(4, 5), Fraction(1, 10))
                 and transition[1][:2] == (Fraction(1, 10), Fraction(2, 5)), True, "fixed-point transition")
    return sqrt(5) - 2


def study_channel(plan, spec):
    alpha, rho, budget = (plan[key] for key in ("power", "rho", "budget"))
    stationary = tuple(Fraction(*p) for p in spec["stationary"])
    no_intent, intent = (tuple(tuple(Fraction(*p) for p in row) for row in spec[key])
                         for key in ("no_intent", "intent"))
    check_replay(row_times_matrix(stationary, no_intent), stationary, "exact stationary start")
    costs = exclusive_mass(no_intent, intent)
    coarse, task = (tuple(spec[key]) for key in ("coarse_bit", "task_bit"))
    check_replay(costs, tuple(map(Fraction, task)), "task bit is sufficient for singular cost")
    check_replay(coarse, (0, 0) + (1,) * (len(coarse) - 2), "coarse bit identifies a pair of states")
    odds_limit = analytic_odds_limit(spec["within_zero_odds_limit"], no_intent)
    baseline_cost = consecutive_zero_posterior(stationary, no_intent, 1)
    limits = {"blind": alpha * rho * sum(p * c for p, c in zip(stationary, costs, strict=True)),
              "full_state": alpha * rho * min(costs), "task_bit": alpha * rho * min(costs),
              "one_symbol_baseline": alpha * rho * baseline_cost,
              "coarse_history": alpha * rho * odds_limit / (1 + odds_limit)}
    max_length = plan["exact_word_check_max_length"]
    minima = minimal_posterior_by_word(stationary, no_intent, costs, coarse, max_length)
    for length, (minimum, word) in minima.items():
        check_replay(minimum, consecutive_zero_posterior(stationary, no_intent, length),
                     "all-zero posterior attains the exact feasible-word minimum")
        check_replay(word, (0,) * length, "minimum attained on all-zero history")
    word_curve = {str(k): str(consecutive_zero_posterior(stationary, no_intent, k))
                  for k in plan["qualifying_word_lengths"]}
    likelihood_ratio = float(max(p1 / p0 for row0, row1 in zip(no_intent, intent, strict=True)
                                 for p0, p1 in zip(row0, row1, strict=True) if p0))
    pi = np.array(stationary, dtype=float)
    kernel = np.array(no_intent, dtype=float)
    costs_array = np.array(costs, dtype=float)
    policies = {"task_bit": (np.array(task) == 0, [1]),
                "coarse_history": (np.array(coarse) == 0, plan["qualifying_word_lengths"])}
    summaries = {}
    for name, (qualifies, words) in policies.items():
        candidates = []
        for block in plan["block_lengths"]:
            for length in words:
                hit, cost = run_rule_forward(pi, kernel, costs_array, qualifies, length, block)
                independent_hit, independent_cost = run_rule_matrix(pi, kernel, costs_array, qualifies, length, block)
                check_replay(max(abs(hit - independent_hit), abs(cost - independent_cost)) < 1e-11,
                             True, "independent absorbing-block calculation")
                # The conditional cost is reported even if activation cannot attain target power.
                candidates.append({"block": block, "word": length, "natural_power": hit, "cost": cost / hit,
                                   "certifies_target_power": hit >= alpha})
        best = {}
        for horizon in plan["horizons"]:
            feasible = []
            for choice in candidates:
                blocks = horizon // choice["block"]
                if not choice["certifies_target_power"] or blocks == 0:
                    continue
                overlap = alpha / choice["natural_power"] * likelihood_ratio * budget / blocks
                upper = min(alpha * rho, alpha * rho * choice["cost"] + overlap)
                check_replay(upper >= limits[name] - 1e-11, True, "achievable risk respects the asymptotic floor")
                feasible.append({"block": choice["block"], "word": choice["word"], "risk_upper": upper})
            best[str(horizon)] = min(feasible, key=lambda item: item["risk_upper"]) if feasible else None
        summaries[name] = {"candidates": candidates, "best": best}
    return {"comparison": limits, "all_zero_word_cost": word_curve, "verified_exact_word_lengths": max_length,
            "likelihood_ratio": likelihood_ratio, "block_rules": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    report = round_report({"protocol_sha256": sha256(raw).hexdigest(), "channels": {
        name: study_channel(plan, spec) for name, spec in plan["channels"].items()
    }})
    if args.stage == "verify":
        check_replay(read_validation(args.output), report, "controller-visible history replay")
    else:
        write_validation(args.output, report)
    for name, channel in report["channels"].items():
        print(name, channel["comparison"], channel["all_zero_word_cost"])
        for policy, result in channel["block_rules"].items():
            print(policy, result["best"], sum(not row["certifies_target_power"] for row in result["candidates"]))


if __name__ == "__main__":
    main()
