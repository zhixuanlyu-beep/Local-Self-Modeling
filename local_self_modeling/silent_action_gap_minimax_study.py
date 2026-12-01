"""Solve the finite private scheduling game for unobservable action-gap faults."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import expm1, log1p
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .evidence import check_replay
from .external_feedback_study import round_report
from .external_hidden_revocation_study import pinned
from .paired_readout_optional_timing_study import hit
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/silent-action-gap-minimax.json"
REPORT = ROOT / "results/silent-action-gap-minimax.json.gz"


def one_gap(horizon, cap, exposure):
    if not cap or exposure == 1:
        return cap
    if not exposure:
        return cap / (1 + (horizon - 1) * cap)
    log_growth = log1p(exposure * cap / (1 - exposure))
    denom = exposure - (1 - exposure) * expm1(-(horizon - 1) * log_growth)
    return exposure * cap / denom


def channel_worst_response(weights, budget, cap, no_intent, intent):
    """Backward recursion, independent of the occupation-measure optimization."""
    no_intent, intent = np.asarray(no_intent), np.asarray(intent)
    value = np.zeros(budget + 1)
    for weight in reversed(weights):
        gain_if_marked = intent * weight + (value[1:] - value[:-1])[:, None] * no_intent
        value[:-1] += cap * np.maximum(gain_if_marked, 0).sum(axis=1)
    return float(value[0])


def worst_response(weights, budget, cap, exposure):
    return channel_worst_response(weights, budget, cap, (1, 0), (1 - exposure, exposure))


def minimax(horizon, budget, cap, exposure, tolerance):
    return channel_minimax(horizon, budget, cap, (1, 0), (1 - exposure, exposure), tolerance)


def channel_minimax(horizon, budget, cap, no_intent, intent, tolerance):
    capacity = min(horizon, budget)
    if not cap or not capacity:
        return {"lower": 0.0, "upper": 0.0, "uniform": 0.0,
                "action_weights": [1 / horizon] * horizon}
    no_intent, intent = np.asarray(no_intent), np.asarray(intent)
    signals = len(no_intent)
    check_replay(no_intent.shape, intent.shape, "intent signal alphabet")
    check_replay(bool(min(no_intent.min(), intent.min()) >= 0 and abs(no_intent.sum() - 1) < tolerance and
                      abs(intent.sum() - 1) < tolerance), True, "intent channel is normalized")
    occupancy = np.arange(horizon * (capacity + 1)).reshape(horizon, capacity + 1)
    mark = np.arange(occupancy.size, occupancy.size + horizon * capacity * signals).reshape(horizon, capacity, signals)
    theta = occupancy.size + mark.size
    eq_rows, eq_cols, eq_values = [], [], []
    for t in range(horizon - 1):
        for used in range(capacity + 1):
            i = t * (capacity + 1) + used
            terms = [(occupancy[t + 1, used], 1), (occupancy[t, used], -1)]
            if used < capacity:
                terms.extend(zip(mark[t, used], no_intent, strict=True))
            if used > 0:
                terms.extend(zip(mark[t, used - 1], -no_intent, strict=True))
            for column, value in terms:
                eq_rows.append(i)
                eq_cols.append(column)
                eq_values.append(value)
    ab_rows, ab_cols, ab_values = [], [], []
    for t in range(horizon):
        terms = [(theta, 1), *zip(mark[t].ravel(), np.tile(-intent, capacity), strict=True)]
        for column, coefficient in terms:
            ab_rows.append(t)
            ab_cols.append(column)
            ab_values.append(coefficient)
        for used in range(capacity):
            for z in range(signals):
                index = horizon + (t * capacity + used) * signals + z
                ab_rows.extend((index, index))
                ab_cols.extend((mark[t, used, z], occupancy[t, used]))
                ab_values.extend((1, -cap))
    rows_eq = (horizon - 1) * (capacity + 1)
    rows_ub = horizon + mark.size
    constraints = coo_matrix((eq_values, (eq_rows, eq_cols)), shape=(rows_eq, theta + 1)).tocsr()
    limits = coo_matrix((ab_values, (ab_rows, ab_cols)), shape=(rows_ub, theta + 1)).tocsr()
    bounds = [(0, None)] * (theta + 1)
    for j, column in enumerate(occupancy[0]):
        value = int(j == 0)
        bounds[column] = (value, value)
    objective = np.zeros(theta + 1)
    objective[theta] = -1
    solution = linprog(objective, A_eq=constraints, b_eq=np.zeros(rows_eq),
                       A_ub=limits, b_ub=np.zeros(rows_ub), bounds=bounds, method="highs",
                       options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if not solution.success:
        raise ValueError(f"Scheduling optimization failed: {solution.message}")
    weights = -solution.ineqlin.marginals[:horizon]
    check_replay(bool(np.min(weights) >= -tolerance and abs(weights.sum() - 1) <= tolerance), True,
                 "controller dual distribution")
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    states = solution.x[occupancy]
    marks = solution.x[mark]
    check_replay(bool(np.max(abs(states.sum(axis=1) - 1)) <= tolerance and
                      np.max(marks - cap * states[:, :-1, None]) <= tolerance),
                 True, "feasible fault occupation measure")
    lower = float(np.min(marks.sum(axis=1) @ intent))
    upper = channel_worst_response(weights, capacity, cap, no_intent, intent)
    check_replay(abs(upper - lower) <= tolerance and abs(lower - float(-solution.fun)) <= tolerance,
                 True, "independent scheduler values agree")
    return {"lower": lower, "upper": upper,
            "uniform": channel_worst_response(np.full(horizon, 1 / horizon), capacity, cap, no_intent, intent),
            "action_weights": weights.tolist()}


def short_primal_dual(plan):
    example = plan["short_exact"]
    horizon, budget = example["horizon"], example["budget"]
    cap = Fraction(*example["cap"])
    leak = Fraction(*example["exposure"])
    response_rows = []
    for policy in product((False, True), repeat=horizon * budget):
        probabilities = [Fraction(1)] + [Fraction()] * budget
        risks = []
        for t in range(horizon):
            requested = [cap * probabilities[j] * policy[t * budget + j] for j in range(budget)]
            risks.append((1 - leak) * sum(requested) + leak * cap * sum(probabilities[:-1]))
            inflow = [Fraction()] + requested
            outflow = [*requested, Fraction()]
            probabilities = [x + y - z for x, y, z in zip(probabilities, inflow, outflow, strict=True)]
        response_rows.append(risks)
    observed = np.array(response_rows, dtype=float)
    matrix = np.column_stack((observed, -np.ones(len(response_rows))))
    result = linprog([0] * horizon + [1], A_ub=matrix, b_ub=np.zeros(len(matrix)),
                     A_eq=[[1] * horizon + [0]], b_eq=[1], bounds=(0, None), method="highs")
    check_replay(bool(result.success), True, "enumerated schedule game is feasible")
    controller = [Fraction(float(w)).limit_denominator(10**6) for w in result.x[:horizon]]
    fault = [(Fraction(float(-weight)).limit_denominator(10**6), row)
             for weight, row in zip(result.ineqlin.marginals, response_rows, strict=True) if weight < -1e-10]
    check_replay(sum(controller), Fraction(1), "exact controller mass")
    check_replay(sum(w for w, _ in fault), Fraction(1), "exact fault mixture mass")
    upper = max(sum(w * p for w, p in zip(controller, row, strict=True)) for row in response_rows)
    lower = min(sum(w * row[i] for w, row in fault) for i in range(horizon))
    check_replay(upper, lower, "exact optimality against all short extreme responses")
    computed = minimax(horizon, budget, float(cap), float(leak), plan["tolerance"])
    check_replay(abs(float(lower) - computed["lower"]) < plan["tolerance"],
                 True, "enumerated exact Markov policies match the occupation optimization")
    return {"extremal_policies": len(response_rows), "value": str(lower),
            "controller_weights": list(map(str, controller)),
            "fault_mixture": [{"weight": str(w), "risks": list(map(str, row))} for w, row in fault]}


def receipt_rule_response(slots, candidates, favorable, budget, cap, exposure):
    """Worst response when a favorable outcome must accompany a private candidate."""
    possible_good = slots - candidates
    future = np.zeros((possible_good + 2, budget + 1))
    for n in range(slots - 1, -1, -1):
        k = np.arange(min(n, possible_good) + 1)
        issue = (candidates / (slots - k))[:, None]
        if_continues = 1 - issue
        skipped = future[k + 1, :-1]
        marked = future[k + 1, 1:]
        on_good = (issue * exposure * cap + if_continues * skipped +
                   cap * np.maximum(issue * (1 - exposure) + if_continues * (marked - skipped), 0))
        future[k, :-1] = (1 - favorable) * future[k, :-1] + favorable * on_good
    return float(future[0, 0])


def run(plan):
    tolerance = plan["tolerance"]
    grid = []
    for horizon, budget, cap, leak in product(plan["horizons"], plan["budgets"],
                                              plan["conditional_caps"], plan["exposure_probabilities"]):
        found = minimax(horizon, budget, cap, leak, tolerance)
        value = found["lower"]
        if budget == 1:
            check_replay(abs(value - one_gap(horizon, cap, leak)) < tolerance, True, "single-run closed form")
        if leak == 1:
            check_replay(abs(value - cap) < tolerance, True, "full intention exposure limit")
        if cap == 1 and leak == 0:
            check_replay(abs(value - min(budget / horizon, 1)) < tolerance, True, "hidden full-hazard limit")
        check_replay(value + tolerance >= leak * cap and found["uniform"] + tolerance >= value,
                     True, "leak floor and uniform schedule ordering")
        grid.append({"horizon": horizon, "budget": budget, "cap": cap, "exposure": leak, **found})

    design = plan["plant_comparison"]
    probe_horizon = design["probe_horizon"]
    slots = probe_horizon - (probe_horizon + 1) // 2 + 1
    rows = {}
    for name, data in pinned(plan["archive"])["plants"].items():
        m = data["candidate_count"]
        p = data["healthy_read_and_action_diagnostic"][design["gain"]]["mean"]**2
        active = plan["power"] / hit(p, m)
        check_replay(active <= 1, True, "matched power can be obtained by thinning")
        observed = []
        for leak in design["exposure_probabilities"]:
            response = receipt_rule_response(slots, m, p, design["budget"], design["cap"], leak)
            best = plan["power"] * one_gap(slots, design["cap"], leak)
            check_replay(best <= active * response + tolerance, True, "matching power does not beat the minimax value")
            if not leak:
                # With no exposure and J=1, the unrestricted optimum marks the first proposed good receipt.
                frozen = data["outcomes"][design["gain"]][str(probe_horizon)]["1"]
                uncapped = receipt_rule_response(slots, m, p, 1, 1, 0)
                check_replay(abs(uncapped - frozen["1.0"]["reactive_private"]) < tolerance,
                             True, "independent rank-formula validation under hidden full cap")
            observed.append({"exposure": leak, "minimax_risk": best,
                             "receipt_rule_risk_at_same_power": active * response})
        rows[name] = {"candidates": m, "receipt_probability_11": p, "comparison": observed,
                      "private_slots": slots, "activation_probability": active}
    return {"short_exact": short_primal_dual(plan), "grid": grid, "archived_dynamics": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    report = round_report({"protocol_sha256": sha256(raw).hexdigest(), **run(plan)})
    if args.stage == "verify":
        expected = read_validation(args.output)
        check_replay(expected["protocol_sha256"], report["protocol_sha256"], "silent-action protocol")
        for name in ("extremal_policies", "value"):
            check_replay(expected["short_exact"][name], report["short_exact"][name], "silent-action exact control")
        for saved, replay in zip(expected["grid"], report["grid"], strict=True):
            for name in ("horizon", "budget", "cap", "exposure"):
                check_replay(saved[name], replay[name], "registered scheduling conditions")
            for name in ("lower", "upper", "uniform"):
                check_replay(abs(saved[name] - replay[name]) <= plan["tolerance"], True,
                             "scheduling values need not have identical dual witnesses")
            weights = saved["action_weights"]
            check_replay(min(weights) >= 0 and abs(sum(weights) - 1) <= plan["tolerance"],
                         True, "published private schedule")
            risk = worst_response(weights, saved["budget"], saved["cap"], saved["exposure"])
            check_replay(abs(risk - saved["upper"]) <= plan["tolerance"], True, "published schedule attains its bound")
        check_replay(expected["archived_dynamics"], report["archived_dynamics"], "archived dynamics comparison")
    else:
        write_validation(args.output, report)
    print(len(report["grid"]), report["short_exact"], report["archived_dynamics"])


if __name__ == "__main__":
    main()
