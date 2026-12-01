"""Audit late-action games with public-to-fault Markov history and burst calibration."""

import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from hashlib import sha256
from itertools import product
from math import exp, log1p
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .evidence import check_replay
from .external_feedback_study import round_report
from .noisy_action_intent_minimax_study import likelihood_order, roc
from .silent_action_gap_minimax_study import channel_minimax
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/markov-intent-history.json"
REPORT = ROOT / "results/markov-intent-history.json.gz"


def worst_response(weights, budget, cap, stationary, no_intent, intent):
    future = np.zeros((budget + 1, len(stationary)))
    for weight in reversed(weights):
        advantage = weight * intent + no_intent * (future[1:] - future[:-1])[:, None, :]
        future[:-1] = future[:-1] @ no_intent.T + cap * np.maximum(advantage, 0).sum(axis=2)
    return float(stationary @ future[0])


def minimax(horizon, budget, cap, stationary, no_intent, intent, tolerance):
    """Optimize guaranteed slot risk over stationary-start, no-intent flow."""
    budget = min(horizon, budget)
    n = len(stationary)
    occupancy = np.arange(horizon * (budget + 1) * n).reshape(horizon, budget + 1, n)
    mark = np.arange(occupancy.size, occupancy.size + horizon * budget * n * n).reshape(horizon, budget, n, n)
    theta = occupancy.size + mark.size

    flow = []
    for t, j, y in product(range(horizon - 1), range(budget + 1), range(n)):
        row = len(flow)
        terms = [(row, occupancy[t + 1, j, y], 1)]
        for x in range(n):
            value = no_intent[x, y]
            if value == 0:
                continue
            terms.append((row, occupancy[t, j, x], -value))
            if j < budget:
                terms.append((row, mark[t, j, x, y], value))
            if j > 0:
                terms.append((row, mark[t, j - 1, x, y], -value))
        flow.append(terms)
    limits = []
    for t in range(horizon):
        limits.append([(t, theta, 1)] + [
            (t, mark[t, j, x, y], -intent[x, y])
            for j, x, y in product(range(budget), range(n), range(n)) if intent[x, y]
        ])
    for t, j, x, y in product(range(horizon), range(budget), range(n), range(n)):
        row = len(limits)
        limits.append([(row, mark[t, j, x, y], 1), (row, occupancy[t, j, x], -cap)])

    def matrix(rows):
        row_ids, columns, coefficients = zip(*(entry for row in rows for entry in row), strict=True)
        return coo_matrix((coefficients, (row_ids, columns)), shape=(len(rows), theta + 1)).tocsr()

    bounds = [(0, None)] * (theta + 1)
    for j, x in product(range(budget + 1), range(n)):
        initial = stationary[x] if j == 0 else 0
        bounds[occupancy[0, j, x]] = (initial, initial)
    objective = np.zeros(theta + 1)
    objective[theta] = -1
    result = linprog(objective, A_ub=matrix(limits), b_ub=np.zeros(len(limits)),
                     A_eq=matrix(flow) if flow else None, b_eq=np.zeros(len(flow)) if flow else None,
                     bounds=bounds, method="highs",
                     options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if not result.success:
        raise ValueError(f"Markov action scheduling failed: {result.message}")

    weights = -result.ineqlin.marginals[:horizon]
    check_replay(bool(weights.min() >= -tolerance and abs(weights.sum() - 1) <= tolerance),
                 True, "valid private Markov schedule")
    weights = np.maximum(0, weights)
    weights /= weights.sum()
    spent_and_state, markings = result.x[occupancy], result.x[mark]
    marginal_error = np.abs(spent_and_state.sum(axis=1) - stationary).max()
    cap_error = (markings - cap * spent_and_state[:, :-1, :, None]).max()
    check_replay(bool(marginal_error <= tolerance and cap_error <= tolerance),
                 True, "feasible Markov fault occupations")
    lower = float(np.min(np.sum(markings * intent, axis=(1, 2, 3))))
    upper = worst_response(weights, budget, cap, stationary, no_intent, intent)
    check_replay(abs(upper - lower) <= tolerance and abs(lower + result.fun) <= tolerance,
                 True, "occupation and independent Markov response agree")
    uniform = worst_response(np.full(horizon, 1 / horizon), budget, cap, stationary, no_intent, intent)
    return lower, uniform


def minimum_burst_rows(delta, refresh, beta):
    with localcontext() as context:
        context.prec = 45
        a, rate, target = map(lambda x: Decimal(str(x)), (delta, refresh, beta))
        required_zero_trace = target / (1 - target)
        first = 1 - a
        if first <= required_zero_trace:
            return 1
        if rate == 0:
            return None
        additional = (required_zero_trace / first).ln() / (1 - rate * a).ln()
        return 1 + int(additional.to_integral_value(rounding=ROUND_CEILING))


def structural_error(rows, delta, refresh):
    if rows == 0:
        return 0.5
    zero_trace = exp(log1p(-delta) + (rows - 1) * log1p(-refresh * delta))
    return zero_trace / (1 + zero_trace)


def matrix_structural_error(rows, delta, refresh):
    if rows == 0:
        return 0.5
    stationary = np.array((1 - delta, delta))
    transition = (1 - refresh) * np.eye(2) + refresh * stationary
    zero_observed = np.diag((1.0, 0.0))
    probability = stationary @ zero_observed @ np.linalg.matrix_power(transition @ zero_observed, rows - 1) @ np.ones(2)
    return float(probability / (1 + probability))


def burst_results(settings):
    delta, beta, reference = (settings[key] for key in ("false_hint_rate", "error_target", "reference_rows"))
    report = []
    for refresh in settings["refresh_probabilities"]:
        rows = minimum_burst_rows(delta, refresh, beta)
        at_reference = structural_error(reference, delta, refresh)
        check_replay(abs(at_reference - matrix_structural_error(reference, delta, refresh)) <= 1e-9,
                     True, "reference burst error by matrix powering")
        if rows is None:
            check_replay(refresh == 0 and at_reference > beta, True, "frozen trajectory never improves")
        else:
            check_replay(structural_error(rows, delta, refresh) <= beta
                         < structural_error(rows - 1, delta, refresh), True, "sharp burst sample size")
            check_replay(matrix_structural_error(rows, delta, refresh) <= beta
                         < matrix_structural_error(rows - 1, delta, refresh), True, "independent burst sample size")
        report.append({"refresh_probability": refresh, "minimum_rows": rows, "error_at_reference": at_reference})
    return report


def run(plan):
    a, cap, tol = (plan[name] for name in ("power", "rho", "tolerance"))
    channels = {}
    for name, spec in plan["channels"].items():
        stationary, no_intent, intent = (np.asarray(spec[key]) for key in ("stationary", "no_intent", "intent"))
        for total in (stationary.sum(), no_intent.sum(axis=1), intent.sum(axis=1)):
            check_replay(bool(np.allclose(total, 1)), True, "Markov channel normalization")
        check_replay(bool(np.allclose(stationary @ no_intent, stationary)), True, "stationary no-intent law")
        pair0, pair1 = stationary[:, None] * no_intent, stationary[:, None] * intent
        tiers = likelihood_order(pair0.ravel(), pair1.ravel())
        floor = a * cap * float(roc(tiers, 0))
        marginal_tv = float(np.abs(pair1.sum(axis=0) - pair0.sum(axis=0)).sum() / 2)
        cases = []
        for h, j in product(plan["horizons"], plan["budgets"]):
            value, uniform = minimax(h, j, cap, stationary, no_intent, intent, tol)
            upper = a * cap * float(roc(tiers, min(1, j / (cap * h))))
            check_replay(floor - tol <= a * value <= a * uniform + tol and a * uniform <= upper + tol,
                         True, "stationary transition ROC envelope")
            if name.startswith("cyclic_"):
                check_replay(marginal_tv <= tol, True, "equal individual signal marginals")
                independent = channel_minimax(h, j, cap, no_intent[0], intent[0], tol)["lower"]
                check_replay(abs(value - independent) <= tol, True, "independent increment representation")
            cases.append({"horizon": h, "budget": j, "risk": a * value, "uniform": a * uniform, "roc_upper": upper})
        channels[name] = {"marginal_tv": marginal_tv, "risk_floor": floor, "cases": cases}
    return {"channels": channels, "burst_calibration": burst_results(plan["burst_calibration"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    report = round_report({"protocol_sha256": sha256(raw).hexdigest(), **run(read_json(raw))})
    if args.stage == "verify":
        check_replay(read_validation(args.output), report, "history-dependent intent replay")
    else:
        write_validation(args.output, report)
    for name, channel in report["channels"].items():
        print(name, channel["marginal_tv"], channel["risk_floor"], channel["cases"][-2])
    for row in report["burst_calibration"]:
        print(row)


if __name__ == "__main__":
    main()
