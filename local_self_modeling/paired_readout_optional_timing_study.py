"""Bracket the value of observation-dependent inspection times."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, expm1, log, log1p, prod
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import gammaln

from .evidence import check_replay
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .paired_readout_adaptive_restoration_study import count_states
from .paired_readout_information_frontier_study import compress
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-optional-timing.json"
CALIBRATION = ROOT / "results/paired-readout-optional-timing-calibration.json"
REPORT = ROOT / "results/paired-readout-optional-timing.json"


def recorded_precision(value):
    """Keep probabilities well below the absolute rounding used in other reports."""
    if isinstance(value, dict):
        return {key: recorded_precision(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [recorded_precision(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.13g}")
    return value


def hit(rate, count):
    return -expm1(count * log1p(-rate))


def prefix_frontier(restored, operating, n, alpha, plan):
    counts = count_states(n)
    orders = gammaln(n + 1) - gammaln(counts + 1).sum(axis=1)
    log_r = counts @ np.log(restored)
    log_q = counts @ np.log(operating)
    ranking = np.argsort(log_q - log_r, kind="stable")
    r = np.exp(log_r[ranking] + orders[ranking])
    q = np.exp(log_q[ranking] + orders[ranking])
    check_replay(bool(abs(r.sum() - 1) < 1e-10 and abs(q.sum() - 1) < 1e-10),
                 True, "normalized prefix likelihoods")
    cumulative = np.cumsum(r)

    def tail(target):
        index = int(np.searchsorted(cumulative, target))
        mixed = (target - (cumulative[index - 1] if index else 0)) / r[index]
        return float(q[:index].sum() + mixed * q[index])

    eps = plan["probability_tolerance"]
    guard = plan["relative_risk_guard"]
    return {"lower": tail(alpha - eps) * (1 - guard),
            "upper": tail(alpha + eps) * (1 + guard)}


def optional_bracket(restored, operating, fault, horizon, plan, fixed=None):
    alpha = plan["power_requirement"]
    posterior = fault / operating
    full = prefix_frontier(restored, operating, horizon, alpha, plan)
    lower = float(posterior.min()) * full["lower"]
    choices = []
    for symbol, length in fixed or product((int(np.argmin(posterior)),), plan["wait_lengths"]):
        if not 0 < length <= horizon - (horizon + 1) // 2 + 1:
            continue
        normal_wait = hit(float(restored[symbol]), length)
        target = alpha / normal_wait
        if target + plan["probability_tolerance"] >= 1:
            continue
        gate = prefix_frontier(restored, operating, horizon - length, target, plan)
        mixed_wait = hit(float(operating[symbol]), length)
        choices.append({
            "symbol": symbol, "waiting_blocks": length, "prefix_blocks": horizon - length,
            "normal_wait_power": normal_wait, "required_prefix_power": target,
            "operating_wait_probability": mixed_wait, "prefix_operating_probability_upper": gate["upper"],
            "upper": float(posterior[symbol]) * gate["upper"] * mixed_wait,
        })
    if not choices:
        raise ValueError("no registered wait permits the required power")
    rule = min(choices, key=lambda row: row["upper"])
    check_replay(lower <= rule["upper"], True, "optional lower and upper bounds are ordered")
    return {"lower": lower, "upper": rule["upper"], "upper_over_lower": rule["upper"] / lower,
            "posteriors_by_symbol": posterior.tolist(), "selected_rule": rule}


def robust_wait(settings, operating, fault, horizon, alpha):
    a = settings["restored_rate_interval"][0]
    d = settings["failed_rate_interval"][1]
    eta = settings["covariance_bound"]
    healthy_joint = max(a**2 - eta, 2 * a - 1, 0)
    worst_failed_joint = min(d**2 + eta, d)
    wait = ceil(log1p(-alpha) / log1p(-healthy_joint))
    check_replay(wait <= horizon - (horizon + 1) // 2 + 1, True, "uniform rule fits inspection window")
    q11, d11 = float(operating[-1]), float(fault[-1])
    return {
        "blocks": wait, "minimum_conditional_normal_11": healthy_joint,
        "guaranteed_power": hit(healthy_joint, wait),
        "fixed_schedule_false_risk": (d11 / q11) * hit(q11, wait),
        "maximum_conditional_failed_11": worst_failed_joint,
        "all_failed_witness": [1 - 2*d + worst_failed_joint, d - worst_failed_joint,
                               d - worst_failed_joint, worst_failed_joint],
        "worst_contract_false_risk": hit(worst_failed_joint, wait),
    }


def short_tree(restored, operating, fault, horizon, alpha):
    first = (horizon + 1) // 2
    nodes = [path for t in range(first, horizon + 1) for path in product(range(3), repeat=t)]
    location = {path: i for i, path in enumerate(nodes)}
    r = [prod(restored[x] for x in path) for path in nodes]
    cost = [prod(operating[x] for x in path[:-1]) * fault[path[-1]] for path in nodes]
    tree = np.zeros((3**horizon, len(nodes)))
    for i, leaf in enumerate(product(range(3), repeat=horizon)):
        for t in range(first, horizon + 1):
            tree[i, location[leaf[:t]]] = 1
    optimum = linprog(np.array(cost, dtype=float), A_ub=np.vstack([tree, -np.array(r, dtype=float)]),
                       b_ub=[1] * len(tree) + [-float(alpha)], bounds=(0, 1), method="highs")
    check_replay(bool(optimum.success), True, "ordered optional stopping LP is feasible")
    return float(optimum.fun), len(nodes)


def check_short(plan):
    r = (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2))
    q = (Fraction(7, 20), Fraction(1, 4), Fraction(2, 5))
    fault = (Fraction(7, 100), Fraction(1, 20), Fraction(1, 250))
    alpha = Fraction(7, 10)
    optimum, nodes = short_tree(r, q, fault, 4, alpha)
    settings = {**plan, "power_requirement": float(alpha), "wait_lengths": [1, 2, 3]}
    case = optional_bracket(*(np.array(law, dtype=float) for law in (r, q, fault)), 4, settings)
    check_replay(case["lower"] <= optimum <= case["upper"], True, "optional bounds cover ordered optimal rule")
    ordered = sorted(product(range(3), repeat=2),
                     key=lambda path: prod(q[x] / r[x] for x in path))
    mass = Fraction(3, 5)
    exact_prefix = Fraction()
    for path in ordered:
        normal = prod(r[x] for x in path)
        accepted = min(normal, mass)
        exact_prefix += accepted * prod(q[x] for x in path) / normal
        mass -= accepted
    fixed = prefix_frontier(np.array(r, dtype=float), np.array(q, dtype=float), 2, 0.6, plan)
    check_replay(fixed["lower"] <= float(exact_prefix) <= fixed["upper"], True, "rational ordered prefix")
    equal = (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))
    equal_fault = (Fraction(1, 8), Fraction(1, 8), Fraction(1, 64))
    exact_power = 1 - (1 - equal[-1])**2
    exact_cost = exact_power * equal_fault[-1] / equal[-1]
    direct, _ = short_tree(equal, equal, equal_fault, 3, exact_power)
    check_replay(abs(float(exact_cost) - direct) < 1e-12, True, "exact posterior bound is attained by waiting")
    return {"ordered_tree_nodes": nodes, "ordered_optimum": optimum, "optional_bracket": case,
            "exact_prefix_optimum": str(exact_prefix), "equal_law_exact_cost": str(exact_cost)}


def run_split(plan, data, contract, frozen=None):
    rows = {}
    for name, source in data["plants"].items():
        r = compress(source["restored"])
        r /= r.sum()
        q = compress(source["operating"])
        q /= q.sum()
        d = compress(source["terminal_failure"])
        cases = {}
        for h in plan["horizons"]:
            fixed = None
            if frozen is not None:
                rule = frozen[name][str(h)]["known_law"]["selected_rule"]
                fixed = [(rule["symbol"], rule["waiting_blocks"])]
            known = optional_bracket(r, q, d, h, plan, fixed)
            robust = robust_wait(contract["plants"][name], q, d, h, plan["power_requirement"])
            old = source["frontiers"][str(h)]["all"]
            cases[str(h)] = {"known_law": known, "uniform_normal_rule": robust,
                             "fixed_inspection_lower": old["lower"],
                             "previous_lower_over_optional_upper": old["lower"] / known["upper"]}
        rows[name] = cases
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    contract = pinned(plan["inputs"]["contract"])
    if args.stage in ("calibrate", "verify"):
        computed = recorded_precision({"protocol_sha256": digest, "short_control": check_short(plan), "plants": run_split(
            plan, pinned(plan["inputs"]["calibration"]), contract)})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, computed)
            print({name: cases[str(plan["primary_horizon"])] for name, cases in computed["plants"].items()})
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(digest, frozen["protocol_sha256"], "optional timing protocol")
    if args.stage == "verify":
        check_replay(computed, frozen, "optional timing calibration")
    held = run_split(plan, pinned(plan["inputs"]["validation"]), contract, frozen["plants"])
    anchor = held["cartpole"][str(plan["primary_horizon"])]
    gates = {
        "cartpole_timing_improvement":
            anchor["previous_lower_over_optional_upper"] >= plan["minimum_cartpole_fixed_over_optional"],
        "cartpole_bracket_width":
            anchor["known_law"]["upper_over_lower"] <= plan["maximum_cartpole_optional_bracket_ratio"],
        "uniform_power": all(case["uniform_normal_rule"]["guaranteed_power"] >= plan["power_requirement"]
                             for horizons in held.values() for case in horizons.values()),
        "uniform_rule_low_fixed_schedule_risk": all(
            case["uniform_normal_rule"]["fixed_schedule_false_risk"] <= plan["maximum_model_free_risk"]
            for horizons in held.values() for case in horizons.values()),
        "uniform_rule_high_stress_risk": all(
            case["uniform_normal_rule"]["worst_contract_false_risk"] >= plan["minimum_stress_failure_risk"]
            for horizons in held.values() for case in horizons.values()),
    }
    report = recorded_precision({"calibration_sha256": sha256(raw_frozen).hexdigest(), "plants": held, "gates": gates})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "optional timing holdout")
    else:
        write_frozen(REPORT, report)
    print(report["gates"], {name: cases[str(plan["primary_horizon"])] for name, cases in report["plants"].items()})


if __name__ == "__main__":
    main()
