"""Audit repeated hidden revocation with periodic failures and budgeted mixtures."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, exp, prod, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .hidden_revocation_study import qualifies
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/repeated-hidden-revocation.json"
REPORT = ROOT / "results/repeated-hidden-revocation.json.gz"


def check_range(horizon, minimum):
    return range(max(minimum, horizon // 2), horizon + 1)


def required_positives(horizon, tick, live, shortfall):
    return max(0, ceil(live * tick - shortfall * sqrt(horizon)))


def periodic_comparison(horizon, minimum, live, failed, shortfall, period):
    # Rows label the phase of the examination tick. Columns count the
    # positives in the observed suffix read from examination toward entry.
    phases = np.arange(period)
    positive_counts = np.zeros((period, horizon + 1))
    positive_counts[:, 0] = 1
    first = check_range(horizon, minimum).start
    suffix_only, both = 0.0, 0.0
    for length in range(1, horizon + 1):
        probabilities = np.where((phases - length + 1) % period == 0, failed, live)[:, None]
        previous = positive_counts[:, :length]
        updated = np.zeros((period, length + 1))
        updated[:, :-1] = (1 - probabilities) * previous
        updated[:, 1:] += probabilities * previous
        if length >= minimum:
            updated[:, :(length + 1) // 2] = 0
        positive_counts[:, :length + 1] = updated
        phase = length % period
        if length >= first and phase == 0:
            suffix_only += updated[phase].sum()
            both += updated[phase, required_positives(horizon, length, live, shortfall):].sum()
    n = len(check_range(horizon, minimum))
    return float(suffix_only / n), float(both / n)


def enumerate_periodic(horizon, minimum, live, failed, shortfall, period):
    result = [0.0, 0.0]
    checks = check_range(horizon, minimum)
    for tick in checks:
        if tick % period:
            continue
        laws = [failed if s % period == 0 else live for s in range(1, tick + 1)]
        for path in product((1, -1), repeat=tick):
            if qualifies(path, minimum):
                mass = prod(p if bit == 1 else 1 - p for p, bit in zip(laws, path, strict=True))
                result[0] += mass
                if path.count(1) >= required_positives(horizon, tick, live, shortfall):
                    result[1] += mass
    return tuple(s / len(checks) for s in result)


def publication_paths(horizon):
    published = []
    for record in product((0, 1), repeat=horizon):
        score = 0
        for index, outcome in enumerate(record):
            score += 2 * outcome - 1
            if index >= 1 and score >= 0:
                published.append((record, index))
                break
    return published


def posterior_contribution(paths, horizon, budget, numerator, denominator):
    mixture_power, false_on_budget = 0, 0
    for outcomes, marked in paths:
        restored = [(denominator - numerator) * (3 if x else 1) for x in outcomes]
        failed = [numerator * (1 if x else 3) for x in outcomes]
        mixture_power += prod(r + f for r, f in zip(restored, failed, strict=True))
        mass_by_count = [1] + [0] * (budget - 1)
        for j, (r, f) in enumerate(zip(restored, failed, strict=True)):
            if j == marked:
                continue
            mass_by_count = [r * w + (f * mass_by_count[k - 1] if k else 0)
                             for k, w in enumerate(mass_by_count)]
        false_on_budget += failed[marked] * sum(mass_by_count)
    scale = (denominator * 4)**horizon
    return Fraction(mixture_power, scale), Fraction(false_on_budget, scale)


def enumerate_truncation(paths, horizon, budget, numerator, denominator):
    restricted, enforced = 0, 0
    for proposal in product((0, 1), repeat=horizon):
        count = sum(proposal)
        prior = numerator**count * (denominator - numerator)**(horizon - count)
        active_ticks = set([s for s, f in enumerate(proposal) if f][:budget])
        for outcomes, marked in paths:
            if marked in active_ticks:
                observation_mass = prod(3 if x != (s in active_ticks) else 1
                                        for s, x in enumerate(outcomes))
                joint = prior * observation_mass
                enforced += joint
                if count <= budget:
                    restricted += joint
    scale = (denominator * 4)**horizon
    return Fraction(restricted, scale), Fraction(enforced, scale)


def audit_mixture(control):
    horizon = control["horizon"]
    paths = publication_paths(horizon)
    denominator = control["mixture_denominator"]
    rows = []
    for k in control["failure_budgets"]:
        numerator = min(k, control["mixture_numerator_cap"])
        epsilon = Fraction(numerator, denominator)
        power, via_posterior = posterior_contribution(paths, horizon, k, numerator, denominator)
        via_pairs, enforced = enumerate_truncation(paths, horizon, k, numerator, denominator)
        check_replay(via_posterior, via_pairs, f"posterior factorization for K={k}")
        bound = epsilon / 3 * (1 - 3 * epsilon * horizon / k) * power
        rows.append({
            "k": k, "epsilon": str(epsilon), "mixture_power": str(power),
            "false_on_budget": str(via_pairs), "false_under_truncation": str(enforced),
            "posterior_bound": str(bound),
            "gates": {"positive_posterior_bound": bound > 0,
                      "posterior_bound_holds": via_pairs >= bound,
                      "truncation_preserves_on_budget_paths": enforced >= via_pairs},
        })
    return rows


def generate(raw):
    plan = read_json(raw)
    binary = [Fraction(*plan[key]) for key in ("restored_positive", "failed_positive")]
    check_replay(binary, [Fraction(3, 4), Fraction(1, 4)], "registered binary laws")
    live, failed = map(float, binary)
    shortfall = float(Fraction(*plan["global_shortfall_in_sqrt_h"]))
    minimum, period = plan["minimum_suffix"], plan["periodic_failure_period"]
    stable_target = plan["stable_power_target"]
    gamma = Fraction(*plan["affinity_upper_bound"])
    check_replay(gamma**2 >= Fraction(3, 4), True, "affinity bound")
    miss_bound = float(gamma**minimum / (1 - gamma)) + exp(-2 * shortfall**2)
    check_replay(miss_bound <= 1 - stable_target, True, "analytic union power bound")

    control = plan["paths_control"]
    tiny = (control["horizon"], control["minimum_suffix"], live, failed, shortfall, period)
    direct, propagated = enumerate_periodic(*tiny), periodic_comparison(*tiny)
    check_replay(all(abs(a - b) < 1e-12 for a, b in zip(direct, propagated, strict=True)), True,
                 "periodic calculation against forward paths")

    curves = []
    for horizon in plan["horizons"]:
        power_suffix, power_both = periodic_comparison(horizon, minimum, live, live, shortfall, 1)
        false_suffix, false_both = periodic_comparison(horizon, minimum, live, failed, shortfall, period)
        gates = {"stable_power": min(power_suffix, power_both) >= stable_target}
        if horizon == max(plan["horizons"]):
            gates |= {"old_suffix_control": false_suffix >= plan["largest_horizon_suffix_risk_floor"],
                      "combined_risk": false_both <= plan["largest_horizon_combined_risk_ceiling"]}
        curves.append({
            "horizon": horizon, "suffix_power": round(power_suffix, 13), "combined_power": round(power_both, 13),
            "suffix_false": round(false_suffix, 13), "combined_false": round(false_both, 13),
            "gates": gates,
        })
    return {"protocol_sha256": sha256(raw).hexdigest(), "periodic_comparison": curves,
            "short_periodic_audit": {"horizon": control["horizon"], "checked_policies": 2},
            "budgeted_mixture_audit": audit_mixture(control)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    data = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(read_validation(args.output), data, "repeated hidden revocation")
    else:
        write_validation(args.output, data)
    print(data["periodic_comparison"])
    print({row["k"]: row["gates"] for row in data["budgeted_mixture_audit"]})


if __name__ == "__main__":
    main()
