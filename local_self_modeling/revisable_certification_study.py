"""Audit revisable likelihood-based probing against a permanent selection."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .coupled_nuisance_certification_study import (
    costs, divergences, first_crossing, likelihood_increments, optimum, profiles,
)
from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments" / "revisable-certification.json"


def physical_deadlines(spec, policies, all_deadlines, visible_deadlines, budget, target, warmup):
    nulls, restored = profiles(spec["nulls"]), profiles(spec["restored"])
    increments = likelihood_increments(nulls, restored)
    threshold = 0
    while Fraction(3)**threshold * budget < len(restored):
        threshold += 1
    results = {}
    at_each_deadline = {}
    for policy in policies:
        under_null = [first_crossing(spec["ticks"], increments, len(nulls), len(restored), world, policy,
                                     warmup, threshold, all_deadlines) for world in nulls]
        under_restored = [first_crossing(spec["ticks"], increments, len(nulls), len(restored), world, policy,
                                         warmup, threshold, all_deadlines) for world in restored]
        if any(p > budget for row in under_null for p in row.values()):
            raise ValueError("first-crossing test violates the common false budget")
        for series in [*under_null, *under_restored]:
            values = list(series.values())
            if any(b < a for a, b in zip(values, values[1:])):
                raise ValueError("first-crossing probabilities must increase with physical horizon")

        def select(series):
            return {str(n): str(series[str(n)]) for n in visible_deadlines}

        hits = [n for n in all_deadlines if min(row[str(n)] for row in under_restored) >= target]
        results[policy] = {
            "false": [select(row) for row in under_null], "detect": [select(row) for row in under_restored],
            "first_deadline_at_target": min(hits) if hits else None,
        }
        at_each_deadline[policy] = {"failed": under_null, "restored": under_restored}
    return {"threshold_log3": threshold, "policies": results}, at_each_deadline


def exact_rates(spec):
    nulls = profiles(spec["nulls"])
    restored = profiles(spec["restored"])
    return [optimum(divergences(kind, nulls), costs(kind, spec["ticks"])) for kind in restored]


def pointwise_control(spec, displayed, horizon, budget, target):
    exact = exact_rates(spec)
    first, second = exact[0][0], exact[1][0]
    check_replay(first, Fraction(*spec["expected_first_type_rate"]), "first restored optimal rate")
    check_replay(second, Fraction(*spec["expected_second_type_rate"]), "second restored optimal rate")
    check_replay([share for _, share in exact], [Fraction(1), Fraction(0)], "distinct best probe for each restored type")
    a, b = profiles(spec["restored"])
    check_replay(a[0], b[0], "first probe is indistinguishable across restored types")
    outcomes, detailed = physical_deadlines(spec, ("likelihood", "first", "second"), horizon, displayed, budget, target, 0)
    check_replay(detailed["likelihood"], detailed["first"], "perpetual first type tie yields fixed first probe")
    check_replay(detailed["likelihood"]["restored"][0], detailed["likelihood"]["restored"][1],
                 "both restored types induce the same full clock-level certification behavior")
    return {
        **outcomes, "true_type_optimal_rates_log3_per_tick": [str(first), str(second)],
        "uniform_rate_achieved_log3_per_tick": str(first),
        "second_type_ratio_to_its_own_optimum": str(first / second),
        "first_probe_certificate_preserved_without_type_identification": True,
    }


def generate(raw):
    plan = read_json(raw)
    inherited_raw = (PLAN.parent / plan["inherited_protocol"]).read_bytes()
    inherited = read_json(inherited_raw)
    budget = Fraction(*inherited["per_round_false_budget"])
    target = Fraction(*plan["target_uniform_power"])
    visible = plan["first_pass_deadlines"]
    horizon = list(range(1, plan["deadline_search_limit"] + 1))
    spec = plan["main"]
    exact = min(rate for rate, _ in exact_rates(spec))
    check_replay(exact, Fraction(*spec["expected_minimal_rate"]), "uniform restored information rate")
    policies = ("alternate", "learn_then_probe", "likelihood", "revisable_after_warmup")
    outcomes, detailed = physical_deadlines(spec, policies, horizon, visible, budget, target, spec["warmup_per_action"])
    threshold = outcomes["threshold_log3"]
    direct = detailed["likelihood"]
    for group, profiles_key in (("failed", "nulls"), ("restored", "restored")):
        for row, profile in zip(direct[group], profiles(spec[profiles_key]), strict=True):
            # No other route can collect threshold units in this many one-tick slots.
            check_replay(row[str(threshold - 1)], Fraction(), "threshold cannot be crossed too early")
            check_replay(row[str(threshold)], profile[0]**threshold, "all-positive first-possible crossing")

    old = read_validation(ROOT / "results" / "coupled-nuisance-certification.json.gz")
    check_replay(old["protocol_sha256"], sha256(inherited_raw).hexdigest(), "inherited benchmark protocol")
    for name in ("alternate", "learn_then_probe"):
        replay = outcomes["policies"][name]
        check_replay({key: replay[key] for key in ("false", "detect")},
                     old["unknown_restored_profile"]["policies"][name], f"unchanged {name} comparison")
    summary = {name: row["first_deadline_at_target"] for name, row in outcomes["policies"].items()}
    first, second = profiles(spec["restored"])
    two_atoms = [(a * b, (1 - a) * (1 - b)) for a, b in zip(first, second, strict=True)]
    check_replay(two_atoms, [(Fraction(3, 16), Fraction(3, 16))] * 2, "exact squared affinity ingredients")
    return {
        "protocol_sha256": sha256(raw).hexdigest(), "comparison_protocol_sha256": sha256(inherited_raw).hexdigest(),
        "case": {**outcomes, "uniform_optimal_rate_log3_per_tick": str(exact)},
        "pointwise_counterexample": pointwise_control(plan["pointwise_counterexample"], visible, horizon, budget, target),
        "first_deadline_at_target": summary,
        "exclusion_examples": {
            "squared_hellinger_affinity_per_distinguishing_probe": "3/4",
            "probability_bound_on_wrong_type_after_32_probes": str(Fraction(3, 4)**16),
        },
        "gates": {name: summary[name] is not None for name in ("likelihood", "revisable_after_warmup")}
        | {"latched_policy_fails_target": summary["learn_then_probe"] is None},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "revisable-certification.json.gz")
    args = parser.parse_args()
    result = generate(PLAN.read_bytes())
    if args.stage == "run":
        write_validation(args.output, result)
    else:
        check_replay(read_validation(args.output), result, "revisable certification comparison")
    print(result["first_deadline_at_target"], result["gates"])


if __name__ == "__main__":
    main()
