"""Rebuild the preregistered certification benchmark with timing-only evidence."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .coupled_nuisance_certification_study import profiles
from .evidence import check_replay
from .manuscript_audit import POLICIES, forward_crossings, log3_increment
from .revisable_certification_study import exact_rates, physical_deadlines
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/stochastic-duration-certification.json"
REPORT = ROOT / "results/stochastic-duration-certification.json.gz"


def check_physical_clock(case, detailed, spec, horizon):
    failed, restored = profiles(spec["nulls"]), profiles(spec["restored"])
    check_replay((len(failed), len(restored)), (1, 2), "timing benchmark has three worlds")
    increments = {}
    for mode in range(2):
        for outcome in (0, 1):
            probabilities = [p[mode] if outcome else 1 - p[mode] for p in (*failed, *restored)]
            increments[mode, outcome] = tuple(log3_increment(p, probabilities[0]) for p in probabilities[1:])
    comparisons = 0
    for policy in POLICIES:
        for key, worlds in (("failed", failed), ("restored", restored)):
            for world, backward in zip(worlds, detailed[policy][key], strict=True):
                forward = forward_crossings(spec["ticks"], increments, world, policy,
                                            2 * spec["warmup_per_action"], case["threshold_log3"], horizon)
                check_replay(forward[1:], list(backward.values()), f"{policy} {key} exact clock crossing")
                comparisons += horizon
    return comparisons


def right_censoring(spec):
    failed = Fraction(*spec["nulls"][0][0])
    restored = Fraction(*spec["restored"][0][0])
    check_replay(spec["ticks"][0], [3, 1], "first-tick censor observation")
    complete_factor = restored / failed
    pending_factor = (1 - restored) / (1 - failed)
    dropped = failed * complete_factor + 1 - failed
    observed = failed * complete_factor + (1 - failed) * pending_factor
    return {
        "completed_factor": str(complete_factor),
        "pending_survival_factor": str(pending_factor),
        "displayed_null_mean_when_pending_ignored": str(dropped),
        "physical_likelihood_null_mean": str(observed),
        "preregistered_null_means_match": (dropped, observed) == (Fraction(3, 2), Fraction(1)),
    }


def generate(raw):
    plan = read_json(raw)
    spec = plan["main"]
    budget = Fraction(*plan["round_false_budget"])
    target = Fraction(*plan["target_uniform_power"])
    horizon = plan["horizon"]
    case, detailed = physical_deadlines(spec, POLICIES, range(1, horizon + 1), plan["report_at"], budget,
                                        target, spec["warmup_per_action"])
    comparisons = check_physical_clock(case, detailed, spec, horizon)
    rates = exact_rates(spec)
    deadlines = {name: data["first_deadline_at_target"] for name, data in case["policies"].items()}
    revised = deadlines["revisable_after_warmup"]
    alternate = deadlines["alternate"]
    censor = right_censoring(spec)
    gates = {
        "known_type_rates_match": [rate for rate, _ in rates]
        == [Fraction(*pair) for pair in plan["expected_rates_log3_per_tick"]],
        "both_revisable_rules_reach_target": revised is not None and deadlines["likelihood"] is not None,
        "revisable_after_warmup_beats_alternation": revised is not None and alternate is not None
        and alternate - revised >= plan["minimum_gain_over_alternation"],
        "locked_rule_fails_by_horizon": deadlines["learn_then_probe"] is None,
        "censoring_control_matches": censor["preregistered_null_means_match"],
    }
    return {
        "protocol_sha256": sha256(raw).hexdigest(),
        "first_deadline_at_target": deadlines,
        "optimal_rates_log3_per_tick": [str(rate) for rate, _ in rates],
        "optimal_fraction_first_mode": [str(share) for _, share in rates],
        "audit_comparisons": comparisons,
        "case": case,
        "censoring": censor,
        "gates": gates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    result = generate(PLAN.read_bytes())
    if args.stage == "run":
        write_validation(args.output, result)
    else:
        check_replay(result, read_validation(args.output), "stochastic-duration benchmark")
    print(result["first_deadline_at_target"], result["gates"], result["audit_comparisons"])


if __name__ == "__main__":
    main()
