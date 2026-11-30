"""Exact finite-deadline checks for partially observed regenerative probes."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import lcm
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments" / "regenerative-certification.json"
ACTIONS = (0, 1, "long")
POLICIES = tuple(product(ACTIONS, repeat=2))


def probability_laws(policy, q, timing):
    """Marginalize the hidden route independently of the analytic rate formula."""
    laws = (defaultdict(Fraction), defaultdict(Fraction))
    for route, receipt in product(range(2), repeat=2):
        path = (q if route == receipt else 1 - q) / 2
        selected = policy[receipt]
        if selected != "long" and selected != route:
            for law in laws:
                law[receipt, timing["empty_ticks"], "empty"] += path
            continue
        duration = timing["long_probe_ticks"] if selected == "long" else timing["usable_ticks"]
        for law, hit in zip(laws, (Fraction(1, 4), Fraction(3, 4)), strict=True):
            law[receipt, duration, 1] += path * hit
            law[receipt, duration, 0] += path * (1 - hit)
    return laws


def exponent(outcome):
    return 0 if outcome == "empty" else 2 * outcome - 1


def collapsed_laws(laws):
    base, alternative = laws
    check_replay(set(base), set(alternative), "common supported transcript leaves")
    aggregate = (defaultdict(Fraction), defaultdict(Fraction))
    divergence = Fraction()
    ticks = Fraction()
    for transcript, probability in base.items():
        _, duration, outcome = transcript
        evidence = exponent(outcome)
        actual = alternative[transcript]
        check_replay(actual, probability * Fraction(3)**evidence, "hidden-branch likelihood")
        aggregate[0][duration, evidence] += probability
        aggregate[1][duration, evidence] += actual
        ticks += duration * actual
        divergence += evidence * actual
    for law in aggregate:
        check_replay(sum(law.values()), Fraction(1), "total episode probability")
    return aggregate, divergence, ticks


def analytic(policy, q, timing):
    evidence = Fraction()
    ticks = Fraction()
    for receipt, selected in enumerate(policy):
        if selected == "long":
            evidence += Fraction(1, 4)
            ticks += Fraction(timing["long_probe_ticks"], 2)
        else:
            validity = q if selected == receipt else 1 - q
            evidence += validity / 4
            ticks += (validity * timing["usable_ticks"] + (1 - validity) * timing["empty_ticks"]) / 2
    return evidence, ticks


def terminal_integer_laws(law, base, maximum):
    weights = {key: int(p * base) for key, p in law.items()}
    complete = [(duration, increment, mass * base**(duration - 1))
                for (duration, increment), mass in weights.items()]
    distributions = [{0: 1}]
    for remaining in range(1, maximum + 1):
        mass = defaultdict(int)
        for duration, increment, scaled in complete:
            if duration > remaining:
                mass[0] += weights[duration, increment] * base**(remaining - 1)
            else:
                for evidence, previous in distributions[remaining - duration].items():
                    mass[evidence + increment] += scaled * previous
        distributions.append(dict(mass))
    return distributions


def enumerate_prefixes(law, deadline):
    distribution = defaultdict(Fraction)
    pending = [(0, 0, Fraction(1))]
    while pending:
        time, score, probability = pending.pop()
        if time == deadline:
            distribution[score] += probability
            continue
        for (duration, increment), weight in law.items():
            ending = time + duration
            if ending > deadline:
                distribution[score] += probability * weight
            else:
                pending.append((ending, score + increment, probability * weight))
    return dict(distribution)


def assay_terminal(laws, deadlines, false_budget, save_law):
    common = lcm(*(value.denominator for law in laws for value in law.values()))
    first, second = (terminal_integer_laws(law, common, max(deadlines)) for law in laws)
    if save_law:
        for law, table in zip(laws, (first, second), strict=True):
            for n in range(1, min(8, max(deadlines)) + 1):
                counted = {score: Fraction(weight, common**n) for score, weight in table[n].items()}
                check_replay(counted, enumerate_prefixes(law, n), "independent short prefix enumeration")
    evidence = {}
    for n in deadlines:
        null, restored = first[n], second[n]
        total = common**n
        check_replay(set(null), set(restored), "fixed-deadline support")
        check_replay(sum(null.values()), total, "failed physical-time mass")
        check_replay(sum(restored.values()), total, "restored physical-time mass")
        for k, weight in null.items():
            left = restored[k] * 3**max(0, -k)
            right = weight * 3**max(0, k)
            check_replay(left, right, "fixed-deadline transcript likelihood")

        critical = max(null) + 1
        false = power = 0
        for k in sorted(null, reverse=True):
            candidate = false + null[k]
            if candidate * false_budget.denominator > total * false_budget.numerator:
                break
            critical, false, power = k, candidate, power + restored[k]
        row = {"critical_log3_likelihood": critical, "false_probability": str(Fraction(false, total)),
               "detect_probability": str(Fraction(power, total))}
        if save_law:
            row["integer_law"] = {"denominator": str(total), "support": sorted(null),
                                  "failed": [str(null[k]) for k in sorted(null)],
                                  "restored": [str(restored[k]) for k in sorted(null)]}
        evidence[str(n)] = row
    return evidence


def evaluate_case(q, timing, plan, primary):
    results = []
    for policy in POLICIES:
        laws, divergence, ticks = collapsed_laws(probability_laws(policy, q, timing))
        check_replay((divergence, ticks), analytic(policy, q, timing), "independent episode rate formula")
        outcome = {
            "policy": list(policy), "episode_information_log3": str(divergence),
            "expected_ticks": str(ticks), "rate_log3_per_tick": str(divergence / ticks),
            "deadlines": assay_terminal(laws, plan["deadlines"], Fraction(*plan["terminal_false_budget"]), primary),
        }
        results.append(outcome)
    best_rate = max(range(len(results)), key=lambda i: Fraction(results[i]["rate_log3_per_tick"]))
    open_loop = max((i for i, p in enumerate(POLICIES) if p[0] == p[1]),
                    key=lambda i: Fraction(results[i]["rate_log3_per_tick"]))
    most_per_episode = max(range(len(results)), key=lambda i: Fraction(results[i]["episode_information_log3"]))
    return {"preview": str(q), "timing": timing, "policies": results,
            "best_rate_policy_index": best_rate, "best_precommitted_policy_index": open_loop,
            "most_information_per_episode_policy_index": most_per_episode}


def negative_controls(lengths):
    failed_duration = {1: Fraction(1, 4), 3: Fraction(3, 4)}
    restored_duration = {1: Fraction(3, 4), 3: Fraction(1, 4)}
    delay = sum(duration * p for duration, p in restored_duration.items())
    timing_information = sum(
        (1 if p == 3 * failed_duration[duration] else -1) * p for duration, p in restored_duration.items()
    )
    check_replay(timing_information / delay, Fraction(1, 3), "clock-only evidence per physical tick")

    records = {}
    for length in lengths:
        # Only two full records can ever occur when a hidden draw is reused.
        joint0 = {"0" * length: Fraction(3, 4), "1" * length: Fraction(1, 4)}
        joint1 = {"0" * length: Fraction(1, 4), "1" * length: Fraction(3, 4)}
        scaled = sum((1 if history[0] == "1" else -1) * prob for history, prob in joint1.items())
        for history, likelihood in joint1.items():
            check_replay(likelihood / joint0[history], Fraction(3) if history[0] == "1" else Fraction(1, 3),
                         "no extra evidence from replaying a hidden draw")
        check_replay(scaled, Fraction(1, 2), "joint information stays constant")
        records[str(length)] = {"joint_information_log3": str(scaled), "false_product_information_log3": str(length * scaled)}
    return {
        "timing_only": {"observed_rate_log3_per_tick": str(timing_information / delay), "payload_ignoring_time": "0"},
        "persistent_hidden_draw": records,
    }


def generate(raw):
    plan = read_json(raw)
    keys = ("usable_ticks", "empty_ticks", "long_probe_ticks")
    primary = plan["primary"]
    cases = []
    for preview, *durations in product(plan["preview_probabilities"], *(plan[key] for key in keys)):
        timing = dict(zip(keys, durations, strict=True))
        marked = {"preview": preview, **timing} == primary
        case = evaluate_case(Fraction(*preview), timing, plan, marked)
        if marked:
            main_case = case
        cases.append(case)

    best = main_case["policies"][main_case["best_rate_policy_index"]]
    open_loop = main_case["policies"][main_case["best_precommitted_policy_index"]]
    slow = main_case["policies"][main_case["most_information_per_episode_policy_index"]]
    check_replay(best["rate_log3_per_tick"], "3/22", "registered feedback rate")
    check_replay(open_loop["rate_log3_per_tick"], "1/10", "registered precommitted rate")
    check_replay(slow["policy"], ["long", "long"], "episode-information maximizer")
    return {"version": plan["version"], "protocol_sha256": sha256(raw).hexdigest(), "cases": cases,
            "negative_controls": negative_controls(plan["history_lengths"]),
            "summary": {"cases": len(cases), "policies_per_case": len(POLICIES),
                        "deadlines_per_policy": len(plan["deadlines"]),
                        "primary_feedback": best["policy"], "primary_rate_log3_per_tick": best["rate_log3_per_tick"],
                        "primary_precommitted_rate_log3_per_tick": open_loop["rate_log3_per_tick"],
                        "largest_episode_information_rate_log3_per_tick": slow["rate_log3_per_tick"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "regenerative-certification.json.gz")
    args = parser.parse_args()
    report = generate(PLAN.read_bytes())
    if args.stage == "run":
        write_validation(args.output, report)
    else:
        check_replay(read_validation(args.output), report, "regenerative-certification evidence")
    print(report["summary"])


if __name__ == "__main__":
    main()
