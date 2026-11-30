"""Exact physical-time audit for unknown profiles that persist within a round."""

import argparse
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments" / "coupled-nuisance-certification.json"


def profiles(rows):
    return [tuple(Fraction(*pair) for pair in row) for row in rows]


def divergences(restored, nulls):
    # In the registered alphabet the two distinct Bernoulli laws have KL log(3)/2.
    return [tuple(Fraction(p != q, 2) for p, q in zip(failed, restored, strict=True))
            for failed in nulls]


def costs(restored, ticks):
    return tuple((1 - p) * t0 + p * t1 for p, (t0, t1) in zip(restored, ticks, strict=True))


def blend(pair, share):
    return pair[0] * share + pair[1] * (1 - share)


def optimum(matrix, lengths):
    candidates = {Fraction(0), Fraction(1)}
    for a, b in combinations(matrix, 2):
        difference_at_zero = a[1] - b[1]
        slope_difference = (a[0] - b[0]) - difference_at_zero
        if slope_difference:
            crossing = -difference_at_zero / slope_difference
            if 0 <= crossing <= 1:
                candidates.add(crossing)

    def rate(share):
        return min(blend(row, share) for row in matrix) / blend(lengths, share)

    first = max(sorted(candidates), key=rate)
    return rate(first), first


def dual_value(matrix, lengths):
    per_tick = [(row[0] / lengths[0], row[1] / lengths[1]) for row in matrix]
    if len(per_tick) == 1:
        return max(per_tick[0])
    first, second = per_tick
    root_points = [Fraction(0), Fraction(1)]
    difference_at_0 = second[0] - second[1]
    change = (first[0] - first[1]) - difference_at_0
    if change and 0 <= -difference_at_0 / change <= 1:
        root_points.append(-difference_at_0 / change)
    return min(max(blend((first[a], second[a]), null_mix) for a in range(2)) for null_mix in root_points)


def evaluate_family(plan):
    palette = [Fraction(*pair) for pair in plan["binary_probability_values"]]
    all_profiles = list(product(palette, repeat=2))
    results = []
    for restored in all_profiles:
        for size in range(1, plan["maximum_null_profiles"] + 1):
            for nulls, ticks in product(combinations(all_profiles, size), plan["episode_ticks"]):
                matrix = divergences(restored, nulls)
                lengths = costs(restored, ticks)
                rate, share = optimum(matrix, lengths)
                check_replay(rate, dual_value(matrix, lengths), "exact time-share game dual")
                check_replay(rate == 0, restored in nulls, "global distinguishability criterion")
                results.append({
                    "restored": list(map(str, restored)), "nulls": [list(map(str, p)) for p in nulls], "ticks": ticks,
                    "expected_lengths": list(map(str, lengths)), "optimal_rate_log3_per_tick": str(rate),
                    "fraction_first_probe": str(share),
                    "single_probe_rates_log3_per_tick": [
                        str(min(row[a] for row in matrix) / lengths[a]) for a in range(2)
                    ],
                })
    return results


def likelihood_increments(nulls, alternatives):
    by_probe = {}
    for mode, result in product(range(2), repeat=2):
        increments = []
        for restored, failed in product(alternatives, nulls):
            q, p = restored[mode], failed[mode]
            ratio = q / p if result else (1 - q) / (1 - p)
            exponent = {Fraction(1, 3): -1, Fraction(1): 0, Fraction(3): 1}[ratio]
            increments.append(exponent)
        by_probe[mode, result] = tuple(increments)
    return by_probe


def first_crossing(ticks, increments, null_count, alternative_count, world, policy, explore, threshold, deadlines):
    def preferred(scores):
        return max(range(alternative_count), key=lambda a: sum(scores[a * null_count:(a + 1) * null_count]))

    @cache
    def accepts(remaining, scores, completed, latched):
        if any(min(scores[i:i + null_count]) >= threshold
               for i in range(0, len(scores), null_count)):
            return Fraction(1)
        if remaining <= 0:
            return Fraction()
        if policy == "learn_then_probe" and completed == 2 * explore:
            latched = preferred(scores)
        if policy in ("first", "second"):
            mode = int(policy == "second")
            progress = 0
        elif policy == "likelihood" or (policy == "revisable_after_warmup" and completed >= 2 * explore):
            mode = preferred(scores)
            progress = completed
        elif policy == "learn_then_probe" and latched >= 0:
            mode = latched
            progress = 2 * explore + 1
        else:
            mode = completed % 2
            progress = completed + 1 if policy in ("learn_then_probe", "revisable_after_warmup") else 1 - completed
        probability = Fraction()
        for result, weight in enumerate((1 - world[mode], world[mode])):
            elapsed = ticks[mode][result]
            if elapsed <= remaining:
                moved = tuple(a + b for a, b in zip(scores, increments[mode, result], strict=True))
                probability += weight * accepts(remaining - elapsed, moved, progress, latched)
        return probability

    start = (0,) * (null_count * alternative_count)
    return {str(n): accepts(n, start, 0, -1) for n in deadlines}


def deadline_assay(nulls, restored, ticks, policies, plan, explore=0):
    budget = Fraction(*plan["per_round_false_budget"])
    threshold = 0
    while Fraction(3)**threshold * budget < len(restored):
        threshold += 1
    inc = likelihood_increments(nulls, restored)
    outcomes = {}
    for name in policies:
        failed_outcomes, restored_outcomes = [
            [first_crossing(ticks, inc, len(nulls), len(restored), world, name, explore, threshold, plan["deadlines"])
             for world in group] for group in (nulls, restored)
        ]
        for row in failed_outcomes:
            for probability in row.values():
                if not 0 <= probability <= budget:
                    raise ValueError("false certification exceeds budget")
        outcomes[name] = {"false": [{n: str(p) for n, p in row.items()} for row in failed_outcomes],
                          "detect": [{n: str(p) for n, p in row.items()} for row in restored_outcomes]}
    return {"crossing_log3_threshold": threshold, "policies": outcomes}


def shared_profile(plan):
    spec = plan["fixed_nuisance"]
    failed, restored = profiles(spec["nulls"]), profiles(spec["restored"])
    known = restored[0]
    result, share = optimum(divergences(known, failed), costs(known, spec["ticks"]))
    check_replay(result, Fraction(*spec["optimal_log3_per_tick"]), "shared-profile rate")
    check_replay(share, Fraction(*spec["optimal_first_action_fraction"]), "balanced episode allocation")
    choices = [next(i for i, p in enumerate(failed) if p[mode] == known[mode]) for mode in range(2)]
    replay = deadline_assay(failed, restored, spec["ticks"], ("alternate", "first", "second"), plan)
    for name in ("first", "second"):
        check_replay(set(replay["policies"][name]["detect"][0].values()), {"0"}, "one probe leaves a null exactly observationally equal")
    first_positive_end = spec["ticks"][0][1] + spec["ticks"][1][1]
    tiny_horizons = [first_positive_end - 1, first_positive_end]
    for world in [*failed, known]:
        early = first_crossing(spec["ticks"], likelihood_increments(failed, restored),
                               2, 1, world, "alternate", 0, 1, tiny_horizons)
        check_replay(early, {str(first_positive_end - 1): Fraction(), str(first_positive_end): world[0] * world[1]},
                     "first possible detection is two positive probes at their full completion times")
    return {"optimal_rate_log3_per_tick": str(result), "fraction_first_probe": str(share),
            "rectangular_null_matches_restoration_by_selecting_profiles": choices,
            "rectangular_rate_log3_per_tick": "0", **replay}


def fixed_exploration_ceiling(failed, restored, explore, threshold):
    """Compute infinite-horizon power after a committed, possibly wrong, estimate."""
    jumps = likelihood_increments(failed, restored)
    ceilings = []
    for true_type, world in enumerate(restored):
        @cache
        def explore_tree(completed, scores):
            if max(scores) >= threshold:
                return Fraction(1)
            if completed == 2 * explore:
                selected = max(range(2), key=scores.__getitem__)
                if selected == true_type:
                    return Fraction(1)
                uphill = world[selected] / (1 - world[selected])
                return uphill**(threshold - scores[selected])
            mode = completed % 2
            return sum(weight * explore_tree(completed + 1, tuple(
                a + b for a, b in zip(scores, jumps[mode, response], strict=True)
            )) for response, weight in enumerate((1 - world[mode], world[mode])))

        ceilings.append(explore_tree(0, (0, 0)))
    return ceilings


def uncertain_alternative(plan):
    spec = plan["unknown_restored_profile"]
    failed, restored = profiles(spec["nulls"]), profiles(spec["restored"])
    timing = spec["ticks"]
    site_rates = [optimum(divergences(profile, failed), costs(profile, timing))[0] for profile in restored]
    unconditioned_cost = costs(restored[0], timing)
    check_replay(costs(restored[1], timing), unconditioned_cost, "equal expected timing for the precommitted control")
    matrix = [row for profile in restored for row in divergences(profile, failed)]
    global_rate, share = optimum(matrix, unconditioned_cost)
    check_replay(min(site_rates), Fraction(*spec["adaptive_log3_per_tick"]), "learned policy rate")
    check_replay(global_rate, Fraction(*spec["precommitted_log3_per_tick"]), "precommitted global rate")
    check_replay(share, Fraction(1, 2), "precommitted uses an alternating allocation")
    outcome = deadline_assay(failed, restored, timing, ("alternate", "learn_then_probe"), plan, spec["explore_per_action"])
    ceilings = fixed_exploration_ceiling(failed, restored, spec["explore_per_action"], outcome["crossing_log3_threshold"])
    for ceiling, finite in zip(ceilings, outcome["policies"]["learn_then_probe"]["detect"], strict=True):
        if max(map(Fraction, finite.values())) > ceiling:
            raise ValueError("finite-horizon power exceeds infinite-horizon power")
    return {"learned_rate_log3_per_tick": str(min(site_rates)),
            "per_type_optimal_rate_log3_per_tick": list(map(str, site_rates)),
            "precommitted_rate_log3_per_tick": str(global_rate),
            "exploratory_power_ceiling_with_four_probes_per_action": list(map(str, ceilings)), **outcome}


def generate(raw):
    plan = read_json(raw)
    families = evaluate_family(plan)
    return {
        "protocol_sha256": sha256(raw).hexdigest(), "families": families,
        "fixed_nuisance": shared_profile(plan), "unknown_restored_profile": uncertain_alternative(plan),
        "summary": {"exact_profiles": len(families),
                    "distinguishable_profiles": sum(row["optimal_rate_log3_per_tick"] != "0" for row in families),
                    "distinguishable_using_both_only": sum(
                        row["optimal_rate_log3_per_tick"] != "0" and row["single_probe_rates_log3_per_tick"] == ["0", "0"]
                        for row in families
                    )},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "coupled-nuisance-certification.json.gz")
    args = parser.parse_args()
    result = generate(PLAN.read_bytes())
    if args.stage == "run":
        write_validation(args.output, result)
    else:
        check_replay(read_validation(args.output), result, "coupled nuisance evidence")
    print(result["summary"])
    print(result["fixed_nuisance"]["optimal_rate_log3_per_tick"],
          result["unknown_restored_profile"]["learned_rate_log3_per_tick"],
          result["unknown_restored_profile"]["precommitted_rate_log3_per_tick"])


if __name__ == "__main__":
    main()
