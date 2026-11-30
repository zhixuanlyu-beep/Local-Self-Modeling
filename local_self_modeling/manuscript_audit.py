"""Check the manuscript tables by forward mass transport and recorded counts.

This checker uses only the standard library and does not import the study
implementations. It checks recorded simulator counts, not simulator dynamics.
"""

from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import ceil, exp, isclose, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("alternate", "learn_then_probe", "likelihood", "revisable_after_warmup")


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def log3_increment(probability, reference):
    factor = probability / reference
    return {Fraction(1, 3): -1, Fraction(1): 0, Fraction(3): 1}[factor]


def forward_crossings(ticks, scores_by_outcome, world, policy, warm_steps, threshold, limit):
    # Completed states at clock n have weights in integer units of 4**-n.
    pending = [Counter() for _ in range(limit + 1)]
    pending[0][(0, 0, 0, None)] = 1
    absorbed = [0] * (limit + 1)
    for now, bucket in enumerate(pending):
        for (first, second, progress, locked), mass in bucket.items():
            leader = int(second > first)
            next_progress = progress
            if policy == "alternate":
                mode, next_progress = progress, 1 - progress
            elif policy == "likelihood":
                mode = leader
            elif progress < warm_steps:
                mode, next_progress = progress % 2, progress + 1
            elif policy == "learn_then_probe":
                locked = leader if locked is None else locked
                mode = locked
            else:
                mode = leader

            for outcome, probability in enumerate((1 - world[mode], world[mode])):
                duration = ticks[mode][outcome]
                arrival = now + duration
                if arrival > limit:
                    continue
                a, b = scores_by_outcome[mode, outcome]
                weight = mass * int(4 * probability) * 4 ** (duration - 1)
                if max(first + a, second + b) >= threshold:
                    absorbed[arrival] += weight
                else:
                    pending[arrival][first + a, second + b, next_progress, locked] += weight
        bucket.clear()

    cumulative = 0
    result = []
    for elapsed, hits in enumerate(absorbed):
        cumulative = 4 * cumulative + hits
        result.append(Fraction(cumulative, 4**elapsed))
    return result


def audit_exact_table():
    plan = json.loads((ROOT / "experiments/revisable-certification.json").read_bytes())
    inherited = json.loads((ROOT / "experiments" / plan["inherited_protocol"]).read_bytes())
    with gzip.open(ROOT / "results/revisable-certification.json.gz", "rt") as handle:
        recorded = json.load(handle)["case"]
    spec = plan["main"]
    worlds = [[Fraction(*p) for p in row] for row in spec["nulls"] + spec["restored"]]
    check(len(worlds), 3, "single failed and two restored types")
    check(all(p in (Fraction(1, 4), Fraction(3, 4)) for row in worlds for p in row),
          True, "quarter probabilities")
    score_changes = {}
    for mode in range(2):
        for positive in (0, 1):
            laws = [row[mode] if positive else 1 - row[mode] for row in worlds]
            score_changes[mode, positive] = tuple(log3_increment(p, laws[0]) for p in laws[1:])
    budget = Fraction(*inherited["per_round_false_budget"])
    target = Fraction(*plan["target_uniform_power"])
    threshold = next(s for s in range(1, 100) if 3**s * budget >= 2)
    check(threshold, recorded["threshold_log3"], "exact threshold")
    deadlines = {}
    for policy in POLICIES:
        false, *detect = [
            forward_crossings(spec["ticks"], score_changes, world, policy,
                              2 * spec["warmup_per_action"], threshold, plan["deadline_search_limit"])
            for world in worlds
        ]
        check(max(false) <= budget, True, f"{policy} common false budget")
        deadline = next((tick for tick, powers in enumerate(zip(*detect)) if min(powers) >= target), None)
        visible = plan["first_pass_deadlines"]
        select = [{str(n): str(row[n]) for n in visible} for row in (false, *detect)]
        check({"false": select[:1], "detect": select[1:], "first_deadline_at_target": deadline},
              recorded["policies"][policy], policy)
        deadlines[policy] = deadline
    return deadlines


def wilson(successes, trials, z):
    if not trials:
        return 0.0, 1.0
    center = (successes + z*z / 2) / (trials + z*z)
    radius = z * sqrt(successes * (trials - successes) / trials + z*z / 4) / (trials + z*z)
    return max(0.0, center - radius), min(1.0, center + radius)


def deadlines_from_counts(runs, z, target):
    n = runs["repetitions"]
    types = [rows for world, rows in runs["worlds"].items() if world != "failed"]
    curves = {
        policy: [min(wilson(count, n, z)[0] for count in counts)
                 for counts in zip(*(row[policy]["by_clock"] for row in types), strict=True)]
        for policy in types[0]
    }
    deadlines = {name: next((tick for tick, power in enumerate(curve) if power >= target), None)
                 for name, curve in curves.items()}
    return deadlines, curves["revise"]


def audit_simulator_table():
    raw_plan = (ROOT / "experiments/external-revisable-certification.json").read_bytes()
    plan = json.loads(raw_plan)
    raw_calibration = (ROOT / "results/external-revisable-certification-calibration.json").read_bytes()
    calibration = json.loads(raw_calibration)
    validation = json.loads((ROOT / "results/external-revisable-certification.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), calibration["protocol_sha256"], "calibration protocol hash")
    check(sha256(raw_calibration).hexdigest(), validation["calibration_sha256"], "frozen calibration hash")
    check(set(validation["plants"]), set(plan["probes"]), "registered simulators")
    power, z = plan["target_power"], plan["interval_z"]
    results = {}
    for name, plant in validation["plants"].items():
        frozen = calibration["plants"][name]
        fitted_deadlines, fitted_curve = deadlines_from_counts(frozen["runs"], z, power)
        fitted = fitted_deadlines["revise"]
        freeze_threshold = power + plan["freeze_power_margin"]
        deadline = next(tick for tick, lower in enumerate(fitted_curve) if lower >= freeze_threshold)
        check(fitted, frozen["calibration_deadline"], f"{name} fitted deadline")
        check(deadline, frozen["frozen_deadline"], f"{name} frozen deadline")
        deadlines, curve = deadlines_from_counts(plant["runs"], z, power)
        check(deadlines, plant["deadlines"], f"{name} validation deadlines")
        check(isclose(curve[deadline], plant["lower_power_at_frozen_deadline"], abs_tol=1e-12),
              True, f"{name} frozen power")

        recovered = locked = misclassified = 0
        margins = []
        recorded_prefix = {row["world"]: row for row in plant["wrong_prefix"]}
        for world, rows in plant["runs"]["worlds"].items():
            if world == "failed":
                continue
            revision, latch = (rows[policy]["wrong_prefix"] for policy in ("revise", "lock"))
            prefix_count = revision["prefix_count"]
            check(prefix_count, latch["prefix_count"], f"{name} {world} common prefix count")
            check(prefix_count, recorded_prefix[world]["counts"], f"{name} {world} recorded prefix count")
            revisable_hits, locked_hits = revision["crossed_by_horizon"], latch["crossed_by_horizon"]
            margin = wilson(revisable_hits, prefix_count, z)[0] - wilson(locked_hits, prefix_count, z)[1]
            check(isclose(margin, recorded_prefix[world]["difference_between_bounds"], abs_tol=1e-12),
                  True, f"{name} {world} recovery margin")
            margins.append((prefix_count, margin))
            misclassified += prefix_count
            recovered += revisable_hits
            locked += locked_hits

        # The probability inputs come from the recorded simulator outputs.
        envelopes = []
        for (failed, _), model, recorded_factor in zip(
            plant["bit_probabilities"], frozen["coefficients"],
            plant["maximum_expected_factors_under_actual_null"], strict=True
        ):
            low, high = (exp(score / plan["score_units"]) for score in model["scores"])
            worst_factor = max(low + p * (high - low) for p in failed)
            check(isclose(worst_factor, recorded_factor, rel_tol=0, abs_tol=1e-12), True,
                  f"{name} expected null factor")
            envelopes.append(max(failed) <= model["upper_null_probability"] and worst_factor <= 1)
        gates = {
            "held_out_null_envelope": all(envelopes),
            "meets_frozen_90_percent": curve[deadline] >= power,
            "forecast_accuracy": abs(deadlines["revise"] - fitted)
            <= max(3, ceil(plan["maximum_relative_forecast_error"] * fitted)),
            "gain_over_alternation": deadlines["alternate"] - deadlines["revise"] >= plan["minimum_clock_gain"],
            "recovers_from_misleading_prefix": all(n >= plan["minimum_wrong_prefix_size"]
                                                 and m >= plan["minimum_recovery_gain"] for n, m in margins),
        }
        check(plant["gates"], gates, f"{name} recorded gates")
        check(plant["accepted"] and all(gates.values()), True, f"{name} passes recorded gates")
        results[name] = (deadline, round(curve[deadline], 6), deadlines, misclassified, recovered, locked)
    return results


if __name__ == "__main__":
    print("Exact deadlines", audit_exact_table())
    print("Simulator thresholds, lower bounds, and prefix counts", audit_simulator_table())
