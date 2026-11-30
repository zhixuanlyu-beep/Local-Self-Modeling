"""Freeze and test paired readouts on two independently authored dynamics."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import factorial, prod, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .evidence import check_replay
from .external_curve_certification_study import summarize
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_radial_geometry_study import response_model
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-paired-readouts.json"
CALIBRATION = ROOT / "results/external-paired-readouts-calibration.json"
REPORT = ROOT / "results/external-paired-readouts.json"
WORDS = tuple(product((0, 1), repeat=2))
ORDINARY = ("stable_low", "stable_middle", "stable_high", "matched_stable", "shared_reset")
STRESS = ("shared_readout", "restored_drift")
FAILURES = ("protected_fault", "split_fault")
POLICIES = ("single", "ideal_pair", "tolerant_pair")


def pair(first, second):
    return np.array([(first if x else 1 - first) * (second if y else 1 - second)
                     for x, y in WORDS])


def diagonal(rate):
    return np.array([1 - rate, 0, 0, rate])


def joint_laws(rates, offset_rates, failure, duplication):
    low, middle, high, failed, matched = (rates[key] for key in ("low", "middle", "high", "failed", "matched"))
    marginal = (1 - failure) * high + failure * failed
    healthy = {"stable_low": pair(low, low), "stable_middle": pair(middle, middle),
               "stable_high": pair(high, high), "matched_stable": pair(matched, matched)}
    healthy["shared_reset"] = np.mean([pair(p, p) for p in offset_rates], axis=0)
    healthy["shared_readout"] = (1 - duplication) * healthy["stable_middle"] + duplication * diagonal(middle)
    healthy["restored_drift"] = (healthy["stable_low"] + healthy["stable_high"]) / 2
    out = {name: np.stack((law, np.zeros_like(law))) for name, law in healthy.items()}
    out["protected_fault"] = np.stack(((1 - failure) * pair(high, high), failure * pair(failed, failed)))
    out["split_fault"] = np.stack(((1 - failure) * pair(marginal, high), failure * pair(marginal, failed)))
    return out


def moments(law):
    first = float(law[2] + law[3])
    second = float(law[1] + law[3])
    return {"first": first, "second": second, "covariance": float(law[3]) - first * second}


def physical_laws(name, plant, source, contract, plan, split, frozen):
    design = {f"{split}_offsets": plan[f"{split}_offsets"],
              "sensor_shifts_in_sigma": [0, 0], "event_cutoff_index": 1}
    read = response_model(name, plant, contract[name], source, design, split)

    def measure(gain):
        return read([gain] * 2)[0]["early"]

    gains = dict(zip(("low", "middle", "high"), plan["restored_gains"], strict=True))
    gains["failed"] = source["plants"][name]["failed_gains"][0]
    offsets = {key: measure(gain) for key, gain in gains.items()}
    rates = {key: sum(values) / len(values) for key, values in offsets.items()}
    failure = plan["failure_probability"]
    if frozen is None:
        target = (1 - failure) * rates["high"] + failure * rates["failed"]
        if not rates["low"] < target < rates["high"]:
            raise ValueError("registered pure comparator is outside the gain bracket")
        gains["matched"] = brentq(lambda gain: float(np.mean(measure(gain))) - target,
                                  gains["low"], gains["high"], xtol=1e-13)
    else:
        gains["matched"] = frozen["gains"]["matched"]
    offsets["matched"] = measure(gains["matched"])
    rates["matched"] = float(np.mean(offsets["matched"]))
    return gains, rates, offsets


def audit_short_paths():
    law = [Fraction(j, 10) for j in (1, 2, 3, 4)]
    final = [[Fraction(j, 24) for j in (1, 4, 3, 2)], [Fraction(j, 24) for j in (5, 2, 1, 6)]]
    exhaustive = defaultdict(Fraction)
    for history in product(range(4), repeat=3):
        for truth, last in product(range(2), range(4)):
            key = tuple(history.count(word) + (word == last) for word in range(4)), truth
            exhaustive[key] += prod(law[word] for word in history) * final[truth][last]
    for (total_counts, truth), direct in exhaustive.items():
        compressed = Fraction()
        for last, count in enumerate(total_counts):
            if count:
                prefix = tuple(n - (j == last) for j, n in enumerate(total_counts))
                ways = factorial(3) // prod(factorial(n) for n in prefix)
                compressed += ways * prod(p**n for p, n in zip(law, prefix, strict=True)) * final[truth][last]
        check_replay(compressed, direct, "independent exact path versus multinomial propagation")
    check_replay(sum(exhaustive.values()), Fraction(1), "short transcript mass")
    return len(exhaustive)


def sample_records(horizon, joint, seed, n):
    rng = np.random.default_rng(seed)
    time = rng.integers((horizon + 1) // 2, horizon + 1, size=n)
    counts = rng.multinomial(time - 1, joint.sum(axis=0))
    category = rng.choice(8, size=n, p=joint.ravel())
    counts[np.arange(n), category % 4] += 1
    return time, counts, category


def evaluate(horizon, joint, seed, settings, plan):
    n = plan["repetitions"]
    time, counts, category = sample_records(horizon, joint, seed, n)
    failed = category >= 4
    first = (counts[:, 2] + counts[:, 3]) / time
    second = (counts[:, 1] + counts[:, 3]) / time
    covariance_score = np.abs(counts[:, 3] / time - ((first + second) / 2)**2)
    margin = plan["moment_margin_in_sqrt_h"] / sqrt(horizon)
    low, high = settings["restored_rate_interval"]
    tolerance = settings["drift_bound"]**2 / 4 + settings["covariance_bound"]
    single = (first >= low - margin) & (first <= high + margin)
    decisions = (single, single & (covariance_score <= margin), single & (covariance_score <= tolerance + margin))
    audit = []
    for row, t, end, observed in zip(counts[:24], time[:24], category[:24],
                                    zip(*(value[:24] for value in decisions)), strict=True):
        first_count = sum(int(count) * x for count, (x, _) in zip(row, WORDS, strict=True))
        mean = sum(int(count) * (x + y) for count, (x, y) in zip(row, WORDS, strict=True)) / (2 * t)
        covariance = abs(row[-1] / t - mean**2)
        allowed = low - margin <= first_count / t <= high + margin
        check_replay(list(map(bool, observed)),
                     list(map(bool, (allowed, allowed and covariance <= margin,
                                     allowed and covariance <= tolerance + margin))), "scalar paired decisions")
        audit.append([int(t), row.tolist(), int(end), list(map(bool, observed))])
    return {"actual_final_failures": int(failed.sum()),
            "scalar_audit_prefix": audit,
            **{policy: summarize(decision, failed, n, plan["interval_z"])
               for policy, decision in zip(POLICIES, decisions, strict=True)}}


def protocol_gates(result, frozen, settings, plan):
    rates, stats = result["rates"], result["moments"]
    a, b = settings["restored_rate_interval"]
    c, d = settings["failed_rate_interval"]
    primary = result["evaluation"][str(max(plan["horizons"]))]
    matched = [stats[key]["first"] for key in ("matched_stable", *FAILURES)]
    intervals = [entry[policy]["publication_interval"][0]
                 for key, entry in primary.items() if key in ORDINARY for policy in POLICIES[1:]]
    false_lower = [primary[key]["single"]["false_interval"][0] for key in FAILURES]
    false_lower += [primary["split_fault"][policy]["false_interval"][0] for policy in POLICIES[1:]]
    forecast_error = max(
        abs(row[policy][metric] - frozen["evaluation"][horizon][case][policy][metric]) / plan["repetitions"]
        for horizon, records in result["evaluation"].items() for case, row in records.items()
        for policy in POLICIES for metric in ("published", "false"))
    return {
        "marginal_envelopes": all(a <= rates[k] <= b for k in ("low", "middle", "high", "matched"))
        and c <= rates["failed"] <= d,
        "matched_marginals": max(matched) - min(matched) <= plan["maximum_matched_marginal_error"]
        and all(abs(row["first"] - row["second"]) <= 1e-12 for row in stats.values()),
        "shared_reset_covariance": 0 < stats["shared_reset"]["covariance"] <= plan["maximum_healthy_shared_reset_covariance"],
        "protected_covariance": stats["protected_fault"]["covariance"] >= plan["minimum_protected_mixture_covariance"],
        "nuisance_envelopes": rates["high"] - rates["low"] <= settings["drift_bound"]
        and stats["shared_readout"]["covariance"] <= settings["covariance_bound"],
        "normal_power": min(intervals) >= plan["minimum_normal_power"],
        "ideal_stress_rejected": all(primary[key]["ideal_pair"]["publication_interval"][1] <= plan["maximum_ideal_stress_power"]
                                     for key in STRESS),
        "tolerant_stress_power": all(primary[key]["tolerant_pair"]["publication_interval"][0] >= plan["minimum_normal_power"]
                                     for key in STRESS),
        "single_and_split_risk": min(false_lower) >= plan["minimum_single_and_split_risk"],
        "protected_pair_risk": all(primary["protected_fault"][policy]["false_interval"][1] <= plan["maximum_protected_pair_risk"]
                                   for policy in POLICIES[1:]),
        "forecast_accuracy": forecast_error <= plan["maximum_forecast_error"],
    }, forecast_error


def run_split(plan, source, contract, plants, split, prediction=None):
    results = {}
    for index, (name, plant) in enumerate(plants.items()):
        locked = None if prediction is None else prediction["plants"][name]
        if locked is not None and "failure" in locked:
            results[name] = locked
            continue
        settings = plan["plants"][name]
        try:
            gains, rates, offset_rates = physical_laws(name, plant, source, contract, plan, split, locked)
            laws = joint_laws(rates, offset_rates["middle"], plan["failure_probability"], plan["duplicate_probability"])
            clock = pinned(source["plants"][name]["clock_protocol"])["plants"][name]
            result = {"gains": gains, "rates": rates, "offset_rates": offset_rates,
                      "word_order": ["".join(map(str, word)) for word in WORDS],
                      "joint_truth_rows": ["restored", "failed"],
                      "joint": {key: value.tolist() for key, value in laws.items()},
                      "moments": {key: moments(value.sum(axis=0)) for key, value in laws.items()},
                      "elapsed_cap_seconds_per_block_excluding_reset": 2 * clock["cap"] * clock["clock_seconds"],
                      "evaluation": {
                          str(h): {key: evaluate(h, law, plan[f"{split}_seed"] + 1000 * index + 100 * i + j, settings, plan)
                                   for j, (key, law) in enumerate(laws.items())}
                          for i, h in enumerate(plan["horizons"])}}
            if locked is not None:
                gates, error = protocol_gates(result, locked, settings, plan)
                result.update(gates=gates, accepted=all(gates.values()), largest_absolute_forecast_error=error)
            results[name] = result
        except ValueError as error:
            results[name] = {"failure": str(error)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    source = pinned(plan["physical_source"])
    contract = pinned(source["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    paths = audit_short_paths()
    if args.stage in ("calibrate", "verify"):
        fresh = round_report({"protocol_sha256": digest, "short_transcript_cells": paths,
                              "scalar_audit_fields": ["time", "ordered_word_counts", "final_truth_and_word", "accepted"],
                              "policy_order": list(POLICIES),
                              "plants": run_split(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, fresh)
            print({name: row.get("failure", row.get("gains")) for name, row in fresh["plants"].items()})
            return
    frozen = CALIBRATION.read_bytes()
    prediction = read_json(frozen)
    check_replay(prediction["protocol_sha256"], digest, "paired-readout protocol")
    if args.stage == "verify":
        check_replay(fresh, prediction, "paired-readout calibration")
    result = run_split(plan, source, contract, plants, "validation", prediction)
    report = round_report({"calibration_sha256": sha256(frozen).hexdigest(), "plants": result})
    if args.stage == "verify":
        check_replay(read_json(REPORT.read_bytes()), report, "paired-readout holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in result.items()})


if __name__ == "__main__":
    main()
