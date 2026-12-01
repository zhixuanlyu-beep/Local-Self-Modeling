"""Validate the effect of private versus revealed intent in an action gap."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from math import ceil, comb, log1p
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_radial_geometry_study import response_model
from .hardware_bearing_study import write_frozen
from .paired_readout_optional_timing_study import hit
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-paired-action-gap.json"
CALIBRATION = ROOT / "results/external-paired-action-gap-calibration.json"
REPORT = ROOT / "results/external-paired-action-gap.json"
METHODS = ("fixed_early_slots", "reactive_private", "revealed_intent")


def required_candidates(plant, target):
    a = plant["restored_rate_interval"][0]
    eta = plant["covariance_bound"]
    gamma = max(a*a - eta, 2*a - 1, 0)
    return ceil(log1p(-target) / log1p(-gamma)), gamma


def issuance_by_good_rank(slots, candidates):
    last = slots - candidates + 1
    ratio = np.arange(slots - candidates, 0, -1) / np.arange(slots - 1, candidates - 1, -1)
    mass = (candidates / slots) * np.concatenate(([1.0], np.cumprod(ratio)))
    check_replay(len(mass), last, "good rank horizon")
    return mass


def calendar_issuance(slots, candidates, favorable, position):
    selected_before = list(range(max(0, candidates - 1 - (slots - 1 - position)),
                                 min(position, candidates - 1) + 1))
    denominator = comb(slots - 1, candidates - 1)
    no_earlier_issue = sum(comb(position, k) * comb(slots - 1 - position, candidates - 1 - k)
                           / denominator * (1 - favorable)**k for k in selected_before)
    return candidates / slots * favorable * no_earlier_issue


def probabilities(slots, candidates, favorable, budget, cap):
    rank_probability = issuance_by_good_rank(slots, candidates)
    ranks = np.arange(1, len(rank_probability) + 1)
    reach = binom.sf(ranks - 1, slots, favorable)
    capacity = binom.cdf(budget - 1, ranks - 1, cap)
    controls = {
        "normal_power": hit(favorable, candidates),
        "fixed_early_slots": cap * sum(calendar_issuance(slots, candidates, favorable, t) for t in range(budget)),
        "reactive_private": float(cap * np.sum(reach * rank_probability * capacity)),
        "revealed_intent": cap * hit(favorable, candidates),
    }
    check_replay(controls["fixed_early_slots"] <= controls["reactive_private"] + 1e-12
                 and controls["reactive_private"] <= controls["revealed_intent"] + 1e-12,
                 True, "private capped opportunity comparisons are ordered")
    return controls


def enumerated_short(control):
    slots, candidates = control["slots"], control["candidates"]
    probability = Fraction(*control["good_probability"])
    sets = list(combinations(range(slots), candidates))
    path_count = len(sets) * 2**slots
    results = []
    for gap, cap_pair in product(control["gap_budgets"], control["hazard_caps"]):
        cap = Fraction(*cap_pair)
        powers = dict.fromkeys(("normal_power", *METHODS), Fraction())
        for receipts in product((False, True), repeat=slots):
            seen = sum(receipts)
            weight = probability**seen * (1 - probability)**(slots - seen) / len(sets)
            for chosen in sets:
                issue = next((t for t in chosen if receipts[t]), None)
                if issue is None:
                    continue
                powers["normal_power"] += weight
                powers["revealed_intent"] += cap * weight
                if issue < gap:
                    powers["fixed_early_slots"] += cap * weight
                good_before = sum(receipts[:issue])
                for proposals in product((False, True), repeat=good_before):
                    used = sum(proposals)
                    if used < gap:
                        powers["reactive_private"] += weight * cap**(used + 1) * (1 - cap)**(good_before - used)
        registered = probabilities(slots, candidates, float(probability), gap, float(cap))
        check_replay(all(abs(registered[key] - float(value)) < 1e-12 for key, value in powers.items()),
                     True, "exact enumeration versus private rank and slot formulas")
        results.append({"budget": gap, "cap": str(cap), "ordered_combinations": path_count,
                        "exact": {key: str(value) for key, value in powers.items()}})
    return results


def physical_tables(name, plant, settings, contract, physical, plan, split):
    design = {f"{split}_offsets": plan[f"{split}_offsets"],
              "event_cutoff_index": 1, "sensor_shifts_in_sigma": [0, 0]}
    response = response_model(name, plant, contract[name], physical, design, split)
    failure = physical["plants"][name]["failed_gains"][0]

    def measure(gain):
        # This receipt law can be sampled on an independent diagnostic run at the action gain.
        model = response([gain, gain])[0]
        return {"gain": gain, "by_offset": model["early"], "mean": model["mean"]}

    failed = measure(failure)
    healthy = {str(gain): measure(gain) for gain in plan["restored_gains"]}
    m, gamma = required_candidates(settings, plan["power_requirement"])
    clock = pinned(physical["plants"][name]["clock_protocol"])["plants"][name]
    row = {"candidate_count": m, "uniform_normal_power": hit(gamma, m),
           "probe_cap_seconds_per_pair_excluding_resets_and_gap": 2 * clock["cap"] * clock["clock_seconds"],
           "healthy_read_and_action_diagnostic": healthy, "failed_action_diagnostic": failed,
           "minimum_action_diagnostic_gap": min(law["mean"] for law in healthy.values()) - failed["mean"]}
    outcomes = {}
    for label, law in healthy.items():
        probability = law["mean"]**2
        by_horizon = {}
        for horizon in plan["horizons"]:
            slots = horizon - (horizon + 1) // 2 + 1
            if slots < m:
                raise ValueError("not enough slots for normal power")
            by_horizon[str(horizon)] = {str(j): {
                str(cap): probabilities(slots, m, probability, j, cap) for cap in plan["hazard_caps"]}
                for j in plan["gap_budgets"]}
        outcomes[label] = by_horizon
    row["outcomes"] = outcomes
    return row


def assess(row, forecast, plan):
    h = str(plan["main_horizon"])
    main = [rows[h]["1"]["1.0"] for rows in row["outcomes"].values()]
    error = max(abs(value - forecast["outcomes"][gain][horizon][budget][cap][key])
                for gain, results in row["outcomes"].items() for horizon, budgets in results.items()
                for budget, caps in budgets.items() for cap, stats in caps.items()
                for key, value in stats.items())
    gates = {
        "uniform_normal_power": row["uniform_normal_power"] >= plan["power_requirement"]
        and all(record["normal_power"] >= plan["power_requirement"] for record in main),
        "diagnostic_action_gap": row["minimum_action_diagnostic_gap"] >= plan["minimum_action_receipt_gap"],
        "private_one_gap_bound": all(record["reactive_private"] <= plan["maximum_private_worst_risk_one_gap"] for record in main),
        "revealed_one_gap_risk": all(record["revealed_intent"] >= plan["minimum_visible_risk_one_gap"] for record in main),
        "forecast_accuracy": error <= plan["maximum_forecast_error"],
    }
    return gates, error


def run_split(plan, parent, source, contract, plants, split, frozen=None):
    result = {}
    for name, plant in plants.items():
        if frozen is not None and "failure" in frozen[name]:
            result[name] = frozen[name]
            continue
        try:
            row = physical_tables(name, plant, parent["plants"][name], contract, source, plan, split)
            if frozen is not None:
                gates, error = assess(row, frozen[name], plan)
                row.update(gates=gates, accepted=all(gates.values()), largest_absolute_forecast_error=error)
            result[name] = row
        except ValueError as error:
            result[name] = {"failure": str(error)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    parent = pinned(plan["parent"])
    source = pinned(parent["physical_source"])
    contract = pinned(source["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        training = round_report({"protocol_sha256": digest, "exact_short": enumerated_short(plan["short_control"]),
                                 "plants": run_split(plan, parent, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print({name: row.get("minimum_action_diagnostic_gap", row.get("failure"))
                   for name, row in training["plants"].items()})
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "paired action-gap protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "paired action-gap calibration")
    report = round_report({"calibration_sha256": sha256(raw_frozen).hexdigest(), "plants": run_split(
        plan, parent, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "paired action-gap holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
