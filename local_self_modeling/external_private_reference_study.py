"""Verify two-mode active reference contrasts on pinned external dynamics."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, prod, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_event_time_study import cart_progress, first_event_distribution, tank_progress
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-private-reference.json"
CALIBRATION = ROOT / "results/external-private-reference-calibration.json"
REPORT = ROOT / "results/external-private-reference.json"


def source_probabilities(name, plant, settings, plan, split):
    design = plan["plants"][name]
    clock = pinned(design["clock_protocol"])["plants"][name]
    reference_mode = design["reference_mode"]
    sensor = pinned(design["sensor_calibration"])["plants"][name]["sensors"][reference_mode]
    gains = {label: [gain] * 2 for label, gain in zip(
        ("restored_low", "restored_high"), design["restored_gains"], strict=True)}
    gains["failed"] = design["failed_gains"]
    reads, early = {}, {}
    for cause, pair in gains.items():
        responses = []
        for mode, gain in enumerate(pair):
            offsets = plan[f"{split}_offsets"]
            if name == "cartpole":
                force = dict(settings, force_multiplier_weak=gain)
                # Opposite force also reflects the complete initial condition.
                values = [cart_progress(plant, force, clock, mode, (1 - 2 * mode) * x, False)
                          for x in offsets]
            else:
                pump = dict(settings, pump_gain_multiplier_weak=gain)
                values = [tank_progress(plant, pump, clock, reference_mode, x, False, split) for x in offsets]
            responses.append(values)
        reads[cause] = responses
        early[cause] = [
            [sum(first_event_distribution(outcomes, sensor)[:plan["event_cutoff_index"] + 1]) for outcomes in row]
            for row in responses
        ]
    return clock, reads, early


def score_law(restored, failed, impaired):
    # The three score increments are -1, 0 and +1.
    p = [(1 - e) * r + e * f for r, f, e in zip(restored, failed, impaired, strict=True)]
    probability = [p[1] / 2, 1 - (p[0] + p[1]) / 2, p[0] / 2]
    fault_joint = [impaired[1] * failed[1] / 2,
                   sum(e * (1 - f) for e, f in zip(impaired, failed, strict=True)) / 2,
                   impaired[0] * failed[0] / 2]
    return probability, fault_joint, p


def suffix_mass(row, index):
    return row[:, max(0, index):].sum(axis=1)


def clock_scores(models, horizons, coefficient):
    names = list(models)
    law = np.array([models[name][0] for name in names])
    failed_joint = np.array([models[name][1] for name in names])
    max_horizon = max(horizons)
    old = np.zeros((len(names), 2 * max_horizon + 1))
    new = np.zeros_like(old)
    old[:, 0] = 1
    start = {}
    threshold = {}
    for n in horizons:
        start[n] = (n + 1) // 2
        threshold[n] = ceil(-coefficient * sqrt(n))
    published = {n: np.zeros(len(names)) for n in horizons}
    incorrect = {n: np.zeros(len(names)) for n in horizons}

    for tick in range(1, max_horizon + 1):
        length = 2 * tick - 1
        previous = old[:, :length]
        updated = new[:, :length + 2]
        updated[:, :length] = previous * law[:, [0]]
        updated[:, length:] = 0
        updated[:, 1:length + 1] += previous * law[:, [1]]
        updated[:, 2:length + 2] += previous * law[:, [2]]
        for n in horizons:
            if start[n] <= tick <= n:
                published[n] += suffix_mass(updated, threshold[n] + tick)
                cutoff = threshold[n] + tick - 1
                best = suffix_mass(previous, cutoff - 1)
                same = best - (previous[:, cutoff - 1] if 0 <= cutoff - 1 < length else 0)
                worst = same - (previous[:, cutoff] if 0 <= cutoff < length else 0)
                incorrect[n] += (worst * failed_joint[:, 0] + same * failed_joint[:, 1]
                                 + best * failed_joint[:, 2])
        old, new = new, old

    return {
        str(n): {name: {"publication": float(published[n][i] / (n - start[n] + 1)),
                        "false": float(incorrect[n][i] / (n - start[n] + 1))}
                 for i, name in enumerate(names)}
        for n in horizons
    }


def exhaustive_path(law, joint, horizon, coefficient):
    published, incorrect = 0.0, 0.0
    first = (horizon + 1) // 2
    cutoff = ceil(-coefficient * sqrt(horizon))
    for tick in range(first, horizon + 1):
        for path in product(range(3), repeat=tick):
            if sum(path) - len(path) < cutoff:
                continue
            previous = prod(law[x] for x in path[:-1])
            published += previous * law[path[-1]]
            incorrect += previous * joint[path[-1]]
    checks = horizon - first + 1
    return published / checks, incorrect / checks


def evaluate(early, plan, clock, frozen=None):
    means = {name: [float(np.mean(row)) for row in values] for name, values in early.items()}
    low, high, fault = (means[name] for name in ("restored_low", "restored_high", "failed"))
    if not 0 < fault[0] < fault[1] < min(low) < max(high) < 1:
        raise ValueError("strongly and weakly failed probes do not separate from the restored gains")
    mode_error = max(abs(p - q) for name in ("restored_low", "restored_high")
                     for p, q in zip(*early[name], strict=True))
    oracle = [(r - target) / (r - f) for r, target, f in zip(high, low, fault, strict=True)]
    locked = oracle if frozen is None else frozen
    models = {
        "restored_low": score_law(low, fault, [0, 0]),
        "restored_high": score_law(high, fault, [0, 0]),
        "private": score_law(high, fault, [plan["private_failure_rate"]] * 2),
        "revealed_frozen": score_law(high, fault, locked),
        "revealed_oracle": score_law(high, fault, oracle),
    }
    coefficient = float(Fraction(*plan["contrast_margin_in_sqrt_h"]))
    tiny = plan["exhaustive_horizon"]
    control = clock_scores(models, [tiny], coefficient)[str(tiny)]
    for name, (law, joint, _) in models.items():
        expected = exhaustive_path(law, joint, tiny, coefficient)
        calc = control[name]
        check_replay(all(abs(x - y) < 1e-12 for x, y in zip((calc["publication"], calc["false"]), expected)),
                     True, "direct signed path and issuer state")
    result = clock_scores(models, plan["horizons"], coefficient)
    for n, row in result.items():
        row["worst_probe_seconds"] = int(n) * clock["cap"] * clock["clock_seconds"]
    return {
        "means": means, "largest_restored_mode_error": mode_error,
        "frozen_revealed_failure_rates": locked, "oracle_failure_rates": oracle,
        "case_mode_marginals": {name: data[2] for name, data in models.items()},
        "short_probability_checks": 2 * len(models), "horizons": result,
    }


def gates(outcome, prediction, plan):
    rows = outcome["horizons"]
    end = rows[str(max(plan["horizons"]))]
    restored = ("restored_low", "restored_high")
    scenarios = ("private", "revealed_frozen")
    revealed, private = end["revealed_frozen"]["false"], end["private"]["false"]
    marginals = outcome["case_mode_marginals"]
    tol = plan["restored_invariance_tolerance"]
    return {
        "restored_invariance": outcome["largest_restored_mode_error"] <= tol,
        "healthy_gain_ordering": True,  # evaluate rejects a mode when ordering fails
        "stable_power": all(row[key]["publication"] >= plan["minimum_power"]
                            for row in rows.values() for key in restored),
        "forecast_accuracy": all(abs(row[name]["false"] - prediction["horizons"][key][name]["false"])
                                 <= plan["maximum_holdout_forecast_error"] for key, row in rows.items()
                                 for name in scenarios),
        "private_risk": private <= plan["maximum_private_risk"],
        "revealed_risk": revealed >= plan["minimum_revealed_risk"],
        "revealed_gap": revealed - private >= plan["minimum_risk_difference"],
        "oracle_erases_contrast": all(abs(x - y) <= tol for x, y in zip(
            marginals["revealed_oracle"], marginals["restored_low"], strict=True)),
    }


def run_split(plan, contract, plants, split, calibration=None):
    result = {}
    for name, plant in plants.items():
        prediction = None if calibration is None else calibration["plants"][name]
        if prediction and "failure" in prediction:
            result[name] = prediction
            continue
        try:
            clock, reads, early = source_probabilities(name, plant, contract[name], plan, split)
            frozen = None if prediction is None else prediction["frozen_revealed_failure_rates"]
            outcome = evaluate(early, plan, clock, frozen)
            row = {"clock": clock, "reads": reads, "early_by_offset": early, **outcome}
            if prediction:
                checks = gates(outcome, prediction, plan)
                row.update({"gates": checks, "accepted": all(checks.values())})
            result[name] = row
        except ValueError as error:
            result[name] = {"failure": str(error)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", required=True, type=Path)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    contract = pinned(plan["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        trained = run_split(plan, contract, plants, "calibration")
        fresh = round_report({"protocol_sha256": digest, "plants": trained})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, fresh)
            return
    frozen = CALIBRATION.read_bytes()
    calibration = read_json(frozen)
    check_replay(calibration["protocol_sha256"], digest, "private-reference protocol hash")
    if args.stage == "verify":
        check_replay(fresh, calibration, "private-reference calibration replay")
    result = run_split(plan, contract, plants, "validation", calibration)
    report = round_report({"calibration_sha256": sha256(frozen).hexdigest(), "plants": result})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "private-reference holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in result.items()})


if __name__ == "__main__":
    main()
