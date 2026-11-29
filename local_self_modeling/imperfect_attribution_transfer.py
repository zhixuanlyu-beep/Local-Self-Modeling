"""Freeze imperfect-control predictions on two pinned physical simulators."""

import argparse
from fractions import Fraction
from hashlib import sha256
from math import ceil, floor, log
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import (
    cartpole_receipt, dense_step, load_plants, receipt_probability, round_report,
    sparse_lattice, tank_receipt,
)
from .imperfect_attribution_study import PLAN, contrast, exact_operating_policy, saddle, verify_saddle
from .unknown_reference_study import episode_levels
from .validation import canonical_json, read_json, read_validation, write_validation


def observed_profiles(name, plant, source, transfer, split, bounds):
    mode, action = transfer["selection"][name]
    settings = source[name]
    command = settings["commands"][action]
    levels = []
    for nominal in (False, True):
        samples = []
        for offset in transfer[f"{split}_offsets"]:
            if name == "cartpole":
                value = cartpole_receipt(plant, settings, mode, offset, command, nominal)
            else:
                value = tank_receipt(plant, settings, mode, offset, command, nominal, split)
            samples.append(receipt_probability(value, settings, source["receipt_randomization"]))
        levels.append(sum(samples) / len(samples))
    weak, live = levels
    artifact = transfer["matched_artifact"]
    profile = tuple(value + artifact[i] for i, value in enumerate((live, weak, weak, weak)))
    null = tuple(weak + shift + nuisance for shift, nuisance in zip(artifact, transfer["null_extra_artifact"]))
    if not all(bounds[0] <= p <= bounds[1] for p in profile + null):
        raise ValueError(f"{name} left the registered probability box")
    return profile, null


def exact_pair(value):
    return [value.numerator, value.denominator]


def first_deadlines(profile, coefficients, plan):
    transfer = plan["transfer"]
    units = transfer["score_units"]
    scores = [k for row in coefficients["scores"] for k in row]
    weights = [Fraction(*entry) for entry in coefficients["weights"]]
    probabilities = [float(weight) * outcome for p, weight in zip(profile, weights) for outcome in (1 - p, p)]
    rate = sum(score * p for score, p in zip(scores, probabilities)) / units
    thresholds = {str(epoch): ceil(units * log(1 / spend)) for epoch, spend in episode_levels(plan)}
    deadlines = {epoch: None for epoch in thresholds}
    low, high = min(scores), max(scores)
    distribution = np.ones(1)
    power_target = 1 - Fraction(*plan["miss_probability"])
    lattice_checked = False
    for trials in range(1, transfer["horizon"] + 1):
        distribution = dense_step(distribution, scores, probabilities, low, high - low)
        if trials == 8:
            independent = sparse_lattice(scores, probabilities, trials)
            expected = [independent.get(i, 0) for i in range(trials * low, trials * high + 1)]
            lattice_checked = bool(np.allclose(distribution, expected, rtol=0, atol=2e-15))
        for epoch, cutoff in thresholds.items():
            power = float(np.sum(distribution[max(0, cutoff - trials * low):]))
            if deadlines[epoch] is None and power >= power_target:
                deadlines[epoch] = {"trials": trials, "power": power}
        if lattice_checked and all(deadlines.values()):
            break
    return {"deadlines": deadlines, "score_rate": rate, "independent_lattice_checked": lattice_checked}


def freeze(plan, source, plants, digest):
    transfer = plan["transfer"]
    allowance = Fraction(*transfer["leakage_margin"])
    bounds = tuple(Fraction(*pair) for pair in plan["probability_box"])
    output = {}
    for name, plant in plants.items():
        try:
            profile, _ = observed_profiles(name, plant, source, transfer, "calibration", bounds)
        except ValueError as error:
            output[name] = {"failure": str(error)}
            continue
        radius, weights, factors, maximum = exact_operating_policy(profile, allowance, bounds)
        scores = [[floor(transfer["score_units"] * (log(x) - 1e-12)) for x in row] for row in factors]
        coefficients = {"weights": list(map(exact_pair, weights)), "scores": scores,
                        "factors": [[exact_pair(value) for value in row] for row in factors],
                        "exact_null_envelope": exact_pair(maximum)}
        output[name] = {"profile": profile, "contrast": contrast(profile), "radius": radius, "coefficients": coefficients,
                        **first_deadlines(profile, coefficients, plan)}
    return round_report({"study": "imperfect-attribution-forecast", "design_sha256": digest, "plants": output})


def test_holdout(plan, source, plants, frozen, frozen_digest):
    transfer = plan["transfer"]
    allowance = Fraction(*transfer["leakage_margin"])
    bounds = tuple(Fraction(*pair) for pair in plan["probability_box"])
    output = {}
    for name, plant in plants.items():
        before = frozen["plants"][name]
        if "failure" in before:
            output[name] = {"accepted": False, "failure": before["failure"]}
            continue
        try:
            profile, null = observed_profiles(name, plant, source, transfer, "validation", bounds)
        except ValueError as error:
            output[name] = {"accepted": False, "failure": str(error)}
            continue
        result = saddle(profile, allowance, bounds)
        verify_saddle(profile, allowance, bounds, result)
        radius = result[0]
        coefficients = before["coefficients"]
        observed = first_deadlines(profile, coefficients, plan)
        null = tuple(Fraction(format(p, ".12f")) for p in null)
        weights = [Fraction(*entry) for entry in coefficients["weights"]]
        factors = [[Fraction(*entry) for entry in row] for row in coefficients["factors"]]
        null_gain = sum(w * ((1 - p) * lo + p * hi) for w, p, (lo, hi) in zip(weights, null, factors))
        close = True
        for epoch, expected in before["deadlines"].items():
            actual = observed["deadlines"][epoch]
            if expected is None or actual is None:
                close = False
                continue
            tolerance = max(transfer["absolute_deadline_tolerance"], ceil(transfer["relative_deadline_tolerance"] * expected["trials"]))
            close &= abs(actual["trials"] - expected["trials"]) <= tolerance
        checks = {
            "aligned_information_radius": before["radius"] > 0 and abs(radius / before["radius"] - 1) <= transfer["relative_radius_tolerance"],
            "locked_rate_transfers": before["score_rate"] > 0 and observed["score_rate"] >= transfer["relative_frozen_rate_floor"] * before["score_rate"],
            "deadlines_transfer": close,
            "null_within_leakage_slab": abs(contrast(null)) <= allowance,
            "null_gain_safe": null_gain <= 1,
            "lattices_cross_checked": before["independent_lattice_checked"] and observed["independent_lattice_checked"],
        }
        output[name] = {"accepted": all(checks.values()), "checks": checks, "radius": radius, "profile": profile,
                        "contrast": contrast(profile), "null_profile": list(map(exact_pair, null)),
                        "null_gain": exact_pair(null_gain), **observed}
    return round_report({"study": "imperfect-attribution-transfer", "forecast_sha256": frozen_digest, "plants": output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, default=Path("results/imperfect-attribution-forecast.json"))
    parser.add_argument("--report", type=Path, default=Path("results/imperfect-attribution-transfer.json.gz"))
    args = parser.parse_args()
    design_bytes = PLAN.read_bytes()
    plan = read_json(design_bytes)
    source_bytes = PLAN.with_name(plan["external_plan"]).read_bytes()
    source = read_json(source_bytes)
    plants = load_plants(source, args.pc_gym_source)
    forecast = freeze(plan, source, plants, sha256(design_bytes + source_bytes).hexdigest())
    if args.stage == "calibrate":
        args.forecast.write_bytes(canonical_json(forecast) + b"\n")
        return
    frozen_raw = args.forecast.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(forecast, frozen, "locked simulator forecasts are exactly reproducible")
    result = test_holdout(plan, source, plants, frozen, sha256(frozen_raw).hexdigest())
    if args.stage == "verify":
        check_replay(read_validation(args.report), result, "held-out attribution with imperfect sham controls")
    else:
        write_validation(args.report, result)
    for name, plant in result["plants"].items():
        print(f"{name}: {'passed' if plant['accepted'] else 'retained failure'}")


if __name__ == "__main__":
    main()
