"""Replay a slew-limited reference and a drift-safe state statistic."""

import argparse
from hashlib import sha256
from math import erfc, exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import (
    CALIBRATION as AMPLITUDE_CALIBRATION, PLAN as AMPLITUDE_PLAN, fits_support, normalized,
)
from .external_feedback_study import load_plants, round_report
from .external_persistent_bias_certification_study import CALIBRATION as POLARITY_CALIBRATION, SOURCE_PLAN
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-drift-tracking-certification"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def evidence_design(plan, support, mix):
    h = plan["reference_step_sigmas"]
    speed = plan["schedule_profiles"]["up_slow"]["speed"]
    margin = plan["proof_comparator_margin_sigmas"]
    variation = h + speed
    radius = max(variation, support["outer"] + margin)
    kappa = h * (1 - mix) * (2 * ndtr(margin) - 1) - speed
    if kappa <= 0:
        raise ValueError("The registered slow schedule has no radial drift slack")
    gap = (1 - mix) * (ndtr(radius + support["inner"]) - ndtr(radius - support["inner"]))
    exponent = kappa / variation**2
    return round_report({
        "thresholds": {str(n): sqrt(2 * n * log(1 / plan["false_budget"])) for n in plan["horizons"]},
        "servo_limit": h * (1 - mix),
        "actuator_limit": h,
        "proof_radius": radius,
        "radial_slack": float(kappa),
        "finite_radius_contrast_gap": float(gap),
        "tracking_error_exponent": float(exponent),
        "moment_contraction": exp(-kappa**2 / (2 * variation**2)),
    })


def probabilities(points, error, mix):
    locations, inverse = np.unique(error, return_inverse=True)
    p = mix / 2 + (1 - mix) * ndtr(locations[:, None] + points).mean(axis=1)
    q = mix / 2 + (1 - mix) * ndtr(locations[:, None] - points).mean(axis=1)
    return p[inverse], q[inverse]


def move(profile, t, error):
    speed = profile["speed"]
    if profile["kind"] == "away":
        return np.where(error >= 0, speed, -speed)
    if profile["kind"] == "reverse":
        return speed if (t // profile["half_period"]) % 2 == 0 else -speed
    return speed


def scalar_trace(points, profile, mix, h, initial_bias, uniforms):
    reference, bias, score = 0., initial_bias, 0
    steps = []
    for t, (u, v) in enumerate(uniforms):
        error = bias - reference
        probability = [
            mix / 2 + (1 - mix) * sum(erfc(-(error + sign * x) / sqrt(2)) for x in points) / (2 * len(points))
            for sign in (1, -1)
        ]
        plus, minus = int(u < probability[0]), int(v < probability[1])
        score += plus - minus
        reference += h * (plus + minus - 1)
        bias += float(move(profile, t, bias - reference))
        steps.append((bias, reference, score))
    return steps


def simulate(points, profile, mix, h, plan, rules, uniforms):
    _, trials, _ = uniforms.shape
    radius = plan["tracking_radius_sigmas"]
    initial = plan["initial_bias_sigmas"]
    bias, reference = np.full(trials, initial), np.zeros(trials)
    score = np.zeros(trials, dtype=int)
    near = np.zeros(trials, dtype=int)
    n_check = 31
    scalar = scalar_trace(points, profile, mix, h, initial, uniforms[:n_check, 0])
    rows = {}
    for t, random in enumerate(uniforms):
        error = bias - reference
        near += (abs(error) <= radius)
        p, q = probabilities(points, error, mix)
        plus = (random[:, 0] < p).astype(np.int8)
        minus = (random[:, 1] < q).astype(np.int8)
        score += plus - minus
        reference += h * (plus + minus - 1)
        bias += move(profile, t, bias - reference)
        if t < n_check:
            b, r, y = scalar[t]
            check_replay(abs(float(bias[0]) - b) < 1e-12 and abs(float(reference[0]) - r) < 1e-12
                         and int(score[0]) == y, True, "scalar tracking trajectory")
        n = t + 1
        if str(n) in rules["thresholds"]:
            threshold = rules["thresholds"][str(n)]
            rows[str(n)] = {
                "certified": int(np.count_nonzero(score >= threshold)),
                "trials": trials,
                "near_count": int(near.sum()),
                "mean_signed_evidence": float(score.mean()),
                "mean_abs_final_error": float(abs(bias - reference).mean()),
                "mean_final_reference": float(reference.mean()),
            }
    return rows


def classify(profiles, forecasts, plan):
    limits = plan["acceptance"]
    trials = plan["replicates_per_case"]
    slow = ("up_slow", "reversing_slow", "away_slow")
    slow_power = min(profiles[name]["tracking"]["restored"]["128"]["certified"] / trials for name in slow)
    false = max(row["certified"] / trials for profile in profiles.values()
                for method in profile.values() for row in method["failed"].values())
    near = min(profiles[name]["tracking"][state]["512"]["near_count"] / (trials * 512)
               for name in slow for state in ("failed", "restored"))
    fixed = profiles["up_slow"]["fixed"]["restored"]["128"]["certified"] / trials
    fast = profiles["over_actuator_limit"]["tracking"]["restored"]["512"]
    error = max(abs(profiles[name]["tracking"]["restored"]["128"]["certified"]
                    - forecasts[name]["tracking"]["restored"]["128"]["certified"]) / trials for name in slow)
    return {
        "slow_tracking_power": slow_power >= limits["minimum_slow_tracking_power"],
        "null_false_rate": false <= limits["maximum_false_rate"],
        "fixed_reference_control": fixed <= limits["maximum_fixed_reference_up_slow_power"],
        "slow_tracking_occupation": near >= limits["minimum_slow_near_fraction"],
        "fast_tracking_error": fast["mean_abs_final_error"] >= limits["minimum_fast_final_mean_error"],
        "fast_power_failure": fast["certified"] / trials <= limits["maximum_fast_power"],
        "power_forecast": error <= limits["maximum_holdout_power_error"],
    }


def run(plan, source, amplitude, polarity, contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        src = amplitude["plants"][name]
        if "failure" in src:
            result[name] = {"failure": src["failure"]}
            continue
        sensor, support = polarity["plants"][name]["sensor"], src["normalized_support"]
        mix = source["receipt_randomization"]
        try:
            progress = src["progress"] if training else physical_progress(name, plant, contract[name], physical, "validation")["payload"]
            rules = evidence_design(plan, support, mix) if training else frozen["plants"][name]["rules"]
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        points = normalized(progress, sensor)
        rng = np.random.default_rng(seed + index)
        profiles = {}
        for label, profile in plan["schedule_profiles"].items():
            profiles[label] = {"tracking": {}, "fixed": {}}
            for state, series in zip(("failed", "restored"), points, strict=True):
                uniforms = rng.random((max(plan["horizons"]), plan["replicates_per_case"], 2))
                for method, step in (("tracking", plan["reference_step_sigmas"]), ("fixed", 0.)):
                    profiles[label][method][state] = simulate(np.array(series), profile, mix, step, plan, rules, uniforms)
        result[name] = {"progress": progress, "rules": rules, "profiles": profiles}
        if training:
            continue
        gates = classify(profiles, frozen["plants"][name]["profiles"], plan)
        gates["frozen_response_support"] = fits_support(points, support)
        result[name].update(gates=gates, accepted=all(gates.values()))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    parent_raw = AMPLITUDE_PLAN.read_bytes()
    amp_raw, polarity_raw = AMPLITUDE_CALIBRATION.read_bytes(), POLARITY_CALIBRATION.read_bytes()
    check_replay(sha256(amp_raw).hexdigest(), plan["amplitude_calibration_sha256"], "amplitude support freeze")
    check_replay(sha256(polarity_raw).hexdigest(), read_json(parent_raw)["source_calibration_sha256"], "polarity sensor freeze")
    amplitude, polarity = read_json(amp_raw), read_json(polarity_raw)
    check_replay(amplitude["protocol_sha256"], sha256(parent_raw).hexdigest(), "amplitude protocol")
    source = read_json(SOURCE_PLAN.read_bytes())
    contract_raw = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), source["plant_contract_sha256"], "plant model contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(plan, source, amplitude, polarity, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("rules", row) for name, row in rebuilt["plants"].items()})
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "drift protocol freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "drift calibration replay")
    report = {"calibration_sha256": sha256(frozen_raw).hexdigest(),
              "plants": run(plan, source, amplitude, polarity, contract, plants, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "drift holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
