"""Align the sensitivity intervals of two shared-noise guard comparisons."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from .evidence import check_replay
from .external_common_context_guard_study import (
    PLAN as INHERITED_PLAN,
    ROOT,
    detector_tables,
    native_brackets,
    physical_setup,
    simulate,
)
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-aligned-readout"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def aligned_table(values, bounds, sigma, detector, inherited, mix, shift):
    lower, upper = bounds
    native = np.asarray(values)
    reference = np.zeros_like(native)
    lower_ports = np.stack(((native-lower)/sigma, reference), axis=-1)
    upper_ports = np.stack(((upper-native)/sigma, reference), axis=-1)+shift
    pair = np.stack((lower_ports, upper_ports))
    links = {"normal": ndtr, "logistic": expit}
    return np.asarray([
        mix/2+(1-mix)*links[family](gain*(pair+bias))
        for family, gain, bias in zip(detector["families"], detector["gains"],
                                      inherited["common_bias"], strict=True)
    ])


def expected_moments(table, spec):
    context = spec["context"]
    if context == "valid":
        pairs = [(1, 1)]
    elif context == "held_invalid":
        pairs = [(0, 0), (2, 2)]
    else:
        pairs = list(product((0, 2), repeat=2))
    contrasts, joints = [], []
    for lower, upper in pairs:
        a, b = table[:, 0, lower], table[:, 1, upper]
        da, db = a[..., 0]-a[..., 1], b[..., 0]-b[..., 1]
        if spec["noise"] == "shared":
            left = np.maximum(a.min(axis=-1), b.min(axis=-1))
            right = np.minimum(a.max(axis=-1), b.max(axis=-1))
            joint = np.sign(da*db)*np.maximum(right-left, 0)
        else:
            joint = da*db
        contrasts.append([da, db])
        joints.append(joint)
    marginals = np.mean(contrasts, axis=(0, 2, 3)).tolist()
    return {
        "means": [*marginals, float(np.mean(joints))],
        "pair_range": [float(np.min(joints)), float(np.max(joints))],
    }


def assess(plan, native, bounds, profiles, frozen):
    n = plan["replicates_per_case"]
    early, late = map(str, plan["deadlines"][1:])
    limits = plan["acceptance"]
    lower, upper = bounds
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}

    def rate(profile, deadline):
        return profiles[profile]["crossing"]["paired"][deadline]/n

    forecast_error = max(
        abs(hit-frozen["profiles"][profile]["crossing"]["paired"][t])/n
        for profile, case in profiles.items() for t, hit in case["crossing"]["paired"].items()
    )
    moment_error = max(
        abs(real-expected)
        for case in profiles.values()
        for real, expected in zip(case["mean_scores"], case["moments"]["means"], strict=True)
    )
    null_profiles = ("legacy_shared_valid", "misaligned_shared_valid", "aligned_shared_held_invalid")
    gates = {
        "native_regions": max(native[0]) < lower < min(native[1]) <= max(native[1]) < upper < min(native[2]),
        "aligned_valid_power": rate("aligned_shared_valid", late) >= limits["minimum_aligned_shared_valid_power"],
        "early_shared_advantage": rate("aligned_shared_valid", early)-rate("aligned_independent_valid", early)
                                  >= limits["minimum_shared_advantage_at_second_deadline"],
        "null_or_disjoint": max(rate(p, late) for p in null_profiles)
                            <= limits["maximum_null_or_disjoint_crossing"],
        "invalid_refresh": rate("aligned_shared_refreshed_invalid", late)
                           >= limits["minimum_refreshed_invalid_false_release"],
        "forecast": forecast_error <= limits["maximum_forecast_error"],
        "moment": moment_error <= limits["maximum_moment_error"],
    }
    return {"gates": gates, "accepted": all(gates.values()), "forecast_error": forecast_error,
            "moment_error": moment_error}


def run(plan, inherited, setup, *, frozen=None):
    _, _, _, detector, private, _, mix, _, _, _ = setup[-1]
    split = "calibration" if frozen is None else "validation"
    native_plan = {**inherited, f"{split}_offsets": plan[f"{split}_offsets"]}
    plants = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            native, bounds, sigma, cost = native_brackets(native_plan, *setup, split, name)
        except ValueError as error:
            plants[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        tables = {
            "legacy": detector_tables(native, bounds, sigma, detector, inherited, mix),
            "aligned": aligned_table(native, bounds, sigma, detector, inherited, mix, 0.),
            "misaligned": aligned_table(native, bounds, sigma, detector, inherited, mix,
                                        plan["misalignment_sigma"]),
        }
        rng = np.random.default_rng(plan[f"{split}_seed"]+i)
        profiles = {}
        for profile, spec in plan["profiles"].items():
            table = tables[spec["encoding"]]
            case = simulate(table, plan, private, spec["context"], cost, rng,
                            shared_noise=spec["noise"] == "shared")
            case["moments"] = expected_moments(table, spec)
            profiles[profile] = case
        plants[name] = {"native": native, "references": bounds, "comparison_cost": cost,
                        "comparator_sigma": sigma, "profiles": profiles}
        if frozen is not None:
            plants[name].update(assess(plan, native, bounds, profiles, frozen["plants"][name]))
    return round_report(plants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    inherited = pinned(INHERITED_PLAN, plan["inherited_protocol_sha256"])
    inputs = plan, inherited, physical_setup(inherited, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*inputs)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "aligned readout freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "aligned readout calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "aligned readout holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
