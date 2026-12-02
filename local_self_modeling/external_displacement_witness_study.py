"""Revalidate a stored capture with a fresh independent displacement report."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_action_window_transport_study import simulate_capture
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_postcapture_bound_study import tables
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-displacement-witness"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
POLICIES = ("cached", "unchecked_age", "fresh")


def monitor_profiles(plan, prefix, factors, slope, radius, rng):
    n = plan["replicates_per_case"]
    cutoff = np.asarray(plan["deadlines"])[:, None]
    actual_time = cutoff-plan["window_width"]*prefix["last_signal"][0]
    approved = prefix["approved"][0]
    n_windows = len(cutoff)
    baseline = factors[plan["capture_context"]]
    zero = rng.uniform(-plan["parameter_zero_range"], plan["parameter_zero_range"], n)
    error = rng.uniform(-plan["parameter_error"], plan["parameter_error"], (n_windows+1, n))
    before = baseline+zero+error[0]
    low_reserve, high_reserve = plan["capture_reserve_sigma"]
    profiles = {}
    for name, spec in plan["profiles"].items():
        after = factors[spec["reported"]]+zero+error[1:]
        center = slope*(after-before)
        time = actual_time-plan["stale_ticks"] if spec["stale"] else actual_time
        contained = (center-radius >= -low_reserve) & (center+radius <= high_reserve)
        fresh = time == actual_time
        allow = (approved, approved & contained, approved & contained & fresh)
        profiles[name] = {
            "actions": {p: a.sum(axis=1).tolist() for p, a in zip(POLICIES, allow, strict=True)},
            "compatible_reports": contained.sum(axis=1).tolist(),
            "fresh_reports": fresh.sum(axis=1).tolist(),
            "trace": {
                "anchor_sample": float(before[0]), "action_samples": after[:, 0].tolist(),
                "actual_times": actual_time[:, 0].tolist(), "report_times": time[:, 0].tolist(),
                "final_bits": prefix["last_signal"][0, :, 0].tolist(), "centers": center[:, 0].tolist(),
                "interval_pass": contained[:, 0].tolist(),
            },
        }
    return profiles


def native_checks(plan, native, references, sigma, factors, slope):
    lower, upper = references
    x = np.asarray(native)
    initial = x[plan["capture_context"]]
    lo, hi = plan["capture_reserve_sigma"]
    m = plan["inward_margin_sigma"]
    normalized = (x-initial)/sigma
    proxy_shift = slope*(np.asarray(factors)-factors[plan["capture_context"]])
    residual = float(np.max(abs(normalized-proxy_shift[:, None])))
    gates = {
        "capture_interior": np.all((lower+(lo+m)*sigma < initial) & (initial < upper-(hi+m)*sigma)),
        "safe_native": np.all((lower < x[1:]) & (x[1:] < upper)),
        "unsafe_native": np.all(x[0] < lower),
        "transfer_residual": residual <= plan["transfer_residual_sigma"],
    }
    return {key: bool(value) for key, value in gates.items()}, residual


def assess(plan, profiles, plant, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n = plan["replicates_per_case"]
    limits = plan["acceptance"]

    def rate(case, method):
        return profiles[case]["actions"][method][-1]/n

    error = max(
        abs(obs-pred)/n
        for case, row in profiles.items() for policy, vals in row["actions"].items()
        for obs, pred in zip(vals, frozen["profiles"][case]["actions"][policy], strict=True)
    )
    gates = {
        **plant,
        "safe_reuse": min(rate(case, "fresh") for case in ("steady", "safe_fall", "safe_rise"))
                      >= limits["minimum_safe_power"],
        "reverse_detected": rate("unsafe_fall", "fresh") <= limits["maximum_witnessed_false_release"]
                            and rate("unsafe_fall", "cached") >= limits["minimum_unchecked_false_release"],
        "stale_rejected": rate("stale_fall", "fresh") == 0
                          and rate("stale_fall", "unchecked_age") >= limits["minimum_unchecked_false_release"],
        "fresh_proxy_bypass": rate("proxy_bypass", "fresh") >= limits["minimum_unchecked_false_release"]
                              and profiles["proxy_bypass"] == profiles["steady"],
        "forecasts": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, setup, *, frozen=None):
    _, _, _, detector, private, _, mix, _, _, _ = setup[-1]
    split = "calibration" if frozen is None else "validation"
    native_keys = ("cart_force_multipliers", "tank_outlet_multipliers", f"{split}_offsets")
    native_plan = {**inherited, **{key: plan[key] for key in native_keys}}
    capture_plan = {**plan, "capture_cutoff_padding": plan["capture_cutoff_padding"]
                    +plan["monitor_setup_ticks"]+plan["monitor_action_ticks"]}
    plants = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            native, bounds, sigma, cost = native_brackets(native_plan, *setup, split, name)
        except ValueError as error:
            plants[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        if name == "cartpole":
            factors, slope = plan["cart_force_multipliers"], plan["cart_slope_per_sigma"]
        else:
            factors, slope = plan["tank_outlet_multipliers"], plan["tank_slope_per_sigma"]
        radius = 2*abs(slope)*plan["parameter_error"]+plan["transfer_residual_sigma"]
        geometry, residual = native_checks(plan, native, bounds, sigma, factors, slope)
        lo, hi = plan["capture_reserve_sigma"]
        capture_interval = (bounds[0]+lo*sigma, bounds[1]-hi*sigma)
        target, pilot, anchor = tables(plan, inherited, native, capture_interval, sigma, detector, mix)
        rng = np.random.default_rng(plan[f"{split}_seed"]+i)
        prefix = simulate_capture(capture_plan, private, target[None, ...], pilot, anchor,
                                  plan["capture_context"], cost, rng)
        profiles = monitor_profiles(plan, prefix, factors, slope, radius, rng)
        row = {"native": native, "references": bounds, "comparator_sigma": sigma, "comparison_cost": cost,
               "capture_interval": capture_interval, "residual": residual, "monitor_radius_sigma": radius,
               "trace": prefix["trace"], "trace_offset": prefix["trace_offset"], "geometry": geometry,
               "profiles": profiles}
        if frozen is not None:
            row.update(assess(plan, profiles, geometry, frozen["plants"][name]))
        plants[name] = row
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
    check_replay(frozen["protocol_sha256"], digest, "live displacement report freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "displacement calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "displacement holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
