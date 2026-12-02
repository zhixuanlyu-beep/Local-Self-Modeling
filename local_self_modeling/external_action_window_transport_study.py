"""Transport single-capture evidence to a bounded action window."""

import argparse
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_postcapture_bound_study import tables
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-action-window-transport"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def registered_bounds(lower, upper, sigma, plan):
    drift = sigma*plan["upward_displacement_sigma"]
    return {
        "snapshot": [lower, upper],
        "directional": [lower, upper-drift],
        "symmetric": [lower+drift, upper-drift],
    }


def simulate_capture(plan, private, target, pilot, anchor, context, cost, rng, *, offsets=None):
    n = plan["replicates_per_case"]
    deadlines = np.array(plan["deadlines"])
    cutoffs = deadlines-plan["window_width"]-plan["capture_cutoff_padding"]
    rounds = int(cutoffs[-1]//(2*cost))
    bets = np.asarray(private["bet_sizes"])
    boundary = log(1/private["false_budget"])
    shape = (len(target), n)
    capital = np.zeros((*shape, len(bets)))
    crossing = np.full(shape, np.inf)
    clock = np.zeros(shape, dtype=int)
    last_signal = np.zeros((len(target), len(deadlines), n), dtype=int)
    offset = rng.integers(target.shape[-1], size=n) if offsets is None else offsets
    records = []
    for step, draws in enumerate(rng.random((rounds, n, 2))):
        phase = step % 2
        direction = (draws[:, 0] >= .5).astype(int)
        use_pilot = rng.integers(0, 3, size=n) == 0
        noise = draws[:, 1]
        active = target[:, phase, direction, context, offset]
        signal = (noise < np.where(use_pilot, pilot[phase], active)).astype(int)
        reference = (noise < anchor[phase]).astype(int)
        inversion = (reference == 1) & (signal == 0)
        score = np.where(use_pilot, reference-signal, -inversion.astype(int))
        clock += 2*cost+signal+reference
        timely = clock[:, None, :] <= cutoffs[None, :, None]
        np.copyto(last_signal, signal[:, None, :], where=timely)
        capital += np.log1p(score[..., None]*bets)
        log_mean = np.logaddexp.reduce(capital, axis=-1)-log(len(bets))
        np.copyto(crossing, clock, where=np.isposinf(crossing) & (log_mean >= boundary))
        if step < 24:
            records.append({
                "direction": int(direction[0]), "pilot": bool(use_pilot[0]), "noise": float(noise[0]),
                "signal": signal[:, 0].tolist(), "reference": int(reference[0]),
                "scores": score[:, 0].tolist(), "clocks": clock[:, 0].tolist(),
            })
    return {
        "trace": records,
        "trace_offset": int(offset[0]),
        "last_signal": last_signal,
        "approved": crossing[:, None, :] <= cutoffs[None, :, None],
    }


def reports_for_action(profiles, captures, plan):
    deadlines = np.asarray(plan["deadlines"])[None, :, None]
    width = plan["window_width"]
    results = {}
    for name, spec in profiles.items():
        prefix = captures[spec["capture"]]
        last = prefix["last_signal"]
        action = deadlines+1+last if spec["timing"] == "after" else deadlines-width*last
        authorized = (deadlines-width <= action) & (action <= deadlines)
        approved = prefix["approved"]
        acted = approved.copy()
        acted[1:] &= authorized[1:]
        results[name] = {
            "histories": {
                policy: {
                    "approved": approved[i].sum(axis=1).tolist(),
                    "acted": acted[i].sum(axis=1).tolist(),
                    "early_times": (action[i] == deadlines[0]-width).sum(axis=1).tolist(),
                    "trace_action_times": action[i, :, 0].tolist(),
                    "trace_last_bits": last[i, :, 0].tolist(),
                } for i, policy in enumerate(plan["policies"])
            },
        }
    return results


def native_geometry(native, bounds, sigma, plan):
    lower, upper = bounds
    m = plan["inward_margin_sigma"]*sigma
    b = plan["upward_displacement_sigma"]*sigma
    failed_low, near_low, near_high, failed_high = map(np.asarray, native)
    rise = failed_high-near_high
    fall = near_low-failed_low
    checks = {
        "directional_interior": np.all((lower+m < near_low) & (near_low < upper-b-m) & (near_low < lower+b)),
        "upper_alias_and_rise": np.all(
            (upper-b < near_high) & (near_high < upper-m) & (upper < failed_high) & (rise <= b)
        ),
        "reverse_out_of_contract": np.all((failed_low < lower) & (fall <= b)),
    }
    return {key: bool(value) for key, value in checks.items()}


def assess(plan, geometry, profiles, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n = plan["replicates_per_case"]
    limits = plan["acceptance"]

    def rate(case, policy, event="acted"):
        return profiles[case]["histories"][policy][event][-1]/n

    error = max(
        abs(observed-predicted)/n
        for case, row in profiles.items()
        for policy, history in row["histories"].items()
        for event in ("approved", "acted")
        for observed, predicted in zip(history[event], frozen["profiles"][case]["histories"][policy][event], strict=True)
    )
    gates = {
        **geometry,
        "directional_power": rate("forward_safe", "directional") >= limits["minimum_safe_directional_power"],
        "symmetric_low_power": rate("forward_safe", "symmetric") <= limits["maximum_safe_symmetric_power"],
        "stale_snapshot_failure": rate("forward_failure", "snapshot") >= limits["minimum_stale_snapshot_false_release"],
        "forward_failure_blocked": rate("forward_failure", "directional") <= limits["maximum_in_scope_false_release"],
        "reverse_failure_exposes_scope": rate("reverse_failure", "directional") >= limits["minimum_unchecked_release"]
                                         and rate("reverse_failure", "symmetric") <= limits["maximum_in_scope_false_release"],
        "expiry_is_enforced": rate("expiry_failure", "directional") == 0
                              and rate("expiry_failure", "directional", "approved") >= limits["minimum_unchecked_release"],
        "forecasts": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, setup, *, frozen=None):
    _, _, _, detector, private, _, mix, _, _, _ = setup[-1]
    split = "calibration" if frozen is None else "validation"
    native_keys = ("cart_force_multipliers", "tank_outlet_multipliers", f"{split}_offsets")
    native_plan = {**inherited, **{key: plan[key] for key in native_keys}}
    plants = {}
    for index, name in enumerate(("cartpole", "four_tank")):
        try:
            native, bounds, sigma, cost = native_brackets(native_plan, *setup, split, name)
        except ValueError as error:
            plants[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        bounds_by_policy = registered_bounds(*bounds, sigma, plan)
        probabilities = [tables(plan, inherited, native, bounds_by_policy[p], sigma, detector, mix)
                         for p in plan["policies"]]
        target = np.asarray([row[0] for row in probabilities])
        _, pilot, anchor = probabilities[0]
        captures = {
            i: simulate_capture(plan, private, target, pilot, anchor, i, cost,
                                np.random.default_rng(plan[f"{split}_seed"]+index))
            for i in sorted({row["capture"] for row in plan["profiles"].values()})
        }
        profiles = reports_for_action(plan["profiles"], captures, plan)
        geometry = native_geometry(native, bounds, sigma, plan)
        row = {
            "native": native, "references": bounds, "thresholds_by_policy": bounds_by_policy,
            "comparator_sigma": sigma, "comparison_cost": cost, "profiles": profiles, "geometry": geometry,
            "captures": {str(i): {"trace_offset": row["trace_offset"], "trace": row["trace"]}
                         for i, row in captures.items()},
        }
        if frozen is not None:
            row.update(assess(plan, geometry, profiles, frozen["plants"][name]))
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
    check_replay(frozen["protocol_sha256"], digest, "action transport freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "action transport calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "action transport holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
