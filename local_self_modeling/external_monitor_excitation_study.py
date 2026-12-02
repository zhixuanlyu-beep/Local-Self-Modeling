"""Challenge independent physical causes of displacement-monitor error."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_action_window_transport_study import simulate_capture
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, cart_progress, physical_setup, tank_gap
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_postcapture_bound_study import tables
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-monitor-excitation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def native_challenges(plan, inherited, setup, split, name):
    from gymnasium.envs.classic_control.cartpole import CartPoleEnv

    powered, _, settings, clock, physical = setup
    law, _, _, _, _, _, _, weak, scale, tank = physical
    offsets = plan[f"{split}_offsets"]
    if name == "cartpole":
        p = plan["cart"]

        def run(levels, offset):
            force, mass = levels

            def configured():
                env = CartPoleEnv()
                env.masscart *= mass
                env.total_mass = env.masscart+env.masspole
                return env

            return cart_progress(configured, settings, clock, force, offset)

        center = p["force_center"]
        force, mass = p["force_half_step"], p["mass_half_step"]
        routes = (((center-force, 1.), (center+force, 1.)),
                  ((center, 1+mass), (center, 1-mass)))
        monitor = (2*force*p["force_gain"], -2*mass*p["mass_gain"])
        sigma, cost = inherited["cart_observation_sigma"], clock["cap"]
    else:
        p = plan["tank"]

        def run(levels, offset):
            outlet, height = levels
            shifted = (height+offset)*inherited["tank_height_offset_scale"]
            return tank_gap(tank, law, powered, scale, weak, outlet, shifted, split)

        center = p["outlet_center"]
        outlet, height = p["outlet_half_step"], p["height_half_step"]
        routes = (((center+outlet, 0.), (center-outlet, 0.)),
                  ((center, -height), (center, height)))
        monitor = (-2*outlet*p["outlet_gain"], 2*height*p["height_gain"])
        sigma, cost = powered["gap_sensor_sigma"], 2*law["seconds"]
    values = np.asarray([[[run(pair, z) for z in offsets] for pair in route] for route in routes])
    return values, np.asarray(monitor), sigma, cost


def capture_route(plan, inherited, private, detector, mix, body, modeled, native_cost, rng, offsets):
    tolerance = plan["tolerance_native_sigma"]
    scale = plan["residual_sigma"]
    slots = {**plan, "deadlines": [t//2 for t in plan["deadlines"]],
             "window_width": 0, "capture_cutoff_padding": 0}
    tested = [(body-modeled)[None, :], body[None, :]]
    probabilities = [tables(plan, inherited, x, (-tolerance, tolerance), scale, detector, mix) for x in tested]
    target = np.asarray([p[0] for p in probabilities])
    _, pilot, anchor = probabilities[0]
    paired_cost = 2*native_cost
    return simulate_capture(slots, private, target, pilot, anchor, 0, paired_cost, rng, offsets=offsets)


def combine_profiles(plan, prefixes, body, monitor):
    profiles = {}
    for name, spec in plan["profiles"].items():
        first, second = [prefix["approved"][int(not track)]
                         for prefix, track in zip(prefixes, spec["probe_tracks"], strict=True)]
        deploy = body-np.asarray(spec["deployment_tracks"])[:, None]*monitor[:, None]
        profiles[name] = {
            "first_route": first.sum(axis=1).tolist(),
            "second_route": second.sum(axis=1).tolist(),
            "two_routes": (first & second).sum(axis=1).tolist(),
            "deployment_error_bounds": [[float(row.min()), float(row.max())] for row in deploy],
        }
    return profiles


def assess(plan, body, monitor, profiles, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    tolerance = plan["tolerance_native_sigma"]
    padding = plan["residual_sigma"]*plan["inward_margin_sigma"]

    def rate(case, policy):
        return profiles[case][policy][-1]/n

    error = max(
        abs(k-h)/n for name, row in profiles.items() for policy in ("first_route", "second_route", "two_routes")
        for k, h in zip(row[policy], frozen["profiles"][name][policy], strict=True)
    )
    gates = {
        "inward_coupled_contrast": bool(np.max(abs(body-monitor[:, None]))+padding < tolerance),
        "each_omission_out_of_band": bool(np.min(body) > tolerance),
        "coupled_power": rate("coupled", "two_routes") >= limits["minimum_coupled_power"],
        "single_route_blind": rate("first_only", "first_route") >= limits["minimum_single_false_confirmation"],
        "fixed_omissions_rejected": max(rate("first_only", "two_routes"), rate("command_only", "two_routes"))
                                    <= limits["maximum_rejected_false_confirmation"],
        "diagnostic_mode_alias": all(profiles["coupled"][k] == profiles["visible_test_mode"][k]
                                     for k in ("first_route", "second_route", "two_routes"))
                                 and rate("visible_test_mode", "two_routes") >= limits["minimum_mode_alias_confirmation"]
                                 and profiles["visible_test_mode"]["deployment_error_bounds"][1][0] > tolerance,
        "forecasts": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, setup, *, frozen=None):
    _, _, _, detector, private, _, mix, _, _, _ = setup[-1]
    split = "calibration" if frozen is None else "validation"
    plants = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            values, monitor, sigma, cost = native_challenges(plan, inherited, setup, split, name)
        except ValueError as error:
            plants[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        body = (values[:, 1]-values[:, 0])/sigma
        prep_seed, *seeds = np.random.SeedSequence(plan[f"{split}_seed"]+i).spawn(len(monitor)+1)
        offsets = np.random.default_rng(prep_seed).integers(body.shape[1], size=plan["replicates_per_case"])
        prefixes = [capture_route(plan, inherited, private, detector, mix, x, model, cost,
                                  np.random.default_rng(seed), offsets)
                    for x, model, seed in zip(body, monitor, seeds, strict=True)]
        profiles = combine_profiles(plan, prefixes, body, monitor)
        plants[name] = {
            "native": values.tolist(), "monitor": monitor.tolist(), "native_sigma": sigma,
            "comparison_cost": 2*cost, "profiles": profiles,
            "traces": [{"offset": p["trace_offset"], "records": p["trace"]} for p in prefixes],
        }
        if frozen is not None:
            plants[name].update(assess(plan, body, monitor, profiles, frozen["plants"][name]))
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
    check_replay(frozen["protocol_sha256"], digest, "monitor excitation freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "monitor excitation calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "monitor excitation holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
