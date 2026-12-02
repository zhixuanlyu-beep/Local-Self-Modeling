"""Pair complementary qualification comparisons while keeping their context fixed."""

import argparse
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from .external_event_time_study import cart_initial, cart_trajectory
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_law_matched_tanks_study import configured_tank, upper_response
from .external_persistent_bias_certification_study import SOURCE_PLAN
from .external_powered_valve_guard_study import CALIBRATION as POWERED_CALIBRATION, PLAN as POWERED_PLAN
from .external_powered_valve_guard_study import physical_inputs
from .evidence import check_replay
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-common-context-guard"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
EVENTS = ("lower", "upper", "paired", "pooled")


def cart_progress(plant, settings, clock, factor, offset):
    def configured():
        env = plant()
        env.force_mag *= factor
        return env

    initial = cart_initial(settings, 0, offset)
    samples, _ = cart_trajectory(configured, settings, clock, 0, initial, True, offset=offset)
    return samples[-1]


def tank_gap(plant, law, powered, scale, weak, factor, offset, split):
    nominal = plant(int_method="numpy")
    model = configured_tank(plant, law, (1, weak))
    model.a3 *= factor
    ref = law["reference_height"]
    outputs = [upper_response(model, nominal, law, 1, scale, h + offset - ref, split)
               for h in powered["guard_initial_heights"]]
    return outputs[1]-outputs[0]


def detector_tables(values, bounds, sigma, detector, plan, mix):
    lo, hi = bounds
    midpoint = (lo+hi)/2
    gap = (np.asarray(values)-midpoint)/sigma
    ref_lo = np.full_like(gap, (lo-midpoint)/sigma)
    ref_hi = np.full_like(gap, (hi-midpoint)/sigma)
    ports = np.array([np.stack((gap, ref_lo), axis=-1), np.stack((ref_hi, gap), axis=-1)])
    links = {"normal": ndtr, "logistic": expit}
    return np.asarray([
        mix/2+(1-mix)*links[family](gain*(ports+bias))
        for family, gain, bias in zip(detector["families"], detector["gains"], plan["common_bias"], strict=True)
    ])


def simulate(table, plan, private, scenario, cost, rng, *, shared_noise=None):
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    rounds = max(deadlines)//(2*cost)
    bets = np.asarray(private["bet_sizes"])
    threshold = log(1/private["false_budget"])
    capital = np.zeros((3, n, len(bets)))
    crossing = np.full((3, n), np.inf)
    clock = np.zeros(n, dtype=int)
    totals = np.zeros(3, dtype=int)
    trace = []
    n_offsets = table.shape[3]
    if shared_noise is None:
        shared_noise = scenario == "shared_noise_valid"
    for step, draws in enumerate(rng.random((rounds, n, 7))):
        choice_lo, choice_hi = ((draws[:, 3+i] >= .5).astype(int) for i in range(2))
        offset = (draws[:, 2]*n_offsets).astype(int)
        context_lo = 2*(draws[:, 0] >= .5).astype(int) if scenario.endswith("_invalid") else np.ones(n, dtype=int)
        context_hi = 2*(draws[:, 1] >= .5).astype(int) if scenario == "refreshed_invalid" else context_lo
        u, v = draws[:, 5], draws[:, 5] if shared_noise else draws[:, 6]
        phase = step % 2
        low_read = (u < table[phase, 0, context_lo, offset, choice_lo]).astype(int)
        high_read = (v < table[phase, 1, context_hi, offset, choice_hi]).astype(int)
        wlo = (1-2*choice_lo)*(2*low_read-1)
        whi = (1-2*choice_hi)*(2*high_read-1)
        scores = np.stack((wlo, whi, wlo*whi))
        totals += scores.sum(axis=1)
        clock += 2*cost+low_read+high_read
        capital += np.log1p(scores[..., None]*bets)
        log_mean = np.logaddexp.reduce(capital, axis=-1)-log(len(bets))
        np.copyto(crossing, clock, where=np.isposinf(crossing) & (log_mean >= threshold))
        if step < 24:
            trace.append({
                "contexts": [int(context_lo[0]), int(context_hi[0])], "offset": int(offset[0]),
                "choices": [int(choice_lo[0]), int(choice_hi[0])], "noise": [float(u[0]), float(v[0])],
                "reads": [int(low_read[0]), int(high_read[0])], "clock": int(clock[0]),
            })
    return {
        "trace": trace, "rounds": rounds, "trials": n, "mean_scores": (totals/(rounds*n)).tolist(),
        "crossing": {event: {str(t): int(np.count_nonzero(times <= t)) for t in deadlines}
                     for event, times in zip(EVENTS, (*crossing, np.maximum(crossing[0], crossing[1])), strict=True)},
    }


def assess(plan, values, bounds, profiles, forecast):
    n = plan["replicates_per_case"]
    last = str(plan["deadlines"][-1])
    limits = plan["acceptance"]
    if "failure" in forecast:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    lo, hi = bounds

    def rate(case, event):
        return profiles[case]["crossing"][event][last]/n

    error = max(
        abs(hit-forecast["profiles"][case]["crossing"][event][t])/n
        for case, row in profiles.items() for event, series in row["crossing"].items() for t, hit in series.items()
    )
    gates = {
        "native_regions": max(values[0]) < lo < min(values[1]) <= max(values[1]) < hi < min(values[2]),
        "valid_paired_power": rate("valid", "paired") >= limits["minimum_valid_paired_power"],
        "held_invalid_paired_false": rate("held_invalid", "paired") <= limits["maximum_held_invalid_paired_false"],
        "held_invalid_pooled_false": rate("held_invalid", "pooled") >= limits["minimum_held_invalid_pooled_false"],
        "refreshed_invalid_paired_false": rate("refreshed_invalid", "paired")
                                          >= limits["minimum_refreshed_invalid_paired_false"],
        "shared_noise_paired_power": rate("shared_noise_valid", "paired") <= limits["maximum_shared_noise_paired_power"],
        "shared_noise_pooled_power": rate("shared_noise_valid", "pooled") >= limits["minimum_shared_noise_pooled_power"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def native_brackets(plan, powered, certificate, settings, clock, powered_setup, split, name):
    from gymnasium.envs.classic_control.cartpole import CartPoleEnv

    law, _, _, _, _, _, _, weak, scale, plant = powered_setup
    offsets = plan[f"{split}_offsets"]
    if name == "cartpole":
        native = [[cart_progress(CartPoleEnv, settings, clock, k, h) for h in offsets]
                  for k in plan["cart_force_multipliers"]]
        bounds = [cart_progress(CartPoleEnv, settings, clock, k, 0.)
                  for k in plan["cart_force_reference_multipliers"]]
        return native, bounds, plan["cart_observation_sigma"], clock["cap"]
    native = [[tank_gap(plant, law, powered, scale, weak, k, h*plan["tank_height_offset_scale"], split)
               for h in offsets] for k in plan["tank_outlet_multipliers"]]
    return native, certificate["gap_references"], powered["gap_sensor_sigma"], 2*law["seconds"]


def run(plan, powered, certificate, settings, clock, powered_setup, *, frozen=None):
    _, _, _, detector, private, _, mix, _, _, _ = powered_setup
    split = "calibration" if frozen is None else "validation"
    seed = plan[f"{split}_seed"]
    result = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            native, bounds, sigma, cost = native_brackets(
                plan, powered, certificate, settings, clock, powered_setup, split, name
            )
        except ValueError as error:
            result[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        table = detector_tables(native, bounds, sigma, detector, plan, mix)
        rng = np.random.default_rng(seed+i)
        profiles = {s: simulate(table, plan, private, s, cost, rng) for s in plan["scenarios"]}
        result[name] = {"native": native, "references": bounds, "comparator_sigma": sigma,
                        "comparison_cost": cost, "profiles": profiles}
        if frozen is not None:
            result[name].update(assess(plan, native, bounds, profiles, frozen["plants"][name]))
    return round_report(result)


def physical_setup(plan, pc_gym_source):
    prior = pinned(POWERED_CALIBRATION, plan["powered_calibration_sha256"])
    powered = pinned(POWERED_PLAN, prior["protocol_sha256"])
    source = pinned(SOURCE_PLAN, "24be20a8384246d199d3397b932b02aba253fdb81a75dab02c78334ffceac424")
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    return (powered, prior["prediction"]["certificate"], contract["cartpole"],
            source["plants"]["cartpole"], physical_inputs(powered["passive_calibration_sha256"], pc_gym_source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    setup = (plan, *physical_setup(plan, args.pc_gym_source))
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    data = CALIBRATION.read_bytes()
    frozen = read_json(data)
    check_replay(frozen["protocol_sha256"], digest, "common context freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "common context calibration replay")
    report = {"calibration_sha256": sha256(data).hexdigest(), "plants": run(*setup, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "common context holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
