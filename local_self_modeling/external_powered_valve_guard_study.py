"""Use contraction under a common powered input to qualify a valve-dependent contrast."""

import argparse
from hashlib import sha256
from math import exp, log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_bias_amplitude_range_study import normalized
from .external_feedback_study import load_plants, round_report
from .external_guarded_switch_margin_study import pinned
from .external_late_sham_switch_study import STATES
from .external_law_matched_tanks_study import CALIBRATION as LAW_CALIBRATION, PLAN as LAW_PLAN
from .external_law_matched_tanks_study import configured_tank, upper_response, voltage
from .external_mirrored_actuation_study import CALIBRATION as MIRROR_CALIBRATION, PLAN as MIRROR_PLAN
from .external_passive_valve_guard_study import CALIBRATION as PASSIVE_CALIBRATION, PLAN as PASSIVE_PLAN
from .external_passive_valve_guard_study import evaluate, outlet
from .external_persistent_bias_certification_study import CALIBRATION as CENTER, SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN
from .external_single_read_reference_study import CALIBRATION as REFERENCE_CALIBRATION, PLAN as REFERENCE_PLAN
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-powered-valve-guard"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def factor_at_preparation(profile, height, plan):
    lo, hi = plan["preparation_trigger_interval"]
    if profile["trigger_on_preparation"] and not lo <= height <= hi:
        return 1.
    return profile["outlet_factor"]


def contraction_certificate(plant, plan, law, passive, scale, weak):
    nominal = plant(int_method="numpy")
    asset = configured_tank(plant, law)
    low, high = plan["guard_initial_heights"]
    floor, ceiling = plan["guard_height_interval"]
    T, e0 = law["seconds"], high-low
    c0 = outlet(asset, 3)
    alpha, beta = plan["outlet_factor_interval"]
    v0, vT = (voltage(nominal, law, 1, scale, t) for t in (0, T))
    u_max = (1-asset.gamma_2)*asset.k2*vT/asset.A3
    u_min = (1-asset.gamma_2)*asset.k2*v0*weak/asset.A3
    c_max = c0*max(row["outlet_factor"] for row in plan["profiles"].values())
    highest = high + T*u_max
    lowest = low + T*min(0., u_min-c_max*sqrt(ceiling))
    if not floor < lowest <= highest < ceiling:
        raise ValueError("The two prepared trajectories lack their declared height envelope")
    r_low = alpha*c0*T/(2*sqrt(floor))
    r_high = beta*c0*T/(2*sqrt(ceiling))
    floor_gap, ceiling_gap = e0*exp(-r_high), e0*exp(-r_low)
    epsilon = plan["gap_measurement_error"]
    if floor_gap+epsilon >= ceiling_gap-epsilon:
        raise ValueError("The allowed gap references leave no qualification interval")
    radius = max(1-alpha, beta-1)
    residual = passive["conditional_prior_native_margin"]-T*sqrt(passive["transport_height_upper"])*radius*c0
    if residual <= 0:
        raise ValueError("The certified outlet range does not ensure the driven sign")
    return {
        "c0": c0, "initial_gap": e0, "guaranteed_height_envelope": [lowest, highest],
        "r_interval": [r_low, r_high], "gap_interval": [floor_gap, ceiling_gap],
        "gap_references": [floor_gap+epsilon, ceiling_gap-epsilon], "conditional_task_margin": residual,
    }


def native_rows(plant, plan, law, scale, weak, profile, offsets, split):
    nominal = plant(int_method="numpy")
    datum = law["reference_height"]
    heights = plan["guard_initial_heights"]
    states = {}
    for i, state in enumerate(STATES):
        active = [[], []]
        for route in range(2):
            for h in offsets:
                model = configured_tank(plant, law, (i, weak))
                model.a3 *= factor_at_preparation(profile, datum+h, plan)
                active[route].append(upper_response(model, nominal, law, route, scale if route else 1., h, split))
        ends = []
        factors = []
        for h in heights:
            model = configured_tank(plant, law, (i, weak))
            f = factor_at_preparation(profile, h, plan)
            model.a3 *= f
            ends.append(datum+upper_response(model, nominal, law, 1, scale, h-datum, split))
            factors.append(f)
        states[state] = {"active": active, "powered_endpoints": ends, "powered_factors": factors}
    return states


def assess(plan, profiles, forecast):
    if any("failure" in case for case in profiles.values()) or any("failure" in case for case in forecast.values()):
        return {"accepted": False, "gates": {"native_domain": False}}
    t = str(plan["deadlines"][-1])
    n = plan["replicates_per_case"]
    limits = plan["acceptance"]

    def rate(profile, state, output="guarded"):
        return profiles[profile][state]["crossing"][output][t]/n

    safe = ("stable", "in_band")
    error = max(abs(v-forecast[p][s]["crossing"][method][h])/n for p, row in profiles.items()
                for s, counts in row.items() for method, series in counts["crossing"].items() for h, v in series.items())
    gates = {
        "valid_guarded_power": min(rate(case, "restored") for case in safe) >= limits["minimum_valid_guarded_power"],
        "valid_guarded_false": max(rate(case, "failed") for case in safe) <= limits["maximum_valid_guarded_false"],
        "unguarded_drift_false": min(rate(case, "failed", "active") for case in ("powered_drift", "preparation_only"))
                                 >= limits["minimum_unguarded_drift_false"],
        "powered_drift_guarded_publication": max(rate("powered_drift", s) for s in STATES)
                                              <= limits["maximum_powered_drift_guarded_publication"],
        "preparation_only_guarded_false": rate("preparation_only", "failed")
                                           >= limits["minimum_preparation_only_guarded_false"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def run(plan, law, passive, reference, detector, private, center, mix, weak, scale, plant, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    offsets = plan[f"{split}_offsets"]
    rng = np.random.default_rng(plan[f"{split}_seed"])
    certificate = contraction_certificate(plant, plan, law, passive, scale, weak)
    e0 = certificate["initial_gap"]
    low, high = certificate["gap_references"]
    datum = (low+high)/2
    sigma = plan["gap_sensor_sigma"]
    T = law["seconds"]
    profiles = {}
    for name, profile in plan["profiles"].items():
        try:
            native = native_rows(plant, plan, law, scale, weak, profile, offsets, split)
        except ValueError as error:
            profiles[name] = {"failure": str(error)}
            continue
        states = {}
        for i, (state, row) in enumerate(native.items()):
            eT = row["powered_endpoints"][1]-row["powered_endpoints"][0]
            r = log(e0/eT)
            points = [np.asarray(normalized(row["active"], center)),
                      np.array([[(eT-datum)/sigma], [(low-datum)/sigma]]),
                      np.array([[(high-datum)/sigma], [(eT-datum)/sigma]])]
            margin = min((2*i-1)*(a-b) for a, b in zip(*row["active"], strict=True))
            outcomes = evaluate(points, plan, law, reference, detector, private, mix, rng, costs=(T, 2*T, 2*T),
                                gap_error=plan["gap_measurement_error"]/sigma)
            states[state] = {**row, "gap": eT, "r": r, "active_margin": margin, **outcomes}
        profiles[name] = states
    result = {"certificate": certificate, "profiles": profiles}
    if frozen is not None:
        result.update(assess(plan, profiles, frozen["profiles"]))
    return round_report(result)


def physical_inputs(passive_calibration_sha256, pc_gym_source):
    previous = pinned(PASSIVE_CALIBRATION, passive_calibration_sha256)
    passive = pinned(PASSIVE_PLAN, previous["protocol_sha256"])
    source_reference = pinned(REFERENCE_CALIBRATION, passive["reference_calibration_sha256"])
    reference = pinned(REFERENCE_PLAN, source_reference["protocol_sha256"])
    source_law = pinned(LAW_CALIBRATION, reference["law_matched_calibration_sha256"])
    law = pinned(LAW_PLAN, source_law["protocol_sha256"])
    scale = source_law["anchors"]["initial"]["selected_scale"]
    if scale is None:
        raise ValueError("frozen anchor has no matching scale")
    prior = pinned(MIRROR_CALIBRATION, reference["mirror_calibration_sha256"])
    mirror = pinned(MIRROR_PLAN, prior["protocol_sha256"])
    source = pinned(SOURCE_PLAN, mirror["source_sha256"])
    private = pinned(PRIVATE_PLAN, mirror["private_order_sha256"])
    center = pinned(CENTER, mirror["center_calibration_sha256"])["plants"]["four_tank"]["sensor"]
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    plant = load_plants(contract, pc_gym_source)["four_tank"]
    return (law, passive, reference, mirror["detector"], private, center, source["receipt_randomization"],
            contract["four_tank"]["pump_gain_multiplier_weak"], scale, plant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    setup = (plan, *physical_inputs(plan["passive_calibration_sha256"], args.pc_gym_source))
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "prediction": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "powered valve guard freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "powered valve guard calibration")
    report = {"calibration_sha256": sha256(raw_frozen).hexdigest(), "holdout": run(*setup, frozen=frozen["prediction"])}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "powered valve guard holdout")
    else:
        write_frozen(REPORT, report)
    print(report["holdout"]["gates"])


if __name__ == "__main__":
    main()
