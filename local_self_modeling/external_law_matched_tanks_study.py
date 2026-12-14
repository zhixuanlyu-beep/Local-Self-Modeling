"""Learn an equal physical endpoint from binary randomized drive comparisons."""

import argparse
from base64 import b64encode
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .evidence import check_replay
from .external_bias_amplitude_range_study import normalized
from .external_feedback_study import bounded_levels, load_plants, round_report
from .external_guarded_switch_margin_study import pinned
from .external_late_sham_switch_study import STATES
from .external_mirrored_actuation_study import CALIBRATION as MIRROR_CALIBRATION, PLAN as MIRROR_PLAN
from .external_mirrored_actuation_study import probabilities, simulate
from .external_persistent_bias_certification_study import CALIBRATION as CENTER, SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN
from .external_tank_dop853 import TankDOP853
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-law-matched-tanks"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def configured_tank(plant, plan, weak=None, valve_drift=False):
    model = plant(int_method="numpy")
    for route, (k_factor, a_factor) in enumerate(zip(plan["asset"]["pump_gain_multipliers"],
                                                     plan["asset"]["upper_outlet_multipliers"], strict=True)):
        pump = f"k{route+1}"
        outlet = f"a{4-route}"
        setattr(model, pump, getattr(model, pump)*k_factor*(weak[1] if weak and weak[0] == route else 1.))
        setattr(model, outlet, getattr(model, outlet)*a_factor)
    if valve_drift:
        model.a3 *= plan["drift"]["second_upper_outlet_multiplier"]
    return model


def voltage(command_model, plan, route, scale, t):
    pump, upper = route+1, 4-route
    area = getattr(command_model, f"A{upper}")
    outflow = getattr(command_model, f"a{upper}")
    gain = getattr(command_model, f"k{pump}")
    split = getattr(command_model, f"gamma_{pump}")
    h = plan["reference_height"]+t*plan["reference_rate"]
    return scale*(area*plan["reference_rate"]+outflow*sqrt(2*command_model.g*h))/((1-split)*gain)


def upper_response(model, command_model, plan, route, scale, start_offset, split):
    height = plan["reference_height"]
    initial = bounded_levels(np.array([height, height, height, height])+np.eye(4)[3-route]*start_offset)
    span = plan["seconds"]
    dt = plan["rk4_step"]
    steps = round(span/dt)

    def flow(t, levels):
        command = np.zeros(2)
        command[route] = voltage(command_model, plan, route, scale, t)
        if not 0 <= command[route] <= plan["voltage_limit"]:
            raise ValueError(f"Pump {route+1} command outside the voltage domain: {command[route]}")
        return np.asarray(model(bounded_levels(levels), command))

    if split == "calibration":
        run = solve_ivp(flow, (0, span), initial, t_eval=np.linspace(0, span, steps+1),
                        method=TankDOP853, rtol=1e-10, atol=1e-12)
        if not run.success:
            raise ValueError(run.message)
        terminal = bounded_levels(run.y)[:, -1]
    else:
        terminal = initial
        for i in range(steps):
            t = i*dt
            a = flow(t, terminal)
            b = flow(t+dt/2, terminal+dt*a/2)
            c = flow(t+dt/2, terminal+dt*b/2)
            d = flow(t+dt, terminal+dt*c)
            terminal = bounded_levels(terminal+dt*(a+2*b+2*c+d)/6)
    return float(terminal[3-route]-height)


def encode_receipts(actions, receipts):
    bits = np.column_stack((actions, receipts)).astype(np.uint8)
    return b64encode(np.packbits(bits.ravel()).tobytes()).decode("ascii")


def learn(plan, mirror, plant, nominal, center, mix, *, after_drift=False):
    settings = plan["training"]
    n = settings["reads_per_candidate"]
    grid = settings["scale_steps"]
    radius = sqrt(2*log(2*len(grid)/settings["family_error"])/n)
    detector = mirror["detector"]
    rng = np.random.default_rng(settings["seeds"][int(after_drift)])
    plant_at_anchor = configured_tank(plant, plan, valve_drift=after_drift)
    first = upper_response(plant_at_anchor, nominal, plan, 0, 1., 0., "calibration")
    rows = []
    positives, negatives = [], []
    # Detector state is fixed before the independent current route draw.
    detector_slots = np.arange(n) % 2
    for scale in grid:
        second = upper_response(plant_at_anchor, nominal, plan, 1, scale/100, 0., "calibration")
        points = np.array(normalized([[first], [second]], center))
        table = probabilities(points, {"common_by_previous_bit": settings["common_bias_by_slot"], "preferred_extra": 0.},
                              detector, mix)
        a, noise = rng.random((2, n))
        actions = (a >= .5).astype(int)
        receipts = noise < table[detector_slots, actions, 0]
        value = float(np.mean((1-2*actions)*(2*receipts-1)))
        if value-radius > 0:
            positives.append(scale)
        if value+radius < 0:
            negatives.append(scale)
        rows.append({"scale_percent": scale, "signed_mean": value,
                     "receipt_bits_base64": encode_receipts(actions, receipts),
                     "native_anchor": [first, second], "physical_cost": n*plan["seconds"]+int(receipts.sum())})
    bracket = [max(positives, default=None), min(negatives, default=None)]
    matched = all(endpoint is not None for endpoint in bracket) and bracket[0] < bracket[1]
    return {"radius": radius, "bracket_percent": bracket, "matched": matched,
            "selected_scale": sum(bracket)/200 if matched else None, "rows": rows}


def comparison_rows(plan, plant, nominal, name, learned, heights, weak_multiplier, split):
    valve_drift = name == "stale_valve"
    exact = name == "exact"
    command_model = configured_tank(plant, plan) if exact else nominal
    scales = (1., 1. if name in ("nominal_only", "exact") else learned)
    voltage_endpoints = [[voltage(command_model, plan, route, scales[route], t) for t in (0, plan["seconds"])]
                         for route in range(2)]
    result = {}
    for state in ("healthy", *STATES):
        weak = None if state == "healthy" else (int(state == "restored"), weak_multiplier)
        body = configured_tank(plant, plan, weak, valve_drift)
        native = [
            [upper_response(body, command_model, plan, route, scales[route],
                            h+(plan["drift"]["preferred_initial_extra"] if name == "wrong_reset" and route == 0 else 0.),
                            split) for h in heights]
            for route in range(2)
        ]
        result[state] = native
    return result, voltage_endpoints


def assess(plan, mirror, summary, anchors, frozen):
    trials = plan["replicates_per_case"]
    last = str(mirror["deadlines"][-1])
    limits = plan["acceptance"]
    stable = ("exact", "learned")
    results = summary["cases"]
    if any("failure" in row for row in results.values()) or not anchors["initial"]["matched"]:
        return {"accepted": False, "gates": {"domain_and_bracket": False}}
    if any("failure" in row for row in frozen["cases"].values()):
        return {"accepted": False, "gates": {"calibration_domain": False}}

    def rate(case, state):
        return results[case]["crossings"][state]["crossing"]["dynamic_contrast"][last]/trials

    error = max(abs(value-frozen["cases"][name]["crossings"][s]["crossing"][method][t])/trials
                for name, row in results.items() for s, counts in row["crossings"].items()
                for method, times in counts["crossing"].items() for t, value in times.items())
    gates = {
        "initial_bracket": anchors["initial"]["matched"],
        "exact_healthy_mismatch": results["exact"]["max_healthy_mismatch"] <= limits["maximum_exact_healthy_mismatch"],
        "learned_healthy_mismatch": results["learned"]["max_healthy_mismatch"]
                                    <= limits["maximum_learned_healthy_mismatch"],
        "deployment_margin": min(results[case]["min_signed_native_margin"] for case in stable)
                             >= limits["minimum_native_deployment_margin"],
        "large_shared_power": min(rate(case, "restored") for case in stable) >= limits["minimum_large_shared_power"],
        "valid_false": max(rate(case, "failed") for case in stable) <= limits["maximum_valid_false"],
        "stale_valve_false": rate("stale_valve", "failed") >= limits["minimum_stale_valve_false"],
        "wrong_reset_false": rate("wrong_reset", "failed") >= limits["minimum_wrong_reset_false"],
        "drift_requalification": not anchors["after_drift"]["matched"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def run(plan, mirror, source, center, private, settings, plant, anchors, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    nominal = plant(int_method="numpy")
    scale = anchors["initial"]["selected_scale"]
    rng = np.random.default_rng(plan[f"{split}_seed"])
    simulation = {**mirror, "replicates_per_case": plan["replicates_per_case"]}
    profile = mirror["profiles"]["large_common"]
    mix = source["receipt_randomization"]
    cases = {}
    for name in ("exact", "nominal_only", "learned", "stale_valve", "wrong_reset"):
        if scale is None and name not in ("exact", "nominal_only"):
            cases[name] = {"failure": "No calibrated scale bracket"}
            continue
        try:
            native, voltages = comparison_rows(plan, plant, nominal, name, scale, plan[f"{split}_height_offsets"],
                                              settings["pump_gain_multiplier_weak"], split)
        except ValueError as error:
            cases[name] = {"failure": str(error)}
            continue
        contrasts = {
            s: simulate(np.asarray(normalized(native[s], center)), profile, simulation, private, mix, plan["seconds"], rng)
            for s in STATES
        }
        margin = min(min((2*i-1)*(u-v) for u, v in zip(*native[s], strict=True)) for i, s in enumerate(STATES))
        cases[name] = {"native": native, "voltage_endpoints": voltages, "min_signed_native_margin": margin,
                       "max_healthy_mismatch": max(abs(u-v) for u, v in zip(*native["healthy"], strict=True)),
                       "crossings": contrasts}
    result = {"cases": cases}
    if frozen is not None:
        result.update(assess(plan, mirror, result, anchors, frozen))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    prior = pinned(MIRROR_CALIBRATION, plan["mirror_calibration_sha256"])
    mirror = pinned(MIRROR_PLAN, prior["protocol_sha256"])
    source = pinned(SOURCE_PLAN, mirror["source_sha256"])
    center = pinned(CENTER, mirror["center_calibration_sha256"])["plants"]["four_tank"]["sensor"]
    private = pinned(PRIVATE_PLAN, mirror["private_order_sha256"])
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    plant = load_plants(contract, args.pc_gym_source)["four_tank"]
    setup = (plan, mirror, source, center, private, contract["four_tank"], plant)
    if args.stage in ("calibrate", "verify"):
        nominal = plant(int_method="numpy")
        anchors = {
            "initial": learn(plan, mirror, plant, nominal, center, source["receipt_randomization"]),
            "after_drift": learn(plan, mirror, plant, nominal, center, source["receipt_randomization"], after_drift=True),
        }
        rebuilt = {"protocol_sha256": digest, "anchors": round_report(anchors), "prediction": run(*setup, anchors)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "law-matched tank freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "law-matched tank calibration")
    report = {"calibration_sha256": sha256(frozen_raw).hexdigest(),
              "holdout": run(*setup, frozen["anchors"], frozen=frozen["prediction"])}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "law-matched tank holdout")
    else:
        write_frozen(REPORT, report)
    print(report["holdout"]["gates"])


if __name__ == "__main__":
    main()
