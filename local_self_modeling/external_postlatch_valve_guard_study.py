"""Compare a physical perturbation that preserves a valve latch with one that resets it."""

import argparse
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_bias_amplitude_range_study import normalized
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_late_sham_switch_study import STATES
from .external_law_matched_tanks_study import configured_tank, upper_response
from .external_passive_valve_guard_study import evaluate
from .external_powered_valve_guard_study import CALIBRATION as POWERED_CALIBRATION, PLAN as POWERED_PLAN
from .external_powered_valve_guard_study import contraction_certificate, physical_inputs
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-postlatch-valve-guard"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def outlet_factor(profile, entry, trigger):
    if profile["initial_trigger"] and not trigger[0] <= entry <= trigger[1]:
        return 1.
    return float(profile["factor"])


def native_rows(plant, law, powered, scale, weak, profile, offsets, split):
    nominal = plant(int_method="numpy")
    base = law["reference_height"]
    heights = powered["guard_initial_heights"]
    trigger = powered["preparation_trigger_interval"]
    prepared = [base+offset for offset in offsets]
    task_factors = [outlet_factor(profile, z, trigger) for z in prepared]
    diagnostic_factors = [
        [outlet_factor(profile, h if profile["relatch"] else z, trigger) for h in heights]
        for z in prepared
    ]
    states = {}
    for i, state in enumerate(STATES):
        def response(route, height, factor):
            model = configured_tank(plant, law, (i, weak))
            model.a3 *= factor
            return upper_response(model, nominal, law, route, scale if route else 1., height-base, split)

        active = [
            [response(route, z, factor) for z, factor in zip(prepared, task_factors, strict=True)]
            for route in range(2)
        ]
        settings = sorted({tuple(row) for row in diagnostic_factors})
        endpoints = {
            pair: [base+response(1, h, factor) for h, factor in zip(heights, pair, strict=True)]
            for pair in settings
        }
        states[state] = {"active": active, "powered_endpoints": [endpoints[tuple(f)] for f in diagnostic_factors]}
    return {"prepared_heights": prepared, "task_factors": task_factors,
            "probe_heights": heights, "diagnostic_factors": diagnostic_factors, "states": states}


def assess(plan, profiles, prediction):
    if any("failure" in case for case in profiles.values()) or any("failure" in case for case in prediction.values()):
        return {"accepted": False, "gates": {"native_domain": False}}
    n = plan["replicates_per_case"]
    primary = str(plan["deadlines"][-1])
    limits = plan["acceptance"]

    def rate(case, state, output="guarded"):
        return profiles[case]["states"][state]["crossing"][output][primary]/n

    error = max(abs(v-prediction[p]["states"][s]["crossing"][method][h])/n for p, row in profiles.items()
                for s, counts in row["states"].items() for method, series in counts["crossing"].items()
                for h, v in series.items())
    valid = ("stable", "in_band")
    gates = {
        "valid_guarded_power": min(rate(case, "restored") for case in valid) >= limits["minimum_valid_guarded_power"],
        "valid_guarded_false": max(rate(case, "failed") for case in valid) <= limits["maximum_valid_guarded_false"],
        "unguarded_latched_false": min(rate(case, "failed", "active") for case in ("retained_latch", "relatch"))
                                   >= limits["minimum_unguarded_latched_false"],
        "retained_latch_guarded_publication": max(rate("retained_latch", s) for s in STATES)
                                             <= limits["maximum_retained_latch_guarded_publication"],
        "relatch_guarded_false": rate("relatch", "failed") >= limits["minimum_relatch_guarded_false"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def run(plan, powered, law, passive, reference, detector, private, center, mix, weak, scale, plant, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    rng = np.random.default_rng(plan[f"{split}_seed"])
    certificate = contraction_certificate(plant, powered, law, passive, scale, weak)
    low, high = certificate["gap_references"]
    datum = (low+high)/2
    sigma = powered["gap_sensor_sigma"]
    gap_error = powered["gap_measurement_error"]/sigma
    T = law["seconds"]
    powered_probe_cost = 2*(T+plan["pulse_ticks_per_run"])
    costs = (T, powered_probe_cost, powered_probe_cost)
    profiles = {}
    for name, profile in plan["profiles"].items():
        try:
            rows = native_rows(plant, law, powered, scale, weak, profile, plan[f"{split}_offsets"], split)
        except ValueError as error:
            profiles[name] = {"failure": str(error)}
            continue
        for i, row in enumerate(rows["states"].values()):
            gaps = [y-x for x, y in row["powered_endpoints"]]
            measured = [(g-datum)/sigma for g in gaps]
            points = [normalized(row["active"], center), [measured, [(low-datum)/sigma]*len(measured)],
                      [[(high-datum)/sigma]*len(measured), measured]]
            row["gaps"] = gaps
            row["r"] = [log(certificate["initial_gap"]/g) for g in gaps]
            row["active_margin"] = min((2*i-1)*(a-b) for a, b in zip(*row["active"], strict=True))
            row.update(evaluate(np.asarray(points), plan, law, reference, detector, private, mix, rng,
                                costs=costs, gap_error=gap_error))
        profiles[name] = rows
    result = {"certificate": certificate, "costs": costs, "profiles": profiles}
    if frozen is not None:
        result.update(assess(plan, profiles, frozen["profiles"]))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    previous = pinned(POWERED_CALIBRATION, plan["powered_calibration_sha256"])
    powered = pinned(POWERED_PLAN, previous["protocol_sha256"])
    setup = (plan, powered, *physical_inputs(powered["passive_calibration_sha256"], args.pc_gym_source))
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "prediction": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    data = CALIBRATION.read_bytes()
    frozen = read_json(data)
    check_replay(frozen["protocol_sha256"], digest, "post-latch freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "post-latch calibration replay")
    report = {"calibration_sha256": sha256(data).hexdigest(), "holdout": run(*setup, frozen=frozen["prediction"])}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "post-latch holdout replay")
    else:
        write_frozen(REPORT, report)
    print(report["holdout"]["gates"])


if __name__ == "__main__":
    main()
