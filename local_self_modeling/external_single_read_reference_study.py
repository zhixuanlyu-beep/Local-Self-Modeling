"""Use each private route receipt to track a threshold and test the native state."""

import argparse
from hashlib import sha256
from math import erfc, exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import normalized
from .external_feedback_study import load_plants, round_report
from .external_guarded_switch_margin_study import pinned
from .external_late_sham_switch_study import STATES
from .external_law_matched_tanks_study import CALIBRATION as LAW_CALIBRATION, PLAN as LAW_PLAN, comparison_rows
from .external_mirrored_actuation_study import CALIBRATION as MIRROR_CALIBRATION, PLAN as MIRROR_PLAN, native_receipts
from .external_persistent_bias_certification_study import CALIBRATION as CENTER, SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-single-read-reference"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
METHODS = ("fixed", "feedback")
SCENARIOS = ("constant", "slow_ramp", "fast_flip", "postdraw_leak")


def shared_offset(case, step, plan):
    if case == "slow_ramp":
        half = plan["ramp_half_period"]
        phase = step % (2*half)
        return plan["ramp_peak"]*(1-2*min(phase, 2*half-phase)/half)
    if case == "fast_flip":
        return plan["fast_flip_offset"]*(1-2*(step % 2))
    return plan["constant_offset"]


def scalar_trace(points, case, plan, detector, mix, cost, uniforms):
    ref = [0., 0.]
    clock = [0, 0]
    limit = plan["reference_limit"]
    for step, (u, v, noise) in enumerate(uniforms):
        route = int(u >= .5)
        index = int(v*len(points[route]))
        sign = 1-2*route
        bias = shared_offset(case, step, plan)
        effect = plan["postdraw_offset"]*sign if case == "postdraw_leak" else 0.
        slot = step % 2
        outcome = []
        for method in range(2):
            x = detector["gains"][slot]*(points[route, index]+bias+effect-ref[method])
            prob = erfc(-x/sqrt(2))/2 if detector["families"][slot] == "normal" else 1/(1+exp(-x))
            y = int(noise < mix/2+(1-mix)*prob)
            clock[method] += cost+y
            outcome.append([ref[method], y, clock[method]])
            if method == 1:
                ref[method] = min(limit, max(-limit, ref[method]+plan["reference_step"]*(2*y-1)))
        yield {"route": route, "offset_index": index, "uniform": float(noise), "methods": outcome}


def simulate(points, case, plan, mirror, private, mix, cost, rng):
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    rounds = max(deadlines)//cost
    burn = plan["occupancy_burn_in"]
    bets = np.asarray(private["bet_sizes"])
    evidence_threshold = log(1/private["false_budget"])
    good_radius, slew, cap = (plan[key] for key in ("useful_radius", "reference_step", "reference_limit"))
    detector = mirror["detector"]
    cdfs = {"normal": ndtr, "logistic": expit}
    links = [cdfs[family] for family in detector["families"]]
    uniforms = rng.random((rounds, n, 3))
    audit = list(scalar_trace(points, case, plan, detector, mix, cost, uniforms[:24, 0]))

    clock = np.zeros((2, n), dtype=int)
    references = np.zeros((2, n))
    capital = np.zeros((2, n, len(bets)))
    crossing = np.full((2, n), np.inf)
    useful = np.zeros(2, dtype=int)
    midpoints = (points[0]+points[1])/2
    for step, draw in enumerate(uniforms):
        route = (draw[:, 0] >= .5).astype(int)
        index = (len(midpoints)*draw[:, 1]).astype(int)
        sign = 1-2*route
        bias = shared_offset(case, step, plan)
        leak = plan["postdraw_offset"]*sign if case == "postdraw_leak" else 0.
        slot = step % 2
        x = detector["gains"][slot]*(points[route, index]+bias+leak-references)
        p = mix/2+(1-mix)*links[slot](x)
        readout = (draw[:, 2] < p).astype(int)
        clock += cost+readout
        if step < len(audit):
            row = audit[step]
            check_replay((route[0], index[0]), (row["route"], row["offset_index"]), "reference private route draw")
            for i, (reference, y, elapsed) in enumerate(row["methods"]):
                check_replay((readout[i, 0], clock[i, 0]), (y, elapsed), "single-read scalar chronology")
                check_replay(bool(abs(references[i, 0]-reference) < 1e-12), True, "preassignment reference")

        if step >= burn:
            useful += (abs(references-bias-midpoints[index]) <= good_radius).sum(axis=1)
        signed = 2*readout-1
        capital += np.log1p((sign*signed)[..., None]*bets)
        log_mean = np.logaddexp.reduce(capital, axis=-1)-log(len(bets))
        np.copyto(crossing, clock, where=np.isposinf(crossing) & (log_mean >= evidence_threshold))
        references[1] = np.clip(references[1]+slew*signed[1], -cap, cap)

    return {
        "trials": n,
        "rounds": rounds,
        "trace": audit,
        "occupancy": {method: int(value)/((rounds-burn)*n) for method, value in zip(METHODS, useful, strict=True)},
        "crossing": {method: {str(t): int(np.count_nonzero(times <= t)) for t in deadlines}
                     for method, times in zip(METHODS, crossing, strict=True)},
    }


def assess(native_margin, profiles, plan, forecast):
    n = plan["replicates_per_case"]
    _, middle, last = (str(t) for t in plan["deadlines"])
    limits = plan["acceptance"]
    protected = ("constant", "slow_ramp", "fast_flip")
    informative = ("constant", "slow_ramp")
    error = max(abs(v-forecast[name][s]["crossing"][method][t])/n
                for name, rows in profiles.items() for s, row in rows.items()
                for method, series in row["crossing"].items() for t, v in series.items())

    def rate(case, state, t, method="feedback"):
        return profiles[case][state]["crossing"][method][t]/n

    gates = {
        "native_order": min(native_margin["stable"]) > 0,
        "protected_power": min(rate(p, "restored", middle) for p in informative) >= limits["minimum_protected_power_at_1536"],
        "power_gain": rate("constant", "restored", middle)-rate("constant", "restored", middle, "fixed")
                      >= limits["minimum_constant_power_gain_at_1536"],
        "protected_occupancy": min(profiles[p][s]["occupancy"]["feedback"] for p in informative for s in STATES)
                               >= limits["minimum_protected_occupancy_after_burn_in"],
        "protected_false": max(rate(p, "failed", last) for p in protected) <= limits["maximum_protected_false"],
        "fast_flip": rate("fast_flip", "restored", last) <= limits["maximum_fast_flip_power_at_3072"],
        "postdraw_leak": rate("postdraw_leak", "failed", middle) >= limits["minimum_postdraw_false_at_1536"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    if "stale_valve" in profiles:
        gates["stale_native_order"] = native_margin["stale"][0] < 0
        gates["stale_valve"] = rate("stale_valve", "failed", middle) >= limits["minimum_stale_valve_false_at_1536"]
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def native_points(name, plant, plan, law, scale, settings, clock, split):
    if name == "cartpole":
        physical = native_receipts(name, plant, settings, clock, plan[f"cart_{split}_offsets"], split)
        return {"stable": physical}
    nominal = plant(int_method="numpy")
    args = (scale, plan[f"tank_{split}_height_offsets"], settings["pump_gain_multiplier_weak"], split)
    phases = {}
    for regime, case in (("stable", "learned"), ("stale", "stale_valve")):
        physical, _ = comparison_rows(law, plant, nominal, case, *args)
        phases[regime] = [physical[state] for state in STATES]
    return phases


def run(plan, law, mirror, scale, source, center, private, contract, plants, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        clock = source["plants"][name]
        try:
            physical = native_points(name, plant, plan, law, scale, contract[name], clock, split)
        except ValueError as error:
            result[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        sensor = center["plants"][name]["sensor"]
        points = {k: [np.asarray(normalized(row, sensor)) for row in rows] for k, rows in physical.items()}
        margins = {k: [float(np.min((2*i-1)*(row[0]-row[1]))) for i, row in enumerate(rows)] for k, rows in points.items()}
        rng = np.random.default_rng(plan[f"{split}_seed"]+index)
        scenarios = (*SCENARIOS, "stale_valve") if "stale" in points else SCENARIOS
        profiles = {
            case: {s: simulate(row, case, plan, mirror, private, source["receipt_randomization"], clock["cap"], rng)
                   for s, row in zip(STATES, points["stale" if case == "stale_valve" else "stable"], strict=True)}
            for case in scenarios
        }
        result[name] = {"native": physical, "margins": margins, "profiles": profiles}
        if frozen is not None:
            if "failure" in frozen["plants"][name]:
                result[name].update(accepted=False, gates={"calibration_domain": False})
            else:
                result[name].update(assess(margins, profiles, plan, frozen["plants"][name]["profiles"]))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    data = PLAN.read_bytes()
    plan, digest = read_json(data), sha256(data).hexdigest()
    matched = pinned(LAW_CALIBRATION, plan["law_matched_calibration_sha256"])
    law = pinned(LAW_PLAN, matched["protocol_sha256"])
    scale = matched["anchors"]["initial"]["selected_scale"]
    if scale is None:
        raise ValueError("the committed tank anchor has no matching command")
    old = pinned(MIRROR_CALIBRATION, plan["mirror_calibration_sha256"])
    mirror = pinned(MIRROR_PLAN, old["protocol_sha256"])
    source = pinned(SOURCE_PLAN, mirror["source_sha256"])
    center = pinned(CENTER, mirror["center_calibration_sha256"])
    private = pinned(PRIVATE_PLAN, mirror["private_order_sha256"])
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    setup = (plan, law, mirror, scale, source, center, private, contract, load_plants(contract, args.pc_gym_source))
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    calibration = CALIBRATION.read_bytes()
    frozen = read_json(calibration)
    check_replay(frozen["protocol_sha256"], digest, "single-read reference freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "single-read reference calibration")
    report = {"calibration_sha256": sha256(calibration).hexdigest(), "plants": run(*setup, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "single-read reference holdout")
    else:
        write_frozen(REPORT, report)
    print({name: p["gates"] for name, p in report["plants"].items()})


if __name__ == "__main__":
    main()
