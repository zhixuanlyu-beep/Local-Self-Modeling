"""Gate an active drive declaration on two pump-off outlet comparisons."""

import argparse
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import normalized
from .external_feedback_study import bounded_levels, load_plants, round_report
from .external_guarded_switch_margin_study import pinned
from .external_late_sham_switch_study import STATES
from .external_law_matched_tanks_study import CALIBRATION as LAW_CALIBRATION, PLAN as LAW_PLAN
from .external_law_matched_tanks_study import configured_tank, upper_response
from .external_mirrored_actuation_study import CALIBRATION as MIRROR_CALIBRATION, PLAN as MIRROR_PLAN
from .external_persistent_bias_certification_study import CALIBRATION as CENTER, SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN
from .external_single_read_reference_study import CALIBRATION as REFERENCE_CALIBRATION, PLAN as REFERENCE_PLAN
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-passive-valve-guard"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
FAMILIES = ("active", "above_low", "below_high")
OUTPUTS = (*FAMILIES, "guard", "guarded")


def outlet(model, index):
    return getattr(model, f"a{index}")*sqrt(2*model.g)/getattr(model, f"A{index}")


def passive_endpoint(model, index, height, law, split):
    initial = np.full(4, law["reference_height"])
    initial[index-1] = height
    duration, step = law["seconds"], law["rk4_step"]
    zero = np.zeros(2)

    def flow(levels):
        return np.asarray(model(bounded_levels(levels), zero))

    if split == "calibration":
        run = solve_ivp(lambda _, z: flow(z), (0, duration), initial,
                        t_eval=np.linspace(0, duration, round(duration/step)+1), method="DOP853",
                        rtol=1e-10, atol=1e-12)
        if not run.success:
            raise ValueError(run.message)
        final = bounded_levels(run.y)[index-1, -1]
    else:
        state = initial
        for _ in range(round(duration/step)):
            a = flow(state)
            b = flow(state+step*a/2)
            c = flow(state+step*b/2)
            d = flow(state+step*c)
            state = bounded_levels(state+step*(a+2*b+2*c+d)/6)
        final = state[index-1]
    exact = max(0., sqrt(height)-outlet(model, index)*duration/2)**2
    check_replay(bool(abs(final-exact) < 1e-9), True, "independent passive square-root law")
    return float(final)


def passive_rows(plant, plan, law, profile, offsets, split):
    model = configured_tank(plant, law)
    baseline = outlet(model, 3)
    reference = outlet(model, 4)
    model.a3 *= profile["passive_outlet_factor"]
    lo, hi = plan["outlet_factor_interval"]
    root_delta = law["seconds"]/2
    prepared = []
    endpoints = []
    for offset in offsets:
        height = law["reference_height"]+offset
        low_start = (sqrt(height)+(reference-hi*baseline)*root_delta)**2
        high_start = (sqrt(height)+(reference-lo*baseline)*root_delta)**2
        prepared.append([height, low_start, high_start])
        endpoints.append([passive_endpoint(model, tank, h, law, split)
                          for tank, h in zip((3, 4, 4), prepared[-1], strict=True)])
    suspect, low_ref, high_ref = np.array(endpoints).T
    datum = law["reference_height"]
    return {"initial": prepared, "endpoints": endpoints,
            "above_low": (np.stack((suspect, low_ref))-datum).round(13).tolist(),
            "below_high": (np.stack((high_ref, suspect))-datum).round(13).tolist()}


def active_rows(plant, law, scale, profile, offsets, weak_multiplier, split):
    nominal = plant(int_method="numpy")
    cases = {}
    for index, state in enumerate(STATES):
        model = configured_tank(plant, law, (index, weak_multiplier))
        model.a3 *= profile["active_outlet_factor"]
        cases[state] = [[upper_response(model, nominal, law, route, scale if route else 1., h, split) for h in offsets]
                        for route in range(2)]
    return cases


def evaluate(points, plan, law, reference, detector, private, mix, rng, *, costs=None, gap_error=0.):
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    costs = (law["seconds"],)*3 if costs is None else costs
    rounds = max(deadlines)//min(costs)
    bets = np.asarray(private["bet_sizes"])
    threshold = log(1/private["false_budget"])
    links = {"normal": ndtr, "logistic": expit}
    slew, limit = reference["reference_step"], reference["reference_limit"]
    bias = reference["constant_offset"]
    refs = np.zeros((3, n))
    capital = np.zeros((3, n, len(bets)))
    crossed = np.full((3, n), np.inf)
    clock = np.zeros(n, dtype=int)
    trace = []
    for step, randoms in enumerate(rng.random((rounds, n, 3))):
        group = step % 3
        slot = step % 2
        route = (randoms[:, 0] >= .5).astype(int)
        arm = points[group]
        index = (len(arm[0])*randoms[:, 1]).astype(int)
        old = refs[group].copy()
        values = arm[route, index]
        if gap_error and group:
            measured = route == group-1
            values = values + measured*gap_error*(1-2*((step//3) % 2))
        x = detector["gains"][slot]*(values+bias-old)
        p = mix/2+(1-mix)*links[detector["families"][slot]](x)
        y = (randoms[:, 2] < p).astype(int)
        signed = 2*y-1
        clock += costs[group]+y
        capital[group] += np.log1p(((1-2*route)*signed)[:, None]*bets)
        log_mean = np.logaddexp.reduce(capital[group], axis=-1)-log(len(bets))
        np.copyto(crossed[group], clock, where=np.isposinf(crossed[group]) & (log_mean >= threshold))
        refs[group] = np.clip(old+slew*signed, -limit, limit)
        if step < 21:
            trace.append([int(route[0]), int(index[0]), float(randoms[0, 2]), float(old[0]), int(y[0]), int(clock[0])])
    checkpoints = (*crossed, np.max(crossed[1:], axis=0), np.max(crossed, axis=0))
    return {"trials": n, "trace": trace,
            "crossing": {event: {str(t): int(np.count_nonzero(times <= t)) for t in deadlines}
                         for event, times in zip(OUTPUTS, checkpoints, strict=True)}}


def assess(plan, profiles, forecast):
    if any("failure" in case for case in profiles.values()) or any("failure" in case for case in forecast.values()):
        return {"accepted": False, "gates": {"native_domain": False}}
    n = plan["replicates_per_case"]
    t = str(plan["deadlines"][-1])
    limits = plan["acceptance"]

    def rate(profile, state, output="guarded"):
        return profiles[profile]["states"][state]["crossing"][output][t]/n

    valid = ("in_band", "stable")
    error = max(abs(v-forecast[p]["states"][s]["crossing"][method][h])/n for p, row in profiles.items()
                for s, values in row["states"].items() for method, series in values["crossing"].items()
                for h, v in series.items())
    gates = {
        "valid_guarded_power": min(rate(case, "restored") for case in valid) >= limits["minimum_valid_guarded_power"],
        "valid_guarded_false": max(rate(case, "failed") for case in valid) <= limits["maximum_valid_guarded_false"],
        "unguarded_stale_false": min(rate(case, "failed", "active") for case in ("persistent_drift", "flow_only_drift"))
                                 >= limits["minimum_unguarded_stale_false"],
        "persistent_guarded_publication": max(rate("persistent_drift", s) for s in STATES)
                                           <= limits["maximum_persistent_guarded_publication"],
        "flow_only_guarded_false": rate("flow_only_drift", "failed") >= limits["minimum_flow_only_guarded_false"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def run(plan, law, reference, detector, private, center, mix, gain, scale, plant, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    rng = np.random.default_rng(plan[f"{split}_seed"])
    profiles = {}
    offsets = plan[f"{split}_offsets"]
    for name, profile in plan["profiles"].items():
        try:
            passive = passive_rows(plant, plan, law, profile, offsets, split)
            active = active_rows(plant, law, scale, profile, offsets, gain, split)
        except ValueError as error:
            profiles[name] = {"failure": str(error)}
            continue
        pa = [passive[family] for family in FAMILIES[1:]]
        states = {
            s: evaluate(np.array([normalized(row, center) for row in (active[s], *pa)]),
                        plan, law, reference, detector, private, mix, rng) for s in STATES
        }
        margin = [min((2*i-1)*(x-y) for x, y in zip(*active[s], strict=True)) for i, s in enumerate(STATES)]
        profiles[name] = {"passive": passive, "native": active, "native_margin": margin, "states": states}
    model = configured_tank(plant, law)
    radius = max(abs(k-1) for k in plan["outlet_factor_interval"])
    deduction = radius*outlet(model, 3)*law["seconds"]*sqrt(plan["transport_height_upper"])
    result = {"coefficients": {"suspect_nominal": outlet(model, 3), "reference": outlet(model, 4)},
              "transport": {"deduction": deduction, "conditional_margin": plan["conditional_prior_native_margin"]-deduction},
              "profiles": profiles}
    if frozen is not None:
        result.update(assess(plan, profiles, frozen["profiles"]))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    registration = PLAN.read_bytes()
    plan, digest = read_json(registration), sha256(registration).hexdigest()
    source_reference = pinned(REFERENCE_CALIBRATION, plan["reference_calibration_sha256"])
    reference = pinned(REFERENCE_PLAN, source_reference["protocol_sha256"])
    source_law = pinned(LAW_CALIBRATION, reference["law_matched_calibration_sha256"])
    law = pinned(LAW_PLAN, source_law["protocol_sha256"])
    scale = source_law["anchors"]["initial"]["selected_scale"]
    if scale is None:
        raise ValueError("frozen anchor has no matching scale")
    preceding = pinned(MIRROR_CALIBRATION, reference["mirror_calibration_sha256"])
    mirror = pinned(MIRROR_PLAN, preceding["protocol_sha256"])
    source = pinned(SOURCE_PLAN, mirror["source_sha256"])
    private = pinned(PRIVATE_PLAN, mirror["private_order_sha256"])
    center = pinned(CENTER, mirror["center_calibration_sha256"])["plants"]["four_tank"]["sensor"]
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    plant = load_plants(contract, args.pc_gym_source)["four_tank"]
    setup = (plan, law, reference, mirror["detector"], private, center, source["receipt_randomization"],
             contract["four_tank"]["pump_gain_multiplier_weak"], scale, plant)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "prediction": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw = CALIBRATION.read_bytes()
    frozen = read_json(raw)
    check_replay(frozen["protocol_sha256"], digest, "passive valve guard freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "passive valve guard calibration")
    report = {"calibration_sha256": sha256(raw).hexdigest(), "holdout": run(*setup, frozen=frozen["prediction"])}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "passive valve guard holdout")
    else:
        write_frozen(REPORT, report)
    print(report["holdout"]["gates"])


if __name__ == "__main__":
    main()
