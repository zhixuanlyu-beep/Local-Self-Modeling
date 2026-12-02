"""Orient a target readout by changing whether sensor inputs share a body run."""

import argparse
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-covariance-routing-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
SIGNS = ("positive", "negative")
RULES = ("routed", "pooled")


def observation_model(probabilities, scenario, sign):
    p = scenario["prevalence"]
    witness = probabilities[0]
    target = probabilities[1] if sign == "positive" else probabilities[1, ::-1]
    w, y = witness.mean(axis=1), target.mean(axis=1)
    body_covariance = p*(1-p)*(w[1]-w[0])*(y[1]-y[0])
    change = scenario["route_change"]
    if change == "cancel_state_covariance":
        change = -body_covariance
    residual = scenario["shared_residual"] + np.array([0., change])
    same_run = np.array([False, True]) ^ scenario["swap_routes"]
    offset_covariance = np.mean(witness[:, None, :]*target[None, :, :], axis=-1)-w[:, None]*y
    shift = residual[:, None, None]-same_run[:, None, None]*offset_covariance
    a, b = witness[:, None, :, None], target[None, :, None, :]
    joint = a*b+shift[:, :, :, None, None]
    if np.any((joint < np.maximum(0., a+b-1)) | (joint > np.minimum(a, b))):
        raise ValueError("registered conditional two-bit probabilities are infeasible")
    marginals = (1-p)*np.array([w[0], y[0]])+p*np.array([w[1], y[1]])
    covariances = residual+same_run*body_covariance
    w, y = marginals
    both = w*y+covariances
    kernel = np.column_stack((1-w-y+both, y-both, w-both, both))
    return p, witness, target, same_run, joint, kernel


def simulate(plan, model, cost, rng):
    p, witness, target, same_run, joint, kernel = model
    n = plan["replicates_per_case"]
    base = 2*cost+1
    clock = np.zeros(n, dtype=int)
    routed_sum = np.zeros(n, dtype=int)
    pooled_sum = np.zeros(n, dtype=int)
    verdict = np.zeros((2, n), dtype=int)
    delivery = np.full((2, n), np.inf)
    offset_count = witness.shape[1]
    log_term = log(4*len(plan["looks"])/plan["alpha"])
    deadlines = plan["deadlines"]
    trace, look_trace = [], []
    completed = 0
    for look in plan["looks"]:
        if base*look > deadlines[-1]:
            break
        while completed < look:
            batch = min(look-completed, 256)
            draws = rng.random((n, batch, 6))
            route = (draws[:, :, 0] >= .5).astype(int)
            states = (draws[:, :, 1:3] < p).astype(int)
            offsets = (draws[:, :, 3:5]*offset_count).astype(int)
            w_state, w_offset = states[:, :, 0], offsets[:, :, 0]
            y_state = np.where(same_run[route], w_state, states[:, :, 1])
            y_offset = np.where(same_run[route], w_offset, offsets[:, :, 1])
            w, y = witness[w_state, w_offset], target[y_state, y_offset]
            both = joint[route, w_state, y_state, w_offset, y_offset]
            draw = draws[:, :, 5]
            w_bit = (draw < w).astype(int)
            y_bit = ((draw < both) | ((draw >= w) & (draw < w+y-both))).astype(int)
            routed = (2*route-1)*(2*w_bit-1)*(2*y_bit-1)
            pooled = (w_bit[:, ::2]-w_bit[:, 1::2])*(y_bit[:, ::2]-y_bit[:, 1::2])
            cost_by_block = base+w_bit+y_bit
            if completed == 0:
                for j in range(12):
                    trace.append({"draws": draws[0, j].tolist(), "route": int(route[0, j]),
                                  "candidate_states": states[0, j].tolist(), "offsets": offsets[0, j].tolist(),
                                  "target_candidate": int(not same_run[route[0, j]]),
                                  "bits": [int(w_bit[0, j]), int(y_bit[0, j])],
                                  "clock": int(cost_by_block[0, :j+1].sum())})
            routed_sum += routed.sum(axis=1)
            pooled_sum += pooled.sum(axis=1)
            clock += cost_by_block.sum(axis=1)
            completed += batch
        radius = sqrt(log_term/(2*look))
        thresholds = np.array([radius+plan["assumed_covariance_change"], sqrt(2)*radius])[:, None]
        estimate = np.stack((routed_sum/(2*look), pooled_sum/look))
        direction = (estimate > thresholds).astype(int)-(estimate < -thresholds).astype(int)
        fresh = (verdict == 0) & (direction != 0)
        np.copyto(verdict, direction, where=fresh)
        np.copyto(delivery, clock, where=fresh)
        look_trace.append({"blocks": look, "score_numerators": [int(routed_sum[0]), int(pooled_sum[0])],
                           "clock": int(clock[0]), "signs": direction[:, 0].tolist()})
    calls = {rule: {tag: [int(np.sum((verdict[i] == sign) & (delivery[i] <= t))) for t in deadlines]
                    for sign, tag in zip((1, -1), SIGNS, strict=True)} for i, rule in enumerate(RULES)}
    return {"observable_kernel": kernel.tolist(), "calls": calls, "trace": trace, "look_trace": look_trace}


def assess(plan, probabilities, scenarios, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    reverse = dict(zip(SIGNS, reversed(SIGNS), strict=True))
    good = ("common_dependence", "opposite_dependence")

    def rate(case, sign, rule, call):
        return scenarios[case][sign]["calls"][rule][call][-1]/n

    gap = probabilities[:, 1].mean(axis=1)-probabilities[:, 0].mean(axis=1)
    alias = scenarios["exact_alias"]
    error = max(abs(a-b)/n for case, rows in scenarios.items() for sign, row in rows.items()
                for rule, outcomes in row["calls"].items() for tag, values in outcomes.items()
                for a, b in zip(values, frozen["scenarios"][case][sign]["calls"][rule][tag], strict=True))
    gates = {
        "gap_and_variance": bool(np.all(gap >= plan["minimum_physical_gaps"]))
                            and all(plan["scenarios"][case]["prevalence"]
                                    *(1-plan["scenarios"][case]["prevalence"]) >= plan["minimum_hidden_variance"]
                                    for case in good),
        "routed_orientation": min(rate(case, s, "routed", s) for case in good for s in SIGNS)
                              >= limits["minimum_routed_correct"]
                              and max(rate(case, s, "routed", reverse[s]) for case in good for s in SIGNS)
                              <= limits["maximum_routed_wrong"],
        "pooled_wrong": min(rate(good[0], "positive", "pooled", "negative"),
                            rate(good[1], "negative", "pooled", "positive"))
                        >= limits["minimum_pooled_wrong_at_adverse_sign"],
        "alias_equal_kernel": bool(np.allclose(alias["positive"]["observable_kernel"],
                                              alias["negative"]["observable_kernel"], atol=1e-14, rtol=0)),
        "alias_abstains": max(sum(rate("exact_alias", s, rule, k) for k in SIGNS)
                              for rule in RULES for s in SIGNS) <= limits["maximum_alias_any"],
        "swapped_route_wrong": min(rate("swapped_route", s, "routed", reverse[s]) for s in SIGNS)
                               >= limits["minimum_swapped_wrong"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, parameters, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    native_plan = {**inherited, f"{split}_offsets": plan[f"{split}_offsets"]}
    result = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            values, bounds, sigma, cost = native_brackets(native_plan, *parameters, split, name)
            native = np.asarray(values)[[0, 2]]
            mix = np.asarray(plan["receipt_randomization"])[:, None, None]
            probabilities = mix/2+(1-mix)*expit(plan["monitor_gain"]*(native-np.mean(bounds))/sigma)
            probabilities += .5-probabilities.mean(axis=(1, 2), keepdims=True)
            rng = np.random.default_rng(plan[f"{split}_seed"]+i)
            scenarios = {
                case: {sign: simulate(plan, observation_model(probabilities, spec, sign), cost, rng)
                       for sign in SIGNS} for case, spec in plan["scenarios"].items()
            }
        except ValueError as error:
            result[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        row = {"native": native.tolist(), "references": bounds, "native_sigma": sigma, "native_cost": cost,
               "physical_probabilities": probabilities.tolist(), "scenarios": scenarios}
        if frozen is not None:
            row.update(assess(plan, probabilities, scenarios, frozen["plants"][name]))
        result[name] = row
    return round_report(result)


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
    check_replay(frozen["protocol_sha256"], digest, "routed covariance freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "routed covariance calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "routed covariance holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
