"""Learn target orientation using an oriented witness and unknown state mixtures."""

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

STEM = "external-unknown-mixture-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
ORIENTATIONS = ("positive", "negative")
RULES = ("joint", "separate")
OUTCOMES = (*ORIENTATIONS, "inconsistent")


def direction_certificate(scores, radius, bounds, gaps):
    """Return the two rules' signs and whether the joint model is infeasible."""
    low, high = scores-radius-bounds, scores+radius+bounds

    def feasible(sign):
        directions = np.array([[1, sign], [-1, -sign]])
        signed_low = np.where(directions > 0, low[:, None, :], -high[:, None, :])
        signed_high = np.where(directions > 0, high[:, None, :], -low[:, None, :])
        lower = np.maximum(0., np.max(signed_low/gaps[:, 1], axis=2))
        upper = np.minimum(1., np.min(signed_high/gaps[:, 0], axis=2))
        return np.any(lower <= upper, axis=1)

    positive, negative = feasible(1), feasible(-1)
    joint = positive.astype(int)-negative.astype(int)
    separate = ((low > 0).astype(int)-(high < 0).astype(int)).prod(axis=1)
    return joint, separate, ~(positive | negative)


def observations(plan, probabilities, scenario, sign):
    by_state = probabilities.copy()
    if scenario["reverse_witness"]:
        by_state[0] = by_state[0, ::-1]
    if sign == "negative":
        by_state[1] = by_state[1, ::-1]
    rates = np.asarray(scenario["rates"])
    means = (1-rates[:, None, None])*by_state[:, 0]+rates[:, None, None]*by_state[:, 1]
    bias = np.clip(by_state.mean(axis=1)-means,
                   -np.asarray(plan["marginal_bias_bounds"])[None, :, None],
                   np.asarray(plan["marginal_bias_bounds"])[None, :, None])
    return rates, by_state, means, bias


def simulate(plan, model, cost, rng):
    rates, probabilities, means, bias = model
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    stops = {look for look in plan["looks"] if 2*cost*look <= deadlines[-1]}
    bounds = 2*np.asarray(plan["marginal_bias_bounds"])
    gaps = np.asarray(plan["gap_limits"])
    log_term = log(4*len(plan["looks"])/plan["alpha"])
    clock = np.zeros(n, dtype=int)
    total = np.zeros((n, 2), dtype=int)
    first = np.zeros((2, n), dtype=int)
    delivered = np.full((2, n), np.inf)
    inconsistent = np.full(n, np.inf)
    trace, look_trace = [], []
    channel = np.arange(2)
    for step in range(1, max(stops, default=0)+1):
        arm = (rng.random(n) >= .5).astype(int)
        draws = rng.random((n, 2, 4))
        offset = (draws[:, :, 0]*probabilities.shape[-1]).astype(int)
        mode = (draws[:, :, 1] < rates[arm, None]).astype(int)
        raw = draws[:, :, 2] < probabilities[channel, mode, offset]
        b, q = bias[arm[:, None], channel, offset], means[arm[:, None], channel, offset]
        add = draws[:, :, 3] < np.maximum(0., b)/(1-q)
        remove = draws[:, :, 3] < np.maximum(0., -b)/q
        bits = ((raw | add) & ~remove).astype(int)
        total += (2*arm[:, None]-1)*(2*bits-1)
        clock += 2*cost+bits.sum(axis=1)
        if step <= 16:
            trace.append({"arm": int(arm[0]), "draws": draws[0].tolist(), "offsets": offset[0].tolist(),
                          "states": mode[0].tolist(), "raw": raw[0].astype(int).tolist(),
                          "bits": bits[0].tolist(), "clock": int(clock[0])})
        if step in stops:
            joint, separate, refuted = direction_certificate(total/step, sqrt(2*log_term/step), bounds, gaps)
            verdict = np.stack((joint, separate))
            fresh = (first == 0) & (verdict != 0)
            np.copyto(first, verdict, where=fresh)
            np.copyto(delivered, clock, where=fresh)
            np.copyto(inconsistent, clock, where=refuted & np.isinf(inconsistent))
            look_trace.append({"look": step, "clock": int(clock[0]), "scores": total[0].tolist(),
                               "joint": int(joint[0]), "separate": int(separate[0]),
                               "inconsistent": bool(refuted[0])})
    calls = {}
    for i, rule in enumerate(RULES):
        calls[rule] = {tag: [int(np.sum((first[i] == sign) & (delivered[i] <= t))) for t in deadlines]
                       for sign, tag in zip((1, -1), ORIENTATIONS, strict=True)}
    calls["joint"]["inconsistent"] = [int(np.sum(inconsistent <= t)) for t in deadlines]
    return {"calls": calls, "receipt_probabilities": (means+bias).tolist(),
            "trace": trace, "look_trace": look_trace}


def assess(plan, probabilities, scenarios, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, settings = plan["replicates_per_case"], plan["acceptance"]

    def count(case, sign, rule, outcome):
        return scenarios[case][sign]["calls"][rule][outcome][-1]/n

    def any_call(case, sign, rule):
        return sum(count(case, sign, rule, tag) for tag in ORIENTATIONS)

    reverse = dict(zip(ORIENTATIONS, reversed(ORIENTATIONS), strict=True))
    good = ("shared", "reversed")
    gaps = probabilities[:, 1]-probabilities[:, 0]
    limits = np.asarray(plan["gap_limits"])
    error = max(abs(a-b)/n for case, rows in scenarios.items() for sign, row in rows.items()
                for rule, outcomes in row["calls"].items() for tag, values in outcomes.items()
                for a, b in zip(values, frozen["scenarios"][case][sign]["calls"][rule][tag], strict=True))
    alias = scenarios["alias"]
    gates = {
        "gap_ranges": bool(np.all((limits[:, :1] <= gaps) & (gaps <= limits[:, 1:]))),
        "shared_and_reversed": min(count(case, sign, "joint", sign) for case in good for sign in ORIENTATIONS)
                               >= settings["minimum_joint_correct"]
                               and max(count(case, sign, "joint", reverse[sign]) for case in good
                                       for sign in ORIENTATIONS) <= settings["maximum_joint_wrong"],
        "separate_abstains": max(any_call(case, sign, "separate") for case in good
                                 for sign in ORIENTATIONS) <= settings["maximum_separate_any"],
        "alias_equal": bool(np.allclose(alias["positive"]["receipt_probabilities"],
                                       alias["negative"]["receipt_probabilities"], rtol=0, atol=1e-14)),
        "alias_abstains": max(any_call("alias", sign, rule) for sign in ORIENTATIONS
                              for rule in RULES) <= settings["maximum_alias_any"],
        "invalid_witness": min(count("invalid_witness", sign, "joint", reverse[sign])
                               for sign in ORIENTATIONS) >= settings["minimum_invalid_wrong"],
        "forecast": error <= settings["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, parameters, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    native_plan = {**inherited, f"{split}_offsets": plan[f"{split}_offsets"]}
    result = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            values, bounds, sigma, cost = native_brackets(native_plan, *parameters, split, name)
        except ValueError as error:
            result[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        native = np.asarray(values)[[0, 2]]
        mix = np.asarray(plan["receipt_randomization"])[:, None, None]
        probabilities = mix/2+(1-mix)*expit(plan["monitor_gain"]*(native-np.mean(bounds))/sigma)
        rng = np.random.default_rng(plan[f"{split}_seed"]+i)
        scenarios = {
            case: {sign: simulate(plan, observations(plan, probabilities, spec, sign), cost, rng)
                   for sign in ORIENTATIONS}
            for case, spec in plan["scenarios"].items()
        }
        row = {"native": native.tolist(), "references": bounds, "native_sigma": sigma,
               "physical_probabilities": probabilities.tolist(), "native_cost": cost, "scenarios": scenarios}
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
    check_replay(frozen["protocol_sha256"], digest, "unknown mixture freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "unknown mixture calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "unknown mixture holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
