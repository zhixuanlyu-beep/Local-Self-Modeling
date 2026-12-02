"""Learn receipt orientation from controlled mixtures without individual labels."""

import argparse
from hashlib import sha256
from math import log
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

STEM = "external-unlabeled-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
ORIENTATIONS = ("positive", "negative")


def observation_model(plan, physical_probabilities, spec, sign):
    by_state = physical_probabilities if sign == "positive" else physical_probabilities[::-1]
    rates = np.asarray(plan["mixture_rates"])
    if spec["reverse_preparation"]:
        rates = rates[::-1]
    mean = (1-rates[:, None])*by_state[0]+rates[:, None]*by_state[1]
    mid = by_state.mean(axis=0)
    bias = np.clip(mid-mean, -spec["bias"], spec["bias"])
    return rates, by_state, mean, bias


def simulate(plan, private, model, cost, rng):
    rates, probabilities, mean, bias = model
    n = plan["replicates_per_case"]
    limit = plan["deadlines"][-1]//cost
    bets = np.asarray(private["bet_sizes"])
    capital = np.zeros((2, n, len(bets)))
    threshold = log(1/private["false_budget"])
    crossing = np.full(n, np.inf)
    verdict = np.full(n, -1, dtype=int)
    clock = np.zeros(n, dtype=int)
    score_total = 0
    trace = []
    for j in range(limit):
        draws = rng.random((n, 5))
        arm = (draws[:, 0] >= .5).astype(int)
        offset = (draws[:, 1]*probabilities.shape[-1]).astype(int)
        mode = (draws[:, 2] < rates[arm]).astype(int)
        raw = draws[:, 3] < probabilities[mode, offset]
        b, q = bias[arm, offset], mean[arm, offset]
        add = draws[:, 4] < np.maximum(0., b)/(1-q)
        remove = draws[:, 4] < np.maximum(0., -b)/q
        bit = ((raw | add) & ~remove).astype(int)
        score = (2*arm-1)*(2*bit-1)
        score_total += int(score.sum())
        clock += cost+bit
        capital += np.log1p(np.stack((score, -score))[..., None]*bets)
        evidence = np.logaddexp.reduce(capital, axis=-1)-log(len(bets))
        hit = (verdict < 0) & (evidence.max(axis=0) >= threshold)
        np.copyto(crossing, clock, where=hit)
        np.copyto(verdict, evidence.argmax(axis=0), where=hit)
        if j < 24:
            trace.append({"arm": int(arm[0]), "offset": int(offset[0]), "mode": int(mode[0]),
                          "draws": draws[0, 2:].tolist(), "raw": int(raw[0]), "bit": int(bit[0]),
                          "clock": int(clock[0])})
    return {
        "calls": {tag: [int(np.sum((verdict == i) & (crossing <= t))) for t in plan["deadlines"]]
                  for i, tag in enumerate(ORIENTATIONS)},
        "marginals": (mean+bias).tolist(), "mean_score": score_total/(limit*n), "trace": trace,
    }


def assess(plan, q, scenarios, frozen):
    n, settings = plan["replicates_per_case"], plan["acceptance"]
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}

    def counts(case, sign):
        calls = scenarios[case][sign]["calls"]
        return calls[sign][-1]/n, calls[ORIENTATIONS[1-ORIENTATIONS.index(sign)]][-1]/n

    error = max(abs(a-b)/n for case, profiles in scenarios.items() for sign, row in profiles.items()
                for k in ORIENTATIONS
                for a, b in zip(row["calls"][k], frozen["scenarios"][case][sign]["calls"][k], strict=True))
    alias = scenarios["alias"]
    effects = [counts(tag, sign) for tag in ("stable", "bounded") for sign in ORIENTATIONS]
    gates = {
        "native_gap": bool(np.min(q[1]-q[0]) >= plan["native_gap_floor"]),
        "bounded_orientation": min(a for a, _ in effects) >= settings["minimum_correct"]
                               and max(b for _, b in effects) <= settings["maximum_wrong"],
        "alias_equal": bool(np.allclose(alias["positive"]["marginals"], alias["negative"]["marginals"],
                                       rtol=0, atol=1e-14)),
        "alias_rare_claims": max(sum(counts("alias", sign)) for sign in ORIENTATIONS)
                             <= settings["maximum_alias_any"],
        "reversed_anchor": min(counts("reversed_preparation", sign)[1] for sign in ORIENTATIONS)
                            >= settings["minimum_reversed_wrong"],
        "forecast": error <= settings["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, parameters, *, frozen=None):
    _, _, _, _, private, _, _, _, _, _ = parameters[-1]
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
        mix = plan["receipt_randomization"]
        q = mix/2+(1-mix)*expit(plan["monitor_gain"]*(native-np.mean(bounds))/sigma)
        rng = np.random.default_rng(plan[f"{split}_seed"]+i)
        scenarios = {
            case: {sign: simulate(plan, private, observation_model(plan, q, spec, sign), cost, rng)
                   for sign in ORIENTATIONS}
            for case, spec in plan["scenarios"].items()
        }
        row = {"native": native.tolist(), "references": bounds, "native_sigma": sigma,
               "physical_probabilities": q.tolist(), "cost": cost, "scenarios": scenarios}
        if frozen is not None:
            row.update(assess(plan, q, scenarios, frozen["plants"][name]))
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
    check_replay(frozen["protocol_sha256"], digest, "unlabeled orientation freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "orientation calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "orientation holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
