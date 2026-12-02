"""Choose a guard direction after storing a single native response."""

import argparse
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-postcapture-bound"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def tables(plan, inherited, native, bounds, sigma, detector, mix):
    lower, upper = bounds
    values = np.asarray(native)
    margins = np.stack(((values-lower)/sigma, (upper-values)/sigma))
    m = plan["inward_margin_sigma"]
    inputs = np.minimum(margins-m, plan["positive_saturation_sigma"])
    targets, pilot, anchor = [], [], []
    links = {"normal": ndtr, "logistic": expit}
    for family, gain, bias in zip(detector["families"], detector["gains"],
                                  inherited["common_bias"], strict=True):
        link = links[family]
        targets.append(mix/2+(1-mix)*link(gain*(inputs+bias)))
        pilot.append(mix/2+(1-mix)*link(gain*(-m+bias)))
        anchor.append(mix/2+(1-mix)*link(gain*bias))
    return np.asarray(targets), np.asarray(pilot), np.asarray(anchor)


def capture_targets(target, context):
    if context == "valid":
        return target[:, :, 1:2]
    if context == "visible":
        return np.stack((target[:, 0, 2:3], target[:, 1, 0:1]), axis=1)
    return target[:, :, (0, 2)]


def predict_moments(target, pilot, anchor, spec):
    active = capture_targets(target, spec["context"])
    a = anchor[:, None, None, None]
    if spec["noise"] == "shared":
        witness = np.maximum(0, a-active)
    else:
        witness = a*(1-active)
    mean_live = np.mean(witness, axis=tuple(range(1, active.ndim)))
    score = (anchor-pilot-2*mean_live)/3
    return {"pilot_contrast": float(np.mean(anchor-pilot)), "live_inversion": float(np.mean(mean_live)),
            "mean_score": float(np.mean(score)), "phase_scores": score.tolist()}


def simulate(plan, private, spec, probabilities, cost, rng):
    target, pilot, anchor = probabilities
    deadlines = plan["deadlines"]
    trials = plan["replicates_per_case"]
    rounds = deadlines[-1]//(2*cost)
    bets = np.asarray(private["bet_sizes"])
    boundary = log(1/private["false_budget"])
    capital = np.zeros((trials, len(bets)))
    crossing = np.full(trials, np.inf)
    clock = np.zeros(trials, dtype=int)
    totals = np.zeros(5, dtype=int)
    records = []
    for step, draws in enumerate(rng.random((rounds, trials, 4))):
        phase = step % 2
        is_pilot = rng.integers(0, 3, size=trials) == 0
        direction = (draws[:, 0] >= .5).astype(int)
        index = (draws[:, 1]*target.shape[-1]).astype(int)
        mode = spec["context"]
        if mode == "visible":
            context = 2*(1-direction)
        elif mode == "private":
            context = 2*(draws[:, 2] >= .5).astype(int)
        else:
            context = np.ones(trials, dtype=int)
        u_signal = draws[:, 3]
        u_anchor = u_signal if spec["noise"] == "shared" else rng.random(trials)
        signal = (u_signal < np.where(is_pilot, pilot[phase], target[phase, direction, context, index])).astype(int)
        reference = (u_anchor < anchor[phase]).astype(int)
        discordance = (reference == 1) & (signal == 0)
        score = np.where(is_pilot, reference-signal, -discordance.astype(int))
        totals += [is_pilot.sum(), (reference-signal)[is_pilot].sum(),
                   (~is_pilot).sum(), discordance[~is_pilot].sum(), score.sum()]
        clock += 2*cost+signal+reference
        capital += np.log1p(score[:, None]*bets)
        log_mean = np.logaddexp.reduce(capital, axis=-1)-log(len(bets))
        np.copyto(crossing, clock, where=np.isposinf(crossing) & (log_mean >= boundary))
        if step < 24:
            records.append({
                "direction": int(direction[0]), "pilot": bool(is_pilot[0]), "bits": [int(signal[0]), int(reference[0])],
                "context": int(context[0]), "offset": int(index[0]), "noise": [float(u_signal[0]), float(u_anchor[0])],
                "clock": int(clock[0]), "score": int(score[0]),
            })
    return {
        "trace": records, "rounds": rounds, "trials": trials, "totals": totals.tolist(),
        "crossing": {str(t): int(np.count_nonzero(crossing <= t)) for t in deadlines},
        "moments": predict_moments(target, pilot, anchor, spec),
    }


def assess(plan, native, bounds, sigma, target, profiles, frozen):
    if "failure" in frozen:
        return {"gates": {"calibration_domain": False}, "accepted": False}
    trials, deadline = plan["replicates_per_case"], str(plan["deadlines"][-1])
    gap = sigma*plan["inward_margin_sigma"]
    lower, upper = bounds
    limits = plan["acceptance"]

    def rate(case):
        return profiles[case]["crossing"][deadline]/trials

    forecast = max(abs(hit-frozen["profiles"][name]["crossing"][t])/trials
                   for name, case in profiles.items() for t, hit in case["crossing"].items())
    moments = max(
        abs(case["totals"][-1]/(case["rounds"]*trials)-case["moments"]["mean_score"])
        for case in profiles.values()
    )
    gates = {
        "native_regions": max(native[0]) < lower < lower+gap < min(native[1])
                          <= max(native[1]) < upper-gap < upper < min(native[2]),
        "saturation_alias": bool(np.array_equal(capture_targets(target, "valid"), capture_targets(target, "visible"))),
        "valid_shared_power": rate("valid_shared") >= limits["minimum_valid_shared_power"],
        "valid_independent_low_power": rate("valid_independent") <= limits["maximum_valid_independent_power"],
        "private_null": max(rate("invalid_private_shared"), rate("invalid_private_independent"))
                        <= limits["maximum_private_invalid_release"],
        "visible_invalid": rate("invalid_visible_shared") >= limits["minimum_visible_invalid_release"],
        "forecast": forecast <= limits["maximum_forecast_error"],
        "moment": moments <= limits["maximum_moment_error"],
    }
    return {"gates": gates, "accepted": all(gates.values()), "forecast_error": forecast, "moment_error": moments}


def run(plan, inherited, setup, *, frozen=None):
    _, _, _, detector, private, _, mix, _, _, _ = setup[-1]
    split = "calibration" if frozen is None else "validation"
    native_plan = {**inherited, f"{split}_offsets": plan[f"{split}_offsets"]}
    plants = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            native, bounds, sigma, cost = native_brackets(native_plan, *setup, split, name)
        except ValueError as error:
            plants[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        probabilities = tables(plan, inherited, native, bounds, sigma, detector, mix)
        rng = np.random.default_rng(plan[f"{split}_seed"]+i)
        profiles = {label: simulate(plan, private, spec, probabilities, cost, rng)
                    for label, spec in plan["profiles"].items()}
        row = {"native": native, "references": bounds, "comparator_sigma": sigma,
               "comparison_cost": cost, "profiles": profiles}
        if frozen is not None:
            row.update(assess(plan, native, bounds, sigma, probabilities[0], profiles, frozen["plants"][name]))
        plants[name] = row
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
    check_replay(frozen["protocol_sha256"], digest, "postcapture guard freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "postcapture guard calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "postcapture guard holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
