"""Separate a readout lag from shared physical latency using a live action marker."""

import argparse
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_event_time_study import cart_initial, cart_trajectory, tank_initial, tank_trajectory
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-active-clock-marker.json"
CALIBRATION = ROOT / "results/external-active-clock-marker-calibration.json"
REPORT = ROOT / "results/external-active-clock-marker.json"


def measured_progress(name, plant, settings, physical, plan, split):
    registered = physical["plants"][name]
    mode = registered["reference_mode"]
    clock = dict(pinned(registered["clock_protocol"])["plants"][name],
                 cap=plan["ticks"], sample_clocks=list(range(1, plan["ticks"]+1)))
    paths = []
    for offset in plan[f"{split}_offsets"]:
        if name == "cartpole":
            initial = cart_initial(settings, mode, offset)
            trajectories = [cart_trajectory(plant, dict(settings, force_multiplier_weak=gain),
                                            clock, mode, initial, False, offset=offset)[0]
                            for gain in (plan["gains"]["low"], plan["gains"]["high"])]
        else:
            initial = tank_initial(settings, mode, offset)
            trajectories = [tank_trajectory(plant, dict(settings, pump_gain_multiplier_weak=gain),
                                            clock, mode, initial, False, split)[0]
                            for gain in (plan["gains"]["low"], plan["gains"]["high"])]
        paths.append(trajectories)
    return np.asarray(paths, dtype=float)


def shift(trace, lag):
    # Age zero is the first pre-response sample. Re-indexing cannot extend the recorded future.
    return np.concatenate((np.zeros_like(trace[..., :lag]), trace[..., :trace.shape[-1]-lag]), axis=-1)


def observed_probabilities(paths, scale, case, excited):
    increments = np.concatenate((np.zeros_like(paths[..., :1]), np.tanh(paths / scale)), axis=-1)
    if not excited:
        increments[:, 1] = increments[:, 0]
    common = case["common_physical_delay"]
    extra = case["report_delay"] + case["differential_physical_delay"]
    arms = np.stack((shift(increments, common), shift(increments, common+extra)))
    labels = np.array([-1, 1])[None, None, :, None]
    return (1 + arms*labels)/2


def candidate_delays(measured, radius, delays):
    ref, test = measured
    eligible = []
    for d in delays:
        early = all(abs(test[t]) <= radius for t in range(d))
        overlap = all(abs(test[t]-ref[t-d]) <= 2*radius for t in range(d, len(test)))
        if early and overlap:
            eligible.append(d)
    return eligible


def trial_outcomes(plan, probabilities, case, name, n, rng):
    times = probabilities.shape[-1]
    arms = probabilities.reshape(2, -1, times)
    signed_mean = 2*arms.mean(axis=1)-1
    radius = sqrt(2*log(4*times/plan["alpha"])/n)
    repetitions = plan["repetitions"]
    allocation = rng.multinomial(n, np.full(arms.shape[1], 1/arms.shape[1]), size=repetitions)
    observations = rng.binomial(allocation[:, None, :, None], arms[None, :, :, :]).sum(axis=2)
    tests = []
    for counts, receipts in zip(allocation, observations, strict=True):
        measured = 2*receipts/n-1
        covered = bool(np.max(abs(measured-signed_mean)) <= radius)
        candidates = candidate_delays(measured, radius, plan["candidate_report_delays"])
        issued = candidates[0] if len(candidates) == 1 else None
        if covered and name != "differential_physical_alias":
            check_replay(case["report_delay"] in candidates, True, "covered reference shift retains the true report lag")
        tests.append({"allocation": counts.tolist(), "signed_positive_counts": receipts.tolist(),
                      "covered": covered, "compatible": candidates, "issued_report_delay": issued})
    return {"radius": radius, "tests": tests,
            "covered": sum(t["covered"] for t in tests),
            "issued": sum(t["issued_report_delay"] is not None for t in tests),
            "correct_reports": sum(t["issued_report_delay"] == case["report_delay"] for t in tests),
            "induced_two_tick_false_reports": sum(t["issued_report_delay"] == 2 and case["report_delay"] != 2 for t in tests)}


def study(plan, physical, contract, plants, split, frozen=None):
    output = {}
    for index, (name, plant) in enumerate(plants.items()):
        paths = measured_progress(name, plant, contract[name], physical, plan, split)
        scale = float(np.max(abs(paths))) if frozen is None else frozen[name]["sensor_scale"]
        scenarios = {}
        for position, (label, case) in enumerate(plan["cases"].items()):
            probabilities = observed_probabilities(paths, scale, case, label != "unexcited")
            scores = {}
            for n in plan["sample_sizes"]:
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], index, position, n]))
                scores[str(n)] = trial_outcomes(plan, probabilities, case, label, n, rng)
            scenarios[label] = {"probabilities": probabilities.tolist(), "budgets": scores,
                                "signed_means": (2*probabilities.mean(axis=(1, 2))-1).tolist()}
        a, b, c = (scenarios[label]["probabilities"] for label in ("shared_physical", "report", "differential_physical_alias"))
        check_replay(a[1], b[1], "test-only raw law cannot distinguish physical latency from report lag")
        check_replay(b, c, "both banks have equal complete laws when the test physical path shifts")
        row = {"sensor_scale": scale, "progress": paths.tolist(), "scenarios": scenarios}
        if frozen is not None:
            repeats = plan["repetitions"]
            largest = str(max(plan["sample_sizes"]))
            target = plan["high_budget_gate_fraction"]*repeats
            errors = [abs(r["issued"] - frozen[name]["scenarios"][label]["budgets"][n]["issued"])/repeats
                      for label, scenario in scenarios.items() for n, r in scenario["budgets"].items()]
            row["forecast_max_fraction_error"] = max(errors)
            row["gates"] = {
                "forecast": max(errors) <= plan["forecast_fraction_tolerance"],
                "stable_lags_recovered": all(scenarios[label]["budgets"][largest]["correct_reports"] >= target
                                             for label in ("none", "shared_physical", "report", "both")),
                "unexcited_does_not_identify": all(r["issued"] == 0 for r in scenarios["unexcited"]["budgets"].values()),
                "differential_physical_aliases_lag": (
                    scenarios["differential_physical_alias"]["budgets"][largest]["induced_two_tick_false_reports"] >= target),
            }
        output[name] = row
    return output


def summarize(report):
    for name, plant in report["plants"].items():
        print(name, plant.get("gates"), {label: {n: (b["issued"], b["correct_reports"], b["covered"])
                                               for n, b in scenario["budgets"].items()}
                                        for label, scenario in plant["scenarios"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    physical = pinned(plan["physical_source"])
    contract = pinned(physical["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage != "validate":
        training = round_report({"protocol_sha256": digest, "plants": study(plan, physical, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            summarize(training)
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "active clock marker protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen clock marker predictions")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": study(plan, physical, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "active clock marker validation")
    else:
        write_frozen(REPORT, report)
    summarize(report)


if __name__ == "__main__":
    main()
