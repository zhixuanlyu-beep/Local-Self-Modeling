"""Separate path and receiver latency with crossed action-marker observations."""

import argparse
from hashlib import sha256
from itertools import product
from math import log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_active_clock_marker_study import candidate_delays, measured_progress, shift
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-clock-crossover.json"
CALIBRATION = ROOT / "results/external-clock-crossover-calibration.json"
REPORT = ROOT / "results/external-clock-crossover.json"
STABLE = ("stable_both", "stable_physical", "stable_receiver")


def clock_arrivals(plan, environment):
    return [[start + environment["physical"][path] + environment["receiver"][receiver]
             + environment["interaction"][path][receiver] for receiver, path in enumerate(paths)]
            for start, paths in zip(environment["start"], plan["assignments"], strict=True)]


def raw_laws(progress, scale, clocks):
    waveform = np.concatenate((np.zeros_like(progress[..., :1]), np.tanh(progress/scale)), axis=-1)
    labels = np.array([-1, 1])[None, :, None]
    return np.array([(1+labels*shift(waveform, lag))/2 for pair in clocks for lag in pair]).reshape(
        len(clocks), 2, *waveform.shape)


def relative_set(rows, radius, bound):
    forward = candidate_delays(rows, radius, range(bound+1))
    backward = candidate_delays(rows[::-1], radius, range(1, bound+1))
    return sorted(forward + [-d for d in backward])


def compatible(hidden_sets, bound):
    return [[physical, receiver] for physical, receiver in product(range(-bound, bound+1), repeat=2)
            if all(lag in possible for lag, possible in zip(
                (physical+receiver, -physical+receiver, receiver, receiver)[:len(hidden_sets)], hidden_sets, strict=True))]


def classify(solution, truth):
    if not solution:
        return "rejected"
    if len(solution) > 1:
        return "unresolved"
    return "correct" if solution[0] == truth else "false"


def trials_for(plan, laws, arrivals, truth, case, rng, n):
    repeats = plan["repetitions"]
    assignments, _, resets, _, length = laws.shape
    radius = sqrt(2*log(4*length*assignments/plan["alpha"])/n)
    possible_bound = plan["max_relative_lag"]
    flattened = laws.reshape(assignments, 2, resets*2, length)
    means = 2*flattened.mean(axis=2)-1
    raw = []
    for group in flattened:
        allocation = rng.multinomial(n, [1/(resets*2)]*(resets*2), size=repeats)
        counts = rng.binomial(allocation[:, None, :, None], group[None, :, :, :]).sum(axis=2)
        raw.append((allocation, counts))
    ideal = [r-l for l, r in arrivals]
    rows = []
    for i in range(repeats):
        samples = [group[1][i] for group in raw]
        measured = 2*np.asarray(samples)/n-1
        covered = bool(np.max(abs(measured-means)) <= radius)
        observed = [relative_set(pair, radius, possible_bound) for pair in measured]
        crossed, full = (compatible(observed[:k], possible_bound) for k in (2, assignments))
        if covered:
            check_replay(all(a in b for a, b in zip(ideal, observed, strict=True)), True, "true observed shift retained")
            if case in STABLE:
                check_replay(truth in full, True, "covered stable experiment retains true relative physical and receiver lags")
        rows.append({"allocation": [g[0][i].tolist() for g in raw], "signed_positive_counts": [x.tolist() for x in samples],
                     "covered": covered, "relative_sets": observed, "crossed": crossed, "full": full})
    return {"radius": radius, "trials": rows, "covered": sum(row["covered"] for row in rows),
            "outcomes": {test: {kind: sum(classify(row[test], truth) == kind for row in rows)
                                for kind in ("correct", "unresolved", "rejected", "false")} for test in ("crossed", "full")}}


def evaluate(plan, physical, contract, plants, split, frozen=None):
    results = {}
    for i, (name, plant) in enumerate(plants.items()):
        progress = measured_progress(name, plant, contract[name], physical, plan, split)
        scale = float(np.max(abs(progress))) if frozen is None else frozen[name]["scale"]
        scenarios = {}
        for j, (case, condition) in enumerate(plan["cases"].items()):
            clocks = clock_arrivals(plan, condition)
            truth = [values[1]-values[0] for values in (condition["physical"], condition["receiver"])]
            laws = raw_laws(progress, scale, clocks)
            budgets = {}
            for n in plan["sample_sizes"]:
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], i, j, n]))
                budgets[str(n)] = trials_for(plan, laws, clocks, truth, case, rng, n)
            scenarios[case] = {"arrivals": clocks, "truth": truth, "laws": laws.tolist(), "budgets": budgets}
        baseline = scenarios["stable_both"]["laws"]
        check_replay(scenarios["hidden_interaction"]["laws"][:2], baseline[:2], "complete crossed-law alias")
        check_replay(scenarios["common_receiver_physical_lag"]["laws"], baseline, "complete four-assignment alias")
        row = {"progress": progress.tolist(), "scale": scale, "scenarios": scenarios}
        if frozen is not None:
            repeats = plan["repetitions"]
            largest = str(max(plan["sample_sizes"]))
            high = {case: scene["budgets"][largest]["outcomes"] for case, scene in scenarios.items()}
            discrepancy = max(abs(count-frozen[name]["scenarios"][case]["budgets"][budget]["outcomes"][test][kind])/repeats
                              for case, scene in scenarios.items() for budget, result in scene["budgets"].items()
                              for test, values in result["outcomes"].items() for kind, count in values.items())
            gate = plan["high_budget_gate_fraction"]*repeats
            row.update(forecast_max_fraction_error=discrepancy, gates={
                "forecast": discrepancy <= plan["forecast_fraction_tolerance"],
                "stable_lags_identified": all(high[case]["full"]["correct"] >= gate for case in STABLE),
                "same_path_exposes_hidden_interaction": high["hidden_interaction"]["full"]["rejected"] >= gate,
                "receiver_linked_physical_lag_alias": high["common_receiver_physical_lag"]["full"]["false"] >= gate,
            })
        results[name] = row
    return results


def summarize(result):
    for name, row in result["plants"].items():
        print(name, row.get("gates"),
              {case: {n: b["outcomes"] for n, b in scene["budgets"].items()} for case, scene in row["scenarios"].items()})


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
        training = round_report({"protocol_sha256": digest, "plants": evaluate(plan, physical, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            summarize(training)
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "crossover protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen crossover predictions")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": evaluate(plan, physical, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "crossover holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


if __name__ == "__main__":
    main()
