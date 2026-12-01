"""Estimate an inter-receiver lag through movable physical boundary witnesses."""

import argparse
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_active_clock_marker_study import measured_progress
from .external_clock_crossover_study import raw_laws, relative_set
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-clock-boundary-taps.json"
CALIBRATION = ROOT / "results/external-clock-boundary-taps-calibration.json"
REPORT = ROOT / "results/external-clock-boundary-taps.json"


def scenarios(plan):
    truth = plan["report_lag"][1]-plan["report_lag"][0]

    def arrivals(second_delta=0, corrupt_tap=None, corruption=0):
        values = []
        for receiver, starts in enumerate(plan["pair_start"]):
            for j, (c, tap) in enumerate(zip(starts, plan["tap_lag"], strict=True)):
                report_lag = plan["report_lag"][receiver]
                shifted = (second_delta + (corruption if j == corrupt_tap else 0)) if receiver else 0
                values.append([c+tap, c+report_lag+shifted])
        return values

    # The coherent case keeps the actual report delays. Earlier common onsets and
    # later receiver-linked tap readings leave the tap's apparent arrival unchanged.
    return {
        "clean": (truth, arrivals()),
        "one_bad_edge": (truth, arrivals(corrupt_tap=1, corruption=-1)),
        "two_tap_alternative": (truth-1, arrivals(second_delta=-1, corrupt_tap=0, corruption=1)),
        "coherent_receiver_failure": (truth, arrivals(second_delta=-1)),
        "healthy_alternative": (truth-1, arrivals(second_delta=-1)),
    }


def compatible(first, second, f, maximum):
    differences = [{b-a for a in lags_a for b in lags_b} for lags_a, lags_b in zip(first, second, strict=True)]
    empty_edges = [int(not a)+int(not b) for a, b in zip(first, second, strict=True)]
    # Unconstrained tap biases allow this exact independent elimination per tap.
    return [d for d in range(-maximum, maximum+1)
            if sum(int(d not in possible)*max(1, missing) for possible, missing in
                   zip(differences, empty_edges, strict=True)) <= f]


def classify(options, truth):
    if not options:
        return "rejected"
    if len(options) > 1:
        return "unresolved"
    return "correct" if options[0] == truth else "false"


def trials_for(plan, laws, arrivals, truth, case, n, rng):
    edges, _, resets, _, length = laws.shape
    radius = sqrt(2*log(4*length*edges/plan["alpha"])/n)
    flatten = laws.reshape(edges, 2, 2*resets, length)
    means = 2*flatten.mean(axis=2)-1
    size = plan["repetitions"]
    budget = plan["fault_budget"]
    bound = plan["relative_bound"]
    m = len(plan["tap_lag"])
    observed = []
    for bank in flatten:
        allocation = rng.multinomial(n, [1/(2*resets)]*(2*resets), size=size)
        counts = rng.binomial(allocation[:, None, :, None], bank[None, :, :, :]).sum(axis=2)
        observed.append((allocation, counts))
    rows = []
    for i in range(size):
        columns = np.asarray([counts[i] for _, counts in observed])
        signed = 2*columns/n-1
        covered = bool(np.max(abs(signed-means)) <= radius)
        edge_options = [relative_set(pair, radius, bound) for pair in signed]
        if covered:
            check_replay(all(b-a in options for (a,b), options in zip(arrivals, edge_options, strict=True)),
                         True, "observed edge differences lie within their intervals")
        first, second = edge_options[:m], edge_options[m:]
        two = compatible(first[:2], second[:2], budget, 2*bound)
        full = compatible(first, second, budget, 2*bound)
        if covered and case != "coherent_receiver_failure":
            check_replay(truth in full and truth in two, True, "bounded edge faults retain true relative lag")
        rows.append({"allocation": [a[i].tolist() for a, _ in observed], "signed_positive_counts": columns.tolist(),
                     "covered": covered, "edge_options": edge_options, "two": two, "full": full})
    return {"radius": radius, "trials": rows, "covered": sum(row["covered"] for row in rows),
            "outcomes": {name: {key: sum(classify(row[name], truth) == key for row in rows)
                                for key in ("correct", "unresolved", "rejected", "false")} for name in ("two", "full")}}


def evaluate(plan, physical, contract, plants, split, frozen=None):
    result = {}
    m = len(plan["tap_lag"])
    for index, (name, plant) in enumerate(plants.items()):
        progress = measured_progress(name, plant, contract[name], physical, plan, split)
        scale = float(np.max(abs(progress))) if frozen is None else frozen[name]["scale"]
        cases = {}
        for j, (case, (truth, times)) in enumerate(scenarios(plan).items()):
            laws = raw_laws(progress, scale, times)
            budgets = {}
            for n in plan["sample_sizes"]:
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], index, j, n]))
                budgets[str(n)] = trials_for(plan, laws, times, truth, case, n, rng)
            cases[case] = {"truth": truth, "arrival_ticks": times, "laws": laws.tolist(), "budgets": budgets}
        indices = [0, 1, m, m+1]
        check_replay([cases["one_bad_edge"]["laws"][i] for i in indices],
                     [cases["two_tap_alternative"]["laws"][i] for i in indices], "two taps have an exact opposite-clock alias")
        check_replay(cases["coherent_receiver_failure"]["laws"], cases["healthy_alternative"]["laws"],
                     "coherent receiver fault aliases every raw measurement")
        row = {"scale": scale, "progress": progress.tolist(), "cases": cases}
        if frozen is not None:
            repeats = plan["repetitions"]
            largest = str(max(plan["sample_sizes"]))
            high = {case: scene["budgets"][largest]["outcomes"] for case, scene in cases.items()}
            error = max(abs(count-frozen[name]["cases"][case]["budgets"][n]["outcomes"][mode][kind])/repeats
                        for case, scene in cases.items() for n, budget in scene["budgets"].items()
                        for mode, values in budget["outcomes"].items() for kind, count in values.items())
            threshold = plan["highest_target_fraction"]*repeats
            row.update(forecast_max_fraction_error=error, gates={
                "forecast": error <= plan["forecast_fraction_tolerance"],
                "three_taps_correct_one_bad_edge": all(high[case]["full"]["correct"] >= threshold
                                                       for case in ("clean", "one_bad_edge")),
                "two_taps_ambiguous_under_one_fault": high["one_bad_edge"]["two"]["unresolved"] >= threshold,
                "coherent_fault_misattributed": high["coherent_receiver_failure"]["full"]["false"] >= threshold,
            })
        result[name] = row
    return result


def summarize(result):
    for name, row in result["plants"].items():
        print(name, row.get("gates"),
              {case: {n: b["outcomes"] for n, b in scene["budgets"].items()} for case, scene in row["cases"].items()})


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
    check_replay(frozen["protocol_sha256"], digest, "boundary tap protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen boundary tap forecasts")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": evaluate(plan, physical, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "boundary tap holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


if __name__ == "__main__":
    main()
