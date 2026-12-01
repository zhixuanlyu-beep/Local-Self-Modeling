"""Audit nuisance coverage from anonymous replicated witness readings."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import log, prod, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .external_protected_deployment_probes_study import majority_error
from .external_single_rule_query_minimax_study import body_kernel, convolution
from .external_unlabeled_self_calibration_study import from_spectrum, sign
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-observable-refresh-coverage.json"
CALIBRATION = ROOT / "results/external-observable-refresh-coverage-calibration.json"
REPORT = ROOT / "results/external-observable-refresh-coverage.json"
SUBSPACES = ((0,), (0, 1), (0, 2), (0, 3), (0, 1, 2, 3))
FULL = SUBSPACES[-1]
EVEN = SUBSPACES[-2]
MOMENTS = ((1, 0), (2, 0), (1, 2), (1, 1), (2, 2))


def witness_law(latent, noise, copies):
    latent = tuple(latent)
    return [sum(prod(noise[x ^ y] for y in outcome) for x in latent)/len(latent)
            for outcome in product(range(len(noise)), repeat=copies)]


def score_sequence(row):
    return [sum(c*sign(a, i//4)*sign(b, i % 4) for i, c in enumerate(row)) for a, b in MOMENTS]


def exact_controls(plan):
    amplitude = Fraction(*plan["exact_basis_noise_amplitude"])
    spectrum = [Fraction(1), amplitude, amplitude, 0, amplitude, 0, 0, 0]
    noise = from_spectrum(spectrum)
    full = tuple(range(8))
    plane = tuple(x for x in full if sign(7, x) == 1)
    differences = []
    for copies in (1, 2, 3):
        a, b = (witness_law(support, noise, copies) for support in (full, plane))
        differences.append(sum(abs(x-y) for x, y in zip(a, b, strict=True))/2)
    check_replay(differences[:2] == [0, 0] and differences[2] > 0, True, "higher replicas expose a missing direction")
    even_with_offset = [x ^ a for x, a in product(plane, (0, 1))]
    check_replay(sorted(even_with_offset), list(full), "shared offset makes every full group law agree")
    check_replay(sorted(x & 3 for x in plane), list(range(4)), "projection aliases proper and full subspaces")
    return {"noise": list(map(str, noise)), "plane": plane, "total_variation": list(map(str, differences))}


def feasible_subspaces(moments, radius):
    first, second, cross, rep_first, rep_second = moments
    retained = (sqrt(max(0, rep_first-radius)), sqrt(max(0, rep_second-radius)))
    lower = (*retained, prod(retained))
    feasible = []
    for space in SUBSPACES:
        constraints = []
        for mask, (observed, minimum) in enumerate(zip((first, second, cross), lower, strict=True), 1):
            invariant = all(sign(mask, x) == 1 for x in space)
            constraints.append(abs(observed)+radius >= minimum if invariant else abs(observed) <= radius)
        if all(constraints):
            feasible.append(list(space))
    return feasible


def coverage_decision(refresh, deployment):
    comparisons = [set(v) <= set(h) for h, v in product(refresh, deployment)]
    if comparisons and all(comparisons):
        return "covered"
    if comparisons and not any(comparisons):
        return "gap"
    return "unknown"


def collect(plan, laws, effective, true_coverage, n, rng):
    radius = sqrt(2*log(20/plan["alpha"])/n)
    reference = [score_sequence(p) for p in laws]
    counts = [rng.multinomial(n, np.asarray(p)/sum(p), size=plan["repetitions"]) for p in laws]
    observable_coverage = set(effective[1]) <= set(effective[0])
    trials = []
    for observed in zip(*counts, strict=True):
        raw = [c.tolist() for c in observed]
        moments = [[value/n for value in score_sequence(c)] for c in raw]
        covered = all(abs(x-y) <= radius for measured, known in zip(moments, reference, strict=True)
                      for x, y in zip(measured, known, strict=True))
        possible = [feasible_subspaces(row, radius) for row in moments]
        if covered:
            check_replay(all(list(space) in kept for space, kept in zip(effective, possible, strict=True)),
                         True, "coverage retains the effective subspaces")
        verdict = coverage_decision(*possible)
        if covered and verdict != "unknown":
            check_replay(verdict == "covered", observable_coverage, "observable coverage certificate under interval coverage")
        trials.append({"counts": raw, "intervals_cover": covered, "possible": possible, "verdict": verdict})
    return {"radius": radius, "trials": trials, "intervals_cover": sum(t["intervals_cover"] for t in trials),
            "verdicts": {label: sum(t["verdict"] == label for t in trials) for label in ("covered", "gap", "unknown")},
            "false_physical_cover": sum(t["verdict"] == "covered" and not true_coverage for t in trials)}


def study(plan, source, contract, plants, split, frozen=None):
    output = {}
    shock = [float(Fraction(*mass)) for mass in plan["parity_erasure"]]
    scenarios = {
        "complete": ((FULL, FULL), (FULL, FULL)),
        "missing": ((EVEN, FULL), (EVEN, FULL)),
        "shared_witness_offset": ((EVEN, FULL), (FULL, FULL)),
        "projected_witness": ((EVEN, FULL), (SUBSPACES[1], SUBSPACES[1])),
    }
    for index, (name, plant) in enumerate(plants.items()):
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        contrasts = [mean_contrast(cells[cell]) for cell in ("negative", "positive")]
        kernels = [convolution(body_kernel([majority_error(plan["witness_votes"][mode], d) for d in contrasts]), shock)
                   for mode in ("refresh", "deployment")]
        kernels[1] = [kernels[1][x ^ plan["deployment_noise_translation"]] for x in range(4)]
        for kernel in kernels:
            a, b = (witness_law(s, kernel, 1) for s in (FULL, EVEN))
            check_replay(max(abs(x-y) for x, y in zip(a, b, strict=True)) < 2e-14,
                         True, "complete and incomplete refresh have identical one-copy laws")
        phases = {}
        for case_index, (case, (physical, effective)) in enumerate(scenarios.items()):
            if case == "shared_witness_offset":
                shifted = [x ^ u for x, u in product(physical[0], (0, 1))]
                check_replay(sorted(shifted), list(effective[0]), "common offset creates effective coverage")
            if case == "projected_witness":
                check_replay([sorted(set(x & 1 for x in s)) for s in physical], [list(s) for s in effective],
                             "projection hides the missing direction")
            laws = [witness_law(s, k, 2) for s, k in zip(effective, kernels, strict=True)]
            true_coverage = set(physical[1]) <= set(physical[0])
            budgets = {}
            for n in plan["sample_sizes"]:
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], index, case_index, n]))
                budgets[str(n)] = collect(plan, laws, effective, true_coverage, n, rng)
            phases[case] = {"physical": physical, "effective": effective, "laws": laws, "budgets": budgets}
        result = {"contrasts": contrasts, "body_cells": cells, "witness_noise": kernels, "phases": phases}
        if frozen is not None:
            repeat = plan["repetitions"]
            gate = plan["high_budget_gate_fraction"]*repeat
            largest = str(max(plan["sample_sizes"]))
            expected = frozen[name]["phases"]
            gap = max(abs(row["verdicts"][status] - expected[case]["budgets"][n]["verdicts"][status])/repeat
                      for case, phase in phases.items() for n, row in phase["budgets"].items() for status in row["verdicts"])
            result["forecast_max_fraction_error"] = gap
            result["gates"] = {
                "forecast": gap <= plan["forecast_fraction_tolerance"],
                "detect_clean_coverage": phases["complete"]["budgets"][largest]["verdicts"]["covered"] >= gate,
                "detect_missing_direction": phases["missing"]["budgets"][largest]["verdicts"]["gap"] >= gate,
                "aliased_controls_break_physical_interpretation": all(
                    phases[case]["budgets"][largest]["false_physical_cover"] >= gate
                    for case in ("projected_witness", "shared_witness_offset")),
            }
        output[name] = result
    return output


def summarize(report):
    if "exact" in report:
        print("Fixed-order total variation:", report["exact"]["total_variation"])
    for name, model in report["plants"].items():
        print(name, model.get("gates"),
              {case: {n: (row["verdicts"], row["intervals_cover"]) for n, row in group["budgets"].items()}
               for case, group in model["phases"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    source = pinned(plan["physical_source"])
    contract = pinned(source["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage != "validate":
        training = round_report({"protocol_sha256": digest, "exact": exact_controls(plan),
                                 "plants": study(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            summarize(training)
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "replicated coverage protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen replicated coverage estimates")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": study(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "replicated coverage holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


if __name__ == "__main__":
    main()
