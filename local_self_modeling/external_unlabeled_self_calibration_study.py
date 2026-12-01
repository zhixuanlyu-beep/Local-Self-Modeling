"""Calibrate a deployed parity task from anonymous groups of repeated reads."""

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
from .external_single_rule_query_minimax_study import body_kernel, convolution, walsh
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-unlabeled-self-calibration.json"
CALIBRATION = ROOT / "results/external-unlabeled-self-calibration-calibration.json"
REPORT = ROOT / "results/external-unlabeled-self-calibration.json"


def sign(mask, word):
    return (-1) ** ((mask & word).bit_count())


def from_spectrum(spectrum):
    return [entry / len(spectrum) for entry in walsh(spectrum)]


def group_law(kernel, size):
    addresses = range(len(kernel))
    return [sum(kernel[x] * prod(kernel[x ^ d] for d in offsets) for x in addresses)
            for offsets in product(addresses, repeat=size-1)]


def exact_controls(plan):
    amp = Fraction(*plan["circuit_amplitude"])
    spectrum = [Fraction(1), amp, amp, 0, amp, 0, 0, amp]
    positive = from_spectrum(spectrum)
    negative = from_spectrum(spectrum[:-1] + [-amp])
    check_replay(all(sum(law) == 1 and min(law) > 0 for law in (positive, negative)),
                 True, "strictly positive rational circuit laws")
    distances = [sum(abs(a - b) for a, b in zip(group_law(positive, size), group_law(negative, size), strict=True))/2
                 for size in (2, 3, 4)]
    check_replay(distances[:2] == [0, 0], True, "pair and triple calibration completely blind")
    check_replay(distances[2] > 0, True, "four-view calibration resolves circuit")
    translated = [positive[x ^ 1] for x in range(8)]
    check_replay(group_law(translated, 4), group_law(positive, 4), "all relative views ignore common translation")
    check_replay(walsh(positive)[7], -walsh(translated)[7], "translation reverses task sign")
    return {"laws": [list(map(str, law)) for law in (positive, negative, translated)],
            "total_variation": list(map(str, distances))}


def calibrate_counts(count, radius, rho, truth, changed, shared):
    n = sum(count)
    power = sum(c * sign(3, i // 4) for i, c in enumerate(count)) / n
    triple = sum(c * sign(1, i // 4) * sign(2, i % 4) for i, c in enumerate(count)) / n
    expected_power = truth[3]**2
    expected_triple = prod(truth[1:])
    covered = max(abs(power - expected_power), abs(triple - expected_triple)) <= radius
    orientation = 0
    if power > radius and abs(triple) > radius:
        orientation = 1 if triple > 0 else -1
    certified = (1 - rho * sqrt(power - radius))/2 if orientation else 0.5
    actual = (1 - rho * orientation * truth[3])/2
    changed_risk = (1 - rho * orientation * changed[3])/2
    shared_risk = (1 - rho * orientation * shared[3])/2
    check_replay(not covered or actual <= certified + 2e-12, True, "issued risk bound under coverage")
    return {"counts": count, "pair_power": power, "triple": triple, "covered": covered,
            "orientation": orientation, "risk_bound": certified, "actual_risk": actual,
            "switched_risk": changed_risk, "shared_fault_risk": shared_risk}


def study(plan, source, contract, plants, split, frozen=None):
    output = {}
    alpha, repetitions = plan["alpha"], plan["repetitions"]
    shocks = {scene: from_spectrum([Fraction(x, plan["shock_spectrum_denominator"]) for x in row])
              for scene, row in plan["shock_spectra"].items()}
    common_fault = [Fraction(*f) for f in plan["shared_fault_probabilities"]]
    for index, (name, plant) in enumerate(plants.items()):
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        contrasts = [abs(mean_contrast(cells[cell])) for cell in ("negative", "positive")]
        base = body_kernel([majority_error(plan["body_votes_per_cell"], d) for d in contrasts])
        rho = 1 - 2 * majority_error(plan["task_votes"], abs(mean_contrast(cells["neutral"])))
        kernels = {scene: convolution(base, [float(x) for x in shock]) for scene, shock in shocks.items()}
        positive, negative = ("positive_parity", "negative_parity")
        pair_gap = max(abs(a-b) for a, b in zip(group_law(kernels[positive], 2),
                                              group_law(kernels[negative], 2), strict=True))
        check_replay(pair_gap < 2e-14, True, "identical entire paired laws")
        scenes = {}
        for scene_index, (scene, kernel) in enumerate(kernels.items()):
            truth = walsh(kernel)
            changed = walsh(kernels[negative if scene == positive else positive])
            shared = walsh(convolution(kernel, [float(x) for x in common_fault]))
            check_replay(min(truth[1:3] + shared[1:3]) > 0 and abs(shared[3]) < 1e-14, True,
                         "two coordinate signs survive the common fault and parity is lost")
            observable = group_law(kernel, 3)
            shifted_laws = [group_law([kernel[x ^ d] for x in range(4)], 3) for d in range(4)]
            shared_observable = [sum(float(p) * shifted_laws[d][i] for d, p in enumerate(common_fault))
                                 for i in range(16)]
            shared_gap = max(abs(a-b) for a, b in zip(observable, shared_observable, strict=True))
            check_replay(shared_gap < 2e-14, True, "entire grouped law unchanged by a shared fault")
            budgets = {}
            for n in plan["sample_sizes"]:
                radius = sqrt(2*log(4/alpha) / n)
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], index, scene_index, n]))
                trials = [calibrate_counts(count.tolist(), radius, rho, truth, changed, shared)
                          for count in rng.multinomial(n, np.asarray(observable)/sum(observable), size=repetitions)]
                certificates = [t for t in trials if t["orientation"]]
                budgets[str(n)] = {
                    "radius": radius, "trials": trials,
                    "issued": len(certificates),
                    "correct": sum(t["actual_risk"] < 0.5-1e-12 for t in certificates),
                    "covered": sum(t["covered"] for t in trials),
                    "switch_worse_than_chance": sum(t["switched_risk"] > 0.5+1e-12 for t in certificates),
                    "shared_at_chance": sum(abs(t["shared_fault_risk"]-0.5) < 1e-12 for t in certificates),
                }
            scenes[scene] = {"kernel": kernel, "spectrum": truth, "switched_spectrum": changed, "shared_spectrum": shared,
                             "observable": observable, "shared_observable_max_error": shared_gap, "budgets": budgets}
        row = {"body_cells": cells, "task_strength": rho, "pair_max_error": pair_gap, "scenes": scenes}
        if frozen is not None:
            largest = str(max(plan["sample_sizes"]))
            maximum_error = max(abs(r["issued"]-frozen[name]["scenes"][s]["budgets"][n]["issued"]) / repetitions
                                for s, scene in scenes.items() for n, r in scene["budgets"].items())
            high = [scenes[s]["budgets"][largest] for s in (positive, negative)]
            row["forecast_max_fraction_error"] = maximum_error
            row["gates"] = {
                "forecast": maximum_error <= plan["forecast_fraction_tolerance"],
                "nonzero_high_budget": all(r["correct"]/repetitions >= plan["nonzero_high_budget_fraction"] for r in high),
                "zero_never_certified": all(r["issued"] == 0 for r in scenes["vanishing_parity"]["budgets"].values()),
                "late_sign_switch": all(r["issued"] > 0 and r["switch_worse_than_chance"] == r["issued"] for r in high),
                "shared_undetectable_fault": all(r["issued"] > 0 and r["shared_at_chance"] == r["issued"] for r in high),
            }
        output[name] = row
    return output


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
    check_replay(frozen["protocol_sha256"], digest, "anonymous calibration protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen anonymous group calibration")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": study(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "anonymous group holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


def summarize(report):
    if "exact" in report:
        print("Circuit pair, triple and quadruple total variation:", report["exact"]["total_variation"])
    for name, row in report["plants"].items():
        print(name, row.get("gates"), {scene: {n: b["issued"] for n, b in r["budgets"].items()}
                                       for scene, r in row["scenes"].items()})


if __name__ == "__main__":
    main()
