"""Replay readout encodings that cancel bounded classes of shared faults."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .external_protected_deployment_probes_study import majority_error
from .external_single_rule_query_minimax_study import body_kernel, walsh
from .external_unlabeled_self_calibration_study import sign
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-fault-selective-interventions.json"
CALIBRATION = ROOT / "results/external-fault-selective-interventions-calibration.json"
REPORT = ROOT / "results/external-fault-selective-interventions.json"
IDENTITY = (1, 2)
SWAP = (2, 1)


@dataclass(frozen=True)
class Read:
    encoding: tuple[int, int]
    fault_frame: tuple[int, int] = IDENTITY
    noise_frame: tuple[int, int] = IDENTITY
    flip: int = 0


def scenarios():
    plain = Read(IDENTITY)
    upfront = Read(SWAP)
    triple = (Read((3, 2)), Read((1, 3)), plain)
    return {
        "repeat": ((plain, plain), False),
        "upstream_swap": ((plain, upfront), False),
        "downstream_swap": ((plain, Read(SWAP, SWAP, SWAP)), False),
        "upstream_swap_task_drift": ((plain, upfront), True),
        "three_routes_task_drift": (triple, True),
        "three_routes_fault_slip": ((*triple[:-1], Read(IDENTITY, flip=1)), True),
    }


def encoded(rows, word):
    return sum(((row & word).bit_count() % 2) << position for position, row in enumerate(rows))


def pack(words):
    return sum(word << (2*index) for index, word in enumerate(words))


def noiseless_worlds(reads, drift, target):
    drifts = [d for d in range(4) if sign(target, d) == 1] if drift else [0]
    worlds = []
    for theta, fault, path in product(range(4), range(4), product(drifts, repeat=len(reads))):
        shift = pack(encoded(r.encoding, theta ^ d) ^ encoded(r.fault_frame, fault)
                     for r, d in zip(reads, path, strict=True))
        worlds.append((shift, sign(target, theta)))
    return worlds


def noise_law(reads, kernel):
    frames = [[encoded(r.noise_frame, x) ^ r.flip for x in range(4)] for r in reads]
    law = [0] * (4**len(reads))
    for errors in product(range(4), repeat=len(reads)):
        outcome = pack(frame[e] for frame, e in zip(frames, errors, strict=True))
        law[outcome] += prod(kernel[e] for e in errors)
    return law


def signed_law(worlds, noise):
    return [sum(truth * noise[y ^ shift] for shift, truth in worlds) / len(worlds) for y in range(len(noise))]


def compatible_masks(worlds, width):
    return [w for w in range(width) if all(sign(w, shift) == truth for shift, truth in worlds)]


def evaluate(reads, drift, target, kernel, rho, frozen=None):
    worlds = noiseless_worlds(reads, drift, target)
    noise = noise_law(reads, kernel)
    response = signed_law(worlds, noise)
    spectrum = walsh(noise)
    compatible = compatible_masks(worlds, len(noise))
    support = [w for w in compatible if abs(spectrum[w]) > 1e-12]
    transformed = walsh(response)
    check_replay(max(abs(transformed[w] - (spectrum[w] if w in compatible else 0))
                     for w in range(len(noise))) < 2e-12, True, "annihilator spectral identity")
    if frozen is None:
        address = max(support, key=lambda w: abs(spectrum[w]), default=None)
        orientation = 0 if address is None else (1 if spectrum[address] > 0 else -1)
    else:
        address, orientation = frozen
    decision = [0 if address is None else orientation * sign(address, y) for y in range(len(noise))]
    worst = max((1-rho*sum(noise[e] * decision[e ^ shift] * truth for e in range(len(noise))))/2
                for shift, truth in worlds)
    exact = (1-abs(rho)*sum(abs(p) for p in response))/2
    check_replay(worst + 2e-12 >= exact, True, "registered product cannot beat unrestricted minimax")
    minimax_decision = [1 if v > 0 else (-1 if v < 0 else 0) for v in response]
    # A numerical zero is a randomized tie in the exact symmetric likelihood.
    minimax_decision = [d if abs(p) > 1e-13 else 0 for d, p in zip(minimax_decision, response, strict=True)]
    achieved = max((1-abs(rho)*sum(noise[e] * minimax_decision[e ^ shift] * truth for e in range(len(noise))))/2
                   for shift, truth in worlds)
    check_replay(abs(achieved - exact) < 2e-12, True, "Bayes sign has constant minimax risk")
    return {"policy": [address, orientation], "worlds": len(worlds), "compatible_masks": compatible,
            "spectral_support": support, "exact_minimax_risk": exact, "frozen_worst_risk": worst,
            "signed_law": response, "noise_law": noise}


def rational_controls(plan):
    kernel = body_kernel([Fraction(*rate) for rate in plan["exact_independent_error"]])
    target = plan["task_mask"]
    encodings = [(a, b) for a, b in product(range(1, 4), repeat=2) if a != b]
    all_pairs = 0
    for a, b in product(encodings, repeat=2):
        reads = (Read(a), Read(b))
        worlds = noiseless_worlds(reads, True, target)
        response = signed_law(worlds, noise_law(reads, kernel))
        check_replay(not any(response), True, "all two-route encodings fail under task-preserving drift")
        all_pairs += 1
    details = {}
    stable_triple = None
    for name, (reads, drift) in scenarios().items():
        row = evaluate(reads, drift, target, kernel, Fraction(1), stable_triple if name.endswith("slip") else None)
        if name == "three_routes_task_drift":
            stable_triple = row["policy"]
        details[name] = {key: str(val) if isinstance(val, Fraction) else val for key, val in row.items()
                         if key not in ("signed_law", "noise_law")}
    check_replay(all_pairs, 36, "all invertible pairs covered")
    return {"checked_two_route_pairs": all_pairs, "cases": details}


def study(plan, source, contract, plants, split, frozen=None):
    answer = {}
    for name, plant in plants.items():
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        contrasts = [mean_contrast(cells[cell]) for cell in ("negative", "positive")]
        neutral = mean_contrast(cells["neutral"])
        orientation = (1 if neutral >= 0 else -1) if frozen is None else frozen[name]["task_orientation"]
        rho = orientation * (1-2*majority_error(plan["task_votes"], neutral))
        budgets = {}
        for n in plan["body_vote_budgets"]:
            kernel = body_kernel([majority_error(n, d) for d in contrasts])
            rows = {}
            for case, (reads, drift) in scenarios().items():
                policy = frozen[name]["budgets"][str(n)][case]["policy"] if frozen is not None else None
                if case == "three_routes_fault_slip":
                    policy = rows["three_routes_task_drift"]["policy"]
                rows[case] = evaluate(reads, drift, plan["task_mask"], kernel, rho, policy)
            budgets[str(n)] = rows
        row = {"body_cells": cells, "contrasts": contrasts, "task_strength": rho,
               "task_orientation": orientation, "budgets": budgets}
        if frozen is not None:
            largest = budgets[str(max(plan["body_vote_budgets"]))]
            unchanged = ("repeat", "downstream_swap", "upstream_swap_task_drift")
            recover = ("upstream_swap", "three_routes_task_drift")
            discrepancy = max(abs(r["frozen_worst_risk"] - frozen[name]["budgets"][n][case]["frozen_worst_risk"])
                              for n, b in budgets.items() for case, r in b.items())
            row["forecast_max_absolute_risk_error"] = discrepancy
            row["gates"] = {
                "forecast": discrepancy <= plan["forecast_absolute_risk_tolerance"],
                "unresolved_remain_at_chance": all(abs(b[c]["exact_minimax_risk"]-0.5) < 2e-12
                                                  for b in budgets.values() for c in unchanged),
                "deployed_gain": all(largest[c]["frozen_worst_risk"] <= 0.5-plan["high_budget_gain_over_chance"]
                                     for c in recover),
                "fault_slip_reverses_action": largest["three_routes_fault_slip"]["frozen_worst_risk"] > 0.5+2e-12,
            }
        answer[name] = row
    return answer


def summarize(report):
    if "exact" in report:
        print("Exact:", {c: (v["exact_minimax_risk"], v["frozen_worst_risk"]) for c, v in report["exact"]["cases"].items()})
    for name, model in report["plants"].items():
        print(name, model.get("gates"), {n: {case: row["frozen_worst_risk"] for case, row in b.items()}
                                       for n, b in model["budgets"].items()})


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
        training = round_report({"protocol_sha256": digest, "exact": rational_controls(plan),
                                 "plants": study(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            summarize(training)
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "readout encoding protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen readout encoding calculation")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": study(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "readout encoding holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


if __name__ == "__main__":
    main()
