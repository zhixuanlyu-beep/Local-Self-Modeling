"""Compare separate, synchronous, and mixed witness packets for refresh coverage."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import log, prod, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_refresh_coverage_study import coverage_decision
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .external_protected_deployment_probes_study import majority_error
from .external_unlabeled_self_calibration_study import sign
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-joint-witness-design.json"
CALIBRATION = ROOT / "results/external-joint-witness-design-calibration.json"
REPORT = ROOT / "results/external-joint-witness-design.json"
FULL = tuple(range(8))
EVEN = tuple(x for x in FULL if sign(7, x) == 1)
SUBSPACES = tuple(tuple(x for x in FULL if membership & (1 << x)) for membership in range(1, 256, 2)
                  if all(membership & (1 << (a ^ b)) for a, b in product(FULL, repeat=2)
                         if membership & (1 << a) and membership & (1 << b)))


def composed_mask(rows, selection):
    mask = 0
    for i, value in enumerate(rows):
        if selection & (1 << i):
            mask ^= value
    return mask


def packet_law(space, rows, errors):
    rates = [errors[mask.bit_length()-1] for mask in rows]
    bank = [[(p if y & 1 else 1-p)*(p if y & 2 else 1-p) for y in range(4)] for p in rates]
    output = []
    for outcome in product(range(4), repeat=len(rows)):
        output.append(sum(prod(component[y ^ (0 if sign(mask, u) == 1 else 3)]
                               for y, mask, component in zip(outcome, rows, bank, strict=True))
                          for u in space)/len(space))
    return output


@lru_cache
def contrasts(width):
    outcomes = tuple(product(range(4), repeat=width))
    joint = [tuple(prod(-1 if part & 1 else 1 for i, part in enumerate(y) if subset & (1 << i)) for y in outcomes)
             for subset in range(1, 1 << width)]
    repeat = [tuple(-1 if y[i] in (1, 2) else 1 for y in outcomes) for i in range(width)]
    return (*joint, *repeat)


def moments(row, width):
    return [sum(c*s for c, s in zip(row, feature, strict=True)) for feature in contrasts(width)]


def subspace_candidates(observations, radius, packets):
    must_annihilate, must_vary = set(), set()
    for estimates, rows in zip(observations, packets, strict=True):
        width = len(rows)
        number = (1 << width)-1
        biases = [sqrt(max(0, a-radius)) for a in estimates[number:]]
        for selection, emp in enumerate(estimates[:number], 1):
            direction = composed_mask(rows, selection)
            lower = prod(biases[i] for i in range(width) if selection & (1 << i))
            if abs(emp) > radius:
                must_annihilate.add(direction)
            if abs(emp)+radius < lower:
                must_vary.add(direction)
    return [list(space) for space in SUBSPACES
            if all(all(sign(w, x) == 1 for x in space) for w in must_annihilate)
            and all(any(sign(w, x) == -1 for x in space) for w in must_vary)]


def exact_controls(plan):
    errors = [Fraction(*r) for r in plan["exact_flip_rates"]]
    distances = {}
    for family in ("direct_pairs", "triple", "mixed_pairs"):
        packets = plan[family]
        distances[family] = [sum(abs(a-b) for a, b in zip(packet_law(EVEN, packet, errors),
                                                           packet_law(FULL, packet, errors), strict=True))/2
                             for packet in packets]
    check_replay(distances["direct_pairs"] == [0, 0, 0], True, "all direct pair laws identical")
    check_replay(distances["triple"][0] > 0 and any(distances["mixed_pairs"]), True,
                 "synchrony or physical mixing exposes the gap")
    check_replay(sorted(a | (b << 2) for a, b in product((x & 3 for x in EVEN), range(2))),
                 list(FULL), "shuffled third bank loses all parity information")
    spread = ((1, 2), (5, 10), (9, 14), (13, 6), (4, 8))
    covered = sorted(composed_mask(rows, select) for rows in spread for select in (1, 2, 3))
    check_replay(covered, list(range(1, 16)), "optimal five rank-two packets in four dimensions")
    return {"total_variation": {k: list(map(str, values)) for k, values in distances.items()},
            "rank_two_four_dimensional_cover": spread}


def trials_for(plan, packets, laws, effective, physical, n, rng):
    comparisons = sum(len(contrasts(len(rows))) for rows in packets)
    radius = sqrt(2*log(4*comparisons/plan["alpha"])/n)
    draws = [[rng.multinomial(n, np.asarray(p)/sum(p), size=plan["repetitions"]) for p in phase] for phase in laws]
    truth = [[moments(row, len(packet)) for packet, row in zip(packets, phase, strict=True)] for phase in laws]
    trials = []
    for repeat in range(plan["repetitions"]):
        counts = [[a[repeat].tolist() for a in phase] for phase in draws]
        estimates = [[[x/n for x in moments(row, len(packet))] for packet, row in zip(packets, phase, strict=True)]
                     for phase in counts]
        covered = all(abs(x-y) <= radius for out, ref in zip(estimates, truth, strict=True)
                      for a, b in zip(out, ref, strict=True) for x, y in zip(a, b, strict=True))
        feasible = [subspace_candidates(rows, radius, packets) for rows in estimates]
        if covered:
            check_replay(all(list(s) in space for s, space in zip(effective, feasible, strict=True)), True,
                         "covered statistical intervals retain the true effective subspaces")
        verdict = coverage_decision(*feasible)
        true_cover = set(effective[1]) <= set(effective[0])
        check_replay(not covered or verdict == "unknown" or (verdict == "covered") == true_cover, True,
                     "no wrong verdict under the aligned packet model on the coverage event")
        trials.append({"counts": counts, "intervals_cover": covered, "possible": feasible, "verdict": verdict})
    return {
        "radius": radius, "trials": trials,
        "intervals_cover": sum(t["intervals_cover"] for t in trials),
        "verdicts": {label: sum(t["verdict"] == label for t in trials) for label in ("covered", "gap", "unknown")},
        "false_physical_cover": sum(t["verdict"] == "covered" for t in trials) if physical[1] != physical[0] else 0,
    }


def study(plan, source, contract, plants, split, frozen=None):
    output = {}
    cases = {
        "direct_complete": ("direct_pairs", FULL, FULL),
        "direct_missing": ("direct_pairs", EVEN, EVEN),
        "synchronous_complete": ("triple", FULL, FULL),
        "synchronous_missing": ("triple", EVEN, EVEN),
        "mixed_complete": ("mixed_pairs", FULL, FULL),
        "mixed_missing": ("mixed_pairs", EVEN, EVEN),
        "mispaired_missing": ("triple", EVEN, FULL),
    }
    for index, (name, plant) in enumerate(plants.items()):
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        margins = [mean_contrast(cells[label]) for label in ("negative", "positive", "neutral")]
        errors = [majority_error(plan["votes_per_bank"], m) for m in margins]
        scenes = {}
        for j, (scene, (family, physical, effective)) in enumerate(cases.items()):
            packets = plan[family]
            laws = [[packet_law(s, packet, errors) for packet in packets] for s in (effective, FULL)]
            blocks = {}
            for n in plan["sample_sizes"]:
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], index, j, n]))
                blocks[str(n)] = trials_for(plan, packets, laws, (effective, FULL), (physical, FULL), n, rng)
            scenes[scene] = {"family": family, "physical_refresh": physical, "effective_refresh": effective,
                             "laws": laws, "budgets": blocks}
        check_replay(scenes["direct_complete"]["laws"], scenes["direct_missing"]["laws"], "full direct-pair alias")
        check_replay(scenes["synchronous_complete"]["laws"], scenes["mispaired_missing"]["laws"], "mispaired full alias")
        result = {"contrasts": margins, "body_cells": cells, "errors": errors, "scenes": scenes}
        if frozen is not None:
            repeats = plan["repetitions"]
            threshold = plan["high_budget_gate_fraction"] * repeats
            largest = str(max(plan["sample_sizes"]))
            high = {scene: row["budgets"][largest] for scene, row in scenes.items()}
            discrepancy = max(abs(k-frozen[name]["scenes"][scene]["budgets"][n]["verdicts"][status])/repeats
                              for scene, row in scenes.items() for n, block in row["budgets"].items()
                              for status, k in block["verdicts"].items())
            result["forecast_max_fraction_error"] = discrepancy
            result["gates"] = {
                "forecast": discrepancy <= plan["forecast_fraction_tolerance"],
                "direct_pairs_abstain": all(high[s]["verdicts"]["unknown"] == repeats
                                            for s in ("direct_complete", "direct_missing")),
                "aligned_packets_identify": all(high[f"{f}_{j}"]["verdicts"][k] >= threshold for f in ("synchronous", "mixed")
                                                for j, k in (("complete", "covered"), ("missing", "gap"))),
                "mispaired_packets_break_physical_claim": high["mispaired_missing"]["false_physical_cover"] >= threshold,
            }
        output[name] = result
    return output


def summarize(report):
    if "exact" in report:
        print("Exact packet total variation:", report["exact"]["total_variation"])
    for name, data in report["plants"].items():
        print(name, data.get("gates"), {case: {n: tuple(row["verdicts"][v] for v in ("covered", "gap", "unknown"))
                                              for n, row in scene["budgets"].items()}
                                       for case, scene in data["scenes"].items()})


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
    check_replay(frozen["protocol_sha256"], digest, "joint witness protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen joint witness design")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": study(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "joint witness holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


if __name__ == "__main__":
    main()
