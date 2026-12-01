"""Find fault-resistant readouts with relative interventions and no true labels."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_fault_selective_interventions_study import (
    Read, compatible_masks, encoded, noise_law, noiseless_worlds, pack,
)
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .external_protected_deployment_probes_study import majority_error
from .external_single_rule_query_minimax_study import body_kernel, convolution, walsh
from .external_unlabeled_self_calibration_study import sign
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-discoverable-fault-routing.json"
CALIBRATION = ROOT / "results/external-discoverable-fault-routing-calibration.json"
REPORT = ROOT / "results/external-discoverable-fault-routing.json"


def schedules():
    rows = ((3, 2), (1, 3), (1, 2))
    return {
        "order_a": tuple(Read(r) for r in rows),
        "order_b": tuple(Read(rows[i]) for i in (1, 2, 0)),
        "downstream": tuple(Read(r, r, r) for r in rows),
    }


def noiseless_word(reads, theta, fault, path):
    return pack(encoded(r.encoding, theta ^ d) ^ encoded(r.fault_frame, fault)
                for r, d in zip(reads, path, strict=True))


def observed_laws(reads, noise, target, strength):
    # A relative task flip uses a representative with odd task parity.
    flip = next(word for word in range(4) if sign(target, word) == -1)
    drifts = tuple(d for d in range(4) if sign(target, d) == 1)
    paths = tuple(product(drifts, repeat=len(reads)))
    width = len(noise)
    paired_noise = convolution(noise, noise)
    arms = []
    for coordinate in (1, 2):
        mass = [0] * (2*width)
        for tag, fault, path in product(range(2), (0, coordinate), paths):
            shift = noiseless_word(reads, tag*flip, fault, path)
            for e, p in enumerate(paired_noise):
                mass[tag*width + (shift ^ e)] += p/(4*len(paths))
        arms.append(mass)
    anchor = [0] * (2*width)
    for truth, tag, path in product(range(2), range(2), paths):
        tag_probability = (1+sign(1, truth ^ tag)*strength)/2
        shift = noiseless_word(reads, truth*flip, 0, path)
        for e, p in enumerate(noise):
            anchor[tag*width + (shift ^ e)] += p*tag_probability/(2*len(paths))
    return (*arms, anchor)


def moments(mass):
    width = len(mass)//2
    return walsh([mass[i]-mass[i+width] for i in range(width)])


def exact_controls(plan):
    q = Fraction(1, 5)
    # Clean and confounded models have the same pair distribution when nuisance never changes.
    def pair(confounded, refresh, shift):
        row = [Fraction(0)]*8
        d_values = (0, 1) if refresh else (0,)
        for theta, u, tag, d, e, f in product(range(2), range(2), range(2), d_values, range(2), range(2)):
            first = theta ^ (u if confounded else 0) ^ shift ^ e
            other = theta ^ tag ^ ((u ^ d) if confounded else 0) ^ shift ^ f
            row[4*tag+2*first+other] += (q if e else 1-q)*(q if f else 1-q)/(8*len(d_values))
        return row

    clean, decoy = pair(False, False, 0), pair(True, False, 0)
    check_replay(clean == decoy, True, "incomplete intervention: full raw laws coincide")
    check_replay(clean == pair(False, False, 1), True, "relative labels do not orient the task")
    refreshed = pair(True, True, 0)
    gap = sum(abs(a-b) for a, b in zip(clean, refreshed, strict=True))/2
    check_replay(gap > 0, True, "refresh exposes hidden dependence")
    warnings = {}
    for name, reads in schedules().items():
        kernel = body_kernel([Fraction(1, 4), Fraction(1, 8)])
        noise = noise_law(reads, kernel)
        first, second, anchor = map(moments, observed_laws(reads, noise, plan["task_mask"], Fraction(1, 4)))
        accepted = [i for i in range(1, len(noise)) if first[i] > 0 and second[i] > 0 and anchor[i] != 0]
        warnings[name] = {"accepted": accepted, "first_only": [i for i in range(1, len(noise))
                                                               if first[i] > 0 and anchor[i] != 0]}
    return {"equivalent_without_refresh": list(map(str, clean)), "refresh_total_variation": str(gap),
            "routing": warnings}


def select(observed, radius, rho, active_arms):
    anchor = observed[2]
    candidates = ((min(observed[j][w] for j in active_arms)-radius, -w)
                  for w in range(1, len(anchor)) if abs(anchor[w]) > radius)
    lower, chosen = max(candidates, default=(0, 0))
    if lower <= 0:
        return None, 0, 0.5
    w = -chosen
    return w, 1 if anchor[w] > 0 else -1, (1-rho*sqrt(lower))/2


def replay_decision(decision, true_mask_set, noise_spectrum, rho):
    w, orientation, bound = decision
    if w is None:
        worst = 0.5
    elif w in true_mask_set:
        worst = (1-rho*orientation*noise_spectrum[w])/2
    else:
        worst = (1+rho*abs(noise_spectrum[w]))/2
    return {"mask": w, "orientation": orientation, "risk_bound": bound, "worst_risk": worst}


def trials_for(plan, laws, n, rng, rho, noise, valid):
    radius = sqrt(2*log(2*3*(len(noise)-1)/plan["alpha"])/n)
    draws = [rng.multinomial(n, np.asarray(p)/sum(p), size=plan["repetitions"]) for p in laws]
    truth = [moments(p) for p in laws]
    spectrum = walsh(noise)
    trials = []
    for raw in zip(*draws, strict=True):
        counts = [c.tolist() for c in raw]
        observed = [[x/n for x in moments(c)] for c in counts]
        covered = all(abs(x-y) <= radius for estimated, exact in zip(observed, truth, strict=True)
                      for x, y in zip(estimated[1:], exact[1:], strict=True))
        full = replay_decision(select(observed, radius, rho, (0, 1)), valid, spectrum, rho)
        incomplete = replay_decision(select(observed, radius, rho, (0,)), valid, spectrum, rho)
        check_replay(not covered or full["worst_risk"] <= full["risk_bound"]+2e-12,
                     True, "a covered full-span decision meets the risk bound")
        trials.append({"counts": counts, "covered": covered, "full": full, "one_arm": incomplete})
    return {"radius": radius, "trials": trials,
            "issued": sum(t["full"]["mask"] is not None for t in trials),
            "correct": sum(t["full"]["worst_risk"] < 0.5-1e-12 for t in trials),
            "covered": sum(t["covered"] for t in trials),
            "one_arm_worse": sum(t["one_arm"]["worst_risk"] > 0.5+1e-12 for t in trials)}


def study(plan, source, contract, plants, split, frozen=None):
    output = {}
    target = plan["task_mask"]
    for index, (name, plant) in enumerate(plants.items()):
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        body = [mean_contrast(cells[cell]) for cell in ("negative", "positive")]
        kernel = body_kernel([majority_error(plan["body_votes_per_cell"], d) for d in body])
        rho = 1-2*majority_error(plan["task_votes"], mean_contrast(cells["neutral"]))
        check_replay(rho > 0, True, "pre-existing task comparator retains its orientation")
        layouts = {}
        for scene_index, (scene, reads) in enumerate(schedules().items()):
            noise = noise_law(reads, kernel)
            valid = compatible_masks(noiseless_worlds(reads, True, target), len(noise))
            laws = observed_laws(reads, noise, target, plan["anchor_strength_fraction"]*rho)
            first, second, _ = map(moments, laws)
            expected = [w for w in range(1, len(noise)) if min(first[w], second[w]) > 1e-12]
            check_replay(expected, valid, "full refresh and direct deployment enumerate the same masks")
            blocks = {}
            for n in plan["sample_sizes"]:
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], index, scene_index, n]))
                blocks[str(n)] = trials_for(plan, laws, n, rng, rho, noise, valid)
            layouts[scene] = {"valid_masks": valid, "noise": noise, "laws": laws, "budgets": blocks}
        result = {"body_cells": cells, "contrasts": body, "task_strength": rho, "layouts": layouts}
        if frozen is not None:
            repeat = plan["repetitions"]
            largest = str(max(plan["sample_sizes"]))
            working = [layouts[scene]["budgets"][largest] for scene in ("order_a", "order_b")]
            discrepancy = max(abs(row["issued"]-frozen[name]["layouts"][scene]["budgets"][n]["issued"])/repeat
                              for scene, layout in layouts.items() for n, row in layout["budgets"].items())
            result["forecast_max_fraction_error"] = discrepancy
            gate = plan["high_budget_correct_fraction"]
            result["gates"] = {
                "forecast": discrepancy <= plan["forecast_fraction_tolerance"],
                "discover_both": all(row["correct"]/repeat >= gate for row in working),
                "downstream_rejected": all(row["issued"] == 0 for row in layouts["downstream"]["budgets"].values()),
                "one_arm_can_mislead": all(row["one_arm_worse"]/repeat >= gate for row in working),
            }
        output[name] = result
    return output


def summarize(report):
    if "exact" in report:
        print("Exact:", report["exact"])
    for name, data in report["plants"].items():
        print(name, data.get("gates"), {scene: {n: (r["issued"], r["correct"], r["one_arm_worse"], r["covered"])
                                              for n, r in layout["budgets"].items()}
                                       for scene, layout in data["layouts"].items()})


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
    check_replay(frozen["protocol_sha256"], digest, "fault routing protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen fault routing experiment")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": study(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "fault routing holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


if __name__ == "__main__":
    main()
