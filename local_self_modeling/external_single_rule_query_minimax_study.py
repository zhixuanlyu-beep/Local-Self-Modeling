"""Calibrate and verify the finite minimax game with one task address."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .evidence import check_replay
from .external_adaptive_probe_exponent_study import integer_shares
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .external_protected_deployment_probes_study import majority_error
from .external_task_rule_discovery_study import design
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-single-rule-query-minimax.json"
CALIBRATION = ROOT / "results/external-single-rule-query-minimax-calibration.json"
REPORT = ROOT / "results/external-single-rule-query-minimax.json"


def parity(mask):
    return 1 if mask.bit_count() % 2 == 0 else -1


def walsh(values):
    return [sum(p * parity(s & x) for x, p in enumerate(values)) for s in range(len(values))]


def convolution(a, b):
    return [sum(a[i] * b[i ^ j] for i in range(len(a))) for j in range(len(a))]


def body_kernel(error):
    return [prod(e if mask & (1 << i) else 1 - e for i, e in enumerate(error))
            for mask in range(1 << len(error))]


def corrected_risk(actual, perturbation, task_error):
    kernel = body_kernel(actual)
    chosen = body_kernel(perturbation)
    result = convolution(kernel, [q * parity(j) for j, q in enumerate(chosen)])
    # At each true address an arbitrary task can set every other entry to oppose its coefficient.
    explicit_gain = min(sum(sign * q for sign, q in zip(label, result, strict=True))
                        for label in product((1, -1), repeat=len(kernel)) if label[0] == 1)
    diagonal = prod(1 - x - y for x, y in zip(actual, perturbation, strict=True))
    l1 = prod(1 - x - y + abs(x - y) for x, y in zip(actual, perturbation, strict=True))
    check_replay(abs(float(explicit_gain - (2 * diagonal - l1))) < 1e-13,
                 True, "enumerated all task tables against the signed coefficient formula")
    return (1 - (1 - 2 * task_error) * explicit_gain) / 2


def correlated_control(spec):
    kernel = [Fraction(*part) for part in spec]
    features = walsh(kernel)
    if 0 in features:
        coefficient = Fraction(0)
        inverse = None
    else:
        inverse = [x / len(kernel) for x in walsh([1 / x for x in features])]
        check_replay(convolution(kernel, inverse), [Fraction(1)] + [Fraction(0)] * (len(kernel)-1), "exact XOR inverse")
        coefficient = 1 / sum(map(abs, inverse))
    constraints = []
    for label in product((1, -1), repeat=len(kernel)):
        if label[0] == 1:
            payoffs = [float(x) for x in convolution(kernel, label)]
            constraints.append([-x for x in payoffs] + payoffs + [1])
    size = 2*len(kernel)
    lp = linprog([0] * size + [-1], A_ub=constraints, b_ub=[0] * len(constraints),
                 A_eq=[[1] * size + [0]], b_eq=[1], bounds=[(0, None)] * size + [(-1, 1)])
    check_replay(bool(lp.success and abs(-lp.fun - float(coefficient)) < 1e-12),
                 True, "independent correlated minimax linear program")
    return {"walsh": list(map(str, features)), "inverse": None if inverse is None else list(map(str, inverse)),
            "retained_signal": str(coefficient), "zero_frequencies": [i for i, x in enumerate(features) if not x]}


def likelihood(word, strength, sign):
    p = (1 + sign*strength)/2
    return prod(p if y == 1 else 1-p for y in word)


def majority_failure(n, d):
    total = Fraction(0)
    for outcomes in product((1, -1), repeat=n):
        if sum(outcomes) <= 0:
            total += likelihood(outcomes, d, 1) * (Fraction(1, 2) if sum(outcomes) == 0 else 1)
    return total


def exact_control(plan):
    fixture = plan["rational"]
    counts = fixture["state_counts"]
    strengths = [Fraction(*entry) for entry in fixture["state_strengths"]]
    task = Fraction(*fixture["task_strength"])
    m = fixture["task_count"]
    k = len(counts)
    body_errors = [majority_failure(n, d) for n, d in zip(counts, strengths, strict=True)]
    label_error = majority_failure(m, task)
    optimal = corrected_risk(body_errors, body_errors, label_error)
    formula = (1 - (1 - 2*label_error) * prod(1 - 2*e for e in body_errors)) / 2
    check_replay(optimal, formula, "exact minimax policy upper bound")

    # Least favorable prior: body state and overall parity-rule sign are independent and uniform.
    average = Fraction(0)
    labels = list(product((1, -1), repeat=m))
    addresses = range(1 << k)
    for body in product(*(list(product((1, -1), repeat=n)) for n in counts)):
        masses = [prod(likelihood(votes, d, -1 if theta & (1 << i) else 1)
                       for i, (votes, d) in enumerate(zip(body, strengths, strict=True))) / (2 << k)
                  for theta in addresses]
        alternatives = []
        for query in addresses:
            error = Fraction(0)
            for votes in labels:
                positive = negative = Fraction(0)
                for overall in (1, -1):
                    chance = likelihood(votes, task, overall * parity(query))
                    for theta, prior in enumerate(masses):
                        if overall * parity(theta) == 1:
                            positive += prior * chance
                        else:
                            negative += prior * chance
                error += min(positive, negative)
            alternatives.append(error)
        average += min(alternatives)
    check_replay(average, formula, "exact full-transcript Bayes lower bound")
    return {"body_errors": list(map(str, body_errors)), "task_error": str(label_error),
            "optimal": str(formula), "old": str(corrected_risk(body_errors, [0] * k, label_error)),
            "correlated": {name: correlated_control(spec) for name, spec in fixture["correlated"].items()}}


def evaluate(plan, physical, contract, plants, split, frozen=None):
    rows = {}
    for name, plant in plants.items():
        laws = physical_cells(name, plant, contract[name], physical, plan[f"{split}_offsets"], split, plan)
        strength = [abs(mean_contrast(laws[cell])) for cell in ("negative", "neutral", "positive")]
        task_strength = strength[1]
        schedule = design(strength, task_strength)["selective"] if frozen is None else frozen[name]["schedule"]
        cases = {}
        for n in plan["horizons"]:
            prior_counts = integer_shares(n, schedule) if frozen is None else frozen[name]["cases"][str(n)]["counts"]
            *counts, rule_count = prior_counts
            actual = [majority_error(m, d) for m, d in zip(counts, strength, strict=True)]
            perturb = actual if frozen is None else frozen[name]["cases"][str(n)]["perturbation"]
            task_error = majority_error(rule_count, task_strength)
            cases[str(n)] = {"counts": prior_counts, "perturbation": perturb, "body_errors": actual, "task_error": task_error,
                             "frozen_corrected": corrected_risk(actual, perturb, task_error),
                             "matched_optimum": (1 - (1 - 2*task_error) * prod(1 - 2*e for e in actual)) / 2,
                             "previous": corrected_risk(actual, [0] * len(actual), task_error),
                             "fair_coin": 0.5,
                             "mismatch_stress": corrected_risk(actual, [0.5] * len(actual), task_error)}
        row = {"laws": laws, "strengths": strength, "schedule": schedule, "cases": cases}
        if frozen is not None:
            earlier = frozen[name]["cases"]
            discrepancy = max(abs(metrics[key] - earlier[n][key]) for n, metrics in cases.items()
                              for key in ("previous", "frozen_corrected", "mismatch_stress"))
            row["forecast_deviation"] = discrepancy
            row["gates"] = {"forecast": discrepancy <= plan["forecast_tolerance"],
                            "small_budget_correction": all(cases[n]["frozen_corrected"] < min(0.5, cases[n]["previous"])
                                                           for n in ("16", "64")),
                            "registered_mismatch_failure": all(r["mismatch_stress"] > 0.5 for r in cases.values())}
        rows[name] = row
    return rows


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
        training = round_report({"protocol_sha256": digest, "exact": exact_control(plan),
                                 "plants": evaluate(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print(training["exact"])
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "single rule query protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen one-address predictions")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": evaluate(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "one-address physical holdout")
    else:
        write_frozen(REPORT, report)
    print({name: (row["gates"], {n: [v["frozen_corrected"], v["previous"], v["mismatch_stress"]]
                               for n, v in row["cases"].items()}) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
