"""Certify a common signed policy from labeled joint-error calibration."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .external_protected_deployment_probes_study import majority_error
from .external_single_rule_query_minimax_study import body_kernel, convolution, walsh
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-robust-error-kernel.json"
CALIBRATION = ROOT / "results/external-robust-error-kernel-calibration.json"
REPORT = ROOT / "results/external-robust-error-kernel.json"


def inverse_policy(kernel):
    spectrum = walsh(kernel)
    if any(abs(value) <= 1e-13 for value in spectrum):
        return [0] * len(kernel)
    raw = walsh([1 / value for value in spectrum])
    length = sum(abs(value) for value in raw)
    return [value / length for value in raw]


def gain(kernel, coefficients):
    adjusted = convolution(kernel, coefficients)
    return adjusted[0] - sum(abs(value) for value in adjusted[1:])


def payoff_rows(kernels):
    n = len(kernels[0])
    signs = [(1, *word) for word in product((-1, 1), repeat=n-1)]
    return [convolution(kernel, task) for kernel, task in product(kernels, signs)]


def optimal(kernels):
    payoff = np.asarray(payoff_rows(kernels), dtype=float)
    width = payoff.shape[1]
    conditions = np.c_[-payoff, payoff, np.ones(len(payoff))]
    result = linprog([0] * (2*width) + [-1], A_ub=conditions, b_ub=np.zeros(len(payoff)),
                     A_eq=[[1] * (2*width) + [0]], b_eq=[1],
                     bounds=[(0, None)] * (2*width) + [(-1, 1)], method="highs")
    if not result.success:
        raise ValueError(result.message)
    policy = result.x[:width] - result.x[width:2*width]
    dual = np.maximum(0, -result.ineqlin.marginals)
    dual /= dual.sum()
    primal = min(gain(kernel, policy) for kernel in kernels)
    upper = np.max(np.abs(dual @ payoff))
    check_replay(bool(sum(abs(policy)) <= 1 + 1e-10 and upper - primal <= 1e-8
                     and abs(result.fun + primal) <= 1e-8), True, "robust kernel primal/dual guarantee")
    return policy.tolist(), float(primal), [(i, float(w)) for i, w in enumerate(dual) if w > 1e-13]


def rational_witness(plan):
    e = Fraction(*plan["common_positive_frequency"])
    spectra = [[Fraction(1)] + [e] * 3]
    for i in range(1, 4):
        row = spectra[0].copy()
        row[i] = Fraction(1)
        spectra.append(row)
    laws = [[value/4 for value in walsh(row)] for row in spectra]
    check_replay(all(min(law) >= 0 and sum(law) == 1 for law in laws), True, "valid rational kernels")
    policy, retention, dual = optimal(laws)
    check_replay(abs(retention) < 1e-12, True, "uncertain positive spectra admit no common gain")
    rows = payoff_rows(laws)
    witness = [(i, Fraction(value).limit_denominator(10**6)) for i, value in dual]
    check_replay(sum(w for _, w in witness), Fraction(1), "exact witness mass")
    avg = [sum(w*rows[i][j] for i,w in witness) for j in range(4)]
    check_replay(avg, [Fraction(0)]*4, "exact dual obstructs all signed policies")
    one_law = [gain(law, inverse_policy(law)) for law in laws]
    check_replay(all(value > 0 for value in one_law), True, "all kernels separately invertible")
    return {"laws": [list(map(str, law)) for law in laws], "spectra": [list(map(str, row)) for row in spectra],
            "optimal_uniform_gain": retention, "single_kernel_gains": list(map(str, one_law)),
            "dual_witness": [[i, str(w)] for i, w in witness], "policy": policy}


def box_vertices(proportions, radius):
    left = [max(0, p-radius) for p in proportions]
    right = [min(1, p+radius) for p in proportions]
    n = len(left)
    vertices = set()
    for free in range(n):
        other = [j for j in range(n) if j != free]
        for limits in product((0, 1), repeat=n-1):
            row = [0.0] * n
            for i, side in zip(other, limits, strict=True):
                row[i] = right[i] if side else left[i]
            row[free] = 1 - sum(row)
            if left[free] - 1e-13 <= row[free] <= right[free] + 1e-13:
                vertices.add(tuple(row))
    if not vertices:
        raise ValueError("calibration confidence region is empty")
    return sorted(vertices)


def audit_draws(plan, kernel, wrong_law, label_error, n, rng):
    radius = sqrt(log(2 * len(kernel) / plan["alpha"]) / (2*n))
    trials = []
    tolerance = plan["certificate_tolerance"]
    for count in rng.multinomial(n, kernel, size=plan["repetitions"]):
        proportions = count / n
        vertices = box_vertices(proportions, radius)
        coefficients, uniform, _ = optimal(vertices)
        covered = max(abs(x - y) for x, y in zip(proportions, kernel, strict=True)) <= radius
        actual = gain(kernel, coefficients)
        point = float(gain(kernel, inverse_policy(proportions)))
        stress = gain(wrong_law, coefficients)
        check_replay(not bool(covered) or actual >= uniform - tolerance, True, "risk bound on the event of coverage")
        trials.append({"counts": count.tolist(), "coefficients": coefficients, "covered": bool(covered),
                       "certificate_gain": uniform, "true_gain": actual, "point_inverse_gain": point,
                       "changed_late_gain": stress, "true_worst_error": (1 - (1 - 2 * label_error)*actual)/2,
                       "certified_worst_error": (1 - (1 - 2 * label_error)*uniform)/2})
    result = {"radius": radius, "trials": trials}
    result["positive_certificates"] = sum(row["certificate_gain"] > tolerance for row in trials)
    result["covered_certificates"] = sum(row["certificate_gain"] > tolerance and row["covered"] for row in trials)
    result["covered"] = sum(row["covered"] for row in trials)
    result["changed_late_failures"] = sum(row["certificate_gain"] > tolerance and row["changed_late_gain"] <= tolerance
                                         for row in trials)
    result["point_inverse_below_chance"] = sum(row["point_inverse_gain"] < -tolerance for row in trials)
    return result


def study(plan, source, contract, plants, split, frozen=None):
    output = {}
    for index, (name, plant) in enumerate(plants.items()):
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        d = [abs(mean_contrast(cells[cell])) for cell in ("negative", "positive")]
        base = body_kernel([majority_error(plan["body_votes_per_cell"], x) for x in d])
        task_error = majority_error(plan["task_votes"], abs(mean_contrast(cells["neutral"])))
        law_samples = {name: convolution(base, [float(Fraction(*part)) for part in shock])
                       for name, shock in plan["shock_laws"].items()}
        stress = law_samples["hidden_parity_loss"]
        check_replay(abs(walsh(stress)[3]) < 1e-13 and min(walsh(stress)[1:3]) > 0,
                     True, "stress preserves marginal information and removes parity")
        cases = {}
        for case_id, (scenario, kernel) in enumerate(law_samples.items()):
            modes = {}
            for n in plan["sample_sizes"]:
                rng = np.random.default_rng(np.random.SeedSequence([plan[f"seed_{split}"], index, case_id, n]))
                modes[str(n)] = audit_draws(plan, kernel, stress, task_error, n, rng)
            cases[scenario] = {"kernel": kernel, "spectrum": walsh(kernel), "budgets": modes}
        row = {"task_error": task_error, "body_cells": cells, "cases": cases}
        if frozen is not None:
            old = frozen[name]["cases"]
            repeat = plan["repetitions"]
            largest = str(max(plan["sample_sizes"]))
            maximum_error = max(abs(metrics[key] - old[scene]["budgets"][n][key]) / repeat
                                for scene, scene_row in cases.items() for n, metrics in scene_row["budgets"].items()
                                for key in ("positive_certificates", "covered_certificates"))
            row["gates"] = {
                "forecast": maximum_error <= plan["forecast_fraction_tolerance"],
                "high_budget_nonsingular_certification": all(cases[scene]["budgets"][largest]["positive_certificates"] / repeat >= 0.9
                                                            for scene in ("independent", "shared_pair_flip")),
                "singular_never_certified": all(r["positive_certificates"] == 0
                                                for r in cases["hidden_parity_loss"]["budgets"].values()),
                "late_shock_breaks_stable_guarantee": cases["independent"]["budgets"][largest]["changed_late_failures"] >= 0.9*repeat,
            }
            row["forecast_max_fraction_error"] = maximum_error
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
        training = round_report({"protocol_sha256": digest, "exact": rational_witness(plan),
                                 "plants": study(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print(training["exact"])
            summarize(training)
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "joint calibration protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen joint calibration")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": study(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "joint calibration holdout")
    else:
        write_frozen(REPORT, report)
    summarize(report)


def summarize(report):
    for name, model in report["plants"].items():
        print(name, model.get("gates"), {case: {n: [row["positive_certificates"], row["covered"], row["point_inverse_below_chance"]]
                                                for n, row in data["budgets"].items()} for case, data in model["cases"].items()})


if __name__ == "__main__":
    main()
