"""Certify a deployment contrast from measured cells and randomized receipts."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb, floor, lcm, log, sqrt
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_diagnostic_carryover_study import simulator
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-observable-transport-certificate.json"
CALIBRATION = ROOT / "results/external-observable-transport-certificate-calibration.json"
REPORT = ROOT / "results/external-observable-transport-certificate.json"
OBSERVED = ("negative", "positive")


def design(quotas, roster, oscillation, error):
    """Fix weights and a two-sided error radius before any recorded outcome."""
    covered = [name for name, n in quotas.items() if n]
    size = sum(roster.values())
    common = lcm(*(quotas[name] for name in covered))
    denominator = size * common
    uncovered = sum(roster[name] for name, n in quotas.items() if not n) / size
    weights = {name: roster[name] / size for name in roster}
    variance = sum(weights[name]**2 / quotas[name] for name in covered)
    sampling = sqrt(2 * variance * log(2 / error)) if error is not None else 0.0
    bias = sum(weights[name] * oscillation for name in covered) + uncovered
    radius = sampling + bias
    return {"coefficients": [roster[name] * (common // quotas[name]) for name in covered],
            "denominator": denominator, "sampling_radius": sampling, "bias_radius": bias,
            "unsupported_weight": uncovered, "radius": radius, "integer_threshold": floor(radius * denominator)}


def score_lattices(quotas, specification):
    return [coefficient * (2 * np.arange(n + 1) - n)
            for n, coefficient in zip(quotas, specification["coefficients"], strict=True)]


def exact_signs(quotas, rates, specification):
    left, right = score_lattices(quotas, specification)
    cutoff = specification["integer_threshold"]
    above = np.searchsorted(right, cutoff - left, side="right")
    below = np.searchsorted(right, -cutoff - left, side="left")
    weights = binom.pmf(np.arange(quotas[0] + 1), quotas[0], rates[0])
    positive = float(weights @ binom.sf(above - 1, quotas[1], rates[1]))
    negative = float(weights @ binom.cdf(below - 1, quotas[1], rates[1]))
    return {"A": positive, "B": negative, "abstain": max(0.0, 1 - positive - negative)}


def count_signs(quotas, counts, specification):
    total = sum(a * (2 * k - n) for a, k, n in zip(specification["coefficients"], counts, quotas, strict=True))
    boundary = specification["integer_threshold"]
    positive, negative = int(np.count_nonzero(total > boundary)), int(np.count_nonzero(total < -boundary))
    return {"A": positive, "B": negative, "abstain": len(total) - positive - negative}


def short_check():
    ns, ps = (2, 3), (Fraction(2, 3), Fraction(1, 3))
    specification = {"coefficients": [3, 2], "integer_threshold": 2}
    terms = {"A": Fraction(0), "B": Fraction(0), "abstain": Fraction(0)}
    for a, b in product(range(3), range(4)):
        weight = comb(2, a) * ps[0]**a * (1 - ps[0])**(2 - a)
        weight *= comb(3, b) * ps[1]**b * (1 - ps[1])**(3 - b)
        score = 6 * a + 4 * b - 12
        terms["A" if score > 2 else "B" if score < -2 else "abstain"] += weight
    exact = exact_signs(ns, list(map(float, ps)), specification)
    check_replay(all(abs(exact[key] - float(value)) < 1e-13 for key, value in terms.items()),
                 True, "independent finite count enumeration")
    return {key: str(value) for key, value in terms.items()}


def physical_cells(name, plant, settings, source, offsets, split, plan):
    start, run, early = simulator(name, plant, settings, source, plan, split)
    coordinate = 1 if name == "cartpole" else 0
    baseline = start(0)[coordinate]
    scale = abs(start(1)[coordinate] - baseline)
    cutoff = plan["neutral_width_in_offset_units"]
    cells = {label: [] for label in ("negative", "neutral", "positive")}
    for offset in offsets:
        state = start(offset)
        reading = float(state[coordinate])
        normalized = (reading - baseline) / scale
        label = "negative" if normalized < -cutoff else "positive" if normalized > cutoff else "neutral"
        high, low = (early(run(gain, state)[0]) for gain in ("high", "low"))
        a, b = (low, high) if label == "positive" else (high, low)
        cells[label].append({"reading": reading, "offset": offset, "A": a, "B": b})
    return cells


def mean_contrast(rows):
    return mean(row["A"] - row["B"] for row in rows)


def recertification_cases(plan, learning, deployment, rng=None):
    quotas = plan["diagnostic_quotas"]
    ns = [quotas[name] for name in OBSERVED]
    probabilities = [(1 + mean_contrast(learning[name])) / 2 for name in OBSERVED]
    rosters = plan["deployment_rosters"]
    planned = {key: (roster, plan["nominal_cell_oscillation_envelope"], plan["confidence_error"], 1)
               for key, roster in rosters.items()}
    target = rosters["negative_heavy"]
    planned.update({"hidden_remap_misspecified": (target, plan["nominal_cell_oscillation_envelope"], plan["confidence_error"], -1),
                    "hidden_remap_unrestricted": (target, plan["unconstrained_cell_envelope"], plan["confidence_error"], -1),
                    "pooled": (quotas, 0, None, 1)})
    counts = None if rng is None else [rng.binomial(n, p, size=plan["validation_repetitions"]) for n, p in zip(ns, probabilities, strict=True)]
    rows = {}
    for name, (weights, omega, alpha, remap) in planned.items():
        specification = design(quotas, weights, omega, alpha)
        intended_roster = target if name == "pooled" else weights
        truth = None
        if all(not count or deployment[cell] for cell, count in intended_roster.items()):
            truth = remap * sum(n * mean_contrast(deployment[cell]) for cell, n in intended_roster.items() if n)
            truth /= sum(intended_roster.values())
        exact = exact_signs(ns, probabilities, specification)
        row = {"design": specification, "true_target_contrast": truth, "exact": exact}
        if counts is not None:
            row["counts"] = count_signs(ns, counts, specification)
        rows[name] = row
    return rows


def run_split(plan, source, contract, plants, split, forecasts=None):
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        def laws(offsets):
            return physical_cells(name, plant, contract[name], source, offsets, split, plan)
        learning = laws(plan[f"{split}_offsets"])
        deployment = laws(plan["deployment_offsets"]) if forecasts is not None else learning
        seed = np.random.default_rng(np.random.SeedSequence([plan["validation_seed"], index])) if forecasts is not None else None
        trials = recertification_cases(plan, learning, deployment, seed)
        row = {"learning_cells": learning, "deployment_cells": deployment, "cases": trials}
        if forecasts is not None:
            omega, omega_remapped = {}, {}
            for cell in OBSERVED:
                diagnostics = [row["A"] - row["B"] for row in learning[cell]]
                target = [row["A"] - row["B"] for row in deployment[cell]]
                omega[cell] = max(diagnostics + target) - min(diagnostics + target)
                stress = diagnostics + [-value for value in target]
                omega_remapped[cell] = max(stress) - min(stress)
            freeze = forecasts[name]["cases"]
            discrepancy = max(abs(value - freeze[case]["exact"][key])
                              for case, result_row in trials.items() for key, value in result_row["exact"].items())
            sample_deviation = max(abs(value - trials[case]["counts"][key] / plan["validation_repetitions"])
                                   for case, result_row in trials.items() for key, value in result_row["exact"].items())
            required = plan["minimum_nominal_right_sign_probability"]
            gates = {
                "registered_nominal_envelope": max(omega.values()) <= plan["nominal_cell_oscillation_envelope"],
                "opposite_roster_certificates": all(trials[case]["exact"][sign] >= required
                                                   for case, sign in (("negative_heavy", "A"), ("positive_heavy", "B"))),
                "unsupported_roster_abstains": trials["unseen_mass"]["exact"]["abstain"] >= 1 - 1e-12,
                "pooled_learns_wrong_sign": trials["pooled"]["exact"]["B"] >= required,
                "hidden_remap_detects_assumption_failure": trials["hidden_remap_misspecified"]["true_target_contrast"] < 0
                and min(omega_remapped.values()) > plan["nominal_cell_oscillation_envelope"]
                and trials["hidden_remap_misspecified"]["exact"]["A"] >= required
                and trials["hidden_remap_unrestricted"]["exact"]["abstain"] >= 1 - 1e-12,
                "forecast": discrepancy <= plan["maximum_forecast_probability_error"],
                "empirical_agreement": sample_deviation <= plan["maximum_empirical_probability_error"],
            }
            row.update(oscillation=omega, remapped_oscillation=omega_remapped,
                       forecast_deviation=discrepancy, empirical_deviation=sample_deviation,
                       gates=gates, accepted=all(gates.values()))
        result[name] = row
    return result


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
        training = round_report({"protocol_sha256": digest, "short_control": short_check(),
                                 "plants": run_split(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print({name: {key: row["exact"] for key, row in plant["cases"].items()}
                   for name, plant in training["plants"].items()})
            return
    raw_training = CALIBRATION.read_bytes()
    frozen = read_json(raw_training)
    check_replay(frozen["protocol_sha256"], digest, "observable transport specification")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen observable transport predictions")
    result = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_training).hexdigest(),
                           "plants": run_split(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(result, read_json(REPORT.read_bytes()), "observable transport holdout")
    else:
        write_frozen(REPORT, result)
    print({name: row["gates"] for name, row in result["plants"].items()})


if __name__ == "__main__":
    main()
