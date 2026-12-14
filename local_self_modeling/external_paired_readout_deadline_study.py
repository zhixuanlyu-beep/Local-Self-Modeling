"""Replay a finite-time cross-moment envelope and an information lower bound."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations_with_replacement
from math import log, log1p
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .evidence import check_replay
from .external_curve_certification_study import summarize
from .external_feedback_study import load_plants, round_report
from .external_float import fused_dot
from .external_hidden_revocation_study import pinned
from .external_paired_readouts_study import (
    ORDINARY, STRESS, WORDS, joint_laws, moments, pair, physical_laws, sample_records,
)
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-paired-readout-deadline.json"
CALIBRATION = ROOT / "results/external-paired-readout-deadline-calibration.json"
REPORT = ROOT / "results/external-paired-readout-deadline.json"
POLICIES = ("original", "envelope")


def max_variance(mean, low, high, diameter):
    width = min(diameter, high - low)
    shorter_side = np.minimum(width / 2, np.minimum(mean - low, high - mean))
    return shorter_side * (width - shorter_side)


def envelope(mean, settings):
    low, high = settings["restored_rate_interval"]
    return mean**2 + settings["covariance_bound"] + max_variance(mean, low, high, settings["drift_bound"])


def mgf_on_envelope(mean, settings, exponents):
    both = envelope(mean, settings)
    return (1 - 2 * mean + both) * exponents[:, 0] + (mean - both) * (
        exponents[:, 1] + exponents[:, 2]) + both * exponents[:, 3]


def audit_geometry():
    lo, hi, width = Fraction(1, 4), Fraction(3, 4), Fraction(1, 4)
    values = [lo + Fraction(i, 32) for i in range(17)]
    checked = 0
    for path in combinations_with_replacement(values, 4):
        if path[-1] - path[0] > width:
            continue
        mean = sum(path) / len(path)
        v = sum((p - mean)**2 for p in path) / len(path)
        check_replay(bool(v <= max_variance(mean, lo, hi, width)), True, "exact finite path upper envelope")
        checked += 1
    for mean in values:
        lower = max(lo, min(mean - width / 2, hi - width))
        upper = lower + width
        high_weight = (mean - lower) / width
        variance = (1 - high_weight) * (lower - mean)**2 + high_weight * (upper - mean)**2
        check_replay(max_variance(mean, lo, hi, width), variance, "sharp width-constrained variance")
    return checked


def score_for_check(counts, times, settings, beta_mean, multiplier):
    means = (counts[:, 1] + counts[:, 2] + 2 * counts[:, 3]) / (2 * times)
    low, high = settings["restored_rate_interval"]
    radius = np.sqrt(log(2 / beta_mean) / (2 * times))
    left, right = np.clip(means - radius, low, high), np.clip(means + radius, low, high)
    compatible = (means + radius >= low) & (means - radius <= high)
    center = (low + high) / 2
    scores = np.array([(x - center) * (y - center) for x, y in WORDS])
    weights = multiplier / np.sqrt(times)
    exponents = np.exp(weights[:, None] * scores)
    mgf = np.maximum(mgf_on_envelope(left, settings, exponents), mgf_on_envelope(right, settings, exponents))
    log_evidence = weights * (counts @ scores) - times * np.log(mgf)
    return compatible, log_evidence


def compare(horizon, joint, seed, settings, prior, plan):
    n = plan["repetitions"]
    times, counts, end = sample_records(horizon, joint, seed, n)
    first = (counts[:, 2] + counts[:, 3]) / times
    means = (counts[:, 1] + counts[:, 2] + 2 * counts[:, 3]) / (2 * times)
    cross = counts[:, 3] / times
    low, high = settings["restored_rate_interval"]
    original_margin = prior["moment_margin_in_sqrt_h"] / np.sqrt(horizon)
    variance_allowance = settings["drift_bound"]**2 / 4 + settings["covariance_bound"]
    original = (low - original_margin <= first) & (first <= high + original_margin) & (
        np.abs(cross - means**2) <= variance_allowance + original_margin)
    beta_cross = plan["cross_moment_error_budget"]
    compatible, log_evidence = score_for_check(
        counts, times, settings, plan["mean_error_budget"], plan["lambda_times_sqrt_t"])
    tightened = compatible & (log_evidence <= log(1 / beta_cross))
    failed = end >= 4
    return {policy: summarize(accept, failed, n, prior["interval_z"])
            for policy, accept in zip(POLICIES, (original, tightened), strict=True)}


def binary_kl_lower(power, budget):
    if power <= 0:
        return 0.0
    if power >= 1:
        return float(np.exp(-budget))

    def divergence(log_probability):
        return power * (log(power) - log_probability) + (1 - power) * (
            log1p(-power) - log1p(-float(np.exp(log_probability))))

    bottom = -740.0
    if divergence(bottom) <= budget:
        return 0.0
    return float(np.exp(brentq(lambda x: divergence(x) - budget, bottom, log(power))))


def inspection_lower_bound(joint, settings, plan):
    operating = joint.sum(axis=0)
    mean = moments(operating)["first"]
    low, high = settings["restored_rate_interval"]
    if not low <= mean <= high:
        raise ValueError("failed mixture is outside the registered null mean envelope")
    eta = settings["covariance_bound"]
    if eta > min(low * (1 - low), high * (1 - high)):
        raise ValueError("the registered upper envelope may not be attainable")
    width = min(settings["drift_bound"], high - low)
    bottom = max(low, min(mean - width / 2, high - width))
    top = bottom + width
    weight = (mean - bottom) / width
    correlation = np.array([eta, -eta, -eta, eta])
    restored = (1 - weight) * pair(bottom, bottom) + weight * pair(top, top) + correlation
    check_replay(bool(abs(restored[-1] - envelope(mean, settings)) < 1e-12), True, "null reaches the envelope")
    # Round once per term: the long horizon magnifies ulps in the four-outcome KL.
    prefix_kl = fused_dot(restored, np.log(restored / operating))
    beta = plan["mean_error_budget"] + plan["cross_moment_error_budget"]
    rows = {}
    for horizon in plan["oracle_lower_bound_horizons"]:
        first = (horizon + 1) // 2
        budget = ((first + horizon) / 2 - 1) * prefix_kl
        conditional = [binary_kl_lower(1 - beta / probability, budget) for probability in restored]
        rows[str(horizon)] = {"expected_prefix_kl": budget, "conditional_acceptance_lower": conditional,
                              "false_at_issuance_lower": fused_dot(joint[1], conditional)}
    return {"null_endpoints": [bottom, top], "upper_endpoint_probability": weight,
            "null_pairs": restored.tolist(), "protected_pairs": operating.tolist(), "kl_per_block": prefix_kl,
            "cross_moment_excess": float(operating[-1] - restored[-1]), "horizons": rows}


def checks(name, output, frozen, plan):
    evaluations = output["evaluation"]
    primary = evaluations[str(plan["primary_horizon"])]
    forecast_error = max(abs(row[p][metric] - frozen["evaluation"][h][world][p][metric]) / plan["repetitions"]
                         for h, worlds in evaluations.items() for world, row in worlds.items() for p in POLICIES
                         for metric in ("published", "false"))
    matched_error = abs(output["rates"]["matched"] - output["moments"]["split_fault"]["first"])
    gates = {
        "matched_marginal": matched_error <= plan["maximum_matched_marginal_error"],
        "healthy_power": all(row["envelope"]["publication_interval"][0] >= plan["minimum_normal_power"]
                             for worlds in evaluations.values() for world, row in worlds.items()
                             if world in ORDINARY + STRESS),
        "primary_protected_risk": primary["protected_fault"]["envelope"]["false_interval"][1] <= plan["maximum_primary_risk"],
        "primary_split_risk": primary["split_fault"]["envelope"]["false_interval"][0] >= plan["minimum_split_risk"],
        "forecast_accuracy": forecast_error <= plan["maximum_forecast_error"],
    }
    if name == "cartpole":
        gates["original_cartpole_stress"] = primary["protected_fault"]["original"]["false_interval"][0] >= plan[
            "minimum_original_cartpole_risk"]
    return gates, forecast_error


def replay(plan, prior, source, contract, plants, split, frozen=None):
    design = {**prior, **plan}
    result = {}
    for i, (name, plant) in enumerate(plants.items()):
        locked = None if frozen is None else frozen["plants"][name]
        if locked is not None and "failure" in locked:
            result[name] = locked
            continue
        try:
            gains, rates, offsets = physical_laws(name, plant, source, contract, design, split, locked)
            laws = joint_laws(rates, offsets["middle"], prior["failure_probability"], prior["duplicate_probability"])
            settings = prior["plants"][name]
            clock = pinned(source["plants"][name]["clock_protocol"])["plants"][name]
            row = {"gains": gains, "rates": rates, "offset_rates": offsets,
                   "elapsed_cap_seconds_per_block_excluding_reset": 2 * clock["cap"] * clock["clock_seconds"],
                   "moments": {key: moments(law.sum(axis=0)) for key, law in laws.items()},
                   "information_control": inspection_lower_bound(laws["protected_fault"], settings, plan),
                   "evaluation": {str(h): {
                       key: compare(h, law, plan[f"{split}_seed"] + 1000 * i + 100 * j + k, settings, prior, plan)
                       for k, (key, law) in enumerate(laws.items())} for j, h in enumerate(plan["horizons"])}}
            if locked is not None:
                gates, error = checks(name, row, locked, plan)
                row.update(gates=gates, accepted=all(gates.values()), largest_absolute_forecast_error=error)
            result[name] = row
        except ValueError as error:
            result[name] = {"failure": str(error)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    prior = pinned(plan["prior_protocol"])
    source = pinned(prior["physical_source"])
    contract = pinned(source["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        training = round_report({"protocol_sha256": digest, "rational_paths_checked": audit_geometry(),
                                 "plants": replay(plan, prior, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print({name: row.get("failure", row.get("gains")) for name, row in training["plants"].items()})
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "envelope protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "envelope calibration replay")
    report = round_report({"calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "plants": replay(plan, prior, source, contract, plants, "validation", frozen)})
    if args.stage == "verify":
        check_replay(read_json(REPORT.read_bytes()), report, "envelope holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
