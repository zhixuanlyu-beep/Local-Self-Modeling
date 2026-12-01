"""Extend a finite-grid risk certificate using one lawful adaptive process."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import log, prod, sqrt
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .evidence import check_replay
from .external_feedback_study import round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .paired_readout_adaptive_restoration_study import backward, finite_policy, signature
from .paired_readout_composite_power_study import two_point_law
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-adaptive-certificate.json"
CALIBRATION = ROOT / "results/paired-readout-adaptive-certificate-calibration.json"
REPORT = ROOT / "results/paired-readout-adaptive-certificate.json"


def law_kernels(input_plan):
    band = input_plan["rate_band"]
    eta = input_plan["conditional_covariance"]
    return np.array([two_point_law(rate, band, eta) for rate in band])


def sample_at_check(rng, count, horizon, kernels, selector):
    """Track the ordered likelihood even though the selector uses counts."""
    check = rng.integers((horizon + 1) // 2, horizon + 1, size=count)
    zero = np.zeros(count, dtype=int)
    both = np.zeros_like(zero)
    log_path = np.zeros(count)
    at_check = np.empty((count, 3), dtype=int)
    terminal = np.empty(count, dtype=int)
    probability = np.empty(count)
    cutoff = np.cumsum(kernels, axis=1)
    log_kernel = np.log(kernels)
    for n in range(horizon):
        index = zero * (n + 1) - zero * (zero - 1) // 2 + both
        source = selector[n][index].astype(int)
        u = rng.random(count)
        symbol = (u >= cutoff[source, 0]).astype(int) + (u >= cutoff[source, 1])
        log_path += log_kernel[source, symbol]
        current = check == n + 1
        at_check[current, 0] = zero[current]
        at_check[current, 1] = n - zero[current] - both[current]
        at_check[current, 2] = both[current]
        terminal[current] = symbol[current]
        probability[current] = log_path[current]
        zero += symbol == 0
        both += symbol == 2
    return at_check, terminal, probability


def log_residual(prefix, terminal, log_adaptive, references, weights, q, fault):
    """Log of (C-S)_+/P_A. Private inspection factors cancel."""
    active = weights > 0
    log_ref = np.log(references[active])
    log_s = logsumexp(prefix @ log_ref.T + log_ref.T[terminal] + np.log(weights[active]), axis=1)
    log_c = prefix @ np.log(q) + np.log(fault[terminal])
    gap = log_s - log_c
    output = np.full(len(terminal), -np.inf)
    keep = gap < 0
    output[keep] = log_c[keep] - log_adaptive[keep] + np.log(-np.expm1(gap[keep]))
    return output


def controls():
    r0 = (Fraction(2, 5), Fraction(1, 5), Fraction(2, 5))
    r1 = (Fraction(1, 5), Fraction(1, 5), Fraction(3, 5))
    q = (Fraction(1, 3),) * 3
    fault = (Fraction(1, 12), Fraction(1, 30), Fraction(1, 20))
    weights = (Fraction(1, 5), Fraction(1, 7))
    adapted_weight = Fraction(1, 9)
    residues, c_values, s_values, a_values = [], [], [], []
    for path in product(range(3), repeat=3):
        chosen = [r1 if prefix and prefix[-1] == 2 else r0 for prefix in ((), path[:1], path[:2])]
        a = prod((3 * r0[x] + row[x]) / 4 for x, row in zip(path, chosen, strict=True))
        c = prod(q[x] for x in path[:-1]) * fault[path[-1]]
        s = sum(w * prod(r[x] for x in path) for w, r in zip(weights, (r0, r1), strict=True))
        counts = np.array([[path[:-1].count(x) for x in range(3)]])
        log_a = sum(log(float((3 * r0[x] + row[x]) / 4)) for x, row in zip(path, chosen, strict=True))
        tested = log_residual(counts, np.array([path[-1]]), np.array([log_a]),
                              np.array([r0, r1], dtype=float), np.array(weights, dtype=float),
                              np.array(q, dtype=float), np.array(fault, dtype=float))
        increment = min(adapted_weight * a, max(Fraction(), c - s))
        residues.append(increment)
        c_values.append(c)
        s_values.append(s)
        a_values.append(a)
        observed = float(np.exp(np.minimum(log(float(adapted_weight)), tested))[0])
        check_replay(abs(observed * float(a) - float(increment)) < 1e-14, True, "exact adaptive path increment")
    baseline = sum(min(c, s) for c, s in zip(c_values, s_values, strict=True))
    expanded = sum(min(c, s + adapted_weight * a) for c, s, a in zip(c_values, s_values, a_values, strict=True))
    check_replay(expanded - baseline, sum(residues), "exact overlap increment identity")
    check_replay(sum(a_values), Fraction(1), "adaptive short path normalization")
    check_replay(sum(residues) > 0, True, "positive rational overlap control")
    return {"paths": len(residues), "overlap_increment": str(sum(residues))}


def residual_samples(plan, adaptive_plan, row, selector, fraction, seed, count):
    q = np.array(row["operating_probability"])
    fault = np.array(row["terminal_failure_subprobability"])
    references = np.array(row["normal_probabilities"])
    weights = np.array(row["joint"]["multipliers"])
    marginal = float(q[2] + q[1] / 2 + adaptive_plan["comparison_mean_offset"])
    stationary = two_point_law(marginal, adaptive_plan["rate_band"], adaptive_plan["conditional_covariance"])
    softened = (1 - fraction) * stationary + fraction * law_kernels(adaptive_plan)
    rng = np.random.default_rng(seed)
    results = []
    for start in range(0, count, 8192):
        prefix, terminal, log_a = sample_at_check(rng, min(8192, count - start), plan["horizon"], softened, selector)
        results.append(log_residual(prefix, terminal, log_a, references, weights, q, fault))
    return np.concatenate(results)


def estimate(residual, weight, beta, error):
    average = float(np.exp(np.minimum(log(weight), residual)).mean())
    margin = weight * sqrt(log(1 / error) / (2 * len(residual)))
    return {"estimate": average - beta * weight, "one_sided_lower": average - beta * weight - margin,
            "hoeffding_margin": margin, "paths": len(residual),
            "mass_of_positive_residual": float(np.isfinite(residual).mean())}


def train(plan, adaptive_plan, row, selector):
    beta = 1 - plan["power_requirement"]
    fits = []
    for i, fraction in enumerate(plan["adaptation_fractions"]):
        residual = residual_samples(plan, adaptive_plan, row, selector, fraction,
                                    plan["training_seed"] + i, plan["training_paths"])
        for weight in plan["dual_weights"]:
            fits.append({"fraction": fraction, "weight": weight,
                         **estimate(residual, weight, beta, (1 - plan["coverage"]) /
                                    (len(plan["adaptation_fractions"]) * len(plan["dual_weights"])))})
    best = max(fits, key=lambda x: x["one_sided_lower"])
    return fits, {"fraction": best["fraction"], "weight": best["weight"]}


def evaluate(plan, adaptive_plan, row, selector, fixed, seed):
    beta = 1 - plan["power_requirement"]
    residual = residual_samples(plan, adaptive_plan, row, selector, fixed["fraction"], seed, plan["evaluation_paths"])
    increment = estimate(residual, fixed["weight"], beta, 1 - plan["coverage"])
    previous = row["joint"]
    new_lower = previous["lower"] + max(0, increment["one_sided_lower"])
    return {"increment": increment, "previous_lower": previous["lower"],
            "finite_grid_feasible_upper": previous["upper"], "new_adaptive_lower": new_lower,
            "exceeds_finite_grid_optimum": new_lower > previous["upper"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    adaptive = pinned(plan["inputs"]["adaptive_protocol"])
    expected = pinned(plan["inputs"]["adaptive_calibration"])
    finite_protocol = pinned(adaptive["inputs"]["finite_protocol"])
    training = pinned(adaptive["inputs"]["finite_training"])["cartpole"]
    _, selector = backward(plan["horizon"], law_kernels(adaptive), finite_policy(training, finite_protocol))
    selector_digest = signature(selector)
    check_replay(selector_digest, expected["policies"]["finite_grid"]["selector_sha256"],
                 "reconstruct frozen normal selector")

    if args.stage in ("calibrate", "verify"):
        fits, fixed = train(plan, adaptive, training, selector)
        calibration = round_report({"protocol_sha256": digest, "selector_sha256": selector_digest, "control": controls(),
                                    "training_candidates": fits, "frozen_candidate": fixed, "forecast":
                                    evaluate(plan, adaptive, training, selector, fixed, plan["calibration_seed"])})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, calibration)
            print(calibration["frozen_candidate"], calibration["forecast"])
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(digest, frozen["protocol_sha256"], "adaptive risk protocol")
    check_replay(selector_digest, frozen["selector_sha256"], "adaptive selector freeze")
    if args.stage == "verify":
        check_replay(calibration, frozen, "adaptive certificate calibration")
    held = pinned(adaptive["inputs"]["finite_validation"])["cartpole"]
    result = round_report({"calibration_sha256": sha256(raw_frozen).hexdigest(), "frozen_candidate": frozen["frozen_candidate"],
                           "held_out": evaluate(plan, adaptive, held, selector, frozen["frozen_candidate"],
                                                plan["validation_seed"])})
    if args.stage == "verify":
        check_replay(result, read_json(REPORT.read_bytes()), "adaptive risk holdout")
    else:
        write_frozen(REPORT, result)
    print(result["held_out"])


if __name__ == "__main__":
    main()
