"""Bracket the finite-normal-class minimum risk by deterministic path sums."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, floor, log, prod, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import gammaln

from .evidence import check_replay
from .external_feedback_study import round_report
from .external_hidden_revocation_study import pinned
from .external_replay import check_profile_replay
from .hardware_bearing_study import write_frozen
from .paired_readout_composite_power_study import comparators
from .paired_readout_information_frontier_study import compress
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-deterministic-composite.json"
CALIBRATION = ROOT / "results/paired-readout-deterministic-composite-calibration.json"
REPORT = ROOT / "results/paired-readout-deterministic-composite.json"


def retained_paths(horizon, normals, operating, fault, tail):
    """Return atom masses after summing all orders at the same private time."""
    laws = np.vstack([normals, operating])
    log_laws = np.log(laws).T
    finals = np.vstack([normals, fault])
    count = len(laws)
    first_time = (horizon + 1) // 2
    time_count = horizon - first_time + 1
    logfactorial = gammaln(np.arange(horizon + 1) + 1)
    parts = []
    for time in range(first_time, horizon + 1):
        n = time - 1
        radius = sqrt(n * log(4 / tail) / 2)
        indices = [np.arange(max(0, floor(n * laws[:, z].min() - radius)),
                             min(n, ceil(n * laws[:, z].max() + radius)) + 1) for z in (0, 2)]
        zeros, both = np.meshgrid(*indices, indexing="ij")
        remaining = n - zeros - both
        legal = remaining >= 0
        triple = np.column_stack((zeros[legal], remaining[legal], both[legal]))
        orders = logfactorial[n] - logfactorial[triple].sum(axis=1) - log(time_count)
        masses = np.exp(triple @ log_laws + orders[:, None])
        parts.append((masses[:, None, :] * finals.T).reshape(-1, count).T.copy())
    return np.concatenate(parts, axis=1)


def support_report(array, epsilon, tail, guard):
    exact = np.concatenate([np.ones(len(array) - 1), [epsilon]])
    omitted = exact - array.sum(axis=1)
    check_replay(bool(np.all(omitted >= -guard) and np.all(omitted <= tail * exact + guard)),
                 True, "omitted support obeys the registered bound")
    return {"retained_atoms": int(array.shape[1]), "omitted_probability_or_cost": omitted.tolist(),
            "relative_mass_bound": tail, "numerical_guard": guard}


def dual_loss(weights, normals, cost, beta):
    mixture = weights @ normals
    active = mixture < cost
    dual = float(np.minimum(mixture, cost).sum() - beta * weights.sum())
    gradient = beta - normals @ active.astype(float)
    return -dual, gradient


def joint_fit(normals, cost, optimum_start, beta):
    initial = np.zeros(len(normals))
    initial[optimum_start[0]] = optimum_start[1]
    fit = minimize(dual_loss, initial, (normals, cost, beta), jac=True, method="L-BFGS-B",
                   bounds=[(0, 1 / beta)] * len(normals),
                   options={"ftol": 5e-14, "gtol": 1e-8, "maxiter": 120})
    return fit.x, {"optimizer_converged": bool(fit.success), "iterations": int(fit.nit)}


def joint_bracket(normals, cost, weights, epsilon, beta, guard):
    mixture = weights @ normals
    rejected = mixture < cost
    rejected_power = normals @ rejected.astype(float)
    rejected_cost = float(cost[rejected].sum())
    # Ignore omitted atoms in the dual overlap and always accept them in the policy.
    lower = float(np.minimum(mixture, cost).sum() - beta * weights.sum())
    maximum_rejection = float(max(rejected_power))
    # Thin rejections with a global coin to satisfy all power constraints.
    retained_fraction = min(1.0, (beta - guard) / (maximum_rejection + guard))
    upper = epsilon - retained_fraction * rejected_cost
    return {"lower": max(0.0, lower - guard), "upper": min(epsilon, upper + guard),
            "multipliers": weights.tolist(), "unthinned_maximum_rejection": maximum_rejection,
            "rejection_coin_probability": retained_fraction}


def single_bracket(normal, cost, epsilon, beta, guard):
    ratio = cost / normal
    order = np.argsort(ratio)[::-1]
    normal_cumulative = np.cumsum(normal[order])
    boundary = int(np.searchsorted(normal_cumulative, beta - guard))
    atom = order[boundary]
    weight = float(ratio[atom])
    rejected = order[:boundary]
    remaining = beta - guard - float(normal[rejected].sum())
    tie_fraction = min(1.0, max(0.0, remaining / float(normal[atom])))
    upper = epsilon - float(cost[rejected].sum()) - tie_fraction * float(cost[atom])
    lower = float(np.minimum(weight * normal, cost).sum() - weight * beta)
    return {"lower": max(0.0, lower - guard), "upper": min(epsilon, upper + guard),
            "multiplier": weight, "tie_rejection_probability": tie_fraction}


def audit_short(plan):
    horizon = 3
    half, third, sixth = Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)
    normals = [(half, third, sixth), (sixth, third, half)]
    q = (third, third, third)
    d = (Fraction(1, 18),) * 3
    beta = 0.1
    ordered = []
    for time in (2, 3):
        for path in product(range(3), repeat=time):
            mass = [prod(law[word] for word in path) / 2 for law in normals]
            submass = prod(q[word] for word in path[:-1]) * d[path[-1]] / 2
            ordered.append(mass + [submass])
    raw = np.array(ordered, dtype=float).T
    optimal = linprog(raw[-1], A_ub=-raw[:-1], b_ub=[beta - 1] * len(normals),
                      bounds=(0, 1), method="highs")
    check_replay(bool(optimal.success), True, "ordered finite primal is solvable")
    guard = plan["numerical_guard"]
    atoms = retained_paths(horizon, np.array(normals, dtype=float), np.array(q, dtype=float),
                           np.array(d, dtype=float), plan["support_tail_bound"])
    epsilon = float(sum(d))
    weights = np.full(2, 1 / 9)
    result = joint_bracket(atoms[:-1], atoms[-1], weights, epsilon, beta, guard)
    check_replay(bool(result["lower"] <= optimal.fun + guard and optimal.fun <= result["upper"] + guard),
                 True, "ordered primal lies inside the deterministic bracket")
    check_replay(bool(optimal.fun - result["lower"] < 2e-6), True, "short dual optimum")
    return {"ordered_atoms": len(ordered), "compressed_atoms": int(atoms.shape[1]),
            "ordered_optimum": float(optimal.fun), "compressed_bracket": result}


def run_split(plan, parent, split, frozen=None):
    source = pinned(parent["sources"][split])["plants"]["cartpole"]
    model = pinned(parent["sources"]["model_contract"])["plants"]["cartpole"]
    q = compress(source["operating"])
    q /= q.sum()
    fault = compress(source["terminal_failure"])
    epsilon = float(fault.sum())
    laws = comparators(q, model, {**parent, "iid_marginal_offsets": plan["marginal_offsets"], "phase_offsets": []})
    distribution = np.array([row["laws"][0] for row in laws.values()])
    tail, guard = plan["support_tail_bound"], plan["numerical_guard"]
    beta = 1 - plan["power_requirement"]
    masses = retained_paths(plan["horizon"], distribution, q, fault, tail)
    result = {"support": support_report(masses, epsilon, tail, guard),
              "normal_probabilities": distribution.tolist(), "operating_probability": q.tolist(),
              "terminal_failure_subprobability": fault.tolist()}
    normals, cost = masses[:-1], masses[-1]
    individuals = [single_bracket(law, cost, epsilon, beta, guard) for law in normals]
    strongest = max(range(len(individuals)), key=lambda i: individuals[i]["lower"])
    if frozen is None:
        weights, fit = joint_fit(normals, cost, (strongest, individuals[strongest]["multiplier"]), beta)
        result["fit"] = fit
    else:
        weights = np.array(frozen["joint"]["multipliers"])
    joint = joint_bracket(normals, cost, weights, epsilon, beta, guard)
    result.update(individuals=individuals, joint=joint, strongest_individual_index=strongest)
    highest_single_upper = max(r["upper"] for r in individuals)
    highest_single_lower = individuals[strongest]["lower"]
    result["gap"] = {
        "lower": joint["lower"] - highest_single_upper, "upper": joint["upper"] - highest_single_lower,
        "positive": joint["lower"] > highest_single_upper,
        "smaller_than_registered_tolerance": joint["upper"] - highest_single_lower < plan["null_maximum_difference"],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    parent = pinned(plan["parent_protocol"])
    if args.stage in ("calibrate", "verify"):
        computed = round_report({"protocol_sha256": digest, "short_control": audit_short(plan),
                                 "cartpole": run_split(plan, parent, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, computed)
            print(computed["cartpole"]["joint"], computed["cartpole"]["gap"])
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "deterministic composite protocol")
    if args.stage == "verify":
        # The audited L-BFGS-B and SIMD profiles shift only two fitted multipliers.
        check_profile_replay(
            computed, raw_frozen, "deterministic composite optimization",
            "da8ac256e5a1459fab549a85b0e7f5c61ca8a72c4de4ea88b751fb8db6ec1768",
            (
                "f40104d35d62c7e979ec4c8204b3d90dbf42bdf38ebe4a445c443c17a3098f04",
                "d5cd480b71ae4647f544db6794314542bba28bd5609bdd28aa7fbfc974ded67e",
            ),
            {"cartpole.joint.multipliers[]": 3.6e-11},
        )
    report = round_report({"calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "cartpole": run_split(plan, parent, "validation", frozen["cartpole"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "deterministic composite holdout")
    else:
        write_frozen(REPORT, report)
    print(report["cartpole"]["joint"], report["cartpole"]["gap"])


if __name__ == "__main__":
    main()
