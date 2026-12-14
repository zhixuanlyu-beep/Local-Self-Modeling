"""Bound current-issuance risk under several admissible restored processes."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import log, prod, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .evidence import check_replay
from .external_feedback_study import round_report
from .external_hidden_revocation_study import pinned
from .external_replay import check_profile_replay
from .hardware_bearing_study import write_frozen
from .paired_readout_information_frontier_study import compress
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-composite-power.json"
CALIBRATION = ROOT / "results/paired-readout-composite-power-calibration.json"
REPORT = ROOT / "results/paired-readout-composite-power.json"
FAMILIES = ("matched", "iid", "iid_and_phased")


def endpoint_band(mean, low, high, width):
    left = max(low, min(mean - width / 2, high - width))
    return left, left + width


def two_point_law(mean, band, eta):
    low, high = band
    if not low - 1e-12 <= mean <= high + 1e-12:
        raise ValueError("registered mean is outside the restored-rate band")
    fraction = (mean - low) / (high - low)
    cross = (1 - fraction) * low**2 + fraction * high**2 + eta
    return np.array([1 - 2 * mean + cross, 2 * (mean - cross), cross])


def comparators(operating, settings, plan):
    mean = float(operating[1] / 2 + operating[2])
    low, high = settings["restored_rate_interval"]
    eta = settings["covariance_bound"]
    width = min(settings["drift_bound"], high - low)
    if not 0 < width or not eta <= min(low * (1 - low), high * (1 - high)):
        raise ValueError("registered endpoint covariance is inadmissible")
    result = {}
    for i, offset in enumerate(plan["iid_marginal_offsets"]):
        target = mean + offset
        band = endpoint_band(target, low, high, width)
        law = two_point_law(target, band, eta)
        result[f"iid_{i}"] = {"laws": np.array([law, law]), "band": band, "means": [target, target]}
    band = endpoint_band(mean, low, high, width)
    for i, offsets in enumerate(plan["phase_offsets"]):
        levels = [mean + offset for offset in offsets]
        result[f"phased_{i}"] = {"laws": np.array([two_point_law(target, band, eta) for target in levels]),
                                "band": band, "means": levels}
    for row in result.values():
        check_replay(bool(np.all(row["laws"] > 0)), True, "strictly positive comparator support")
        check_replay(bool(np.all(abs(row["laws"].sum(axis=1) - 1) < 1e-12)), True, "comparator normalizes")
    return result


def log_path_laws(first, second, terminal, after, laws, ends):
    path_scores = first @ np.log(laws[:, 0, :]).T + second @ np.log(laws[:, 1, :]).T
    return path_scores + np.log(ends).transpose(1, 2, 0)[after, terminal]


def proposal_counts(rng, n, laws, ends, plan):
    h = plan["horizon"]
    time = rng.integers((h + 1) // 2, h + 1, size=n)
    boundary = plan["phase_boundary"]
    first_size = np.minimum(time - 1, boundary)
    after = (time > boundary).astype(int)
    states = np.where(rng.random(n) < 0.5, len(laws) - 1, rng.integers(len(laws) - 1, size=n))
    first = np.empty((n, 3), dtype=int)
    second = np.empty_like(first)
    terminal = np.empty(n, dtype=int)
    for world, world_laws in enumerate(laws):
        use = states == world
        first[use] = rng.multinomial(first_size[use], world_laws[0])
        second[use] = rng.multinomial(time[use] - 1 - first_size[use], world_laws[1])
        for phase in (0, 1):
            candidate = use & (after == phase)
            terminal[candidate] = rng.choice(3, size=int(candidate.sum()), p=ends[world, phase])
    return first, second, terminal, after


def weighted_densities(rng, n, observations, operating, terminal_fault, plan):
    failure = float(terminal_fault.sum())
    laws = np.array([row["laws"] for row in observations.values()] + [np.array([operating, operating])])
    ends = laws.copy()
    ends[-1, :] = terminal_fault / failure
    counts = proposal_counts(rng, n, laws, ends, plan)
    logs = log_path_laws(*counts, laws, ends)
    log_normal = logsumexp(logs[:, :-1], axis=1) - log(len(laws) - 1)
    base = np.logaddexp(log_normal, logs[:, -1]) - log(2)
    restored = np.exp(logs[:, :-1] - base[:, None])
    false = failure * np.exp(logs[:, -1] - base)
    check_replay(bool(np.max(false) <= 2 * failure + 1e-12), True, "bounded overlap proposal")
    return restored, false


def fit_multipliers(restored, false, ids, matched, beta):
    density = np.ascontiguousarray(restored[:, ids])
    initial = np.zeros(len(ids))
    initial[ids.index(matched)] = 0.3

    def loss(weights):
        mixture = density @ weights
        active = mixture < false
        overlap = np.minimum(mixture, false).mean()
        gradient = beta - density[active].sum(axis=0) / len(density)
        return beta * weights.sum() - overlap, gradient

    fit = minimize(loss, initial, jac=True, method="L-BFGS-B",
                   bounds=[(0, 1 / beta)] * len(ids), options={"maxiter": 350, "ftol": 1e-13, "gtol": 1e-7})
    weights = np.zeros(restored.shape[1])
    weights[ids] = fit.x
    return {"weights": weights.tolist(), "training_certificate": float(-fit.fun),
            "optimizer_converged": bool(fit.success), "iterations": int(fit.nit)}


def integrate(seed, observations, operating, fault, fits, plan):
    rng = np.random.default_rng(seed)
    weights = np.array([fits[name]["weights"] for name in FAMILIES])
    n = plan["evaluation_repetitions"]
    mass = np.zeros(len(weights))
    beta = plan["miss_budget"]
    for start in range(0, n, 65536):
        restored, false = weighted_densities(rng, min(65536, n - start), observations, operating, fault, plan)
        mass += np.minimum(restored @ weights.T, false[:, None]).sum(axis=0)
    estimates = mass / n - beta * weights.sum(axis=1)
    # Two tails for each of three certificates in both plants.
    radius = 2 * float(fault.sum()) * sqrt(log(12 / plan["familywise_error"]) / (2 * n))
    return {name: {"estimate": float(value), "lower": float(value - radius), "upper": float(value + radius),
                   "hoeffding_radius": radius} for name, value in zip(FAMILIES, estimates, strict=True)}


def short_control():
    left, right = (Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4))
    cost = (Fraction(1, 8), Fraction(1, 8))
    beta = Fraction(1, 10)

    def evaluate(normals, weights):
        p = [sum(w * law[s] for w, law in zip(weights, normals, strict=True)) for s in range(2)]
        return sum(min(a, b) for a, b in zip(p, cost, strict=True)) - beta * sum(weights)

    single = evaluate([left], [Fraction(1, 2)])
    composite = evaluate([left, right], [Fraction(1, 8)] * 2)
    check_replay(single, Fraction(1, 5), "one-law optimum")
    check_replay(composite, Fraction(9, 40), "two-law exact optimum and feasible primal")
    q = (Fraction(1, 5), Fraction(3, 10), Fraction(1, 2))
    rs = [(Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)), (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))]
    d = (Fraction(1, 2), Fraction(3, 10), Fraction(1, 5))
    full_laws = np.array([rs, [q, q]], dtype=float)
    endings = np.array([rs, [d, d]], dtype=float)
    for word in product(range(3), repeat=4):
        first = np.array([[word[:2].count(i) for i in range(3)]])
        second = np.array([[int(word[2] == i) for i in range(3)]])
        evaluated = np.exp(log_path_laws(first, second, np.array([word[3]]), np.array([1]), full_laws, endings)[0])
        exact = [prod(rs[i // 2][z] for i, z in enumerate(word)),
                 prod(q[z] for z in word[:-1]) * d[word[-1]]]
        check_replay(bool(np.max(abs(evaluated - np.array(exact, dtype=float))) < 1e-14),
                     True, "ordered phase likelihood")
    return {"single_optimum": str(single), "composite_optimum": str(composite), "paths_checked": 81}


def split_run(plan, split, source, model_contract, frozen=None):
    results = {}
    for index, (name, record) in enumerate(source.items()):
        operating = compress(record["operating"])
        fault = compress(record["terminal_failure"])
        normals = comparators(operating, model_contract["plants"][name], plan)
        keys = list(normals)
        matched = plan["iid_marginal_offsets"].index(0)
        check_replay(bool(np.max(abs(normals[keys[matched]]["laws"][0] - compress(record["restored"]))) < 2e-12),
                     True, "reconstruct the exact matched comparator")
        if frozen is None:
            training = weighted_densities(np.random.default_rng(plan["training_seed"] + index),
                                          plan["training_repetitions"], normals, operating, fault, plan)
            indices = [[matched], list(range(len(plan["iid_marginal_offsets"]))), list(range(len(keys)))]
            fits = {key: fit_multipliers(*training, ids, matched, plan["miss_budget"])
                    for key, ids in zip(FAMILIES, indices, strict=True)}
            assessed = integrate(plan["calibration_check_seed"] + index, normals, operating, fault, fits, plan)
        else:
            locked = frozen[name]
            check_replay(keys, list(locked["comparator_order"]), "retained normalization and comparator order")
            fits = locked["multipliers"]
            assessed = integrate(plan["validation_seed"] + index, normals, operating, fault, fits, plan)
        known = record["frontiers"][str(plan["horizon"])]["all"]
        result = {"comparator_order": keys, "comparators": {
            key: {**row, "laws": row["laws"].tolist()} for key, row in normals.items()},
                  "multipliers": fits, "certificate_values": assessed, "matched_oracle": known}
        if split == "validation":
            difference = max(abs(assessed[key]["estimate"] - locked["certificate_values"][key]["estimate"])
                             for key in FAMILIES)
            result["outcomes"] = {
                "forecast_agreement": difference <= plan["maximum_forecast_discrepancy"],
                "single_certificate_respects_oracle_upper": assessed["matched"]["lower"] <= known["upper"],
                "iid_bound_exceeds_matched_optimum": assessed["iid"]["lower"] > known["upper"],
                "full_bound_exceeds_matched_optimum": assessed["iid_and_phased"]["lower"] > known["upper"],
                "phased_certificate_exceeds_iid_certificate": assessed["iid_and_phased"]["lower"] > assessed["iid"]["upper"],
            }
            result["largest_absolute_forecast_difference"] = difference
        results[name] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    contract = pinned(plan["sources"]["model_contract"])
    if args.stage in ("calibrate", "verify"):
        computed = round_report({"protocol_sha256": digest, "short_control": short_control(), "plants": split_run(
            plan, "calibration", pinned(plan["sources"]["calibration"])["plants"], contract)})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, computed)
            print({name: row["certificate_values"] for name, row in computed["plants"].items()})
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "composite-power protocol")
    if args.stage == "verify":
        # L-BFGS-B and SIMD reductions shift up to eight CartPole weights and one estimate.
        # Holdout integration always uses the archived fit, not the recomputed weights.
        check_profile_replay(
            computed, raw_calibration, "training replay of composite multipliers",
            "df4593afc735a440cdaccca8be66077067b312233def1909ba8ee5263abe3b12",
            (
                "7f5ab7e93dc5b400ed42ec2135ede91cd0423fa256111a8cfd7a1b79606267a3",
                "0aacef461e6bb97108254087492f12aca1067273656e87c2590c05162db5fa74",
            ),
            {
                "plants.cartpole.multipliers.matched.weights[]": 2.01e-13,
                "plants.cartpole.multipliers.iid.weights[]": 1.16e-11,
                "plants.cartpole.multipliers.iid_and_phased.weights[]": 1.46e-10,
                "plants.cartpole.certificate_values.iid_and_phased.estimate": 1.01e-13,
            },
        )
    report = round_report({"calibration_sha256": sha256(raw_calibration).hexdigest(), "plants": split_run(
        plan, "validation", pinned(plan["sources"]["validation"])["plants"], contract, frozen["plants"])})
    if args.stage == "verify":
        check_replay(read_json(REPORT.read_bytes()), report, "composite-power holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["outcomes"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
