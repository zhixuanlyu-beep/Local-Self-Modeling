"""Revalidate the sign of a deployment action with protected one-bit probes."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-protected-deployment-probes.json"
CALIBRATION = ROOT / "results/external-protected-deployment-probes-calibration.json"
REPORT = ROOT / "results/external-protected-deployment-probes.json"
STAGES = {
    "stable": ((1, 1), (1, 1)),
    "global_remap": ((-1, -1), (-1, -1)),
    "dominant_only_remap": ((-1, 1), (-1, 1)),
    "late_remap": ((1, 1), (-1, -1)),
}


def signed_effect(cells):
    return tuple(mean_contrast(cells[cell]) for cell in ("negative", "positive"))


def majority_error(n, margin):
    p = (1 + margin) / 2
    midpoint = n // 2
    if n % 2:
        return float(binom.cdf(midpoint, n, p))
    return float(binom.cdf(midpoint - 1, n, p) + binom.pmf(midpoint, n, p) / 2)


def minimum_count(margin, alpha):
    if margin <= 0:
        return None
    low, high = 0, 1
    while majority_error(high, margin) > alpha:
        low, high = high, high * 2
    while high - low > 1:
        midpoint = (low + high) // 2
        if majority_error(midpoint, margin) > alpha:
            low = midpoint
        else:
            high = midpoint
    return high


def exact_short(plan):
    strengths = tuple(Fraction(*value) for value in plan["short_margins"])
    probabilities = tuple((1 + d) / 2 for d in strengths)

    @lru_cache(maxsize=None)
    def optimal(n, prob_a, prob_b):
        if n == 0:
            return min(prob_a, prob_b)
        return min(optimal(n - 1, p * prob_a, (1 - p) * prob_b)
                   + optimal(n - 1, (1 - p) * prob_a, p * prob_b) for p in probabilities)

    p = max(probabilities)
    output = []
    for n in plan["short_horizons"]:
        exact = sum(comb(n, k) * p**k * (1 - p)**(n-k) * (Fraction(1, 2) if 2*k == n else 1)
                    for k in range(n // 2 + 1))
        extremum = optimal(n, Fraction(1, 2), Fraction(1, 2))
        check_replay(exact, extremum, "adaptive symmetric experiments equal strongest fixed channel")
        check_replay(abs(float(exact) - majority_error(n, float(2*p-1))) < 1e-13, True, "exact binomial control")
        output.append({"probes": n, "minimax_error": str(exact)})
    return output


def calibrate_design(plan, name):
    low, high = plan["held_out_band"][name]
    weights = plan["roster"]
    share = weights["negative"] / sum(weights.values())
    envelope = {"matched": share * low - (1 - share) * high, "dominant": low}
    return {key: {"margin": d, "minimum_count": minimum_count(d, plan["risk_target"])} for key, d in envelope.items()}


def all_predictions(plan, probes, deployed, rng=None):
    target = plan["risk_target"]
    weights = plan["roster"]
    w = weights["negative"] / sum(weights.values())
    cases = {}
    for phase, (pre, post) in STAGES.items():
        early_a, early_b = (x*y for x, y in zip(probes, pre, strict=True))
        late_a, late_b = (x*y for x, y in zip(deployed, post, strict=True))
        actual = w * late_a + (1 - w) * late_b
        check_replay(actual * late_a > 0, True, "dominant cell determines target sign")
        designs = {"matched": w * early_a + (1 - w) * early_b, "dominant": early_a, "minority": -early_b}
        trials = {}
        for policy, vote_effect in designs.items():
            aligned = vote_effect if actual > 0 else -vote_effect
            threshold = minimum_count(aligned, target)
            if threshold is not None:
                check_replay(majority_error(threshold, aligned) <= target < majority_error(threshold - 1, aligned),
                             True, "minimal protected sample count")
            errors = {}
            for n in plan["probe_counts"]:
                risk = majority_error(n, aligned)
                summary = {"exact_error": risk}
                if rng is not None:
                    scores = 2 * rng.binomial(n, (1 + aligned) / 2, size=plan["validation_repetitions"])
                    tiebreaker = rng.integers(2, size=len(scores))
                    summary["errors"] = int(np.count_nonzero((scores < n) | ((scores == n) & (tiebreaker == 0))))
                errors[str(n)] = summary
            trials[policy] = {"aligned_contrast": aligned, "minimum_count": threshold, "risks": errors}
        cases[phase] = {"deployment_contrast": actual, "designs": trials}
    return cases


def run_split(plan, source, contract, plants, split, frozen=None):
    report = {}
    for index, (name, plant) in enumerate(plants.items()):
        def measure(offsets):
            return physical_cells(name, plant, contract[name], source, offsets, split, plan)
        probe_field = "calibration_offsets" if frozen is None else "probe_validation_offsets"
        probe_rows = measure(plan[probe_field])
        deployment_rows = measure(plan["deployment_validation_offsets"]) if frozen is not None else probe_rows
        probe, deployed = signed_effect(probe_rows), signed_effect(deployment_rows)
        rng = None if frozen is None else np.random.default_rng(np.random.SeedSequence([plan["validation_seed"], index]))
        trials = all_predictions(plan, probe, deployed, rng)
        conservative = calibrate_design(plan, name)
        late_risk = {str(cap): {n: cap + (1-cap) * row["exact_error"]
                               for n, row in trials["stable"]["designs"]["dominant"]["risks"].items()}
                     for cap in plan["post_probe_caps"]}
        strongest = "negative" if abs(probe[0]) >= abs(probe[1]) else "positive"
        output = {"probe_rows": probe_rows, "deployment_rows": deployment_rows, "cases": trials,
                  "global_strongest_cell": strongest, "band_counts": conservative, "capped_late_risk": late_risk}
        if frozen is not None:
            prior = frozen[name]["cases"]
            maximum_forecast = max(abs(row["exact_error"] - prior[phase]["designs"][policy]["risks"][n]["exact_error"])
                                   for phase, phase_row in trials.items() for policy, case in phase_row["designs"].items()
                                   for n, row in case["risks"].items())
            maximum_empirical = max(abs(row["exact_error"] - row["errors"] / plan["validation_repetitions"])
                                    for phase_row in trials.values() for case in phase_row["designs"].values()
                                    for row in case["risks"].values())
            band_min, band_max = plan["held_out_band"][name]
            stable_phases = [row["designs"] for name, row in trials.items() if name != "late_remap"]
            gates = {
                "margin_band": all(band_min <= abs(row["A"] - row["B"]) <= band_max
                                   for cells in (probe_rows, deployment_rows) for cell in ("negative", "positive") for row in cells[cell]),
                "stable_probes_recover": all(c["dominant"]["risks"]["256"]["exact_error"] <= plan["risk_target"]
                                             and c["matched"]["risks"]["1024"]["exact_error"] <= plan["risk_target"]
                                             for c in stable_phases),
                "dominant_needs_fewer_probes": all(c["dominant"]["minimum_count"] < c["matched"]["minimum_count"] for c in stable_phases),
                "minority_fails_local_shift": trials["dominant_only_remap"]["designs"]["minority"]["risks"]["256"]["exact_error"] >= 0.95,
                "late_shift_escapes_all_probes": all(c["risks"]["1024"]["exact_error"] >= 0.95
                                                    for c in trials["late_remap"]["designs"].values()),
                "forecast": maximum_forecast <= plan["maximum_forecast_deviation"],
                "empirical": maximum_empirical <= plan["maximum_empirical_deviation"],
            }
            output.update(gates=gates, accepted=all(gates.values()), forecast_deviation=maximum_forecast,
                          empirical_deviation=maximum_empirical)
        report[name] = output
    return report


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
        training = round_report({"protocol_sha256": digest, "exact_short": exact_short(plan),
                                 "plants": run_split(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print({name: row["band_counts"] for name, row in training["plants"].items()})
            return
    raw_training = CALIBRATION.read_bytes()
    frozen = read_json(raw_training)
    check_replay(frozen["protocol_sha256"], digest, "protected deployment protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen protected deployment forecasts")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_training).hexdigest(),
                           "plants": run_split(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "protected deployment holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
