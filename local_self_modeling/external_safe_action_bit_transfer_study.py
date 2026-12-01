"""Predict and validate a learned action bit on two continuous benchmark dynamics."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_radial_geometry_study import response_model
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-safe-action-bit-transfer.json"
CALIBRATION = ROOT / "results/external-safe-action-bit-transfer-calibration.json"
REPORT = ROOT / "results/external-safe-action-bit-transfer.json"


def read_laws(name, plant, settings, physical, offsets, split, plan):
    design = {f"{split}_offsets": offsets, "event_cutoff_index": plan["event_cutoff_index"],
              "sensor_shifts_in_sigma": [0, 0]}
    compute = response_model(name, plant, settings, physical, design, split)
    gains = {"high": plan["high_gain"], "weak": plan["low_healthy_gain"],
             "failed": physical["plants"][name]["failed_gains"][0]}
    return {key: compute((gain, gain))[0]["early"] for key, gain in gains.items()}


def score_error(n, high, low):
    win = high * (1 - low)
    lose = low * (1 - high)
    tie = 1 - win - lose
    score_law = np.array([1.0])
    for _ in range(n):
        score_law = np.convolve(score_law, [lose, tie, win])
    result = float(score_law[:n].sum() + score_law[n] / 2)
    hits = np.arange(n + 1)
    independent = np.sum(binom.pmf(hits, n, high) *
                         (binom.sf(hits, n, low) + binom.pmf(hits, n, low) / 2))
    check_replay(bool(abs(result - independent) < 1e-12), True, "independent binomial route comparison")
    return result


def unordered_receipts(p, q):
    return [(1 - p) * (1 - q), p * (1 - q) + q * (1 - p), p * q]


def exact_predictions(plan, learning, deployment, low):
    p, q = mean(learning["high"]), mean(learning[low])
    high, degraded = mean(deployment["high"]), mean(deployment[low])
    check_replay(unordered_receipts(p, q), unordered_receipts(q, p), "erasing route labels hides orientation")
    tables = {}
    for n in plan["paired_sample_counts"]:
        error = score_error(n, p, q)
        accurate = high * (1 - error) + degraded * error
        tables[str(n)] = {"orientation_error": error, "paired_receipt": accurate,
                          "unpaired_receipt": (high + degraded) / 2,
                          "stale_after_remap": degraded * (1 - error) + high * error,
                          "relearned_after_remap": accurate}
    return tables


def receipt_draws(rng, laws, shape):
    offsets = rng.integers(len(laws), size=shape)
    return rng.random(shape) < np.asarray(laws)[offsets]


def heldout_trials(plan, learning, deployment, low, seed):
    rng = np.random.default_rng(seed)
    repetitions = plan["validation_repetitions"]
    shape = (repetitions, max(plan["paired_sample_counts"]))
    learned_votes = []
    for _ in range(2):
        high = receipt_draws(rng, learning["high"], shape)
        degraded = receipt_draws(rng, learning[low], shape)
        learned_votes.append(np.cumsum(high.astype(np.int8) - degraded, axis=1))
    original, revised = learned_votes
    deployment_high = receipt_draws(rng, deployment["high"], repetitions)
    deployment_low = receipt_draws(rng, deployment[low], repetitions)
    remapped_high = receipt_draws(rng, deployment["high"], repetitions)
    remapped_low = receipt_draws(rng, deployment[low], repetitions)
    tables = {}
    for n in plan["paired_sample_counts"]:
        ties = rng.integers(2, size=(3, repetitions))
        before, after = original[:, n - 1], revised[:, n - 1]
        tables[str(n)] = {}
        for orientation in (0, 1):
            remapped = 1 - orientation
            current_score, revised_score = before * (1 - 2 * orientation), after * (1 - 2 * remapped)
            current_bit = np.where(current_score == 0, ties[0], current_score < 0)
            revised_bit = np.where(revised_score == 0, ties[1], revised_score < 0)
            tables[str(n)][str(orientation)] = {
                "orientation_error": int(np.count_nonzero(current_bit != orientation)),
                "paired_receipt": int(np.count_nonzero(np.where(current_bit == orientation, deployment_high, deployment_low))),
                "unpaired_receipt": int(np.count_nonzero(np.where(ties[2] == orientation, deployment_high, deployment_low))),
                "stale_after_remap": int(np.count_nonzero(np.where(current_bit == remapped, remapped_high, remapped_low))),
                "relearned_after_remap": int(np.count_nonzero(np.where(revised_bit == remapped, remapped_high, remapped_low))),
            }
    return tables


def predict(plan, physical, contract, plants):
    predictions = {}
    for name, plant in plants.items():
        law = read_laws(name, plant, contract[name], physical, plan["calibration_offsets"], "calibration", plan)
        predictions[name] = {"receipt_laws": law,
                             "forecasts": {low: exact_predictions(plan, law, law, low) for low in ("failed", "weak")}}
    return predictions


def validate(plan, physical, contract, plants, prediction):
    output = {}
    for plant_id, (name, plant) in enumerate(plants.items()):
        learning = read_laws(name, plant, contract[name], physical, plan["learning_holdout_offsets"], "validation", plan)
        deployment = read_laws(name, plant, contract[name], physical, plan["deployment_holdout_offsets"], "validation", plan)
        reference = prediction[name]["forecasts"]
        cases = {}
        for contrast_id, low in enumerate(("failed", "weak")):
            exact = exact_predictions(plan, learning, deployment, low)
            seed = np.random.SeedSequence([plan["validation_seed"], plant_id, contrast_id])
            counts = heldout_trials(plan, learning, deployment, low, seed)
            forecast_error = max(abs(value - reference[low][n][metric])
                                 for n, row in exact.items() for metric, value in row.items())
            empirical_error = max(abs(count / plan["validation_repetitions"] - exact[n][metric])
                                  for n, orientations in counts.items()
                                  for result in orientations.values() for metric, count in result.items())
            cases[low] = {"exact": exact, "counts": counts, "maximum_forecast_error": forecast_error,
                          "maximum_empirical_error": empirical_error}
        primary = cases["failed"]["exact"][str(plan["primary_paired_count"])]
        gaps = {split: mean(law["high"]) - mean(law["failed"])
                for split, law in (("learning", learning), ("deployment", deployment))}
        gates = {
            "strong_receipt_separation": min(gaps.values()) >= plan["minimum_strong_gain_separation"],
            "primary_orientation": primary["orientation_error"] <= plan["maximum_primary_orientation_error"],
            "primary_deployment": primary["paired_receipt"] - primary["unpaired_receipt"] >= plan["minimum_primary_deployment_gain"],
            "relearning_after_remap": primary["relearned_after_remap"] - primary["stale_after_remap"] >= plan["minimum_relearning_gain"],
            "forecast_agreement": max(case["maximum_forecast_error"] for case in cases.values()) <= plan["maximum_deployment_forecast_error"],
            "empirical_agreement": max(case["maximum_empirical_error"] for case in cases.values()) <= plan["maximum_empirical_error"],
        }
        output[name] = {"learning_receipt_laws": learning, "deployment_receipt_laws": deployment,
                        "strong_receipt_separation": gaps, "contrasts": cases, "gates": gates,
                        "accepted": all(gates.values())}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw_plan = PLAN.read_bytes()
    digest = sha256(raw_plan).hexdigest()
    plan = read_json(raw_plan)
    physical = pinned(plan["physical_source"])
    contract = pinned(physical["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage != "validate":
        forecasts = round_report({"protocol_sha256": digest, "plants": predict(plan, physical, contract, plants)})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, forecasts)
            print({name: {key: mean(law) for key, law in row["receipt_laws"].items()}
                   for name, row in forecasts["plants"].items()})
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "frozen task-bit transfer protocol")
    if args.stage == "verify":
        check_replay(forecasts, frozen, "frozen task-bit reports")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_calibration).hexdigest(),
                           "plants": validate(plan, physical, contract, plants, frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "task-bit held-out transfer")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
