"""Replay a shared-threshold flag on the same external probe trajectories."""

import argparse
from hashlib import sha256
from math import ceil, exp, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_curve_certification_study import accepts, observation_intervals, summarize
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_radial_geometry_study import radial_mixture, response_model
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-reference-augmentation.json"
CALIBRATION = ROOT / "results/external-reference-augmentation-calibration.json"
REPORT = ROOT / "results/external-reference-augmentation.json"
CASES = ("restored_anchor", "restored_witness", "tangent")


def laws_on_split(name, plant, context, split):
    plan, old_protocol, old_calibration, geometry, geometry_calibration, physical, contract = context
    new = {**geometry, f"{split}_offsets": plan[f"{split}_offsets"]}
    shifted = new["sensor_shifts_in_sigma"][0]
    shared = {**new, "sensor_shifts_in_sigma": [shifted, shifted]}
    original = response_model(name, plant, contract[name], physical, new, split)
    augmented = response_model(name, plant, contract[name], physical, shared, split)
    earlier = old_calibration["plants"][name]["laws"]
    fault_gains = geometry_calibration["plants"][name]["design"]["tangent_failed_gains"]
    gains = {"restored_anchor": [geometry["anchor_gain"]] * 2,
             "restored_witness": [earlier["witness_gain"]] * 2, "failed": fault_gains}
    results = {}
    for name, pair in gains.items():
        mode0, mode1 = original(pair)
        new_bit = augmented(pair)[1]
        check_replay(new_bit["reads"], mode1["reads"], "same physical trajectory under both comparators")
        results[name] = {"mean": [mode0["mean"], mode1["mean"], new_bit["mean"]],
                         "early_offsets": [mode0["early"], mode1["early"], new_bit["early"]]}
    return results


def admissibility(laws, earlier, plan, curve):
    nesting = all(all(0 < h <= l < 1 for h, l in zip(*item["early_offsets"][1:], strict=True))
                  for item in laws.values())
    restored = [laws[name] for name in CASES[:2]]
    error = max(abs(p - q) for item in restored for p, q in zip(
        item["early_offsets"][0], item["early_offsets"][2], strict=True))
    controls = [earlier["family"][0], earlier["witness"]]
    drift = max(abs(p - q) for case, old in zip(restored, controls, strict=True)
                for p, q in zip(case["mean"][:2], old, strict=True))
    return {"nested_observations": nesting,
            "restored_alignment": error <= plan["restored_alignment_tolerance"],
            "original_family_envelope": drift <= curve["law_margin"],
            "largest_restored_alignment_error": error, "largest_original_family_error": drift}


def draw_counts(rng, horizon, n, healthy, failed, fraction):
    time = rng.integers((horizon + 1) // 2, horizon + 1, size=n)
    a = rng.binomial(time - 1, 0.5)
    counts = np.column_stack([a, time - 1 - a])
    p0, p_high, p_low = radial_mixture(healthy, failed, fraction)
    low0 = rng.binomial(counts[:, 0], p0)
    low1 = rng.binomial(counts[:, 1], p_low)
    high1 = rng.binomial(low1, p_high / p_low)
    original = np.column_stack([low0, high1])
    shared = np.column_stack([low0, low1])

    # One uniform generates the two nested flags in the same noisy probe.
    # Current truth is drawn before the privately selected action.
    state = rng.random(n) < fraction
    last_a = rng.integers(0, 2, size=n)
    rows = np.arange(n)
    uniform = rng.random(n)
    old_law = np.where(state, np.array(failed)[last_a], np.array(healthy)[last_a])
    shared_index = 2 * last_a
    shared_law = np.where(state, np.array(failed)[shared_index], np.array(healthy)[shared_index])
    counts[rows, last_a] += 1
    original[rows, last_a] += uniform < old_law
    shared[rows, last_a] += uniform < shared_law
    check_replay(bool(np.all(original <= shared) and np.all(shared <= counts)), True, "nested counts")
    return counts, original, shared, state


def evaluate(laws, horizons, earlier, seed, plan, curve):
    family = np.array(earlier["family"])
    n = plan["repetitions"]
    failed = laws["failed"]["mean"]
    outcomes = {}
    for tag, horizon in horizons.items():
        rows = {}
        for j, case in enumerate(CASES):
            true = laws["restored_witness" if case == "tangent" else case]["mean"]
            fraction = curve["failure_fraction"] if case == "tangent" else 0
            rng = np.random.default_rng(seed + j)
            counts, original, shared, state = draw_counts(rng, horizon, n, true, failed, fraction)
            lower, upper = observation_intervals(
                original, counts, plan["curve_miss_budget"], curve["law_margin"])
            curve_only = accepts(family, lower, upper)
            score = shared[:, 1] - shared[:, 0]
            contrast = score >= -plan["contrast_margin_in_sqrt_h"] * sqrt(horizon)
            subset = slice(0, 24)
            direct = np.any(np.all((family[None, :, :] >= lower[subset, None, :])
                                   & (family[None, :, :] <= upper[subset, None, :]), axis=2), axis=1)
            check_replay(curve_only[subset].tolist(), direct.tolist(), "same-record candidate enumeration")
            z = plan["interval_z"]
            rows[case] = {"curve_only": summarize(curve_only, state, n, z),
                          "augmented": summarize(curve_only & contrast, state, n, z),
                          "contrast_only": summarize(contrast, state, n, z)}
        outcomes[tag] = rows
    return outcomes


def gates(result, locked, plan):
    data = result["empirical"]
    primary = data[str(plan["primary_multiplier"])]["tangent"]
    curve_lb = primary["curve_only"]["false_interval"][0]
    augmented_ub = primary["augmented"]["false_interval"][1]
    n = plan["repetitions"]
    return {
        **{k: b for k, b in result["eligibility"].items() if isinstance(b, bool)},
        "stable_power": all(rows[case][policy]["publication_interval"][0] >= plan["minimum_power"]
                            for rows in data.values() for case in CASES[:2]
                            for policy in ("curve_only", "augmented")),
        "original_curve_risk": curve_lb >= plan["minimum_curve_only_risk"],
        "augmented_risk": augmented_ub <= plan["maximum_augmented_risk"],
        "risk_reduction": curve_lb - augmented_ub >= plan["minimum_risk_reduction"],
        "forecasts": all(abs(row[policy][metric] - locked["empirical"][tag][case][policy][metric]) / n
                         <= plan["maximum_absolute_forecast_error"]
                         for tag, rows in data.items() for case, row in rows.items()
                         for policy in ("curve_only", "augmented") for metric in ("published", "false")),
    }


def run_split(context, plants, split, training=None):
    plan, curve, archived = context[:3]
    results = {}
    for index, (name, plant) in enumerate(plants.items()):
        locked = None if training is None else training["plants"][name]
        if locked is not None and "failure" in locked:
            results[name] = locked
            continue
        try:
            laws = laws_on_split(name, plant, context, split)
            earlier = archived["plants"][name]["laws"]
            eligible = admissibility(laws, earlier, plan, curve)
            if not eligible["nested_observations"]:
                raise ValueError("registered high and low threshold flags are not nested")
            q = laws["failed"]["mean"]
            drift = curve["failure_fraction"] * (q[0] - q[2]) / 2
            if not drift > 0:
                raise ValueError("the added reference has no signed failure contrast")
            if locked is None:
                horizons = {str(k): ceil(k / drift**2) for k in plan["horizon_multipliers"]}
                if max(horizons.values()) > plan["horizon_maximum"]:
                    raise ValueError("reference contrast cannot meet the registered finite horizon")
            else:
                horizons = locked["horizons"]
            seed = plan[f"{split}_seed"] + len(CASES) * index
            result = {"laws": laws, "eligibility": eligible, "mean_failure_contrast": drift, "horizons": horizons,
                      "empirical": evaluate(laws, horizons, earlier, seed, plan, curve)}
            if locked is not None:
                checks = gates(result, locked, plan)
                result.update({"gates": checks, "accepted": all(checks.values())})
            results[name] = result
        except ValueError as error:
            results[name] = {"failure": str(error)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    curve = pinned(plan["curve_protocol"])
    geometry = pinned(curve["geometry_protocol"])
    physical = pinned(geometry["physical_sources"])
    contract = pinned(physical["plant_contract"])
    context = (plan, curve, pinned(plan["curve_calibration"]), geometry, pinned(curve["frozen_geometry"]),
               physical, contract)
    plants = load_plants(contract, args.pc_gym_source)
    check_replay(plan["curve_miss_budget"] + exp(-plan["contrast_margin_in_sqrt_h"]**2 / 2)
                 <= 1 - plan["minimum_power"], True, "union power budget")
    if args.stage in ("calibrate", "verify"):
        fresh = round_report({"protocol_sha256": digest, "plants": run_split(context, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, fresh)
            return
    frozen = CALIBRATION.read_bytes()
    prediction = read_json(frozen)
    check_replay(prediction["protocol_sha256"], digest, "reference augmentation protocol")
    if args.stage == "verify":
        check_replay(fresh, prediction, "reference augmentation calibration")
    result = run_split(context, plants, "validation", prediction)
    report = round_report({"calibration_sha256": sha256(frozen).hexdigest(), "plants": result})
    if args.stage == "verify":
        check_replay(read_json(REPORT.read_bytes()), report, "reference augmentation holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in result.items()})


if __name__ == "__main__":
    main()
