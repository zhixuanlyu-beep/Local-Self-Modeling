"""Learn point or segment references from matched budgets on two physical models."""

import argparse
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_curve_certification_study import observation_intervals, summarize
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_radial_geometry_study import means, radial_mixture, response_model
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-learned-reference.json"
CALIBRATION = ROOT / "results/external-learned-reference-calibration.json"
REPORT = ROOT / "results/external-learned-reference.json"
RESTORED = ("low", "middle", "high")
CONDITIONS = (*RESTORED, "mixed")


def probe_laws(name, plant, physical, contract, plan, split):
    settings = {"sensor_shifts_in_sigma": [0, 0], "event_cutoff_index": 1,
                f"{split}_offsets": plan[f"{split}_offsets"]}
    read = response_model(name, plant, contract[name], physical, settings, split)
    gains = {label: [gain] * 2 for label, gain in zip(RESTORED, plan["restored_gains"], strict=True)}
    gains["failed"] = physical["plants"][name]["failed_gains"]
    result = {}
    for world, pair in gains.items():
        observed = read(pair)
        result[world] = {"by_offset": [row["early"] for row in observed], "mean": means(observed)}
    return result


def segment_distance(laws):
    low, middle, high = (np.array(laws[key]["mean"]) for key in RESTORED)
    direction = high - low
    square = float(direction @ direction)
    if not square > 0:
        raise ValueError("the two physical calibration contexts coincide")
    coordinate = min(1.0, max(0.0, float((middle - low) @ direction) / square))
    return float(np.max(np.abs(middle - (low + coordinate * direction))))


def intersects(start, finish, lower, upper):
    # Outward rounding protects the decision when the segment touches a corner.
    lower, upper = lower - 1e-13, upper + 1e-13
    direction = finish - start
    moving = direction != 0
    x1 = np.divide(lower - start, direction, out=np.zeros_like(direction), where=moving)
    x2 = np.divide(upper - start, direction, out=np.zeros_like(direction), where=moving)
    lows = np.where(moving, np.minimum(x1, x2), 0)
    highs = np.where(moving, np.maximum(x1, x2), 1)
    fixed_inside = moving | ((start >= lower) & (start <= upper))
    return fixed_inside.all(axis=1) & (np.maximum(0, lows.max(axis=1)) <= np.minimum(1, highs.min(axis=1)))


def direct_intersection(start, finish, lower, upper):
    direction = finish - start
    parameters = [0.0, 1.0]
    for j, velocity in enumerate(direction):
        if velocity != 0:
            parameters.extend(((lower[j] - start[j]) / velocity, (upper[j] - start[j]) / velocity))
    return bool(any(0 <= t <= 1 and np.all((start + t * direction >= lower - 1e-13)
                                           & (start + t * direction <= upper + 1e-13)) for t in parameters))


def check_intersection():
    # Include a horizontal, vertical, descending and degenerate segment.
    start = np.array([[0.2, 0.3], [0.2, 0.3], [0.2, 0.6], [0.4, 0.4]])
    finish = np.array([[0.6, 0.3], [0.2, 0.7], [0.6, 0.2], [0.4, 0.4]])
    lower = np.array([[0.4, 0.2], [0.3, 0.4], [0.4, 0.4], [0.39, 0.39]])
    upper = np.array([[0.5, 0.4], [0.4, 0.5], [0.5, 0.5], [0.50, 0.50]])
    expected = [direct_intersection(*args) for args in zip(start, finish, lower, upper, strict=True)]
    check_replay(intersects(start, finish, lower, upper).tolist(), expected, "short rectangle intersection")


def sample_operating_counts(rng, n, horizon, live, failed, failure_chance):
    clock = rng.integers((horizon + 1) // 2, horizon + 1, size=n)
    n0 = rng.binomial(clock - 1, 0.5)
    actions = np.column_stack([n0, clock - 1 - n0])
    receipts = rng.binomial(actions, radial_mixture(live, failed, failure_chance))
    failed_now = rng.random(n) < failure_chance
    last = rng.integers(0, 2, size=n)
    rows = np.arange(n)
    actions[rows, last] += 1
    last_probability = np.where(failed_now, np.array(failed)[last], np.array(live)[last])
    receipts[rows, last] += rng.random(n) < last_probability
    return receipts, actions, failed_now


def replay(laws, seed, budget, condition, plan):
    rng = np.random.default_rng(seed)
    n = plan["repetitions"]
    per_cell = budget // 4
    check_replay(budget % 4, 0, "balanced training budget")
    p0, p1 = (laws[name]["mean"] for name in ("low", "high"))
    shared = rng.binomial(per_cell, p0, size=(n, 2))
    start = shared / per_cell
    finish = rng.binomial(per_cell, p1, size=(n, 2)) / per_cell
    single = (shared + rng.binomial(per_cell, p0, size=(n, 2))) / (2 * per_cell)
    live = laws["high" if condition == "mixed" else condition]["mean"]
    failure_chance = plan["failure_probability"] if condition == "mixed" else 0
    receipts, actions, truth = sample_operating_counts(rng, n, plan["horizon"], live, laws["failed"]["mean"],
                                                        failure_chance)
    low, high = observation_intervals(receipts, actions, plan["runtime_miss"], 0)
    e_segment = sqrt(log(8 / plan["training_miss"]) / (2 * per_cell))
    e_point = sqrt(log(4 / plan["training_miss"]) / (4 * per_cell))
    lower, upper = low - e_segment, high + e_segment
    segment = intersects(start, finish, lower, upper)
    point = np.all((single >= low - e_point) & (single <= high + e_point), axis=1)
    direct = [direct_intersection(*params) for params in zip(
        start[:12], finish[:12], lower[:12], upper[:12], strict=True)]
    check_replay(segment[:12].tolist(), direct, "direct intersection of actual trained examples")
    return {"point": summarize(point, truth, n, plan["interval_z"]),
            "segment": summarize(segment, truth, n, plan["interval_z"])}


def assess(row, frozen, plan):
    first = str(plan["training_budgets"][0])
    last = str(plan["training_budgets"][-1])
    runs = row["runs"]
    return {
        "unseen_middle_on_physical_segment": row["midpoint_distance"] <= plan["maximum_restored_segment_distance"],
        "stable_segment_power": all(conditions[case]["segment"]["publication_interval"][0] >= plan["minimum_segment_power"]
                                    for conditions in runs.values() for case in RESTORED),
        "point_misses_unseen_middle": runs[last]["middle"]["point"]["publication_interval"][1]
        <= plan["maximum_single_anchor_midpoint_power"],
        "small_training_leaves_risk": runs[first]["mixed"]["segment"]["false_interval"][0]
        >= plan["minimum_low_budget_failure_risk"],
        "large_training_reduces_risk": runs[last]["mixed"]["segment"]["false_interval"][1]
        <= plan["maximum_high_budget_failure_risk"],
        "forecast_agreement": all(abs(value[policy][metric] - frozen["runs"][budget][case][policy][metric])
                                  / plan["repetitions"] <= plan["maximum_absolute_forecast_error"]
                                  for budget, cases in runs.items() for case, value in cases.items()
                                  for policy in ("point", "segment") for metric in ("published", "false")),
    }


def run_split(plan, physical, contract, plants, split, calibration=None):
    out = {}
    for j, (name, plant) in enumerate(plants.items()):
        fitted = None if calibration is None else calibration["plants"][name]
        if fitted is not None and "failure" in fitted:
            out[name] = fitted
            continue
        try:
            laws = probe_laws(name, plant, physical, contract, plan, split)
            seed = plan[f"{split}_seed"] + j * len(CONDITIONS)
            runs = {
                str(budget): {case: replay(laws, seed + k, budget, case, plan)
                              for k, case in enumerate(CONDITIONS)}
                for budget in plan["training_budgets"]
            }
            report = {"laws": laws, "midpoint_distance": segment_distance(laws), "runs": runs}
            if fitted is not None:
                gates = assess(report, fitted, plan)
                report.update({"gates": gates, "accepted": all(gates.values())})
            out[name] = report
        except ValueError as error:
            out[name] = {"failure": str(error)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    physical = pinned(plan["physical_source"])
    contract = pinned(physical["plant_contract"])
    available = load_plants(contract, args.pc_gym_source)
    plants = {name: available[name] for name in plan.get("include_plants", available)}
    check_intersection()
    if args.stage in ("calibrate", "verify"):
        fresh = round_report({"protocol_sha256": digest,
                              "plants": run_split(plan, physical, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(args.calibration, fresh)
            return
    frozen = args.calibration.read_bytes()
    prediction = read_json(frozen)
    check_replay(prediction["protocol_sha256"], digest, "active reference training protocol")
    if args.stage == "verify":
        check_replay(fresh, prediction, "active reference training replay")
    result = run_split(plan, physical, contract, plants, "validation", prediction)
    report = round_report({"calibration_sha256": sha256(frozen).hexdigest(), "plants": result})
    if args.stage == "verify":
        check_replay(read_json(args.report.read_bytes()), report, "active reference holdout replay")
    else:
        write_frozen(args.report, report)
    print({name: row.get("gates", row.get("failure")) for name, row in result.items()})


if __name__ == "__main__":
    main()
