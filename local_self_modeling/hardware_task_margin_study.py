"""Certify a frozen nearest-centroid decision under bounded feature error."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from .evidence import check_replay
from .hardware_bearing_study import fetch_file, metadata, write_frozen
from .hardware_phase_substitution_study import (
    BEARING_PLAN, SHAFT_PLAN, RESULTS, forecast, frozen_feature_pipeline, pinned_json, training_features,
)
from .validation import read_json

PLAN = BEARING_PLAN.with_name("hardware-task-margin.json")
PINS = PLAN.with_name("hardware-task-margin-inputs.json")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def scaled(features, scales):
    return tuple(Fraction(str(value)) / Fraction(str(scale)) for value, scale in zip(features, scales, strict=True))


def normalized_centroids(model):
    return {label: scaled(values, model["scale"]) for label, values in zip(model["classes"], model["centres"], strict=True)}


def vertex_residuals(records, model):
    origin = (Fraction(0),) * len(model["scale"])
    return [origin] + [
        subtract(scaled(row["measured"], model["scale"]), scaled(row["reconstructed"], model["scale"]))
        for row in records.values() if "failure" not in row
    ]


def projections(centroids, vertices):
    return {
        (first, second): max(dot(subtract(centroids[second], centroids[first]), v) for v in vertices)
        for first in centroids for second in centroids if first != second
    }


def squared_distances(point, centroids):
    return {label: dot(subtract(point, centre), subtract(point, centre)) for label, centre in centroids.items()}


def admit(point, selected, centroids, vertices, upper, radius_squared):
    distances = squared_distances(point, centroids)
    lows = []
    ball = []
    for competitor, centre in centroids.items():
        if competitor == selected:
            continue
        direction = subtract(centre, centroids[selected])
        gap = distances[competitor] - distances[selected]
        lows.append(gap - 2 * upper[selected, competitor])
        ball.append(gap > 0 and gap**2 > 4 * radius_squared * dot(direction, direction))
    conditional_margin = min(lows)
    directional = conditional_margin > 0
    replay = []
    for vertex in vertices:
        moved = squared_distances(add(point, vertex), centroids)
        replay.append(all(moved[selected] < distance for c, distance in moved.items() if c != selected))
    check_replay(directional, all(replay), "exact decision against the calibration vertices")
    if all(ball) and not directional:
        raise ValueError("ball certification must imply directional certification")
    return {"directional": directional, "norm_ball": all(ball), "lower_squared_distance_gap": str(conditional_margin)}


def enroll(points, model, guesses):
    centroids = normalized_centroids(model)
    vertices = vertex_residuals(points, model)
    upper = projections(centroids, vertices)
    radius = max(dot(v, v) for v in vertices)
    rows = {}
    for identifier, row in guesses.items():
        if "failure" in row:
            rows[identifier] = {"failure": row["failure"], "directional": False, "norm_ball": False}
        else:
            position = scaled(row["features"], model["scale"])
            rows[identifier] = {"diagnosis": row["diagnosis"],
                                **admit(position, row["diagnosis"], centroids, vertices, upper, radius)}
    return {
        "max_calibration_squared_error_norm": str(radius),
        "upper_projections": {"/".join(labels): str(value) for labels, value in upper.items()},
        "records": rows,
    }


def residual_status(value, centroids, frozen):
    upper = frozen["upper_projections"]
    inside = True
    for first, second in combinations(centroids, 2):
        projection = dot(subtract(centroids[second], centroids[first]), value)
        inside &= -Fraction(upper[f"{second}/{first}"]) <= projection <= Fraction(upper[f"{first}/{second}"])
    return inside, dot(value, value) <= Fraction(frozen["max_calibration_squared_error_norm"])


def evaluate(guess, reference, frozen, model, plan):
    centroids = normalized_centroids(model)
    rows = {}
    for key, accepted in frozen["records"].items():
        if "measured" not in reference[key] or "failure" in accepted:
            rows[key] = {"measurable": False}
            continue
        measured = reference[key]["measured"]
        value = subtract(scaled(measured["features"], model["scale"]), scaled(guess[key]["features"], model["scale"]))
        direction, ball = residual_status(value, centroids, frozen)
        agrees = measured["diagnosis"] == guess[key]["diagnosis"]
        if not agrees and ((direction and accepted["directional"]) or (ball and accepted["norm_ball"])):
            raise ValueError("observed in-envelope residual violated strict stability")
        rows[key] = {
            "measurable": True, "agrees": agrees, "in_directional_envelope": direction, "in_norm_ball": ball,
            "measured_diagnosis": measured["diagnosis"], "residual": [str(component) for component in value],
        }

    def summarize(method, membership):
        records = frozen["records"]
        admitted = [key for key, candidate in records.items() if candidate[method]]
        return {
            "admitted": len(admitted),
            "in_envelope": sum(row.get(membership, False) for row in rows.values()),
            "false_admissions": sum(rows[key]["measurable"] and not rows[key]["agrees"] for key in admitted),
            "unvalidated_admissions": sum(not rows[key]["measurable"] for key in admitted),
        }

    direction = summarize("directional", "in_directional_envelope")
    ball = summarize("norm_ball", "in_norm_ball")
    gates = {
        "admission_count": direction["admitted"] >= plan["min_certified"],
        "error_membership_count": direction["in_envelope"] >= plan["min_in_envelope"],
        "zero_false_or_unverified_admissions": direction["false_admissions"] + direction["unvalidated_admissions"] == 0,
    }
    return {"records": rows, "directional": direction, "norm_ball": ball, "gates": gates, "accepted": all(gates.values())}


def witness():
    points = {"first": (0, 0), "second": (2, 0)}
    history = [(0, 0), (0, 2), (0, -2)]
    upper = projections(points, history)
    action = admit((0, 0), "first", points, history, upper, 4)
    outside = (Fraction(3, 2), Fraction(0))
    exact = squared_distances(outside, points)
    check_replay(action["directional"], True, "directional witness")
    check_replay(action["norm_ball"], False, "ball witness")
    check_replay(exact["second"] < exact["first"], True, "same history with changed future label")
    ties = [(0, 0), (1, 0)]
    check_replay(admit((0, 0), "first", points, ties, projections(points, ties), 1)["directional"], False, "boundary abstention")
    return {
        "centroids": {key: list(v) for key, v in points.items()},
        "shared_calibration": [list(v) for v in history],
        "reconstructed": [0, 0],
        "compatible_future_residuals_without_an_envelope": [["0", "0"], ["3/2", "0"]],
        "measured_future_labels": ["first", "second"],
        "decision_from_history": action,
        "ties_abstain": True,
    }


def collect(directory, entries, shaft_plan, feature_plan, shaft_model, model):
    measured = training_features(directory, entries, shaft_plan, feature_plan)
    records = {}
    for entry in entries:
        key = entry["id"]
        estimate = forecast(directory, entry, shaft_plan, feature_plan, shaft_model, model)
        if "failure" in measured[key] or "failure" in estimate:
            records[key] = {"failure": measured[key].get("failure") or estimate["failure"]}
        else:
            records[key] = {"measured": measured[key]["features"], "reconstructed": estimate["features"]}
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "calibrate", "admit", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="fetch and replay all 30 raw calibration traces")
    args = parser.parse_args()
    raw_plan, raw_pins = PLAN.read_bytes(), PINS.read_bytes()
    plan, pins = read_json(raw_plan), read_json(raw_pins)
    root = RESULTS.parent

    def load(relative):
        return pinned_json(root / relative, pins[relative])

    parent = load("experiments/" + plan["phase_substitution_protocol"])
    entries = {version: load("experiments/" + cohort["manifest"])
               for version, cohort in parent["comparison_records"].items()}
    train = {version: [e for e in rows if metadata(e)[1] in plan["calibration_schedules"]]
             for version, rows in entries.items()}
    raw_checks = set(plan["ci_raw_calibration"])
    samples = {version: [e for e in rows if args.full or e["filename"] in raw_checks] for version, rows in train.items()}
    if args.stage == "fetch":
        args.dataset.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda e: fetch_file(args.dataset, e), samples["v1"] + samples["v2"]))
        return
    shaft_plan = load("experiments/" + SHAFT_PLAN.name)
    feature_plan, shaft_model, canonical = frozen_feature_pipeline(parent, load("experiments/" + BEARING_PLAN.name))
    models = {
        "v1": {**canonical, "classes": parent["comparison_records"]["v1"]["classes"]},
        "v2": load("results/hardware-phase-substitution-calibration.json")["v2"]["classifier"],
    }
    namespace = RESULTS / "hardware-task-margin"
    calibration_file = namespace.with_name(namespace.name + "-calibration.json")
    admission_file = namespace.with_name(namespace.name + "-admission.json")
    report_file = namespace.with_suffix(".json")
    protocol_sha = sha256(raw_plan + raw_pins).hexdigest()
    if args.stage == "calibrate":
        cohorts = {version: collect(args.dataset, rows, shaft_plan, feature_plan, shaft_model, models[version])
                   for version, rows in train.items()}
        write_frozen(calibration_file, {"protocol_sha256": protocol_sha, "calibration": cohorts})
        return
    raw_calibration = calibration_file.read_bytes()
    calibration = read_json(raw_calibration)
    check_replay(calibration["protocol_sha256"], protocol_sha, "calibration protocol")
    cohorts = calibration["calibration"]
    guesses = load("results/hardware-phase-substitution-predictions.json")["records"]
    for version in cohorts:
        check_replay(set(cohorts[version]), {e["id"] for e in train[version]}, "registered calibration traces")
        check_replay(set(guesses[version]), {e["id"] for e in entries[version] if metadata(e)[1] in plan["replay_schedules"]},
                     "registered retrospective predictions")
    replay = {"calibration_sha256": sha256(raw_calibration).hexdigest(), "cohorts": {
        version: enroll(cohorts[version], model, guesses[version]) for version, model in models.items()
    }}
    if args.stage == "admit":
        write_frozen(admission_file, replay)
        return
    raw_admissions = admission_file.read_bytes()
    admissions = read_json(raw_admissions)
    check_replay(admissions, replay, "frozen admission from vibration features only")
    truth = load("results/hardware-phase-substitution.json")["comparators"]
    results = {"admission_sha256": sha256(raw_admissions).hexdigest(), "counterexample": witness(), "cohorts": {
        version: evaluate(guesses[version], truth[version], admissions["cohorts"][version], model, plan["cohorts"][version])
        for version, model in models.items()
    }}
    if args.stage == "validate":
        write_frozen(report_file, results)
    else:
        check_replay(read_json(report_file.read_bytes()), results, "frozen judgment replay")
        for version, subset in samples.items():
            observed = collect(args.dataset, subset, shaft_plan, feature_plan, shaft_model, models[version])
            check_replay(observed, {e["id"]: cohorts[version][e["id"]] for e in subset}, "raw paired calibration")
    for version, record in results["cohorts"].items():
        print(version, record["directional"], record["norm_ball"], record["gates"])


if __name__ == "__main__":
    main()
