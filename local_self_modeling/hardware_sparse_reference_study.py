"""Test how a small number of independent shaft reads changes diagnostic usefulness."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .hardware_bearing_study import fetch_file, metadata, vibration_features, write_frozen
from .hardware_phase_substitution_study import (
    BEARING_PLAN, SHAFT_PLAN, RESULTS, angular_samples, diagnose, frozen_feature_pipeline, measured_phase,
    phase_from_speed, pinned_json,
)
from .hardware_shaft_recovery_study import frames, read_channel
from .validation import read_json, read_validation

PLAN = BEARING_PLAN.with_name("hardware-sparse-reference.json")
METHODS = ("assisted", "sparse_only")


def locations(count, frame_count):
    return np.rint(np.linspace(0, frame_count - 1, count)).astype(int)


def match_phase(position, estimates, reads):
    time = np.arange(len(estimates))
    linear = np.interp(time, position, reads)
    correction = np.interp(time, position, np.asarray(reads) - estimates[position])
    return {"assisted": estimates + correction, "sparse_only": linear}


def phase_truth(directory, entry, shaft_plan):
    time, angle = measured_phase(directory, entry, shaft_plan)
    return np.round(np.interp(frames(shaft_plan), time, angle), 10).tolist()


def reduce_reads(truth, budgets):
    if "failure" in truth:
        return truth
    phase = np.asarray(truth["phase"])
    return {str(count): phase[locations(count, len(phase))].tolist() for count in budgets}


def predict(directory, entry, source, recorded, plan, shaft_plan, feature_plan, model):
    if "failure" in recorded or "failure" in source:
        return {"failure": recorded.get("failure", source.get("failure"))}
    try:
        vibration = read_channel(directory, entry, shaft_plan, "Channel_1")
    except ValueError as error:
        return {"failure": str(error)}
    estimates = phase_from_speed(source["speed_hz"], shaft_plan)
    time = frames(shaft_plan)
    available = {}
    output = {}
    for count in plan["budgets"]:
        budget = str(count)
        selected = locations(count, len(time))
        report = {}
        for method, phase in match_phase(selected, estimates, recorded[budget]).items():
            try:
                sample, _ = angular_samples(time, phase, feature_plan)
                available[f"{budget}/{method}"] = sample
                report[method] = {}
            except ValueError as error:
                report[method] = {"failure": str(error)}
        output[budget] = report
    by_method = vibration_features(vibration, available, feature_plan)
    for pair, values in by_method.items():
        budget, method = pair.split("/")
        features = values[0]
        output[budget][method] = {"features": features, "diagnosis": diagnose(features, model)}
    return output


def curvature(values):
    return float(np.max(np.abs(np.diff(values, n=2))))


def bound_at_samples(anchors, curvature_max, frame_count):
    time = np.arange(frame_count)
    before = anchors[np.maximum(0, np.searchsorted(anchors, time, side="right") - 1)]
    after = anchors[np.minimum(len(anchors) - 1, np.searchsorted(anchors, time, side="left"))]
    return curvature_max * (time - before) * (after - time) / 2


def error_budget(frame_count, cap, tolerance):
    largest_gap = max(gap for gap in range(1, frame_count)
                      if cap * (gap * gap // 4) / 2 <= tolerance)
    return {
        "calibrated_curvature_revolutions_per_frame_squared": cap,
        "largest_spacing_certifying_tolerance_in_frames": largest_gap,
        "minimum_reads_for_the_uniform_interval_bound": 1 + ceil((frame_count - 1) / largest_gap),
    }


def check_discrete_bound():
    checked = 0
    for intervals in range(2, 9):
        maximal = [Fraction(0)] * (intervals + 1)
        for seconds in product((-1, 1), repeat=intervals - 1):
            values = [0, 0]
            for second in seconds:
                values.append(2 * values[-1] - values[-2] + second)
            for j, value in enumerate(values):
                maximal[j] = max(maximal[j], abs(Fraction(value) - Fraction(values[-1] * j, intervals)))
            checked += 1
        check_replay(maximal, [Fraction(j * (intervals - j), 2) for j in range(intervals + 1)],
                     f"exact interpolation bound with {intervals} intervals")
    return {"largest_interval": 8, "signed_curvatures_checked": checked, "all_pointwise_bounds_attained": True}


def score_trace(entry, source, reads, forecast, truth, plan, shaft_plan, cap, model):
    if "failure" in reads or "failure" in forecast or "failure" in truth:
        return {"failure": reads.get("failure", forecast.get("failure", truth.get("failure")))}
    check_replay(reads, reduce_reads(truth, plan["budgets"]), "recorded turns match full encoder audit")
    phi = np.asarray(truth["phase"])
    estimates = phase_from_speed(source["speed_hz"], shaft_plan)
    residual_curvature = curvature(phi - estimates)
    label = metadata(entry)[0]
    results = {}
    for count in plan["budgets"]:
        index = str(count)
        anchors = locations(count, len(phi))
        paths = match_phase(anchors, estimates, reads[index])
        interval_bound = bound_at_samples(anchors, cap, len(phi))
        local = {}
        for method, path in paths.items():
            predicted = forecast[index][method]
            if "failure" in predicted:
                local[method] = predicted
                continue
            check_replay(predicted["diagnosis"], diagnose(predicted["features"], model), "frozen diagnosis")
            errors = np.abs(path - phi)
            local[method] = {
                "correct": predicted["diagnosis"] == label,
                "phase_max_error_revolutions": round(float(max(errors)), 8),
                "phase_pass": bool(max(errors) <= plan["phase_tolerance_revolutions"]),
            }
            if method == "assisted":
                local[method]["inside_curvature_bound"] = bool(np.all(errors <= interval_bound + 1e-8))
        results[index] = local
    return {"expected": label, "curvature": round(residual_curvature, 10),
            "inside_calibrated_curvature": residual_curvature <= cap + 1e-8, "budgets": results}


def summarize(entries, traces, plan, rule, original):
    scores = {}
    for count in plan["budgets"]:
        budget = str(count)
        summary = {}
        for method in METHODS:
            rows = {e["id"]: traces[e["id"]].get("budgets", {}).get(budget, {}).get(method, {}) for e in entries}
            summary[method] = {
                "correct": sum(row.get("correct", False) for row in rows.values()),
                "correct_by_schedule": {
                    schedule: sum(rows[e["id"]].get("correct", False) for e in entries if metadata(e)[1] == schedule)
                    for schedule in ("C", "D")
                },
                "phase_passes": sum(row.get("phase_pass", False) for row in rows.values()),
                "unscored": sum("correct" not in row for row in rows.values()),
            }
            if method == "assisted":
                summary[method]["inside_curvature_bound"] = sum(row.get("inside_curvature_bound", False)
                                                                for row in rows.values())
        scores[budget] = summary
    primary = scores[str(plan["primary_budget"])]
    assisted = primary["assisted"]
    gates = {
        "correct": assisted["correct"] >= rule["min_correct"],
        "each_schedule": all(value >= rule["min_correct_per_schedule"] for value in assisted["correct_by_schedule"].values()),
        "additional_vibration_benefit": assisted["correct"] - primary["sparse_only"]["correct"]
        >= rule["min_gain_over_sparse_only"],
        "phase": assisted["phase_passes"] >= rule["min_phase_passes"],
    }
    return {
        "total": len(entries), "budgets": scores, "gates": gates, "accepted": all(gates.values()),
        "inside_calibrated_curvature": sum(row.get("inside_calibrated_curvature", False) for row in traces.values()),
        "previous_measured_and_reconstructed": {m: original["totals"][m]["correct"] for m in ("measured", "reconstructed")},
    }


def calibration_cap(load, entries, shaft_plan):
    old = load("results/hardware-shaft-calibration.json")
    v2_pred = load("results/hardware-shaft-predictions.json")["records"]
    v2_truth = load("results/hardware-shaft-recovery.json.gz")["encoder_truth"]
    curves = {"v1": {}, "v2": {}}
    for version, rows in entries.items():
        for entry in rows:
            if metadata(entry)[1] not in ("A", "B"):
                continue
            key = entry["id"]
            if version == "v1":
                record = old["records"][key]
                phase = record["truth"]["phase_revolutions"]
                speed = record["candidate_speeds_hz"][old["selected"]]
            else:
                phase = v2_truth[key]["phase_revolutions"]
                speed = v2_pred[key]["speed_hz"]
            curves[version][key] = round(curvature(np.asarray(phase) - phase_from_speed(speed, shaft_plan)), 10)
    return {version: {"curvature_by_record": c, "cap": max(c.values())} for version, c in curves.items()}


def extract_truth(dataset, entry, shaft_plan):
    try:
        return {"phase": phase_truth(dataset, entry, shaft_plan)}
    except ValueError as error:
        return {"failure": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "anchors", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="fetch or rebuild all thirty held-out raw files")
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    pins = plan["sources"]

    def load(relative):
        path = RESULTS.parent / relative
        if path.suffix == ".gz":
            check_replay(sha256(path.read_bytes()).hexdigest(), pins[relative], f"fingerprint of {path.name}")
            return read_validation(path)
        return pinned_json(path, pins[relative])

    old_protocol = load("experiments/hardware-phase-substitution.json")
    entries = {version: load("experiments/" + cohort["manifest"])
               for version, cohort in old_protocol["comparison_records"].items()}
    heldout = {version: [entry for entry in rows if metadata(entry)[1] in old_protocol["testing_schedules"]]
               for version, rows in entries.items()}
    sample_names = set(plan["ci_raw_checks"])
    if args.stage == "fetch":
        selected = [e for rows in heldout.values() for e in rows if args.full or e["filename"] in sample_names]
        args.dataset.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda entry: fetch_file(args.dataset, entry), selected))
        return

    shaft_plan = load("experiments/" + SHAFT_PLAN.name)
    anchor_path = RESULTS / "hardware-sparse-reference-anchors.json"
    forecast_path = RESULTS / "hardware-sparse-reference-predictions.json"
    result_path = RESULTS / "hardware-sparse-reference.json"
    curvature_data = calibration_cap(load, entries, shaft_plan)
    protocol = sha256(raw).hexdigest()
    if args.stage == "anchors":
        reads = {
            version: {entry["id"]: reduce_reads(extract_truth(args.dataset, entry, shaft_plan), plan["budgets"])
                      for entry in rows}
            for version, rows in heldout.items()
        }
        write_frozen(anchor_path, {"protocol_sha256": protocol, "curvature": curvature_data, "reads": reads})
        return
    raw_anchors = anchor_path.read_bytes()
    anchors = read_json(raw_anchors)
    check_replay(anchors["protocol_sha256"], protocol, "registered sparse intervention")
    check_replay(anchors["curvature"], curvature_data, "curvature calibration from A/B")
    feature_plan, _, canonical = frozen_feature_pipeline(old_protocol, load("experiments/" + BEARING_PLAN.name))
    frozen = load("results/hardware-phase-substitution-predictions.json")["records"]
    models = {"v1": {**canonical, "classes": old_protocol["comparison_records"]["v1"]["classes"]},
              "v2": load("results/hardware-phase-substitution-calibration.json")["v2"]["classifier"]}
    reads = anchors["reads"]
    for version, rows in heldout.items():
        ids = {entry["id"] for entry in rows}
        check_replay(set(reads[version]), ids, "registered sparse reads")
        check_replay(set(frozen[version]), ids, "registered original estimates")
    anchor_sha = sha256(raw_anchors).hexdigest()
    if args.stage == "predict":
        forecasts = {
            version: {e["id"]: predict(args.dataset, e, frozen[version][e["id"]], reads[version][e["id"]],
                                       plan, shaft_plan, feature_plan, models[version]) for e in rows}
            for version, rows in heldout.items()
        }
        write_frozen(forecast_path, {"anchors_sha256": anchor_sha, "records": forecasts})
        return

    raw_forecasts = forecast_path.read_bytes()
    locked = read_json(raw_forecasts)
    check_replay(locked["anchors_sha256"], anchor_sha, "predictions used the locked reads")
    forecasts = locked["records"]
    prior = load("results/hardware-phase-substitution.json")["cohorts"]
    saved = read_json(result_path.read_bytes()) if args.stage == "verify" else None
    report = {"forecast_sha256": sha256(raw_forecasts).hexdigest(), "proof_check": check_discrete_bound(), "cohorts": {}}
    for version, rows in heldout.items():
        phase = saved["cohorts"][version]["encoder_phase"] if saved else {}
        records = {}
        ids = {e["id"] for e in rows}
        check_replay(set(forecasts[version]), ids, "registered intervention predictions")
        if saved:
            check_replay(set(phase), ids, "registered frame truths")
        for entry in rows:
            key = entry["id"]
            if not saved:
                phase[key] = extract_truth(args.dataset, entry, shaft_plan)
            elif args.full or entry["filename"] in sample_names:
                check_replay(phase[key], extract_truth(args.dataset, entry, shaft_plan), "raw encoder frames")
                predicted = predict(args.dataset, entry, frozen[version][key], reads[version][key], plan,
                                    shaft_plan, feature_plan, models[version])
                check_replay(predicted, forecasts[version][key], "raw intervention diagnosis")
            records[key] = score_trace(entry, frozen[version][key], reads[version][key], forecasts[version][key],
                                       phase[key], plan, shaft_plan, curvature_data[version]["cap"], models[version])
        report["cohorts"][version] = {
            "encoder_phase": phase, "traces": records,
            "summary": summarize(rows, records, plan, plan["rules"][version], prior[version]),
            "conditional_phase_budget": error_budget(len(frames(shaft_plan)), curvature_data[version]["cap"],
                                                     plan["phase_tolerance_revolutions"]),
        }
        summary = report["cohorts"][version]["summary"]
        print(version, summary["gates"], summary["budgets"])

    if saved:
        check_replay(saved, report, "sparse reference experiment")
    else:
        write_frozen(result_path, report)


if __name__ == "__main__":
    main()
