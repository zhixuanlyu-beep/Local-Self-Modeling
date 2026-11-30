"""Compare task-aware and phase-aware timing on fresh physical recordings."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import numpy as np

from .evidence import check_replay
from .hardware_bearing_study import write_frozen
from .hardware_phase_substitution_study import RESULTS, phase_from_speed, pinned_json
from .hardware_shaft_recovery_study import frames
from .hardware_vibrobox_archive import fetch_members
from .hardware_vibrobox_task_study import (
    choose_velocity, classify_phase, corrected_phase, envelope, reveal, tachometer, vibration,
)
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments" / "hardware-vibrobox-trajectory-sampling.json"
METHODS = ("uniform", "task", "phase")


def library(plan, historic, forecasts, setup):
    return {
        key: np.asarray(historic["truth"][key]["phase"]) - phase_from_speed(forecasts[key]["speed_hz"], setup)
        for key in plan["residual_library"]
    }


def select(dataset, index, plan, model, residuals):
    try:
        wave = vibration(dataset, index, plan)
        signal = envelope(wave, plan)
        speed = choose_velocity(plan, wave, model["velocity_model"])
    except ValueError as error:
        return {"failure": str(error)}
    estimate = phase_from_speed(speed, plan)
    time = frames(plan)
    schedules = plan["schedules"]
    outcomes = {name: [] for name in schedules}
    ignored = []
    for scenario, delta in residuals.items():
        full = estimate + delta
        fitted = {name: corrected_phase(estimate, positions, full[positions]) for name, positions in schedules.items()}
        if any(np.any(np.diff(phase) <= 0) for phase in [full, *fitted.values()]):
            ignored.append(scenario)
            continue
        reference = classify_phase(signal, time, full, plan, model)
        alternatives = {name: classify_phase(signal, time, curve, plan, model) for name, curve in fitted.items()}
        if any("failure" in row for row in [reference, *alternatives.values()]):
            ignored.append(scenario)
            continue
        for name, curve in fitted.items():
            alternative = alternatives[name]
            outcomes[name].append({
                "changed": alternative["diagnosis"] != reference["diagnosis"],
                "feature_shift": abs(alternative["feature"] - reference["feature"]),
                "phase_error": float(max(abs(curve - full))),
            })
    scores = {
        name: {"changes": sum(case["changed"] for case in rows),
               "mean_feature_shift": round(mean(case["feature_shift"] for case in rows), 8),
               "mean_max_frame_error": round(mean(case["phase_error"] for case in rows), 8)}
        for name, rows in outcomes.items() if rows
    }
    task = min(schedules, key=lambda name: (scores[name]["changes"], scores[name]["mean_feature_shift"])) if scores else "uniform"
    phase = min(schedules, key=lambda name: scores[name]["mean_max_frame_error"]) if scores else "uniform"
    return {"speed_hz": speed, "skipped_scenarios": ignored, "scores": scores,
            "timing": {"uniform": "uniform", "task": task, "phase": phase}}


def predict(dataset, index, chosen, plan, model):
    if "failure" in chosen:
        return chosen
    try:
        time, truth, _ = tachometer(dataset, index, plan)
        signal = envelope(vibration(dataset, index, plan), plan)
    except ValueError as error:
        return {"failure": str(error)}
    estimate = phase_from_speed(chosen["speed_hz"], plan)
    time_grid = frames(plan)
    result = {}
    for method in METHODS:
        positions = plan["schedules"][chosen["timing"][method]]
        reads = np.round(np.interp(time_grid[positions], time, truth), 10).tolist()
        phase = corrected_phase(estimate, positions, reads)
        result[method] = {"reads": reads, **classify_phase(signal, time_grid, phase, plan, model)}
    return result


def score(spec, plan, timing, predicted, truth):
    methods = (*METHODS, "measured")
    details = {}
    totals = {name: {"H": 0, "O": 0} for name in methods}
    for key, label in spec["holdout"].items():
        rows = {method: predicted[key].get(method, predicted[key]) for method in METHODS}
        rows["measured"] = truth[key].get("measured", truth[key])
        record = {"label": label, "methods": rows}
        for method, row in rows.items():
            totals[method][label] += row.get("diagnosis") == label
        if "phase" in truth[key] and "speed_hz" in timing[key] and "failure" not in predicted[key]:
            estimate = phase_from_speed(timing[key]["speed_hz"], plan)
            full = np.asarray(truth[key]["phase"])
            errors = {}
            for method in METHODS:
                positions = plan["schedules"][timing[key]["timing"][method]]
                reads = rows[method]["reads"]
                check_replay(reads, full[positions].tolist(), f"matched sparse and full tacho for {key}/{method}")
                phase = corrected_phase(estimate, positions, reads)
                errors[method] = round(float(max(abs(phase - full))), 8)
            record["max_frame_errors"] = errors
        details[key] = record
    counts = {name: sum(row.values()) for name, row in totals.items()}
    gates = {
        "reference_qualified": counts["measured"] >= spec["minimum_full_reference"] and
        min(totals["measured"].values()) >= spec["minimum_full_reference_per_class"],
        "task_accuracy": counts["task"] >= spec["minimum_task_correct"],
        "task_gain_over_uniform": counts["task"] - counts["uniform"] >= spec["minimum_gain"],
        "task_gain_over_phase": counts["task"] - counts["phase"] >= spec["minimum_gain"],
    }
    pair = {method: {"task_only": 0, "comparison_only": 0} for method in ("uniform", "phase")}
    for record in details.values():
        label, rows = record["label"], record["methods"]
        task_ok = rows["task"].get("diagnosis") == label
        for comparator in pair:
            comparator_ok = rows[comparator].get("diagnosis") == label
            pair[comparator]["task_only"] += task_ok and not comparator_ok
            pair[comparator]["comparison_only"] += comparator_ok and not task_ok
    errors = [row["max_frame_errors"] for row in details.values() if "max_frame_errors" in row]
    return {
        "details": details, "correct": counts, "correct_by_class": totals, "gates": gates,
        "accepted": all(gates.values()), "paired_changes": pair,
        "median_max_frame_errors": {name: round(median(row[name] for row in errors), 8) for name in METHODS} if errors else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "select", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    spec = read_json(raw)

    def load(relative):
        return pinned_json(RESULTS.parent / relative, spec["sources"][relative])

    plan = load(spec["base"])
    check_replay(set(plan["recordings"]) & set(spec["holdout"]), set(), "new recordings disjoint from every previous trial")
    plan["members"] = spec["members"]
    if args.stage == "fetch":
        fetch_members(args.dataset, plan["archive"], plan["members"])
        return
    model = load("results/hardware-vibrobox-task-calibration.json")
    plan["amplitude_order_candidates"] = [plan["amplitude_order_candidates"][model["order_index"]]]
    model["order_index"] = 0

    prefix = RESULTS / "hardware-vibrobox-trajectory"
    timing_file = prefix.with_name(prefix.name + "-timing.json")
    predictions_file = prefix.with_name(prefix.name + "-predictions.json")
    report_file = prefix.with_name(prefix.name + "-report.json")
    protocol = sha256(raw).hexdigest()
    if args.stage in ("select", "verify"):
        prior = load("results/hardware-vibrobox-task-report.json")
        older = load("results/hardware-vibrobox-task-predictions.json")
        residuals = library(spec, prior, older["records"], plan)
        replay_timing = {"protocol_sha256": protocol, "records": {
            key: select(args.dataset, key, plan, model, residuals) for key in spec["holdout"]
        }}
        if args.stage == "select":
            write_frozen(timing_file, replay_timing)
            return
    raw_timing = timing_file.read_bytes()
    frozen_timing = read_json(raw_timing)
    check_replay(frozen_timing["protocol_sha256"], protocol, "timing protocol")
    if args.stage == "verify":
        check_replay(frozen_timing, replay_timing, "vibration-only timing selection")
    timing = frozen_timing["records"]
    timing_sha = sha256(raw_timing).hexdigest()
    if args.stage in ("predict", "verify"):
        replay_predictions = {"timing_sha256": timing_sha, "records": {
            key: predict(args.dataset, key, timing[key], plan, model) for key in spec["holdout"]
        }}
        if args.stage == "predict":
            write_frozen(predictions_file, replay_predictions)
            return
    raw_predictions = predictions_file.read_bytes()
    predictions = read_json(raw_predictions)
    check_replay(predictions["timing_sha256"], timing_sha, "timing provenance")
    if args.stage == "verify":
        check_replay(predictions, replay_predictions, "raw sparse diagnosis")
    truth = {key: reveal(args.dataset, key, plan, model) for key in spec["holdout"]}
    outcome = {"predictions_sha256": sha256(raw_predictions).hexdigest(), "truth": truth,
               **score(spec, plan, timing, predictions["records"], truth)}
    if args.stage == "validate":
        write_frozen(report_file, outcome)
    else:
        check_replay(read_json(report_file.read_bytes()), outcome, "new random-schedule trials")
    print(outcome["correct"], outcome["gates"], outcome["median_max_frame_errors"], outcome["paired_changes"])


if __name__ == "__main__":
    main()
