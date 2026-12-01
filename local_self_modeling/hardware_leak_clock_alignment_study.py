"""Stress the frozen three-tank localized residual with pressure clock errors."""

import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .evidence import check_replay
from .hardware_leak_study import Operation, detector_inputs, first_run, metered_onset, operating_streams, write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/hardware-leak-clock-alignment.json"
PREDICTION = ROOT / "results/hardware-leak-clock-alignment-predictions.json"
REPORT = ROOT / "results/hardware-leak-clock-alignment.json"
ZERO = (0, 0, 0)


def offsets(sensor, shift):
    return tuple(shift if channel == sensor else 0 for channel in (1, 2, 3))


def shifted_operation(operation, shifts):
    clocks = set.intersection(*(set(t - shift for t in operation.levels) for shift in shifts))
    levels = {t: np.array([operation.levels[t + shift][i] for i, shift in enumerate(shifts)]) for t in sorted(clocks)}
    return Operation(levels, operation.inputs)


def build_predictions(archive, plan, prior, model, original):
    operation = operating_streams(archive, prior["holdout_prefix"], prior)
    origin = min(operation.levels)
    thresholds = np.asarray(model["thresholds"]["local"]) - 1e-13

    @lru_cache(maxsize=None)
    def local_scores(shifts):
        times, data, _ = detector_inputs(shifted_operation(operation, shifts), model["model"], prior)
        return dict(zip(map(int, times), data["local"], strict=True))

    def decisions(rows):
        return {t: int(y[0] >= thresholds[0]) + 2*int(y[1] >= thresholds[1]) for t, y in rows.items()}

    aligned = local_scores(ZERO)
    original_mask = [a+2*b for a, b in original["flags"]["local"]]
    check_replay({str(t-origin): decision for t, decision in decisions(aligned).items()},
                 dict(zip(map(str, original["seconds"]), original_mask, strict=True)), "pre-existing zero-delay masks")
    delays = plan["single_sensor_delays_seconds"]
    raw = {(sensor, delay): decisions(local_scores(offsets(sensor, -delay)))
           for sensor in (1, 2, 3) for delay in delays}
    downstream = {delay: decisions({t: (v[0], aligned[t-delay][1]) for t, v in aligned.items() if t-delay in aligned})
                  for delay in delays}
    bound = plan["correction_bound_seconds"]
    corrections = [(None, 0)] + [(sensor, delay) for sensor in (1, 2, 3) for delay in range(1, bound+1)]
    robust = {}
    for case in plan["robust_cases"]:
        injected = offsets(case["sensor"], -case["delay"])
        worlds = []
        for sensor, delay in corrections:
            combined = tuple(a+b for a, b in zip(injected, offsets(sensor, delay), strict=True))
            worlds.append(decisions(local_scores(combined)))
        robust[case["name"]] = (case, worlds)
    baseline = decisions(aligned)
    seconds = sorted(set.intersection(set(baseline), *(set(row) for row in raw.values()),
                                      *(set(row) for row in downstream.values()),
                                      *(set(row) for _, worlds in robust.values() for row in worlds)))

    def ordered(trace):
        return [trace[t] for t in seconds]

    conditional = {}
    direct = ordered(baseline)
    for name, (case, worlds) in robust.items():
        paths = [ordered(row) for row in worlds]
        if case["delay"] <= bound:
            correct_world = corrections.index((case["sensor"], case["delay"]))
            check_replay(paths[correct_world], direct, "true in-class correction restores synchronized flags")
        consensus = [row[0] if len(set(row)) == 1 else None for row in zip(*paths, strict=True)]
        conditional[name] = {"case": case, "candidate_masks": paths, "issued_masks": consensus}

    return {
        "clock_origin": origin, "target_seconds": [t-origin for t in seconds], "aligned_masks": direct,
        "raw_pressure": {f"tank_{sensor}_{delay}": ordered(row) for (sensor, delay), row in raw.items()},
        "downstream": {str(delay): ordered(row) for delay, row in downstream.items()},
        "corrections": [list(correction) for correction in corrections], "consensus": conditional,
        "source_heights": [[t-origin, *values.tolist()] for t, values in operation.levels.items()],
        "source_pump_inputs": [[t-origin, *values.tolist()] for t, values in operation.inputs[model["model"]["source"]].items()],
    }


def ratio(num, den):
    return round(num/den, 12) if den else None


def metrics(seconds, masks, onsets, confirmation, latency=0):
    truth = [int(t >= onsets[0])+2*int(t >= onsets[1]) for t in seconds]
    issued = [(t, pred, label) for t, pred, label in zip(seconds, masks, truth, strict=True) if pred is not None]
    correct = sum(pred == label for _, pred, label in issued)
    details = []
    for j in (0, 1):
        mask = 1 << j
        pos = [bool(pred & mask) for _, pred, label in issued if label & mask]
        neg = [bool(pred & mask) for _, pred, label in issued if not label & mask]
        alarm = first_run(seconds, (p is not None and (p & mask) != 0 for p in masks), confirmation)
        target = None if alarm is None else alarm+confirmation-1
        emitted = None if target is None else target+latency
        details.append({
            "balanced_accuracy": round((sum(pos)/len(pos) + 1-sum(neg)/len(neg))/2, 12) if pos and neg else None,
            "pre_onset_flag_fraction": ratio(sum(neg), len(neg)),
            "target_alarm_second": target, "release_alarm_second": emitted,
            "release_alarm_minus_meter_seconds": None if emitted is None else emitted-onsets[j],
        })
    return {
        "seconds": len(seconds), "issued": len(issued), "correct": correct, "incorrect": len(issued)-correct,
        "coverage": ratio(len(issued), len(seconds)), "issued_exact_accuracy": ratio(correct, len(issued)), "tanks": details,
    }


def compare(archive, plan, prior, prediction):
    onsets = [metered_onset(archive, prior["holdout_prefix"], tank, prior)-prediction["clock_origin"]
              for tank in prior["holdout_meter_tanks"]]
    clock = prediction["target_seconds"]
    confirmation = prior["alarm_confirmation_seconds"]
    aligned = prediction["aligned_masks"]
    raw = prediction["raw_pressure"]
    downstream = prediction["downstream"]
    bound = plan["correction_bound_seconds"]
    raw_metrics = {name: metrics(clock, row, onsets, confirmation) for name, row in raw.items()}

    def compare_masks(x, y):
        return [sum((a ^ b) & (1 << t) != 0 for a, b in zip(x, y, strict=True)) for t in (0, 1)]

    raw_changes = {name: compare_masks(row, aligned) for name, row in raw.items()}
    downstream_changes = {name: compare_masks(row, aligned) for name, row in downstream.items()}
    base = metrics(clock, aligned, onsets, confirmation)
    robust = {}
    for name, row in prediction["consensus"].items():
        metrics_row = metrics(clock, row["issued_masks"], onsets, confirmation, bound)
        metrics_row["issued_aligned_disagreements"] = sum(a is not None and a != b
                                                         for a, b in zip(row["issued_masks"], aligned, strict=True))
        metrics_row["within_bound"] = row["case"]["delay"] <= bound
        robust[name] = metrics_row
    worst_delays = [row["issued_exact_accuracy"] for key, row in raw_metrics.items() if key.endswith("_20")]
    gates = {
        "original_zero_delay_replayed": True,
        "downstream_first_tank_unchanged": all(row[0] == 0 for row in downstream_changes.values()),
        "upstream_affects_other_tank": any(changes[1 if name.startswith("tank_1_") else 0] > 0
                                          for name, changes in raw_changes.items()),
        "large_raw_delay_lowers_accuracy": base["issued_exact_accuracy"]-min(worst_delays) >= plan["min_misalignment_mask_loss"],
        "in_class_consensus_preserves_accuracy_and_coverage": all(
            row["coverage"] >= plan["min_robust_coverage"] and row["issued_exact_accuracy"] is not None
            and row["issued_exact_accuracy"] >= plan["min_robust_issued_accuracy"] and row["issued_aligned_disagreements"] == 0
            for row in robust.values() if row["within_bound"]),
    }
    return {
        "meter_onsets": onsets, "aligned": base, "raw_pressure": raw_metrics, "raw_mask_changes": raw_changes,
        "downstream": {name: metrics(clock, row, onsets, confirmation) for name, row in downstream.items()},
        "downstream_mask_changes": downstream_changes, "consensus": robust, "gates": gates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    raw_plan = PLAN.read_bytes()
    plan = read_json(raw_plan)
    raw_prior, raw_model, raw_original = ((ROOT / plan[key]).read_bytes()
                                          for key in ("source_protocol", "frozen_calibration", "original_prediction"))
    prior, model, original = map(read_json, (raw_prior, raw_model, raw_original))
    check_replay(sha256(args.dataset.read_bytes()).hexdigest(), prior["source"]["archive_sha256"], "pinned tank archive")
    check_replay(model["plan_sha256"], sha256(raw_prior).hexdigest(), "frozen detector from the previous protocol")
    check_replay(original["calibration_sha256"], sha256(raw_model).hexdigest(), "original predictions link to frozen detector")
    with ZipFile(args.dataset) as archive:
        prediction = build_predictions(archive, plan, prior, model, original)
        prediction.update({"protocol_sha256": sha256(raw_plan).hexdigest(),
                           "calibration_sha256": sha256(raw_model).hexdigest(),
                           "previous_prediction_sha256": sha256(raw_original).hexdigest()})
        if args.stage == "predict":
            write_frozen(PREDICTION, prediction)
            return
        raw_prediction = PREDICTION.read_bytes()
        check_replay(read_json(raw_prediction), prediction, "clock predictions reproduced before opening meter workbooks")
        report = compare(archive, plan, prior, prediction)
    report["prediction_sha256"] = sha256(raw_prediction).hexdigest()
    if args.stage == "validate":
        write_frozen(REPORT, report)
    else:
        check_replay(read_json(REPORT.read_bytes()), report, "clock alignment against independent meters")
    print("Clock alignment gates:", report["gates"])
    print("Common seconds and aligned accuracy:", report["aligned"]["seconds"], report["aligned"]["issued_exact_accuracy"])
    print("Buffered consensus:", {k: {s: r[s] for s in ("issued", "incorrect", "coverage", "issued_exact_accuracy")}
                                 for k, r in report["consensus"].items()})


if __name__ == "__main__":
    main()
