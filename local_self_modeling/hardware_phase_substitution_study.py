"""Substitute vibration-reconstructed phase in a frozen bearing classifier."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from .evidence import check_replay
from .hardware_bearing_study import PLAN as BEARING_PLAN
from .hardware_bearing_study import encoder_pulse_train, fetch_file, metadata, vibration_features, write_frozen
from .hardware_shaft_recovery_study import PLAN as SHAFT_PLAN
from .hardware_shaft_recovery_study import frames, read_channel, ridge, spectra_by_window
from .validation import read_json

PLAN = BEARING_PLAN.with_name("hardware-phase-substitution.json")
RESULTS = PLAN.parents[1] / "results"
METHODS = ("measured", "reconstructed", "constant")


def pinned_json(path, sha):
    raw = path.read_bytes()
    check_replay(sha256(raw).hexdigest(), sha, f"fingerprint of {path.name}")
    return read_json(raw)


def angular_samples(time, phase, feature_plan):
    block_turns = feature_plan["revolutions_per_block"]
    if phase[-1] - phase[0] < block_turns or np.any(np.diff(phase) <= 0):
        raise ValueError("reference must be increasing and span a complete block")
    starts = np.linspace(phase[0], phase[-1] - block_turns, feature_plan["blocks_per_trace"])
    points_per_rev = feature_plan["samples_per_revolution"]
    offsets = np.arange(points_per_rev * block_turns) / points_per_rev
    order_grid = (starts[:, None] + offsets).ravel()
    return np.interp(order_grid, phase, time), order_grid


def measured_phase(directory, entry, plan):
    encoder = read_channel(directory, entry, plan, "Channel_2")
    time, phase, _ = encoder_pulse_train(encoder, plan)
    first, last = frames(plan)[[0, -1]]
    if not time[0] < first < last < time[-1]:
        raise ValueError("encoder does not span the shared analysis crop")
    interior = (first < time) & (time < last)
    support = np.r_[first, time[interior], last]
    angle = np.interp(support, time, phase)
    return support, angle - angle[0]


def training_features(directory, entries, plan, feature_plan):
    records = {}
    for entry in entries:
        try:
            time, phase = measured_phase(directory, entry, plan)
            sample_times, _ = angular_samples(time, phase, feature_plan)
            signal = read_channel(directory, entry, plan, "Channel_1")
            features = vibration_features(signal, {"measured": sample_times}, feature_plan)
            records[entry["id"]] = {"features": features["measured"][0]}
        except ValueError as error:
            records[entry["id"]] = {"failure": str(error)}
    return records


def fit_v2(records, entries, classes):
    check_replay(set(records), {entry["id"] for entry in entries}, "training records")
    if any("failure" in row for row in records.values()):
        return {"records": records, "failure": "training must cover both new fault classes"}
    by_class = {
        label: np.asarray([records[entry["id"]]["features"] for entry in entries if metadata(entry)[0] == label])
        for label in classes
    }
    scale = np.maximum(np.std(np.concatenate(list(by_class.values())), axis=0), 1e-10)
    return {"records": records, "classifier": {
        "classes": classes,
        "centres": [np.round(values.mean(axis=0), 10).tolist() for values in by_class.values()],
        "scale": np.round(scale, 10).tolist(),
    }}


def diagnose(features, model):
    distance = ((np.asarray(model["centres"]) - features) / model["scale"])**2
    return model["classes"][int(np.argmin(distance.sum(axis=1)))]


def phase_from_speed(speed, plan):
    velocity = np.asarray(speed)
    return np.r_[0, np.cumsum((velocity[:-1] + velocity[1:]) * plan["frame_step_seconds"] / 2)]


def forecast(directory, entry, plan, feature_plan, shaft_model, fault_model):
    try:
        signal = read_channel(directory, entry, plan, "Channel_1")
        window = shaft_model["window_seconds"]
        spectrum = spectra_by_window(signal, plan, [window])[window]
        speed = ridge(spectrum, plan, shaft_model["harmonics"], shaft_model["penalty"])
        time, phase = frames(plan), phase_from_speed(speed, plan)
        samples, _ = angular_samples(time, phase, feature_plan)
        vector = vibration_features(signal, {"reconstructed": samples}, feature_plan)["reconstructed"][0]
        return {"speed_hz": speed, "features": vector, "diagnosis": diagnose(vector, fault_model)}
    except ValueError as error:
        return {"failure": str(error)}


def coherence(prediction, time, phase, plan, feature_plan):
    if "failure" in prediction:
        return prediction
    phase_estimate = phase_from_speed(prediction["speed_hz"], plan)
    frame_times = frames(plan)
    samples, estimated_angles = angular_samples(frame_times, phase_estimate, feature_plan)
    error_at_samples = (np.interp(samples, time, phase) - estimated_angles).reshape(feature_plan["blocks_per_trace"], -1)
    taper = np.hanning(error_at_samples.shape[1])
    per_order = {}
    for name, order in feature_plan["fault_orders"].items():
        values = []
        for harmonic in range(1, feature_plan["harmonics"] + 1):
            phasors = np.exp(2j * np.pi * order * harmonic * error_at_samples)
            values.append(np.round(np.abs(phasors @ taper / taper.sum()), 8).tolist())
        per_order[name] = values
    maximum = np.max(np.abs(np.interp(frame_times, time, phase) - phase_estimate))
    return {"maximum_cumulative_error_revolutions": round(float(maximum), 8),
            "coherence_by_order_and_harmonic": per_order}


def displacements(entries, rows, classes):
    by_class = {}
    for label in classes:
        class_rows = [rows[entry["id"]] for entry in entries if metadata(entry)[0] == label]
        paired = [row for row in class_rows if "measured" in row and "features" in row["reconstructed"]]
        if not paired:
            continue
        by_class[label] = {
            "count": len(paired),
            "median_shift_in_log_peak_contrast": [
                round(median(row["reconstructed"]["features"][i] - row["measured"]["features"][i]
                             for row in paired), 8) for i in (0, 1)
            ],
            "median_block_coherence_by_order_and_harmonic": {
                name: np.round(np.median(
                    [row["coherence"]["coherence_by_order_and_harmonic"][name] for row in paired], axis=(0, 2),
                ), 8).tolist() for name in ("inner", "outer")
            },
        }
    return by_class


def comparisons(directory, entry, prediction, plan, feature_plan, fault_model):
    try:
        time, phase = measured_phase(directory, entry, plan)
        references = {
            "measured": angular_samples(time, phase, feature_plan)[0],
            "constant": angular_samples(time[[0, -1]], phase[[0, -1]], feature_plan)[0],
        }
        signal = read_channel(directory, entry, plan, "Channel_1")
        features = vibration_features(signal, references, feature_plan)
        result = {method: {"features": rows[0], "diagnosis": diagnose(rows[0], fault_model)}
                  for method, rows in features.items()}
        return {**result, "coherence": coherence(prediction, time, phase, plan, feature_plan)}
    except ValueError as error:
        return {"failure": str(error)}


def counts(entries, outputs, method, labels):
    confusion = [[0] * len(labels) for _ in labels]
    unscored = 0
    for entry in entries:
        prediction = outputs[entry["id"]].get(method, {}).get("diagnosis")
        if prediction is None:
            unscored += 1
        else:
            truth = metadata(entry)[0]
            confusion[labels.index(truth)][labels.index(prediction)] += 1
    return {"correct": sum(confusion[i][i] for i in range(len(labels))), "total": len(entries), "unscored": unscored,
            "confusion": confusion}


def score(entries, forecasts, reference, gates, plan):
    rows = {entry["id"]: {"reconstructed": forecasts[entry["id"]], **reference[entry["id"]]} for entry in entries}
    labels = gates["classes"]
    totals = {method: counts(entries, rows, method, labels) for method in METHODS}
    scheduled = {
        schedule: {method: counts([entry for entry in entries if metadata(entry)[1] == schedule], rows, method, labels)
                   for method in METHODS}
        for schedule in plan["testing_schedules"]
    }

    def qualifies(method):
        return totals[method]["correct"] >= gates["min_correct"] and all(
            result[method]["correct"] >= gates["min_correct_per_schedule"] for result in scheduled.values()
        )

    measured_ok = qualifies("measured")
    recovered = totals["reconstructed"]["correct"]
    comparisons_pass = {
        "measured_qualifies": measured_ok,
        "reconstructed_qualifies": qualifies("reconstructed"),
        "deficit_to_measured": totals["measured"]["correct"] - recovered <= plan["max_count_deficit_to_measured"],
        "gain_over_constant": recovered - totals["constant"]["correct"] >= gates["min_gain_over_constant"],
    }
    metrics = [row["coherence"] for row in reference.values() if "coherence" in row and "failure" not in row["coherence"]]
    return {
        "by_schedule": scheduled, "totals": totals, "gates": comparisons_pass,
        "accepted": all(comparisons_pass.values()),
        "median_maximum_cumulative_error_revolutions": round(median(
            m["maximum_cumulative_error_revolutions"] for m in metrics), 8) if metrics else None,
        "median_block_coherence": {
            name: round(median(value for m in metrics for value in m["coherence_by_order_and_harmonic"][name][0]), 8)
            for name in ("inner", "outer")
        } if metrics else {},
        "exploratory_feature_displacement": displacements(entries, rows, labels),
    }


def frozen_feature_pipeline(plan, feature_plan):
    old = pinned_json(RESULTS / "hardware-bearing-calibration.json", plan["fault_classifier_sha256"])
    canonical = old["models"]["shaft_phase"]
    n_widths = len(feature_plan["peak_half_width_orders"])
    band, width = divmod(canonical["candidate"], n_widths)
    feature_plan = {
        **feature_plan,
        "demodulation_bands_hz": [feature_plan["demodulation_bands_hz"][band]],
        "peak_half_width_orders": [feature_plan["peak_half_width_orders"][width]],
        "blocks_per_trace": plan["blocks_per_trace"],
    }
    previous = pinned_json(RESULTS / "hardware-shaft-calibration.json", plan["phase_estimator_sha256"])
    shaft_model = previous["candidates"][previous["selected"]]
    return feature_plan, shaft_model, canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "calibrate", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="fetch and replay all 42 recordings")
    parser.add_argument("--calibration", type=Path, default=RESULTS / "hardware-phase-substitution-calibration.json")
    parser.add_argument("--predictions", type=Path, default=RESULTS / "hardware-phase-substitution-predictions.json")
    parser.add_argument("--report", type=Path, default=RESULTS / "hardware-phase-substitution.json")
    args = parser.parse_args()
    raw_plan, raw_bearing, raw_shaft = (path.read_bytes() for path in (PLAN, BEARING_PLAN, SHAFT_PLAN))
    plan, feature_plan, shaft_plan = (read_json(raw) for raw in (raw_plan, raw_bearing, raw_shaft))
    cohorts = plan["comparison_records"]
    manifests = {version: PLAN.with_name(cohort["manifest"]).read_bytes() for version, cohort in cohorts.items()}
    entries = {version: read_json(raw) for version, raw in manifests.items()}
    heldout = {version: [entry for entry in version_entries if metadata(entry)[1] in plan["testing_schedules"]]
               for version, version_entries in entries.items()}
    v2_train = [entry for entry in entries["v2"] if metadata(entry)[1] in plan["training_schedules"]]
    all_entries = v2_train + heldout["v1"] + heldout["v2"]
    raw_checks = {entry["id"] for entry in all_entries if args.full or entry["filename"] in plan["ci_raw_checks"]}
    if args.stage == "fetch":
        args.dataset.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda entry: fetch_file(args.dataset, entry),
                          [entry for entry in all_entries if entry["id"] in raw_checks]))
        return

    provenance = sha256(raw_plan + raw_bearing + raw_shaft + b"".join(manifests.values())).hexdigest()
    feature_plan, shaft_model, canonical = frozen_feature_pipeline(plan, feature_plan)
    if args.stage == "calibrate":
        features = training_features(args.dataset, v2_train, shaft_plan, feature_plan)
        v2 = fit_v2(features, v2_train, cohorts["v2"]["classes"])
        write_frozen(args.calibration, {"protocol_sha256": provenance, "v2": v2})
        return
    raw_calibration = args.calibration.read_bytes()
    calibration = read_json(raw_calibration)
    check_replay(calibration["protocol_sha256"], provenance, "analysis provenance")
    check_replay(calibration["v2"], fit_v2(calibration["v2"]["records"], v2_train, cohorts["v2"]["classes"]),
                 "frozen calibration from recorded features")
    if "failure" in calibration["v2"]:
        raise ValueError(calibration["v2"]["failure"])
    models = {"v1": {"classes": cohorts["v1"]["classes"], "centres": canonical["centres"], "scale": canonical["scale"]},
              "v2": calibration["v2"]["classifier"]}
    calibration_sha = sha256(raw_calibration).hexdigest()
    if args.stage == "predict":
        records = {version: {entry["id"]: forecast(args.dataset, entry, shaft_plan, feature_plan, shaft_model, models[version])
                             for entry in version_entries}
                   for version, version_entries in heldout.items()}
        write_frozen(args.predictions, {"calibration_sha256": calibration_sha, "records": records})
        return
    raw_predictions = args.predictions.read_bytes()
    predictions = read_json(raw_predictions)
    check_replay(predictions["calibration_sha256"], calibration_sha, "locked diagnosis calibration")
    predictions = predictions["records"]
    result = {"predictions_sha256": sha256(raw_predictions).hexdigest(), "comparators": {}, "cohorts": {}}
    if args.stage == "verify":
        expected = read_json(args.report.read_bytes())
        subset = [entry for entry in v2_train if entry["id"] in raw_checks]
        observed = training_features(args.dataset, subset, shaft_plan, feature_plan)
        check_replay(observed, {entry["id"]: calibration["v2"]["records"][entry["id"]] for entry in subset},
                     "v2 raw calibration replay")
    for version, version_entries in heldout.items():
        check_replay(set(predictions[version]), {entry["id"] for entry in version_entries}, "registered predictions")
        reference = {} if args.stage == "validate" else expected["comparators"][version]
        for entry in version_entries:
            key = entry["id"]
            frozen = predictions[version][key]
            if "failure" not in frozen:
                check_replay(frozen["diagnosis"], diagnose(frozen["features"], models[version]),
                             f"vibration-only classification at {entry['filename']}")
            if args.stage == "validate":
                reference[key] = comparisons(args.dataset, entry, frozen, shaft_plan, feature_plan, models[version])
            elif key in raw_checks:
                new_forecast = forecast(args.dataset, entry, shaft_plan, feature_plan, shaft_model, models[version])
                check_replay(new_forecast, predictions[version][key], f"vibration-only forecast at {entry['filename']}")
                new_comparators = comparisons(args.dataset, entry, new_forecast, shaft_plan, feature_plan, models[version])
                check_replay(new_comparators, reference[key], f"comparators at {entry['filename']}")
            for method in ("measured", "constant"):
                if method in reference[key]:
                    comparator = reference[key][method]
                    check_replay(comparator["diagnosis"], diagnose(comparator["features"], models[version]),
                                 f"{method} classification at {entry['filename']}")
        result["comparators"][version] = reference
        result["cohorts"][version] = score(version_entries, predictions[version], reference, cohorts[version], plan)
    if args.stage == "validate":
        write_frozen(args.report, result)
    else:
        check_replay(result, expected, "paired substitution report")
    for version, summary in result["cohorts"].items():
        print(version, summary["gates"], {method: row["correct"] for method, row in summary["totals"].items()})


if __name__ == "__main__":
    main()
