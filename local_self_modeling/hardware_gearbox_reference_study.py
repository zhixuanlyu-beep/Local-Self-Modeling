"""Test agreement among physical shaft references and use them for diagnosis."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from .evidence import check_replay
from .hardware_bearing_study import encoder_pulse_train, fetch_file, verify_digest, write_frozen
from .hardware_shaft_recovery_study import PLAN as OTTAWA_PLAN
from .hardware_shaft_recovery_study import frames, measure_reference, ridge, spectra_by_window, speed_nrmse, trace_scores
from .validation import read_json

PLAN = OTTAWA_PLAN.with_name("hardware-gearbox-reference.json")
RESULTS = PLAN.parents[1] / "results"


def read_channels(directory, entry, plan, names):
    path = directory / entry["filename"]
    verify_digest(path, entry)
    with path.open(encoding="ascii") as stream:
        header = {}
        for line in islice(stream, 40):
            fields = line.rstrip("\r\n").split("\t")
            header[fields[0]] = fields
            if fields[0] == "Time (seconds) and Data Channels":
                break
        required = ("Legend", "Volts/Unit", "Time (seconds) and Data Channels")
        if not all(row in header for row in required):
            raise ValueError("unrecognized sensor header")
        missing = set(names) - set(header["Legend"])
        if missing:
            raise ValueError(f"unavailable channels: {sorted(missing)}")
        columns = [header["Legend"].index(name) for name in names]
        gains = np.asarray([float(header["Volts/Unit"][column]) for column in columns])
        values = np.loadtxt(stream, delimiter="\t", usecols=columns, max_rows=plan["raw_samples"], ndmin=2)
        if len(values) != plan["raw_samples"] or not np.all(np.isfinite(values)) or np.any(gains <= 0):
            raise ValueError("wrong sample count or invalid waveform calibration")
    return dict(zip(names, (values / gains).T, strict=True))


def source_plan(plan, source):
    ratio = source["speed_ratio"]
    ratio = ratio[0] / ratio[1] if isinstance(ratio, list) else ratio
    return {
        **plan,
        "encoder_pulses_per_revolution": source["pulses_per_revolution"] * ratio,
        "encoder_rising_threshold_volts": source["threshold"],
        "valid_pulse_gap_samples": source["valid_gaps"],
    }


def references(directory, entry, plan):
    sources = plan["sources"]
    try:
        waveforms = read_channels(directory, entry, plan, [source["channel"] for source in sources.values()])
    except ValueError as error:
        return {name: {"failure": str(error)} for name in sources}
    traces = {}
    for name, source in sources.items():
        try:
            traces[name] = measure_reference(waveforms[source["channel"]], source_plan(plan, source))
        except ValueError as error:
            traces[name] = {"failure": str(error)}
    return traces


def anchor_check(refs, plan):
    failures = {name: ref["failure"] for name, ref in refs.items() if "failure" in ref}
    if failures:
        return {"pass": False, "failures": failures}
    input_speed = refs["input_encoder"]["speed_hz"]
    output_speed = refs["output_encoder"]["speed_hz"]
    tachometer = np.asarray(refs["tachometer"]["speed_hz"])
    agreement = speed_nrmse(output_speed, input_speed)
    hypotheses = plan["scale_hypotheses"]
    tolerance = plan["anchor_pair_tolerance"]
    gap = plan["anchor_gap_tolerance"]

    def challenge(injected):
        errors = [round(max(speed_nrmse(tachometer * injected * scale, source)
                            for source in (input_speed, output_speed)), 8)
                  for scale in hypotheses]
        winner = min(range(len(hypotheses)), key=errors.__getitem__)
        winner_gap = sorted(errors)[1] - errors[winner]
        return {"errors": errors, "scale": hypotheses[winner], "pass": bool(
            hypotheses[winner] * injected == 1 and errors[winner] <= tolerance and winner_gap >= gap)}

    outcomes = {str(multiplier): challenge(multiplier) for multiplier in hypotheses}
    return {
        "pass": agreement <= tolerance and all(outcome["pass"] for outcome in outcomes.values()),
        "encoder_pair_nrmse": round(agreement, 8),
        "hypotheses": outcomes,
    }


def integrate_speed(estimate, plan):
    speed = np.asarray(estimate)
    return np.r_[0, np.cumsum((speed[1:] + speed[:-1]) * plan["frame_step_seconds"] / 2)]


def phase_spectrum(signal, phase, plan, times):
    revolutions = plan["revolutions_per_block"]
    subdivisions = plan["samples_per_revolution"]
    turns = int(phase[-1] / revolutions)
    if turns < 2 or not np.all(np.diff(phase) > 0):
        raise ValueError("fewer than two complete blocks or a nonmonotone phase")
    points = revolutions * subdivisions
    grid = np.arange(turns * points) / subdivisions
    phase_time = np.interp(grid, phase, times)
    blocks = np.interp(phase_time * plan["raw_frequency_hz"], np.arange(len(signal)), signal).reshape(-1, points)
    spectrum = abs(np.fft.rfft((blocks - blocks.mean(axis=1, keepdims=True)) * np.hanning(points), axis=1))**2
    return np.fft.rfftfreq(points, d=1 / subdivisions), spectrum


def peak_score(waveform, phase, plan, target_orders, times):
    frequency, power = phase_spectrum(waveform, phase, plan, times)
    width = plan["peak_half_width_orders"]
    contrasts = []
    for order in target_orders:
        distance = abs(frequency - order)
        peak = power[:, distance <= width].mean(axis=1)
        background = power[:, (distance >= 1.5 * width) & (distance <= 2.75 * width)].mean(axis=1)
        contrasts.append(np.log((peak + 1e-30) / (background + 1e-30)))
    return round(float(np.median(np.mean(contrasts, axis=0))), 8)


def diagnostic_features(raw, phase, plan, times=None):
    if times is None:
        times = frames(plan)
    rate = plan["raw_frequency_hz"]
    bearing = raw[plan["bearing_channel"]]
    gear = raw[plan["gear_channel"]]
    bearing_band = butter(4, plan["bearing_band_hz"], btype="bandpass", fs=rate, output="sos")
    envelope = abs(hilbert(sosfiltfilt(bearing_band, bearing)))
    envelope = sosfiltfilt(butter(4, 400, fs=rate, output="sos"), envelope)
    gear_band = butter(4, plan["gear_band_hz"], btype="bandpass", fs=rate, output="sos")
    gear = sosfiltfilt(gear_band, gear)
    gear_span = plan["gear_sideband_count"]
    return [
        peak_score(envelope, phase, plan,
                   [plan["bearing_order"] * i for i in range(1, 1 + plan["bearing_harmonics"])], times),
        peak_score(gear, phase, plan, [plan["gear_mesh_order"] + plan["gear_shaft_order"] * i
                                     for i in range(-gear_span, gear_span + 1) if i], times),
    ]


def learn(directory, entries, plan):
    names = [plan["bearing_channel"], plan["gear_channel"]]
    features = {}
    format_check = None
    for entry in entries:
        if entry["filename"] == plan["anchor_format_file"]:
            refs = references(directory, entry, plan)
            format_check = {**anchor_check(refs, plan), "references": refs}
            input_truth = refs["input_encoder"]
        else:
            input_plan = {**plan, "sources": {"input_encoder": plan["sources"]["input_encoder"]}}
            input_truth = references(directory, entry, input_plan)["input_encoder"]
        try:
            if "failure" in input_truth:
                raise ValueError(input_truth["failure"])
            raw = read_channels(directory, entry, plan, names)
            features[entry["configuration"]] = diagnostic_features(raw, input_truth["phase_revolutions"], plan)
        except ValueError as error:
            features[entry["configuration"]] = {"failure": str(error)}
    if any("failure" in row for row in features.values()):
        return {"format": format_check, "centroids": features, "failure": "calibration trace unavailable"}
    scale = np.round(np.maximum(np.std(list(features.values()), axis=0), 1e-10), 10).tolist()
    return {"format": format_check, "centroids": features, "scales": scale}


def classify(features, learned):
    centroids = learned["centroids"]
    label = min(sorted(centroids), key=lambda key:
                np.sum(((np.asarray(centroids[key]) - features) / learned["scales"])**2))
    return {"features": features, "diagnosis": label}


def diagnose(raw, phase, plan, learned):
    try:
        return classify(diagnostic_features(raw, phase, plan), learned)
    except ValueError as error:
        return {"failure": str(error)}


def forecast(directory, entries, plan, model, learned):
    records = {}
    window = model["window_seconds"]
    names = [plan["vibration_channel"], plan["bearing_channel"], plan["gear_channel"]]
    for entry in entries:
        try:
            raw = read_channels(directory, entry, plan, names)
            spectra = spectra_by_window(raw[plan["vibration_channel"]], plan, [window])[window]
            speed = ridge(spectra, plan, model["harmonics"], model["penalty"])
            records[entry["filename"]] = {"speed_hz": speed, **diagnose(raw, integrate_speed(speed, plan), plan, learned)}
        except ValueError as error:
            records[entry["filename"]] = {"failure": str(error)}
    return records


def compare_methods(directory, entries, plan, forecasts, learned):
    rows = {}
    fault_sets = {"healthy": (), "gear": ("gear",), "bearing": ("bearing",), "both": ("bearing", "gear")}
    for entry in entries:
        name = entry["filename"]
        label = entry["configuration"]
        refs = references(directory, entry, plan)
        anchor = anchor_check(refs, plan)
        truth = refs["input_encoder"]
        prediction = forecasts[name]
        speed_forecast = {"speed_hz": prediction["speed_hz"]} if "speed_hz" in prediction else prediction
        row = {"expected": label, "reference": refs, "anchor": anchor,
               "reconstructed": prediction, "shaft_scores": trace_scores(speed_forecast, truth, plan)}
        try:
            if "failure" in truth:
                raise ValueError(truth["failure"])
            raw = read_channels(directory, entry, plan, [plan["bearing_channel"], plan["gear_channel"]])
            angle = truth["phase_revolutions"]
            row["measured"] = diagnose(raw, angle, plan, learned)
            row["constant"] = diagnose(raw, np.linspace(0, angle[-1], len(angle)), plan, learned)
        except ValueError as error:
            row.update({method: {"failure": str(error)} for method in ("measured", "constant")})
        for method in ("reconstructed", "measured", "constant"):
            prediction = row[method].get("diagnosis")
            row[method] = {**row[method], "correct": prediction == label, "components": {
                fault: None if prediction is None else (fault in fault_sets[prediction]) == (fault in fault_sets[label])
                for fault in ("bearing", "gear")
            }}
        rows[name] = row

    valid_count = sum(row["anchor"]["pass"] for row in rows.values())
    correct = {method: sum(row["anchor"]["pass"] and row[method]["correct"] for row in rows.values())
               for method in ("reconstructed", "measured", "constant")}
    reference_gate = valid_count >= plan["min_anchor_passes"] and learned["format"]["pass"]
    diagnostic_gate = (
        correct["reconstructed"] >= plan["min_diagnosis_correct"]
        and correct["reconstructed"] - correct["constant"] >= plan["min_gain_over_constant"]
        and correct["measured"] - correct["reconstructed"] <= plan["max_diagnosis_deficit_to_measured"]
    )
    return {
        "traces": rows, "references_qualified": valid_count, "correct_on_qualified_traces": correct,
        "reference_gate": reference_gate, "diagnostic_gate": diagnostic_gate, "accepted": reference_gate and diagnostic_gate,
    }


def dense_reference_features(directory, entry, plan):
    source = plan["sources"]["input_encoder"]
    raw = read_channels(directory, entry, plan, [source["channel"], plan["bearing_channel"], plan["gear_channel"]])
    times, angle, _ = encoder_pulse_train(raw[source["channel"]], source_plan(plan, source))
    start, end = frames(plan)[[0, -1]]
    if not times[0] < start < end < times[-1]:
        raise ValueError("encoder does not span the shared diagnosis window")
    interior = (start < times) & (times < end)
    support = np.r_[start, times[interior], end]
    phase = np.interp(support, times, angle)
    return diagnostic_features(raw, phase - phase[0], plan, support)


def assess_exploratory_controls(directory, train, holdout, plan, report):
    # Refit the same classifier on the full-rate phase of the same four calibration traces.
    centroids = {entry["configuration"]: dense_reference_features(directory, entry, plan) for entry in train}
    dense_model = {"centroids": centroids,
                   "scales": np.round(np.maximum(np.std(list(centroids.values()), axis=0), 1e-10), 10).tolist()}
    by_name = report["traces"]
    dense = {}
    invariant = 0
    for entry in holdout:
        name = entry["filename"]
        if by_name[name]["anchor"]["pass"]:
            result = classify(dense_reference_features(directory, entry, plan), dense_model)
            dense[name] = {**result, "correct": result["diagnosis"] == entry["configuration"]}
            # A common error in all reference speeds preserves their relative agreement.
            half = {source: {"speed_hz": [speed / 2 for speed in ref["speed_hz"]]}
                    for source, ref in by_name[name]["reference"].items()}
            check_replay(anchor_check(half, plan), by_name[name]["anchor"], f"common scale negative control at {name}")
            invariant += 1
    return {
        "dense_encoder_diagnosis": {"calibration": dense_model, "traces": dense,
                                   "correct": sum(record["correct"] for record in dense.values())},
        "common_scale_does_not_change_vote": invariant,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "calibrate", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=RESULTS / "hardware-gearbox-calibration.json")
    parser.add_argument("--predictions", type=Path, default=RESULTS / "hardware-gearbox-predictions.json")
    parser.add_argument("--report", type=Path, default=RESULTS / "hardware-gearbox-reference.json")
    args = parser.parse_args()
    raw_plan = PLAN.read_bytes()
    ottawa_plan = OTTAWA_PLAN.read_bytes()
    plan = read_json(ottawa_plan) | read_json(raw_plan)
    train = [entry for entry in plan["entries"] if entry["split"] == "calibration"]
    holdout = [entry for entry in plan["entries"] if entry["split"] == "heldout"]
    if args.stage == "fetch":
        args.dataset.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda entry: fetch_file(args.dataset, entry, plan["dataset_id"]), train + holdout))
        return
    raw_ottawa = (RESULTS / "hardware-shaft-calibration.json").read_bytes()
    check_replay(sha256(raw_ottawa).hexdigest(), plan["ottawa_calibration_sha256"], "Ottawa estimator provenance")
    ottawa = read_json(raw_ottawa)
    model = ottawa["candidates"][ottawa["selected"]]
    protocol_sha = sha256(raw_plan + ottawa_plan).hexdigest()
    if args.stage in ("calibrate", "verify"):
        rebuilt = learn(args.dataset, train, plan)
        if args.stage == "calibrate":
            write_frozen(args.calibration, {"protocol_sha256": protocol_sha, **rebuilt})
            return
    raw_calibration = args.calibration.read_bytes()
    learned = read_json(raw_calibration)
    check_replay(learned["protocol_sha256"], protocol_sha, "protocol provenance")
    if args.stage == "verify":
        check_replay(learned, {"protocol_sha256": protocol_sha, **rebuilt}, "source calibration")
    if "failure" in learned:
        raise ValueError(learned["failure"])
    provenance = sha256(raw_calibration).hexdigest()
    if args.stage in ("predict", "verify"):
        forecast_replay = {"calibration_sha256": provenance, "records": forecast(args.dataset, holdout, plan, model, learned)}
        if args.stage == "predict":
            write_frozen(args.predictions, forecast_replay)
            return
    raw_predictions = args.predictions.read_bytes()
    predictions = read_json(raw_predictions)
    check_replay(predictions["calibration_sha256"], provenance, "calibration provenance")
    check_replay(set(predictions["records"]), {entry["filename"] for entry in holdout}, "registered holdout outputs")
    if args.stage == "verify":
        check_replay(predictions, forecast_replay, "vibration-only forecasts")
    report = {"predictions_sha256": sha256(raw_predictions).hexdigest(),
              **compare_methods(args.dataset, holdout, plan, predictions["records"], learned)}
    report["exploratory_controls"] = assess_exploratory_controls(args.dataset, train, holdout, plan, report)
    if args.stage == "validate":
        write_frozen(args.report, report)
    else:
        check_replay(read_json(args.report.read_bytes()), report, "hardware gearbox outcome")
    print({key: report[key] for key in ("references_qualified", "correct_on_qualified_traces",
                                      "reference_gate", "diagnostic_gate", "accepted")})


if __name__ == "__main__":
    main()
