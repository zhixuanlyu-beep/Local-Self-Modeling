"""Separate vibration-only shaft predictions from the encoder reveal."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

from .evidence import check_replay
from .hardware_bearing_study import encoder_pulse_train, fetch_file, in_schedules, metadata, verify_digest, write_frozen
from .validation import read_json, read_validation, write_validation

PLAN = Path(__file__).resolve().parents[1] / "experiments" / "hardware-shaft-recovery.json"


def frames(plan):
    step = plan["frame_step_seconds"]
    return np.arange(plan["frame_start_seconds"], plan["frame_stop_seconds"] + step / 2, step)


def read_channel(directory, entry, plan, name):
    path = directory / entry["filename"]
    verify_digest(path, entry)
    columns = loadmat(path, variable_names=[name])
    samples = columns.get(name, np.array([])).ravel()
    if len(samples) != plan["raw_samples"] or not np.all(np.isfinite(samples)):
        raise ValueError(f"missing, nonfinite, or wrong length: {name}")
    return samples


def spectra_by_window(vibration, plan, windows):
    rate = plan["raw_frequency_hz"] // plan["decimation"]
    signal = resample_poly(vibration, 1, plan["decimation"])
    fft_size = plan["fft_size"]
    centers = np.rint(frames(plan) * rate).astype(int)
    background = int(plan["spectrum_background_hz"] * fft_size / rate) // 2 * 2 + 1
    spectra = {}
    for duration in windows:
        width = round(duration * rate)
        offsets = np.arange(width) - width // 2
        spans = signal[centers[:, None] + offsets]
        power = np.square(np.abs(np.fft.rfft(spans * np.hanning(width), n=fft_size, axis=1)))
        log_power = np.log(np.maximum(power, np.finfo(float).tiny))
        spectra[duration] = log_power - median_filter(log_power, size=(1, background))
    return spectra


def ridge(spectra, plan, harmonics, penalty):
    lower, upper, step = plan["speed_grid_hz"]
    candidates = np.arange(lower, upper + step / 2, step)
    bin_width = plan["raw_frequency_hz"] / plan["decimation"] / plan["fft_size"]
    bins = np.rint(np.asarray(harmonics)[:, None] * candidates / bin_width).astype(int)
    scores = spectra[:, bins].mean(axis=1)

    change = candidates[None, :] - candidates[:, None]
    max_change = plan["bounded_acceleration_hz_per_second"] * plan["frame_step_seconds"]
    transition = np.where(np.abs(change) <= max_change, -penalty * change**2, -np.inf)
    path_score = scores[0]
    backtrack = []
    for frame_score in scores[1:]:
        from_previous = path_score[:, None] + transition
        backtrack.append(from_previous.argmax(axis=0))
        path_score = frame_score + from_previous.max(axis=0)
    path = [int(path_score.argmax())]
    for predecessors in reversed(backtrack):
        path.append(predecessors[path[-1]])
    return candidates[path[::-1]].tolist()


def measure_reference(waveform, plan):
    time, angle, bad_gap_share = encoder_pulse_train(waveform, plan)
    centers = frames(plan)
    step = plan["frame_step_seconds"]
    if not (time[0] < centers[0] - step / 2 and centers[-1] + step / 2 < time[-1]):
        raise ValueError("encoder does not span all prediction intervals")
    phase = np.interp(centers, time, angle)
    speed = (np.interp(centers + step / 2, time, angle)
             - np.interp(centers - step / 2, time, angle)) / step
    return {
        "speed_hz": np.round(speed, 10).tolist(),
        "phase_revolutions": np.round(phase - phase[0], 10).tolist(),
        "out_of_range_gap_fraction": round(bad_gap_share, 8),
    }


def encoder_truth(directory, entry, plan):
    try:
        return measure_reference(read_channel(directory, entry, plan, "Channel_2"), plan)
    except ValueError as error:
        return {"failure": str(error)}


def speed_nrmse(predicted, true):
    return float(np.sqrt(np.mean((np.asarray(predicted) - true)**2)) / np.mean(true))


def candidate_models(plan):
    return [
        {"window_seconds": window, "harmonics": harmonics, "penalty": penalty}
        for window, harmonics, penalty in product(
            plan["window_seconds"], plan["candidate_harmonics"], plan["speed_change_penalty"],
        )
    ]


def calibration_record(directory, entry, plan, models):
    truth = encoder_truth(directory, entry, plan)
    if "failure" in truth:
        return truth
    try:
        options = spectra_by_window(read_channel(directory, entry, plan, "Channel_1"),
                                    plan, plan["window_seconds"])
        return {
            "truth": truth,
            "candidate_speeds_hz": [
                ridge(options[model["window_seconds"]], plan, model["harmonics"], model["penalty"])
                for model in models
            ],
        }
    except ValueError as error:
        return {"failure": str(error)}


def fit(records, plan, design_sha):
    models = candidate_models(plan)
    selection = {"design_sha256": design_sha, "records": records, "candidates": models}
    good = [record for _, record in sorted(records.items()) if "failure" not in record]
    if len(good) != len(records):
        selection["failure"] = "at least one calibration record failed"
        return selection
    expected = [record["truth"]["speed_hz"] for record in good]
    scores = [
        round(mean(speed_nrmse(record["candidate_speeds_hz"][i], speed)
                   for record, speed in zip(good, expected, strict=True)), 10)
        for i in range(len(models))
    ]
    return {**selection, "selection_scores": scores, "selected": min(range(len(scores)), key=scores.__getitem__)}


def forecast(directory, entry, plan, model):
    try:
        waveform = read_channel(directory, entry, plan, "Channel_1")
        window = model["window_seconds"]
        spectrum = spectra_by_window(waveform, plan, [window])[window]
        return {"speed_hz": ridge(spectrum, plan, model["harmonics"], model["penalty"])}
    except ValueError as error:
        return {"failure": str(error)}


def trace_scores(predicted, truth, plan):
    if "failure" in predicted or "failure" in truth:
        return {"failures": [source["failure"] for source in (predicted, truth) if "failure" in source]}
    phase = np.asarray(truth["phase_revolutions"])
    speed = np.asarray(predicted["speed_hz"])
    dt = plan["frame_step_seconds"]
    integrated = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) * dt / 2)]
    optimal_constant = phase[-1] / (dt * (len(phase) - 1))
    constant_phase = np.arange(len(phase)) * dt * optimal_constant
    nrmse = speed_nrmse(speed, truth["speed_hz"])
    constant_nrmse = speed_nrmse(optimal_constant, truth["speed_hz"])
    return {
        "speed_nrmse": round(nrmse, 8),
        "speed_pass": bool(nrmse <= plan["max_speed_nrmse"]),
        "maximum_phase_error_revolutions": round(float(np.max(np.abs(integrated - phase))), 8),
        "constant_speed_nrmse": round(constant_nrmse, 8),
        "constant_maximum_phase_error_revolutions": round(float(np.max(np.abs(constant_phase - phase))), 8),
        "speed_gain_over_constant": round(constant_nrmse - nrmse, 8),
    }


def group_scores(records):
    valid = [record for record in records if "failures" not in record]
    return {
        "count": len(records),
        "speed_pass_count": sum(record["speed_pass"] for record in valid),
        "failed_record_count": len(records) - len(valid),
        "medians": {
            key: round(median(record[key] for record in valid), 8) if valid else None
            for key in ("speed_nrmse", "maximum_phase_error_revolutions", "constant_speed_nrmse",
                        "constant_maximum_phase_error_revolutions", "speed_gain_over_constant")
        },
    }


def harmonic_ambiguity():
    # Both speeds fit the search range, even with smooth acceleration.
    time = np.linspace(0, 10, 801)
    phase = 28 * time + 0.2 * time**2
    first = np.cos(2 * np.pi * phase)
    second = np.cos(2 * np.pi * 2 * (phase / 2))
    # The relative error is equal in both worlds at the harmonic mean.
    fast = 28 + 0.4 * time
    slow = fast / 2
    optimum = 2 * fast * slow / (fast + slow)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(np.abs(optimum / fast - 1), 1 / 3)
    np.testing.assert_allclose(np.abs(optimum / slow - 1), 1 / 3)
    return {"fast_speed_hz": [28, 32], "slow_speed_hz": [14, 16],
            "worst_case_relative_error_lower_bound": "1/3", "samplewise_equal": True}


def score(predictions, truth, holdout, plan, prediction_sha):
    traces = {entry["filename"]: trace_scores(predictions[entry["id"]], truth[entry["id"]], plan)
              for entry in holdout}
    groups = {label: group_scores([entry for name, entry in traces.items() if name.startswith(label + "-")])
              for label in sorted({metadata(entry)[0] for entry in holdout})}
    total = group_scores(list(traces.values()))
    speed_gate = total["speed_pass_count"] >= plan["min_speed_pass_count"] and all(
        group["speed_pass_count"] >= plan["min_speed_pass_count_per_class"] for group in groups.values()
    )
    phase_gate = all(group["medians"]["maximum_phase_error_revolutions"] is not None
                     and group["medians"]["maximum_phase_error_revolutions"]
                     <= plan["max_median_phase_error_revolutions_per_class"] for group in groups.values())
    gain_gate = all(group["medians"]["speed_gain_over_constant"] is not None
                    and group["medians"]["speed_gain_over_constant"] > 0 for group in groups.values())
    return {
        "predictions_sha256": prediction_sha,
        "encoder_truth": truth,
        "traces": traces,
        "fault_classes": groups,
        "total": total,
        "gates": {"speed": speed_gate, "phase": phase_gate, "better_than_constant_speed": gain_gate},
        "accepted": bool(speed_gate and phase_gate and gain_gate and not total["failed_record_count"]),
        "harmonic_ambiguity": harmonic_ambiguity(),
    }


def load_protocol():
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    old_raw = PLAN.with_name(plan["calibration_manifest"]).read_bytes()
    new_raw = PLAN.with_name(plan["holdout_manifest"]).read_bytes()
    old, new = read_json(old_raw), read_json(new_raw)
    train = in_schedules(old, plan["calibration_schedules"])
    check_replay(len(train), 18, "number of registered calibration records")
    check_replay(len(new), 24, "number of held-out records")
    check_replay(len({entry["sha256"] for entry in old + new}), len(old + new), "provenance split")
    return plan, train, new, sha256(raw + old_raw + new_raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "calibrate", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("training", "holdout", "ci", "all"), default="all")
    parser.add_argument("--full", action="store_true", help="replay all 42 raw recordings during verification")
    parser.add_argument("--calibration", type=Path, default=Path("results/hardware-shaft-calibration.json"))
    parser.add_argument("--predictions", type=Path, default=Path("results/hardware-shaft-predictions.json"))
    parser.add_argument("--report", type=Path, default=Path("results/hardware-shaft-recovery.json.gz"))
    args = parser.parse_args()
    plan, train, holdout, design_sha = load_protocol()
    ci_names = set(plan["ci_raw_checks"])

    if args.stage == "fetch":
        ci = [entry for entry in train + holdout if entry["filename"] in ci_names]
        selected = {"training": train, "holdout": holdout, "ci": ci, "all": train + holdout}[args.split]
        args.dataset.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda entry: fetch_file(args.dataset, entry), selected))
        print(f"Verified {len(selected)} original bearing files")
        return

    models = candidate_models(plan)
    if args.stage == "calibrate":
        records = {entry["id"]: calibration_record(args.dataset, entry, plan, models) for entry in train}
        write_frozen(args.calibration, fit(records, plan, design_sha))
        return

    raw_calibration = args.calibration.read_bytes()
    calibration = read_json(raw_calibration)
    check_replay(set(calibration["records"]), {entry["id"] for entry in train}, "registered calibration records")
    check_replay(calibration, fit(calibration["records"], plan, design_sha), "calibration from frozen candidates")
    if "failure" in calibration:
        raise ValueError(calibration["failure"])
    model = models[calibration["selected"]]
    calibration_sha = sha256(raw_calibration).hexdigest()
    if args.stage == "predict":
        predictions = {entry["id"]: forecast(args.dataset, entry, plan, model) for entry in holdout}
        write_frozen(args.predictions, {"calibration_sha256": calibration_sha, "records": predictions})
        return

    raw_predictions = args.predictions.read_bytes()
    locked = read_json(raw_predictions)
    check_replay(locked["calibration_sha256"], calibration_sha, "locked calibration provenance")
    predictions = locked["records"]
    check_replay(set(predictions), {entry["id"] for entry in holdout}, "registered holdout records")
    prediction_sha = sha256(raw_predictions).hexdigest()
    if args.stage == "validate":
        truth = {entry["id"]: encoder_truth(args.dataset, entry, plan) for entry in holdout}
        report = score(predictions, truth, holdout, plan, prediction_sha)
        write_validation(args.report, report)
    else:
        report = read_validation(args.report)
        truth = report["encoder_truth"]
        check_replay(set(truth), set(predictions), "holdout encoder reveals")
        check_replay(report, score(predictions, truth, holdout, plan, prediction_sha), "frozen scoring replay")
        for entry in train:
            if args.full or entry["filename"] in ci_names:
                actual = calibration_record(args.dataset, entry, plan, models)
                check_replay(actual, calibration["records"][entry["id"]], f"calibration at {entry['filename']}")
        for entry in holdout:
            if args.full or entry["filename"] in ci_names:
                check_replay(forecast(args.dataset, entry, plan, model), predictions[entry["id"]],
                             f"vibration-only prediction at {entry['filename']}")
                check_replay(encoder_truth(args.dataset, entry, plan), truth[entry["id"]],
                             f"encoder truth at {entry['filename']}")
    print(f"Physical shaft recovery: {'passed' if report['accepted'] else 'retained failure'}")
    print(report["gates"])


if __name__ == "__main__":
    main()
