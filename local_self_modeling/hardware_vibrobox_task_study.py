"""Check diagnostic timing transfer on an independent VibroBox apparatus."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

from .evidence import check_replay
from .hardware_bearing_study import write_frozen
from .hardware_phase_substitution_study import RESULTS, angular_samples, phase_from_speed
from .hardware_shaft_recovery_study import frames, ridge, spectra_by_window, speed_nrmse
from .hardware_sparse_reference_study import match_phase
from .hardware_vibrobox_archive import fetch_members, verify_member
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments" / "hardware-vibrobox-task-sampling.json"
CLASSES = ("H", "O")


def checked_file(directory, index, extension, plan):
    name = f"{index}.{extension}"
    source = directory / name
    verify_member(source.read_bytes(), plan["members"][name], name)
    return source


def tachometer(directory, index, plan):
    source = checked_file(directory, index, "csv", plan)
    data = np.loadtxt(source, delimiter=",")
    time = data[:, 0] - data[0, 0]
    if np.any(np.diff(time) <= 0) or not (plan["min_tachometer_duration_seconds"]
                                        <= time[-1] <= plan["max_tachometer_duration_seconds"]):
        raise ValueError("invalid tacho timestamps or coverage")
    raw_speed = data[:, 1] / 2
    speed = median_filter(raw_speed, size=plan["tachometer_median_samples"], mode="nearest")
    lower, upper = plan["tachometer_range_hz"]
    valid = np.isfinite(speed) & (lower <= speed) & (speed <= upper)
    time, speed = time[valid], speed[valid]
    first, last = frames(plan)[[0, -1]]
    if not len(time) or not time[0] < first < last < time[-1]:
        raise ValueError("tachometer does not span the diagnosis crop")
    interior = (first < time) & (time < last)
    support = np.r_[first, time[interior], last]
    if max(np.diff(support)) > plan["max_tachometer_gap_seconds"]:
        raise ValueError("tachometer gaps exceed the registered limit")
    velocities = np.interp(support, time, speed)
    phase = np.r_[0, np.cumsum((velocities[1:] + velocities[:-1]) * np.diff(support) / 2)]
    return support, phase, np.interp(frames(plan), time, speed)


def vibration(directory, index, plan):
    source = checked_file(directory, index, "wav", plan)
    rate, waveform = wavfile.read(source, mmap=True)
    if rate != plan["raw_frequency_hz"] or waveform.shape != (rate * plan["raw_seconds"],):
        raise ValueError("different WAV format or duration")
    return waveform


def envelope(waveform, plan):
    rate = plan["raw_frequency_hz"]
    start, stop = int(plan["frame_start_seconds"]) - 1, int(plan["frame_stop_seconds"]) + 1
    sample_rate = rate // 4
    cropped = resample_poly(np.asarray(waveform[start * rate:stop * rate], dtype=float), 1, 4)
    band = butter(4, plan["demodulation_band_hz"], btype="bandpass", fs=sample_rate, output="sos")
    low = butter(4, 450, fs=sample_rate, output="sos")
    filtered = sosfiltfilt(low, abs(hilbert(sosfiltfilt(band, cropped))))
    return start + np.arange(len(filtered)) / sample_rate, filtered


def order_scores(signal, phase_time, phase, plan):
    samples, _ = angular_samples(phase_time, phase, plan)
    points = plan["revolutions_per_block"] * plan["samples_per_revolution"]
    blocks = np.interp(samples, *signal).reshape(-1, points)
    centered = blocks - blocks.mean(axis=1, keepdims=True)
    power = abs(np.fft.rfft(centered * np.hanning(points), axis=1))**2
    orders = np.fft.rfftfreq(points, d=1 / plan["samples_per_revolution"])
    width = plan["peak_half_width_orders"]
    result = []
    for target in plan["amplitude_order_candidates"]:
        contrasts = []
        for order in (target, target * 2):
            distance = abs(orders - order)
            peak = power[:, distance <= width].mean(axis=1)
            side = power[:, (distance >= 1.5 * width) & (distance <= 2.75 * width)].mean(axis=1)
            contrasts.append(np.log((peak + 1e-30) / (side + 1e-30)))
        result.append(round(float(np.median(np.mean(contrasts, axis=0))), 8))
    return result


def centres(records, values):
    return {label: round(float(np.mean([values[key] for key, r in records.items() if r["label"] == label])), 10)
            for label in CLASSES}


def diagnose(value, model):
    return min(CLASSES, key=lambda label: abs(value - model[label]))


def band_validation(records, fitted, candidates, order):
    correct = 0
    for band in ("middle", "high"):
        other = {key: row for key, row in records.items() if row["band"] != band}
        model = centres(other, {key: v[order] for key, v in fitted.items()})
        correct += sum(diagnose(candidates[key][order], model) == row["label"]
                       for key, row in records.items() if row["band"] == band)
    return correct


def choose_velocity(plan, waveform, model, spectra=None):
    duration, harmonics = model
    if spectra is None:
        spectra = spectra_by_window(waveform.astype(float), plan, [duration])
    return ridge(spectra[duration], plan, harmonics, plan["speed_change_penalty"])


def corrected_phase(estimate, support, reads):
    return match_phase(np.asarray(support), estimate, reads)["assisted"]


def learn(dataset, records, plan):
    candidates = [(window, harmonics) for window, harmonics in product(plan["window_seconds"], plan["harmonics"])]
    training = {}
    for index in records:
        try:
            raw = vibration(dataset, index, plan)
            time, phase, speed = tachometer(dataset, index, plan)
            signal = envelope(raw, plan)
            spectra = spectra_by_window(raw.astype(float), plan, plan["window_seconds"])
            candidates_speed = [choose_velocity(plan, raw, model, spectra) for model in candidates]
            training[index] = {
                "measured_features": order_scores(signal, time, phase, plan),
                "candidate_speeds": candidates_speed,
                "true_speed": speed.tolist(),
                "integrated_phase": np.interp(frames(plan), time, phase).tolist(),
            }
        except ValueError as error:
            training[index] = {"failure": str(error)}
    if any("failure" in row for row in training.values()):
        return {"records": training, "failure": "incomplete registered calibration"}

    losses = [round(float(np.mean([speed_nrmse(r["candidate_speeds"][i], r["true_speed"]) for r in training.values()])), 10)
              for i in range(len(candidates))]
    chosen = min(range(len(candidates)), key=losses.__getitem__)
    measured = {key: row["measured_features"] for key, row in training.items()}
    order_scores_by_fold = [band_validation(records, measured, measured, i)
                            for i in range(len(plan["amplitude_order_candidates"]))]
    order = max(range(len(order_scores_by_fold)), key=order_scores_by_fold.__getitem__)

    schedule_features = {name: {} for name in plan["schedules"]}
    for index, row in training.items():
        signal = envelope(vibration(dataset, index, plan), plan)
        estimate = phase_from_speed(row["candidate_speeds"][chosen], plan)
        for name, anchors in plan["schedules"].items():
            reads = np.asarray(row["integrated_phase"])[anchors]
            phase = corrected_phase(estimate, anchors, reads)
            schedule_features[name][index] = order_scores(signal, frames(plan), phase, plan)
    accuracy = {name: band_validation(records, measured, group, order) for name, group in schedule_features.items()}
    schedule = max(plan["schedules"], key=accuracy.__getitem__)
    return {"records": training, "velocity_model": list(candidates[chosen]), "velocity_losses": losses,
            "order_index": order, "order_fold_accuracy": order_scores_by_fold,
            "centroids": centres(records, {key: v[order] for key, v in measured.items()}),
            "schedule_features": schedule_features, "schedule_fold_accuracy": accuracy, "schedule": schedule}


def used_schedules(plan, learned):
    return {"uniform": plan["schedules"]["uniform"], "selected": plan["schedules"][learned["schedule"]]}


def sparse_reads(dataset, index, plan, learned):
    try:
        time, phase, _ = tachometer(dataset, index, plan)
        return {method: np.round(np.interp(frames(plan)[xs], time, phase), 10).tolist()
                for method, xs in used_schedules(plan, learned).items()}
    except ValueError as error:
        return {"failure": str(error)}


def classify_phase(raw, time, phase, plan, calibration):
    try:
        vector = order_scores(raw, time, phase, plan)
        feature = vector[calibration["order_index"]]
        return {"feature": feature, "diagnosis": diagnose(feature, calibration["centroids"])}
    except ValueError as error:
        return {"failure": str(error)}


def predict(dataset, index, reads, plan, learned):
    try:
        wave = vibration(dataset, index, plan)
        speed = choose_velocity(plan, wave, learned["velocity_model"])
        signal = envelope(wave, plan)
    except ValueError as error:
        return {"failure": str(error)}
    estimate = phase_from_speed(speed, plan)
    time = frames(plan)
    decisions = {"no_reads": classify_phase(signal, time, estimate, plan, learned)}
    for method, xs in used_schedules(plan, learned).items():
        decisions[method] = (reads if "failure" in reads else
                             classify_phase(signal, time, corrected_phase(estimate, xs, reads[method]), plan, learned))
    return {"speed_hz": speed, "decisions": decisions}


def reveal(dataset, index, plan, learned):
    try:
        time, phase, speed = tachometer(dataset, index, plan)
        signal = envelope(vibration(dataset, index, plan), plan)
        return {"measured": classify_phase(signal, time, phase, plan, learned),
                "speed_hz": np.round(speed, 10).tolist(), "phase": np.round(np.interp(frames(plan), time, phase), 10).tolist()}
    except ValueError as error:
        return {"failure": str(error)}


def alignment_sensitivity(dataset, records, plan, learned):
    results = {}
    for shift in (-0.10, 0.10):
        shifted = {**plan, "frame_start_seconds": plan["frame_start_seconds"] + shift,
                   "frame_stop_seconds": plan["frame_stop_seconds"] + shift}
        by_trace = {}
        for key in records:
            try:
                time, phase, _ = tachometer(dataset, key, shifted)
                signal = envelope(vibration(dataset, key, plan), plan)
                by_trace[key] = classify_phase(signal, time - shift, phase, plan, learned)
            except ValueError as error:
                by_trace[key] = {"failure": str(error)}
        results[str(shift)] = {
            "records": by_trace,
            "correct": sum(by_trace[key].get("diagnosis") == row["label"] for key, row in records.items()),
        }
    return results


def score(records, plan, learned, frozen, true, reads):
    details = {}
    methods = ("measured", "no_reads", "uniform", "selected")
    for index, entry in records.items():
        truth = true[index]
        estimate = frozen[index]
        row = {"measured": truth.get("measured", truth), **estimate.get("decisions", {})}
        results = {"decisions": row, "label": entry["label"]}
        if "speed_hz" in estimate and "speed_hz" in truth:
            for name, position in used_schedules(plan, learned).items():
                check_replay(reads[index][name], [truth["phase"][i] for i in position], "sparse and full tacho agreement")
            vibration_phase = phase_from_speed(estimate["speed_hz"], plan)
            results["speed_nrmse"] = round(speed_nrmse(estimate["speed_hz"], truth["speed_hz"]), 8)
            results["maximum_phase_error"] = {
                name: round(float(max(abs(corrected_phase(vibration_phase, position, reads[index][name]) - truth["phase"]))), 8)
                for name, position in used_schedules(plan, learned).items()
            }
        details[index] = results
    counts = {
        method: {label: sum(row["label"] == label and row["decisions"].get(method, {}).get("diagnosis") == label
                            for row in details.values()) for label in CLASSES}
        for method in methods
    }
    totals = {method: sum(by_class.values()) for method, by_class in counts.items()}
    qualification = totals["measured"] >= plan["minimum_measured_correct"] and (
        min(counts["measured"].values()) >= plan["minimum_measured_correct_per_class"]
    )
    gain = totals["selected"] - totals["uniform"]
    gates = {"measured_qualifies": qualification,
             "selected_accuracy": totals["selected"] >= plan["minimum_adaptive_correct"],
             "gain_over_uniform": gain >= plan["minimum_gain_over_matched_uniform"]}
    paired = {"both_correct": 0, "selected_only": 0, "uniform_only": 0, "neither_correct": 0, "unscored": 0}
    for row in details.values():
        chosen = row["decisions"].get("selected", {}).get("diagnosis")
        uniform = row["decisions"].get("uniform", {}).get("diagnosis")
        if chosen is None or uniform is None:
            paired["unscored"] += 1
        else:
            category = {(True, True): "both_correct", (True, False): "selected_only",
                        (False, True): "uniform_only", (False, False): "neither_correct"}
            paired[category[chosen == row["label"], uniform == row["label"]]] += 1
    phase_errors = [row["maximum_phase_error"] for row in details.values() if "maximum_phase_error" in row]
    return {"details": details, "correct_by_class": counts, "totals": totals, "gates": gates,
            "paired_outcomes": paired,
            "median_tacho_relative_phase_errors": {
                method: round(median(row[method] for row in phase_errors), 8)
                for method in ("uniform", "selected")
            } if phase_errors else {},
            "selected_gain_over_uniform": gain, "accepted": all(gates.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "calibrate", "anchors", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    train = {key: record for key, record in plan["recordings"].items() if record["split"] == "calibration"}
    holdout = {key: record for key, record in plan["recordings"].items() if record["split"] == "heldout"}
    if args.stage == "fetch":
        fetch_members(args.dataset, plan["archive"], plan["members"])
        return
    prefix = "hardware-vibrobox-task"
    files = {kind: RESULTS / f"{prefix}-{kind}.json" for kind in ("calibration", "anchors", "predictions", "report")}
    design = sha256(raw).hexdigest()
    if args.stage in ("calibrate", "verify"):
        replay = {"protocol_sha256": design, **learn(args.dataset, train, plan)}
        if args.stage == "calibrate":
            write_frozen(files["calibration"], replay)
            return
    raw_calibration = files["calibration"].read_bytes()
    learned = read_json(raw_calibration)
    check_replay(learned["protocol_sha256"], design, "registered experiment")
    if "failure" in learned:
        raise ValueError(learned["failure"])
    calibration_sha = sha256(raw_calibration).hexdigest()
    if args.stage in ("anchors", "verify"):
        new_reads = {"calibration_sha256": calibration_sha, "records": {
            key: sparse_reads(args.dataset, key, plan, learned) for key in holdout}}
        if args.stage == "anchors":
            write_frozen(files["anchors"], new_reads)
            return
        check_replay(learned, replay, "raw source calibration")
    raw_anchors = files["anchors"].read_bytes()
    frozen_reads = read_json(raw_anchors)
    check_replay(frozen_reads["calibration_sha256"], calibration_sha, "reference timing provenance")
    if args.stage == "verify":
        check_replay(frozen_reads, new_reads, "raw sparse timing reads")
    reads = frozen_reads["records"]
    anchor_sha = sha256(raw_anchors).hexdigest()
    if args.stage in ("predict", "verify"):
        new_predictions = {"anchor_sha256": anchor_sha, "records": {
            key: predict(args.dataset, key, reads[key], plan, learned) for key in holdout}}
        if args.stage == "predict":
            write_frozen(files["predictions"], new_predictions)
            return
    raw_predictions = files["predictions"].read_bytes()
    frozen = read_json(raw_predictions)
    check_replay(frozen["anchor_sha256"], anchor_sha, "intervention provenance")
    if args.stage == "verify":
        check_replay(frozen, new_predictions, "raw sparse diagnoses")
    truth = {key: reveal(args.dataset, key, plan, learned) for key in holdout}
    report = {"predictions_sha256": sha256(raw_predictions).hexdigest(), "truth": truth,
              **score(holdout, plan, learned, frozen["records"], truth, reads),
              "exploratory_alignment_sensitivity": alignment_sensitivity(args.dataset, holdout, plan, learned)}
    if args.stage == "validate":
        write_frozen(files["report"], report)
    else:
        check_replay(read_json(files["report"].read_bytes()), report, "registered independent benchmark")
    print(report["totals"], report["gates"])


if __name__ == "__main__":
    main()
