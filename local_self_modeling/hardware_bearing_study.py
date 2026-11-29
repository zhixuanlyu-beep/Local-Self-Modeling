"""Check whether a measured shaft reference preserves physical fault labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from subprocess import run
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

from .evidence import check_replay
from .validation import canonical_json, read_json, read_validation, write_validation


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "hardware-bearing-reference.json"
CLASSES = ("H", "I", "O")
METHODS = ("shaft_phase", "mean_speed", "encoder_only")


def metadata(entry):
    return entry["filename"].removesuffix(".mat").split("-")


def in_schedules(manifest, schedules):
    return [entry for entry in manifest if metadata(entry)[1] in schedules]


def verify_digest(path, entry):
    check_replay(path.stat().st_size, entry["size"], f"{path.name} original file size")
    with path.open("rb") as stream:
        check_replay(file_digest(stream, "sha256").hexdigest(), entry["sha256"], f"{path.name} original fingerprint")


def fetch_file(directory, entry, dataset_id="v43hmbwxpm"):
    path = directory / entry["filename"]
    if path.exists():
        verify_digest(path, entry)
        return
    url = f"https://data.mendeley.com/public-files/datasets/{dataset_id}/files/{entry['id']}/file_downloaded"
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        staging = Path(stream.name)
    try:
        run(["curl", "-fLsS", "--retry", "2", "--max-time", "150", "-o", str(staging), url], check=True)
        verify_digest(staging, entry)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def read_channels(path, entry, plan):
    verify_digest(path, entry)
    columns = loadmat(path, variable_names=["Channel_1", "Channel_2"])
    if not all(name in columns for name in ("Channel_1", "Channel_2")):
        raise ValueError("missing vibration or encoder channel")
    arrays = tuple(columns[name].ravel() for name in ("Channel_1", "Channel_2"))
    if any(len(column) != plan["raw_samples"] or not np.all(np.isfinite(column)) for column in arrays):
        raise ValueError("wrong length or nonfinite raw channel")
    return arrays


def encoder_pulse_train(encoder, plan):
    state = encoder > plan["encoder_rising_threshold_volts"]
    pulses = np.flatnonzero(~state[:-1] & state[1:]) + 1
    gaps = np.diff(pulses)
    if len(gaps) == 0:
        raise ValueError("encoder has no rising pulse train")
    low, high = plan["valid_pulse_gap_samples"]
    bad_gap_share = float(np.mean((gaps < low) | (gaps > high)))
    if bad_gap_share > plan["max_bad_pulse_gap_fraction"]:
        raise ValueError(f"encoder pulse gaps out of range: {bad_gap_share:.8f}")
    physical_time = pulses / plan["raw_frequency_hz"]
    angle = np.arange(len(pulses)) / plan["encoder_pulses_per_revolution"]
    return physical_time, angle, bad_gap_share


def shaft_reference(encoder, plan):
    physical_time, angle, bad_gap_share = encoder_pulse_train(encoder, plan)
    lower = plan["discard_edge_seconds"]
    upper = plan["raw_samples"] / plan["raw_frequency_hz"] - lower
    if not (physical_time[0] < lower < upper < physical_time[-1]):
        raise ValueError("encoder does not span the cropped recording")
    phase_start, phase_end = np.interp((lower, upper), physical_time, angle)
    speeds = np.diff(np.interp(np.linspace(lower, upper, 41), physical_time, angle)) / ((upper - lower) / 40)
    encoder_features = [speeds[0], speeds[-1], np.mean(speeds), np.std(speeds), phase_end - phase_start]
    block_revolutions = plan["revolutions_per_block"]
    points_per_revolution = plan["samples_per_revolution"]
    blocks = int((phase_end - phase_start) // block_revolutions)
    if blocks < 2:
        raise ValueError("too few complete revolutions for the registered features")
    grid = phase_start + np.arange(blocks * block_revolutions * points_per_revolution) / points_per_revolution
    measured = np.interp(grid, angle, physical_time)
    mean = lower + (grid - phase_start) * (upper - lower) / (phase_end - phase_start)
    quality = {"rising_pulses": len(physical_time), "out_of_range_gap_fraction": round(bad_gap_share, 8), "complete_blocks": blocks}
    return {"shaft_phase": measured, "mean_speed": mean}, np.round(encoder_features, 8).tolist(), quality


def averaged_peak_scores(power, frequency, plan, width):
    scores = []
    for target in (plan["fault_orders"]["inner"], plan["fault_orders"]["outer"]):
        ratios = []
        for harmonic in range(1, plan["harmonics"] + 1):
            distance = np.abs(frequency - target * harmonic)
            peak = np.mean(power[:, distance <= width], axis=1)
            flanks = np.mean(power[:, (distance >= 1.5 * width) & (distance <= 3 * width)], axis=1)
            ratios.append(np.log((peak + 1e-30) / (flanks + 1e-30)))
        scores.append(np.median(np.mean(ratios, axis=0)))
    return np.round(scores, 8).tolist()


def vibration_features(vibration, references, plan):
    down = plan["decimation"]
    sampling = plan["raw_frequency_hz"] / down
    waveform = resample_poly(vibration, 1, down)
    seconds = np.arange(len(waveform)) / sampling
    lowpass = butter(4, plan["envelope_lowpass_hz"], fs=sampling, output="sos")
    points = plan["samples_per_revolution"]
    length = points * plan["revolutions_per_block"]
    frequency = np.fft.rfftfreq(length, d=1 / points)
    taper = np.hanning(length)
    result = {method: [] for method in references}
    for band in plan["demodulation_bands_hz"]:
        passband = butter(4, band, btype="bandpass", fs=sampling, output="sos")
        envelope = abs(hilbert(sosfiltfilt(passband, waveform)))
        envelope = sosfiltfilt(lowpass, envelope)
        for method, sample_times in references.items():
            blocks = np.interp(sample_times, seconds, envelope).reshape(-1, length)
            blocks -= np.mean(blocks, axis=1, keepdims=True)
            power = abs(np.fft.rfft(blocks * taper, axis=1)) ** 2
            for width in plan["peak_half_width_orders"]:
                result[method].append(averaged_peak_scores(power, frequency, plan, width))
    return result


def extract(directory, entry, plan):
    try:
        vibration, encoder = read_channels(directory / entry["filename"], entry, plan)
        references, speed_only, quality = shaft_reference(encoder, plan)
    except ValueError as error:
        return {"failure": str(error)}
    return {**vibration_features(vibration, references, plan), "encoder_only": [speed_only], "quality": quality}


def measured_features(directory, entries, plan):
    return {entry["id"]: extract(directory, entry, plan) for entry in entries}


def feature(record, method, candidate):
    return record[method][candidate]


def centroid_model(values, labels):
    scale = np.maximum(np.std(values, axis=0), 1e-10)
    centres = [np.mean(values[labels == label], axis=0).tolist() for label in CLASSES]
    return {"scale": np.round(scale, 10).tolist(), "centres": np.round(centres, 10).tolist()}


def classify(values, model):
    distance = ((np.asarray(model["centres"]) - values) / model["scale"]) ** 2
    return CLASSES[int(np.argmin(np.sum(distance, axis=1)))]


def training_accuracy(method, candidate, features, entries, schedules):
    scores = []
    for schedule in schedules:
        other = [entry for entry in entries if metadata(entry)[1] != schedule]
        labels = np.asarray([metadata(entry)[0] for entry in other])
        values = np.asarray([feature(features[entry["id"]], method, candidate) for entry in other])
        model = centroid_model(values, labels)
        here = [entry for entry in entries if metadata(entry)[1] == schedule]
        scores.append(sum(classify(feature(features[entry["id"]], method, candidate), model) == metadata(entry)[0]
                          for entry in here))
    return scores


def calibration(features, entries, plan, design_sha):
    check_replay(set(features), {entry["id"] for entry in entries}, "training set is complete and exclusive")
    invalid = {key: row["failure"] for key, row in features.items() if "failure" in row}
    header = {"study": "hardware-bearing-calibration", "design_sha256": design_sha, "features": features}
    if invalid:
        return {**header, "failure": invalid}
    models = {}
    candidates = len(plan["demodulation_bands_hz"]) * len(plan["peak_half_width_orders"])
    labels = np.asarray([metadata(entry)[0] for entry in entries])
    for method in METHODS:
        count = candidates if method != "encoder_only" else 1
        scores = [training_accuracy(method, candidate, features, entries, plan["training_schedules"]) for candidate in range(count)]
        best = max(range(count), key=lambda candidate: sum(scores[candidate]))
        values = np.asarray([feature(features[entry["id"]], method, best) for entry in entries])
        models[method] = {"candidate": best, "correct_by_training_schedule": scores, **centroid_model(values, labels)}
    return {**header, "models": models}


def predict(features, frozen, calibration_sha):
    output = {}
    for record_id, scores in features.items():
        if "failure" in scores:
            output[record_id] = {"failure": scores["failure"]}
        else:
            output[record_id] = {method: classify(feature(scores, method, model["candidate"]), model)
                                 for method, model in frozen["models"].items()}
    return {"study": "hardware-bearing-predictions", "calibration_sha256": calibration_sha,
            "features": features, "predictions": output}


def performance(predictions, entries):
    scores = {}
    totals = [sum(metadata(entry)[0] == label for entry in entries) for label in CLASSES]
    for method in METHODS:
        confusion = [[0] * len(CLASSES) for _ in CLASSES]
        invalid = 0
        for entry in entries:
            row = predictions[entry["id"]]
            if "failure" in row:
                invalid += 1
            else:
                truth = CLASSES.index(metadata(entry)[0])
                confusion[truth][CLASSES.index(row[method])] += 1
        scores[method] = {"confusion": confusion, "unscored": invalid,
                          "balanced_accuracy": round(sum(confusion[i][i] / totals[i] for i in range(len(CLASSES))) / len(CLASSES), 10)}
    return scores


def evaluate(frozen, entries, plan, prediction_sha):
    predictions = frozen["predictions"]
    check_replay(set(predictions), {entry["id"] for entry in entries}, "holdout identities are fixed")
    all_scores = performance(predictions, entries)
    schedules = {phase: performance(predictions, in_schedules(entries, [phase])) for phase in plan["holdout_schedules"]}
    score = all_scores["shaft_phase"]["balanced_accuracy"]
    gates = {
        "all_traces_scored": all_scores["shaft_phase"]["unscored"] == 0,
        "both_schedules": all(row["shaft_phase"]["balanced_accuracy"] >= plan["min_per_schedule_balanced_accuracy"] for row in schedules.values()),
        "above_mean_speed": score - all_scores["mean_speed"]["balanced_accuracy"] >= plan["min_gain_over_mean_speed"],
        "above_encoder_only": score - all_scores["encoder_only"]["balanced_accuracy"] >= plan["min_gain_over_encoder_only"],
    }
    return {"study": "hardware-bearing-reference", "prediction_sha256": prediction_sha, "classes": list(CLASSES),
            "accepted": all(gates.values()), "gates": gates, "all": all_scores, "by_schedule": schedules}


def exploratory_single_scores(learned, frozen, training, holdout):
    if any("failure" in scores for scores in frozen["features"].values()):
        return None
    candidate = learned["models"]["shaft_phase"]["candidate"]
    training_labels = np.asarray([metadata(entry)[0] for entry in training])
    result = {}
    for column, marker in enumerate(("inner_order_score", "outer_order_score")):
        training_values = [[learned["features"][entry["id"]]["shaft_phase"][candidate][column]] for entry in training]
        model = centroid_model(np.asarray(training_values), training_labels)
        correct = sum(classify([frozen["features"][entry["id"]]["shaft_phase"][candidate][column]], model) == metadata(entry)[0]
                      for entry in holdout)
        result[marker] = {"correct": correct, "records": len(holdout)}
    return result


def write_frozen(path, evidence):
    path.write_bytes(canonical_json(evidence) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "calibrate", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("training", "holdout", "ci", "all"), default="all")
    parser.add_argument("--full", action="store_true", help="replay all raw feature extraction during verification")
    parser.add_argument("--calibration", type=Path, default=Path("results/hardware-bearing-calibration.json"))
    parser.add_argument("--predictions", type=Path, default=Path("results/hardware-bearing-predictions.json"))
    parser.add_argument("--report", type=Path, default=Path("results/hardware-bearing-reference.json.gz"))
    args = parser.parse_args()
    design_raw = PLAN.read_bytes()
    plan = read_json(design_raw)
    manifest_raw = PLAN.with_name(plan["manifest"]).read_bytes()
    entries = read_json(manifest_raw)
    design_sha = sha256(design_raw + manifest_raw).hexdigest()
    train = in_schedules(entries, plan["training_schedules"])
    holdout = in_schedules(entries, plan["holdout_schedules"])
    ci = [entry for entry in entries if entry["filename"] in plan["ci_raw_checks"]]
    if args.stage == "fetch":
        selected = {"training": train, "holdout": holdout, "ci": ci, "all": entries}[args.split]
        args.dataset.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda entry: fetch_file(args.dataset, entry), selected))
        print(f"Verified {len(selected)} original bearing files")
        return
    if args.stage == "calibrate":
        measured = measured_features(args.dataset, train, plan)
        write_frozen(args.calibration, calibration(measured, train, plan, design_sha))
        return
    calibration_raw = args.calibration.read_bytes()
    learned = read_json(calibration_raw)
    learned_sha = sha256(calibration_raw).hexdigest()
    check_replay(learned, calibration(learned["features"], train, plan, design_sha), "training replay without holdout telemetry")
    if "failure" in learned:
        raise ValueError(f"retained training failure: {learned['failure']}")
    if args.stage == "predict":
        measured = measured_features(args.dataset, holdout, plan)
        write_frozen(args.predictions, predict(measured, learned, learned_sha))
        return
    predictions_raw = args.predictions.read_bytes()
    frozen = read_json(predictions_raw)
    check_replay(frozen, predict(frozen["features"], learned, learned_sha), "held-out blind prediction replay")
    result = evaluate(frozen, holdout, plan, sha256(predictions_raw).hexdigest())
    result["exploratory_single_scores"] = exploratory_single_scores(learned, frozen, train, holdout)
    if args.stage == "validate":
        write_validation(args.report, result)
    else:
        check_replay(read_validation(args.report), result, "scoring labels from pinned metadata")
        original = {**learned["features"], **frozen["features"]}
        for entry in entries if args.full else ci:
            check_replay(extract(args.dataset, entry, plan), original[entry["id"]], f"raw feature replay for {entry['filename']}")
    print(f"physical bearing reference: {'passed' if result['accepted'] else 'retained failure'}")


if __name__ == "__main__":
    main()
