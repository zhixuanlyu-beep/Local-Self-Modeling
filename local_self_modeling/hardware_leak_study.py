"""Lock a double-leak diagnosis before opening independent flow-meter labels."""

import argparse
from csv import reader
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import nnls

from .evidence import check_replay
from .validation import canonical_json, read_json, read_validation, write_validation


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "hardware-leak-localization.json"
METHODS = ("local", "global_residual", "trial_clock")


def archive_file(archive, name):
    candidates = [item for item in archive.namelist() if item.endswith(f"/DataSet1/{name}")]
    check_replay(len(candidates), 1, f"unique source member for {name}")
    return archive.read(candidates[0])


def numeric_rows(raw, columns):
    # These data logger workbooks declare sheetId=0, which conventional readers discard.
    with ZipFile(BytesIO(raw)) as book:
        files = [name for name in book.namelist() if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")]
        check_replay(len(files), 1, "each physical spreadsheet has one worksheet")
        root = ET.fromstring(book.read(files[0]))
    for row in root.findall(".//{*}row"):
        index = int(row.attrib["r"])
        if index > 2:
            cells = {cell.attrib["r"]: cell.findtext("{*}v") for cell in row.findall("{*}c")}
            yield [float(cells[f"{column}{index}"]) for column in columns]


def stream(rows):
    values = {}
    for hour, minute, second, fraction, value in rows:
        whole_second = int(hour * 3600 + minute * 60 + second)
        check_replay(whole_second in values, False, "physical sensor has at most one row per second")
        check_replay(0 <= fraction < 1 and bool(np.isfinite(value)), True, "valid physical clock and sensor value")
        values[whole_second] = (fraction, value)
    check_replay(list(values), sorted(values), "sensor timestamps are ordered")
    return values


def joined(streams, tolerance):
    common = set.intersection(*(set(source) for source in streams))
    joined_values = {}
    for clock in sorted(common):
        fractions, values = zip(*(source[clock] for source in streams))
        if max(fractions) - min(fractions) <= tolerance:
            joined_values[clock] = np.asarray(values)
    return joined_values


@dataclass(frozen=True)
class Operation:
    levels: dict
    inputs: dict


def operating_streams(archive, prefix, plan):
    pressure = [stream(numeric_rows(archive_file(archive, f"{prefix}pressure_sensor_tank{k}.xlsx"), "FGHIK")) for k in (1, 2, 3)]
    pwm = [stream(numeric_rows(archive_file(archive, f"{prefix}PWM_duty_tank{k}.xlsx"), "ABCDE")) for k in (1, 3)]
    flow = []
    for k in (1, 3):
        raw = archive_file(archive, f"{prefix}pulses_counted_out_to_tank{k}.csv")
        rows = [tuple(map(float, row[:4] + row[6:7])) for row in list(reader(raw.decode().splitlines()))[2:] if row]
        flow.append(stream(rows))
    tolerance = plan["max_intra_second_offset"]
    slopes = np.asarray(plan["pressure_slopes"])
    intercepts = np.asarray(plan["pressure_intercepts"])
    heights = {t: slopes * v + intercepts for t, v in joined(pressure, tolerance).items()}
    commands = {t: np.maximum(0, (v - 0.01) / 0.98) for t, v in joined(pwm, tolerance).items()}
    measured = {t: v for t, v in joined(flow, tolerance).items() if min(v) >= 0}
    return Operation(heights, {"pwm": commands, "flow": measured})


def first_run(seconds, positive, length):
    consecutive = 0
    previous = None
    for second, present in zip(seconds, positive):
        if not present:
            consecutive = 0
        elif previous is not None and second == previous + 1:
            consecutive += 1
        else:
            consecutive = 1
        if consecutive == length:
            return int(second) - length + 1
        previous = second
    return None


def metered_onset(archive, prefix, tank, plan):
    raw = archive_file(archive, f"{prefix}pulses_counted_leakage_tank{tank}.xlsx")
    pulses = stream(numeric_rows(raw, "ABCDE"))
    onset = first_run(pulses, (value[1] > 0 for value in pulses.values()), plan["meter_positive_run_seconds"])
    if onset is None:
        raise ValueError(f"no confirmed positive pulse run for {prefix or '1_'} tank {tank}")
    return onset


def transfer_rate(head):
    return np.sign(head) * np.sqrt(abs(head))


def physical_design(height, actuators):
    left = transfer_rate(height[1] - height[0])
    right = transfer_rate(height[1] - height[2])
    return ((left, 0, actuators[0], 0), (-left, -right, 0, 0), (0, right, 0, actuators[1]))


def steps(operation, source, lag):
    samples = []
    actuators = operation.inputs[source]
    for end in operation.levels:
        if end - 1 in operation.levels and end - 1 - lag in actuators:
            initial = operation.levels[end - 1]
            observed = operation.levels[end] - initial
            samples.append((end, physical_design(initial, actuators[end - 1 - lag]), observed))
    times, features, change = zip(*samples)
    return np.asarray(times), np.asarray(features), np.asarray(change)


def fit(features, changes):
    return nnls(features.reshape(-1, 4), changes.ravel())[0]


def choose_model(operations, onsets, plan):
    trials = []
    guard = plan["healthy_end_guard_seconds"]
    for source in plan["candidate_actuator_inputs"]:
        for lag in plan["candidate_lags_seconds"]:
            segments = []
            for operation, onset in zip(operations, onsets):
                t, x, y = steps(operation, source, lag)
                healthy = t <= onset - guard
                segments.append((x[healthy], y[healthy]))
            errors = []
            for trained, scored in (segments, segments[::-1]):
                residuals = scored[0] @ fit(*trained) - scored[1]
                errors.append(float(np.sqrt(np.mean(residuals ** 2))))
            trials.append((sum(errors) / 2, source, lag, errors, segments))
    _, source, lag, _, healthy = min(trials, key=lambda item: item[0])
    x, y = (np.concatenate(blocks) for blocks in zip(*healthy))
    return {"source": source, "lag": lag, "coefficients": np.round(fit(x, y), 12).tolist(),
            "healthy_steps": [len(x) for x, _ in healthy],
            "candidates": [{"source": arm, "lag": delay, "held_out_healthy_rmse": np.round(errors, 12).tolist()}
                           for _, arm, delay, errors, _ in trials]}


def detector_inputs(operation, model, plan):
    t, x, y = steps(operation, model["source"], model["lag"])
    residual = x @ model["coefficients"] - y
    window = plan["median_window_seconds"]
    times, smoothed = [], []
    for end in range(window - 1, len(t)):
        start = end - window + 1
        if t[end] - t[start] == window - 1:
            times.append(t[end])
            smoothed.append(np.median(residual[start:end + 1], axis=0))
    times = np.asarray(times)
    local = np.asarray(smoothed)[:, :2]
    summed = np.repeat(np.sum(smoothed, axis=1)[:, None], 2, axis=1)
    clock = np.repeat((times - min(operation.levels))[:, None], 2, axis=1)
    return times, {"local": local, "global_residual": summed, "trial_clock": clock}, np.asarray(smoothed)


def balanced_accuracy(decision, truth):
    return (np.mean(decision[truth]) + np.mean(~decision[~truth])) / 2


def best_threshold(values, truth):
    candidates = sorted(set(np.round(values, 12)))
    candidates = [candidates[0] - 1, *candidates, candidates[-1] + 1]
    return float(max(candidates, key=lambda value: (balanced_accuracy(values >= value - 1e-13, truth), value)))


def calibration(archive, plan, digest):
    prefixes = plan["training_prefixes"]
    tanks = plan["training_leaks"]
    operations = [operating_streams(archive, prefix, plan) for prefix in prefixes]
    onsets = [metered_onset(archive, prefix, tank, plan) for prefix, tank in zip(prefixes, tanks)]
    model = choose_model(operations, onsets, plan)
    traces = [detector_inputs(operation, model, plan) for operation in operations]
    truth = np.concatenate([np.column_stack([t >= onset if tank == configured else np.zeros(len(t), dtype=bool)
                                              for tank in (1, 2)]) for (t, _, _), configured, onset in zip(traces, tanks, onsets)])
    thresholds = {}
    for method in METHODS:
        observations = np.concatenate([features[method] for _, features, _ in traces])
        thresholds[method] = [best_threshold(observations[:, j], truth[:, j]) for j in range(2)]
    return {"study": "hardware-leak-calibration", "plan_sha256": digest, "model": model, "thresholds": thresholds,
            "input_onset_seconds_from_start": [onset - min(op.levels) for onset, op in zip(onsets, operations)]}


def predictions(archive, plan, frozen, calibration_sha):
    operation = operating_streams(archive, plan["holdout_prefix"], plan)
    seconds, observations, residual = detector_inputs(operation, frozen["model"], plan)
    active = {method: (observations[method] >= np.asarray(frozen["thresholds"][method]) - 1e-13).astype(int).tolist()
              for method in METHODS}
    return {"study": "hardware-leak-predictions", "calibration_sha256": calibration_sha, "clock_origin": min(operation.levels),
            "seconds": (seconds - min(operation.levels)).tolist(), "residual_metres": np.round(residual, 12).tolist(),
            "flags": active}


def evaluate_labels(archive, plan, frozen, prediction_sha):
    onsets = [metered_onset(archive, plan["holdout_prefix"], tank, plan) - frozen["clock_origin"]
              for tank in plan["holdout_meter_tanks"]]
    times = np.asarray(frozen["seconds"])
    truth = times[:, None] >= np.asarray(onsets)
    metrics = {}
    length = plan["alarm_confirmation_seconds"]
    for method, predictions in frozen["flags"].items():
        signal = np.asarray(predictions, dtype=bool)
        tanks = []
        for j in range(2):
            first = first_run(times, signal[:, j], length)
            confirmed = first + length - 1 if first is not None else None
            tanks.append({"balanced_accuracy": round(float(balanced_accuracy(signal[:, j], truth[:, j])), 10),
                          "pre_fault_flag_fraction": round(float(np.mean(signal[~truth[:, j], j])), 10),
                          "confirmed_alarm_second": confirmed,
                          "alarm_minus_meter_seconds": None if confirmed is None else confirmed - onsets[j]})
        metrics[method] = {"tanks": tanks, "exact_mask_accuracy": round(float(np.mean(np.all(truth == signal, axis=1))), 10)}
    local = metrics["local"]
    gates = {
        "per_tank_classification": all(t["balanced_accuracy"] >= plan["min_balanced_accuracy_by_tank"] for t in local["tanks"]),
        "per_tank_onset": all(t["alarm_minus_meter_seconds"] is not None and abs(t["alarm_minus_meter_seconds"]) <= plan["max_absolute_onset_error_seconds"] for t in local["tanks"]),
        "pre_fault_flags": all(t["pre_fault_flag_fraction"] <= plan["max_pre_fault_alarm_fraction"] for t in local["tanks"]),
        "exact_mask": local["exact_mask_accuracy"] >= plan["min_exact_two_tank_mask_accuracy"],
        "gain_over_global": local["exact_mask_accuracy"] - metrics["global_residual"]["exact_mask_accuracy"] >= plan["min_mask_gain_over_global_residual"],
    }
    return {"study": "hardware-leak-localization", "predictions_sha256": prediction_sha, "meter_onsets": onsets,
            "scored_seconds": len(times), "metrics": metrics, "gates": gates, "accepted": all(gates.values())}


def write_frozen(path, evidence):
    path.write_bytes(canonical_json(evidence) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("results/hardware-leak-calibration.json"))
    parser.add_argument("--predictions", type=Path, default=Path("results/hardware-leak-predictions.json"))
    parser.add_argument("--report", type=Path, default=Path("results/hardware-leak-localization.json.gz"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    check_replay(sha256(args.dataset.read_bytes()).hexdigest(), plan["source"]["archive_sha256"], "pinned physical archive")
    with ZipFile(args.dataset) as archive:
        learned = calibration(archive, plan, sha256(raw).hexdigest())
        if args.stage == "calibrate":
            write_frozen(args.calibration, learned)
            return
        calibration_raw = args.calibration.read_bytes()
        check_replay(read_json(calibration_raw), learned, "single-leak calibration is exactly reproduced")
        forecast = predictions(archive, plan, learned, sha256(calibration_raw).hexdigest())
        if args.stage == "predict":
            write_frozen(args.predictions, forecast)
            return
        predictions_raw = args.predictions.read_bytes()
        check_replay(read_json(predictions_raw), forecast, "predictions are reproduced before opening holdout meters")
        report = evaluate_labels(archive, plan, forecast, sha256(predictions_raw).hexdigest())
    if args.stage == "validate":
        write_validation(args.report, report)
    else:
        check_replay(read_validation(args.report), report, "independent meter replay")
    print(f"physical leak localization: {'passed' if report['accepted'] else 'retained failure'}")


if __name__ == "__main__":
    main()
