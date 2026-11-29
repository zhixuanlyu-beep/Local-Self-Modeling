"""Replay a frozen Ottawa shaft estimator on the Tecnalia test rig."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
from pathlib import Path
from statistics import median

import numpy as np

from .evidence import check_replay
from .hardware_bearing_study import fetch_file, verify_digest, write_frozen
from .hardware_shaft_recovery_study import PLAN as OTTAWA_PLAN
from .hardware_shaft_recovery_study import measure_reference, ridge, spectra_by_window, trace_scores
from .validation import read_json

PLAN = OTTAWA_PLAN.with_name("hardware-shaft-transfer.json")
RESULTS = PLAN.parents[1] / "results"


def read_channel(directory, entry, plan, name):
    path = directory / entry["filename"]
    verify_digest(path, entry)
    with path.open(encoding="ascii") as stream:
        header = [line.rstrip("\r\n").split("\t") for line in islice(stream, plan["data_skip_rows"])]
        labels = next(row for row in header if row[0] == "Legend")
        scale = next(row for row in header if row[0] == "Volts/Unit")
        column = labels.index(name)
        factor = float(scale[column])
        samples = np.loadtxt(stream, delimiter="\t", usecols=column) / factor
    if len(samples) != plan["raw_samples"] or not np.all(np.isfinite(samples)):
        raise ValueError(f"missing, nonfinite, or wrong length: {name}")
    return samples


def forecast(directory, entry, plan, model):
    try:
        vibration = read_channel(directory, entry, plan, plan["vibration_column"])
        window = model["window_seconds"]
        spectrum = spectra_by_window(vibration, plan, [window])[window]
        return {"speed_hz": ridge(spectrum, plan, model["harmonics"], model["penalty"])}
    except ValueError as error:
        return {"failure": str(error)}


def tachometer_record(directory, entry, plan):
    try:
        waveform = read_channel(directory, entry, plan, plan["tachometer_column"])
        truth = measure_reference(waveform, plan)
    except ValueError as error:
        return {"failure": str(error)}, {}
    # The waveform can reveal multiple distinct rising pulses in one repeated cycle.
    above = waveform > plan["encoder_rising_threshold_volts"]
    rises = np.flatnonzero(~above[:-1] & above[1:]) + 1
    falls = np.r_[np.flatnonzero(above[:-1] & ~above[1:]) + 1, len(above)]
    widths = falls[np.searchsorted(falls, rises)] - rises
    gaps = np.diff(rises)
    profile = {
        "rising_edges": len(rises),
        "median_pulse_width_samples_by_parity": [float(np.median(widths[i::2])) for i in (0, 1)],
        "median_pulse_gap_samples_by_parity": [float(np.median(gaps[i::2])) for i in (0, 1)],
    }
    return truth, profile


def validate(directory, plan, predictions, predictions_sha):
    format_entry = next(entry for entry in plan["entries"] if entry["condition"] == "format_check")
    format_check, _ = tachometer_record(directory, format_entry, plan)
    lower, upper = plan["format_reference_median_speed_hz"]
    format_ok = "failure" not in format_check and lower <= median(format_check["speed_hz"]) <= upper
    records = {}
    for entry in plan["entries"]:
        if entry == format_entry:
            continue
        name = entry["filename"]
        truth, pulses = tachometer_record(directory, entry, plan)
        scores = trace_scores(predictions[name], truth, plan)
        passed = format_ok and scores.get("speed_pass", False) and (
            scores["maximum_phase_error_revolutions"] <= plan["max_phase_error_revolutions"]
            and ("varying" not in entry["condition"] or scores["speed_gain_over_constant"] > 0)
        )
        records[name] = {"condition": entry["condition"], "tachometer": truth, "scores": scores, "passed": passed}
        if "varying" in entry["condition"] and "failure" not in truth:
            half_speed_truth = {
                quantity: [value / 2 for value in truth[quantity]]
                for quantity in ("speed_hz", "phase_revolutions")
            }
            records[name]["exploratory_tachometer_sensitivity"] = {
                "pulse_pattern": pulses,
                "scores_at_two_pulses_per_revolution": trace_scores(predictions[name], half_speed_truth, plan),
            }
    return {"predictions_sha256": predictions_sha, "tachometer_format_check": format_check,
            "tachometer_format_passed": format_ok, "records": records,
            "accepted": all(record["passed"] for record in records.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=RESULTS / "hardware-shaft-transfer-predictions.json")
    parser.add_argument("--report", type=Path, default=RESULTS / "hardware-shaft-transfer.json")
    args = parser.parse_args()
    raw_plan = PLAN.read_bytes()
    plan = read_json(OTTAWA_PLAN.read_bytes()) | read_json(raw_plan)
    if args.stage == "fetch":
        args.dataset.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda entry: fetch_file(args.dataset, entry, plan["dataset_id"]), plan["entries"]))
        return
    raw_calibration = (RESULTS / "hardware-shaft-calibration.json").read_bytes()
    fingerprint = plan["ottawa_calibration_sha256"]
    check_replay(sha256(raw_calibration).hexdigest(), fingerprint, "frozen model from the Ottawa apparatus")
    calibration = read_json(raw_calibration)
    model = calibration["candidates"][calibration["selected"]]
    holdout = [entry for entry in plan["entries"] if entry["condition"] != "format_check"]
    provenance = {"protocol_sha256": sha256(raw_plan).hexdigest(), "ottawa_calibration_sha256": fingerprint}
    if args.stage in ("predict", "verify"):
        records = {entry["filename"]: forecast(args.dataset, entry, plan, model) for entry in holdout}
        replay = {**provenance, "records": records}
        if args.stage == "predict":
            write_frozen(args.predictions, replay)
            return
    raw_predictions = args.predictions.read_bytes()
    predictions = read_json(raw_predictions)
    check_replay({key: predictions[key] for key in provenance}, provenance, "predictions provenance")
    check_replay(set(predictions["records"]), {entry["filename"] for entry in holdout}, "registered transfer records")
    if args.stage == "verify":
        check_replay(predictions, replay, "frozen vibration forecasts")
    result = validate(args.dataset, plan, predictions["records"], sha256(raw_predictions).hexdigest())
    if args.stage == "validate":
        write_frozen(args.report, result)
    else:
        check_replay(read_json(args.report.read_bytes()), result, "transfer scoring replay")
    print(f"Cross-rig shaft recovery: {'passed' if result['accepted'] else 'retained failure'}")


if __name__ == "__main__":
    main()
