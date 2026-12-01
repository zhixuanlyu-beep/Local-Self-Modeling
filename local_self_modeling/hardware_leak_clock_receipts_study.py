"""Use sparse source-time receipts to constrain the buffered clock decision."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from .evidence import check_replay
from .hardware_leak_clock_alignment_study import metrics, offsets
from .hardware_leak_study import archive_file, metered_onset, numeric_rows, write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/hardware-leak-clock-receipts.json"
PREDICTION = ROOT / "results/hardware-leak-clock-receipts-predictions.json"
REPORT = ROOT / "results/hardware-leak-clock-receipts.json"


def clock_fields(archive, prior, origin, scheduled):
    fields = {}
    for sensor in (1, 2, 3):
        raw = archive_file(archive, f"{prior['holdout_prefix']}pressure_sensor_tank{sensor}.xlsx")
        stamps = {}
        measurement_minus_loop = []
        for h, m, s, f, ph, pm, ps, pf in numeric_rows(raw, "ABCDFGHI"):
            before = int(3600*h+60*m+s)-origin
            sampled = int(3600*ph+60*pm+ps)-origin
            delta = sampled-before+pf-f
            measurement_minus_loop.append(delta)
            if sampled in scheduled:
                check_replay(sampled in stamps, False, "unique archived clock receipt row")
                stamps[sampled] = {"measurement_second": sampled, "measurement_fraction": pf,
                                   "loop_second": before, "loop_fraction": f}
        check_replay(sorted(stamps), scheduled, "prespecified receipt rows exist without interpolation")
        fields[str(sensor)] = {
            "rows": len(measurement_minus_loop),
            "measurement_minus_loop_range": [round(x, 12) for x in (min(measurement_minus_loop), max(measurement_minus_loop))],
            "anchors": [stamps[t] for t in scheduled],
        }
    return fields


def receipts(fields, case, plan, mode):
    output = []
    bad = plan["single_bad_receipt"]
    actual = offsets(case["sensor"], case["delay"])
    for channel, values in fields.items():
        sensor = int(channel)
        for row in values["anchors"]:
            source = row["measurement_second"]
            arrival = source + actual[sensor-1]
            claimed = arrival if mode == "shared" else source
            if mode == "one_bad" and (sensor, source) == (bad["sensor"], bad["capture_second"]):
                claimed = arrival-bad["reported_delay"]
            output.append({"sensor": sensor, "arrival": arrival, "source_tag": claimed})
    return sorted(output, key=lambda row: (row["arrival"], row["sensor"]))


def decide(seconds, hypotheses, paths, observed, bad_budget, horizon):
    banks = [offsets(sensor, d) for sensor, d in hypotheses]
    mismatches = [0]*len(banks)
    live_at = {}
    pending_index = 0
    end = seconds[-1]+horizon
    for receiver in range(min(seconds[0], observed[0]["arrival"]), end+1):
        while pending_index < len(observed) and observed[pending_index]["arrival"] <= receiver:
            packet = observed[pending_index]
            sensor = packet["sensor"]-1
            reported = packet["arrival"]-packet["source_tag"]
            for i, bank in enumerate(banks):
                mismatches[i] += bank[sensor] != reported
            pending_index += 1
        live_at[receiver] = tuple(i for i, count in enumerate(mismatches) if count <= bad_budget)
    decisions = []
    for column, target in enumerate(seconds):
        entry = {"mask": None, "release": None, "status": "ambiguous"}
        for receiver in range(target, target+horizon+1):
            live = live_at[receiver]
            if not live:
                entry["status"] = "contradiction"
                break
            complete = all(hypotheses[i][1] <= receiver-target for i in live)
            if complete:
                proposed = {paths[i][column] for i in live}
                if len(proposed) == 1:
                    entry = {"mask": proposed.pop(), "release": receiver, "status": "issued"}
                    break
        decisions.append(entry)
    return decisions, {str(t): list(active) for t, active in live_at.items()}


def prediction(archive, plan, alignment_plan, prior, previous):
    horizon = alignment_plan["correction_bound_seconds"]
    fields = clock_fields(archive, prior, previous["clock_origin"], plan["capture_seconds"])
    prepared = {name: (name, "honest") for name in previous["consensus"]}
    repaired = "tank_2_late_10"
    prepared.update({"one_bad_receipt": (repaired, "one_bad"), "co_shifted_source_clock": (repaired, "shared")})
    hypotheses = previous["corrections"]
    clock = previous["target_seconds"]
    scenarios = {}
    for name, (original, mode) in prepared.items():
        row = previous["consensus"][original]
        observed = receipts(fields, row["case"], plan, mode)
        calls, viable = decide(clock, hypotheses, row["candidate_masks"], observed, plan["receipt_mismatch_budget"], horizon)
        scenarios[name] = {"input_case": original, "receipts": observed, "viable_at_receiver": viable, "calls": calls}
    clean = sorted((p["sensor"], p["arrival"]-p["source_tag"]) for p in scenarios["aligned"]["receipts"])
    shared = sorted((p["sensor"], p["arrival"]-p["source_tag"]) for p in scenarios["co_shifted_source_clock"]["receipts"])
    check_replay(shared, clean, "shared clock errors have identical per-channel lag marks")
    return {"clock_origin": previous["clock_origin"], "target_seconds": clock, "clock_fields": fields, "scenarios": scenarios}


def scores(clock, calls, onsets, confirmation):
    masks = [row["mask"] for row in calls]
    score = metrics(clock, masks, onsets, confirmation)
    releases = {t: row for t, row in zip(clock, calls, strict=True) if row["release"] is not None}
    for i, tank in enumerate(score["tanks"]):
        flag = 1 << i
        windows = []
        for t in releases:
            group = [releases.get(t-d) for d in range(confirmation)]
            if all(row is not None and row["mask"] & flag for row in group):
                windows.append((max(row["release"] for row in group), t))
        wall_time, target = min(windows, default=(None, None))
        tank["target_alarm_second"] = target
        tank["release_alarm_second"] = wall_time
        tank["release_alarm_minus_meter_seconds"] = None if wall_time is None else wall_time-onsets[i]
    elapsed = [row["release"]-t for t, row in releases.items()]
    score["mean_release_lag_seconds"] = round(sum(elapsed)/len(elapsed), 12) if elapsed else None
    score["contradiction_targets"] = sum(row["status"] == "contradiction" for row in calls)
    return score


def comparison(archive, plan, prior, previous, older_scores, frozen):
    onsets = [metered_onset(archive, prior["holdout_prefix"], sensor, prior)-frozen["clock_origin"]
              for sensor in prior["holdout_meter_tanks"]]
    clock = frozen["target_seconds"]
    repaired = "tank_2_late_10"
    outside = "tank_2_late_20_outside_bound"
    shared = "co_shifted_source_clock"
    rows = {}
    for name, row in frozen["scenarios"].items():
        score = scores(clock, row["calls"], onsets, prior["alarm_confirmation_seconds"])
        score["issued_aligned_disagreements"] = sum(r["mask"] is not None and r["mask"] != aligned
                                                   for r, aligned in zip(row["calls"], previous["aligned_masks"], strict=True))
        empty = [int(t) for t, valid in row["viable_at_receiver"].items() if not valid]
        score["first_empty_receiver_second"] = min(empty, default=None)
        rows[name] = score
    second_outside_receipt = sorted(r["arrival"] for r in frozen["scenarios"][outside]["receipts"] if r["sensor"] == 2)[1]
    difference = rows[repaired]["coverage"]-older_scores["consensus"][repaired]["coverage"]
    gates = {
        "all_in_bound_have_usable_coverage": all(
            r["coverage"] >= plan["min_repaired_coverage"] and r["issued_exact_accuracy"] is not None
            and r["issued_exact_accuracy"] >= plan["min_repaired_accuracy"] and r["issued_aligned_disagreements"] == 0
            for name, r in rows.items() if name not in (outside, shared)),
        "previous_failure_coverage_recovers": difference >= plan["min_coverage_gain_on_previous_failure"],
        "outside_bound_rejected_by_second_receipt": rows[outside]["first_empty_receiver_second"] is not None
        and rows[outside]["first_empty_receiver_second"] <= second_outside_receipt,
    }
    return {"meter_onsets": onsets, "coverage_gain_on_previous_failure": round(difference, 12),
            "gates": gates, "scenarios": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    raw_plan = PLAN.read_bytes()
    plan = read_json(raw_plan)
    raw_alignment, raw_previous, raw_scored = [(ROOT / plan[key]).read_bytes() for key in
                                               ("alignment_protocol", "alignment_predictions", "alignment_report")]
    alignment, previous, scored = map(read_json, (raw_alignment, raw_previous, raw_scored))
    prior = read_json((ROOT / alignment["source_protocol"]).read_bytes())
    check_replay(previous["protocol_sha256"], sha256(raw_alignment).hexdigest(), "previous hardware clock protocol")
    check_replay(scored["prediction_sha256"], sha256(raw_previous).hexdigest(), "archived unanchored result")
    check_replay(sha256(args.dataset.read_bytes()).hexdigest(), prior["source"]["archive_sha256"], "pinned three-tank archive")
    with ZipFile(args.dataset) as archive:
        forecast = prediction(archive, plan, alignment, prior, previous)
        forecast.update({"protocol_sha256": sha256(raw_plan).hexdigest(),
                         "alignment_prediction_sha256": sha256(raw_previous).hexdigest()})
        if args.stage == "predict":
            write_frozen(PREDICTION, forecast)
            return
        raw_prediction = PREDICTION.read_bytes()
        check_replay(read_json(raw_prediction), forecast, "sparse clock receipt forecasts frozen before meter scoring")
        report = comparison(archive, plan, prior, previous, scored, forecast)
    report["prediction_sha256"] = sha256(raw_prediction).hexdigest()
    if args.stage == "validate":
        write_frozen(REPORT, report)
    else:
        check_replay(read_json(REPORT.read_bytes()), report, "independent meter evaluation")
    print("Sparse clock receipt gates:", report["gates"])
    print({name: (r["issued"], r["incorrect"], r["first_empty_receiver_second"]) for name, r in report["scenarios"].items()})


if __name__ == "__main__":
    main()
