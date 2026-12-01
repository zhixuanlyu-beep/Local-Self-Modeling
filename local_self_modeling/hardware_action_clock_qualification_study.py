"""Audit the semantics and resolution of two public hardware clocks."""

import argparse
from collections import Counter
from csv import DictReader
from datetime import datetime
from fractions import Fraction
from hashlib import file_digest, sha256
from itertools import combinations_with_replacement, product
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from .evidence import check_replay
from .hardware_bearing_study import write_frozen
from .hardware_leak_study import archive_file, numeric_rows
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/hardware-action-clock-qualification.json"
REPORT = ROOT / "results/hardware-action-clock-qualification.json"
MICROSECONDS = 1_000_000


def verify_file(path, expected):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    check_replay(digest, expected["sha256"], path.name)


def two_tank_summary(path):
    trials = {}
    with ZipFile(path) as z:
        for item in sorted(name for name in z.namelist() if name.endswith(".csv")):
            counts = Counter()
            transitions = []
            previous = None
            with z.open(item) as stream:
                rows = DictReader(line.decode() for line in stream)
                for row in rows:
                    wall = datetime.fromisoformat(row["Timestamp"])
                    elapsed = int(row["Time_s"])
                    command = Fraction(row["Control_Signal_pct"])
                    flag = int(row["perturbation"]) if row.get("perturbation") else None
                    counts["rows"] += 1
                    counts["wall_clock_rows_with_nonzero_seconds"] += wall.second != 0
                    if previous is not None:
                        time_before, elapsed_before, command_before, flag_before = previous
                        counts["nominal_one_second_intervals"] += elapsed - elapsed_before == 1
                        counts["duplicate_wall_clock_rows"] += wall == time_before
                        counts["reversed_wall_clock_rows"] += wall < time_before
                        counts["command_change_rows"] += command != command_before
                        counts["command_changes_under_same_wall_clock"] += wall == time_before and command != command_before
                        if flag is not None and flag_before is not None and flag != flag_before:
                            transitions.append({"nominal_elapsed_interval_seconds": [elapsed_before, elapsed],
                                                "flag_before": flag_before, "flag_after": flag})
                    previous = wall, elapsed, command, flag
            trials[item] = {"columns": rows.fieldnames, **dict(counts), "disturbance_flag_transitions": transitions}
    total = Counter()
    for item in trials.values():
        total.update({key: value for key, value in item.items() if isinstance(value, int)})
    return {"trials": trials, "total": dict(total),
            "clock_qualification": {"logged_pump_command": True, "independent_commit_acknowledgement": False,
                                    "subinterval_failure_truth_at_commit": False, "action_intent_event_timestamp": False,
                                    "nominal_elapsed_is_sample_index": True}}


def as_microseconds(fields):
    hour, minute, second, fraction = fields
    check_replay(0 <= fraction < 1, True, "native fractional second")
    return (int(hour) * 3600 + int(minute) * 60 + int(second)) * MICROSECONDS + round(fraction * MICROSECONDS)


def pressure_stream(archive, prefix, channel):
    rows = numeric_rows(archive_file(archive, f"{prefix}pressure_sensor_tank{channel}.xlsx"), "ABCDFGHI")
    values = {}
    for row in rows:
        host, measured = as_microseconds(row[:4]), as_microseconds(row[4:])
        second = host // MICROSECONDS
        check_replay(second not in values, True, "unique pressure system-loop second")
        values[second] = (host, measured)
    return values


def pwm_stream(archive, prefix, channel):
    rows = numeric_rows(archive_file(archive, f"{prefix}PWM_duty_tank{channel}.xlsx"), "ABCD")
    values = {}
    for row in rows:
        host = as_microseconds(row)
        second = host // MICROSECONDS
        check_replay(second not in values, True, "unique PWM system second")
        values[second] = host
    return values


def order(timestamp, earliest, latest, margin):
    if timestamp + margin < earliest:
        return "before_both"
    if timestamp - margin > latest:
        return "after_both"
    return "between_or_unresolved"


def three_tank_summary(path, plan):
    trials = {}
    with ZipFile(path) as z:
        for prefix in plan["three_tank_trials"]:
            pressure = [pressure_stream(z, prefix, k) for k in (1, 2, 3)]
            pwm = [pwm_stream(z, prefix, k) for k in (1, 3)]
            shared = sorted(set.intersection(*(set(stream) for stream in pressure + pwm)))
            lags = []
            for stream in pressure:
                lag = [measurement - host for host, measurement in stream.values()]
                counts = Counter(lag)
                lags.append({"median_us": float(median(lag)), "distribution_us": {str(k): v for k, v in counts.items()}})
            result = {}
            for margin in plan["logged_order_margins_ms"]:
                history = Counter()
                for t in shared:
                    lower, upper = sorted(p[t] for p in pwm)
                    host = max(s[t][0] for s in pressure)
                    measured = max(s[t][1] for s in pressure)
                    history[order(host, lower, upper, margin * 1000),
                            order(measured, lower, upper, margin * 1000)] += 1
                check_replay(sum(history.values()), len(shared), "clock order cross-classification accounts for every row")
                result[str(margin)] = {
                    "changed": sum(value for (a, b), value in history.items() if a != b),
                    "order_pairs_loop_then_measurement": {f"{a}/{b}": value for (a, b), value in history.items()},
                }
            trials[prefix or "1_"] = {"common_system_loop_seconds": len(shared),
                                      "pressure_measurement_minus_loop": lags, "registered_margins_ms": result}
    return {"trials": trials,
            "clock_qualification": {"native_measurement_timestamp": True, "system_time_of_logged_pwm": True,
                                    "synchronized_delivery_to_controller": False, "independent_commit_acknowledgement": False,
                                    "subinterval_failure_truth_at_commit": False, "action_intent_event_timestamp": False}}


def action_interval_bounds(read, commit, fault):
    r0, r1 = read
    a0, a1 = commit
    lower, upper = fault
    if lower >= upper or r0 > r1 or a0 > a1 or r0 > a1:
        raise ValueError("infeasible timestamp intervals")
    return (int(r1 <= lower and upper <= a0),
            int(max(lower, r0) < min(upper, a1)))


def shared_switch_bounds(windows, lower, upper):
    if lower >= upper or any(read > action for read, action in windows):
        raise ValueError("infeasible shared fault interval")
    endpoints = sorted({upper, *(edge for window in windows for edge in window if lower < edge < upper)})
    possible = [sum(read < fault <= action for read, action in windows) for fault in endpoints]
    return min(possible), max(possible)


def exact_controls(plan):
    endpoints = list(combinations_with_replacement(range(4), 2))
    count = 0
    for read, act, fault in product(endpoints, repeat=3):
        if fault[0] >= fault[1] or read[0] > act[1]:
            continue
        # Integer endpoints allow a half-unit grid to realize every viable ordering.
        feasible = [int(r < theta <= a)
                    for r in range(2 * read[0], 2 * read[1] + 1)
                    for a in range(2 * act[0], 2 * act[1] + 1) if r <= a
                    for theta in range(2 * fault[0] + 1, 2 * fault[1] + 1)]
        check_replay(action_interval_bounds(read, act, fault), (min(feasible), max(feasible)),
                     "sharp single-event interval bound")
        count += 1
    control = plan["shared_switch_control"]
    limits = control["last_good"], control["first_failed"]
    windows = control["exact_action_windows"]
    exact = shared_switch_bounds(windows, *limits)
    possible = [sum(read < Fraction(theta, 2) <= commit for read, commit in windows)
                for theta in range(2 * limits[0] + 1, 2 * limits[1] + 1)]
    check_replay(exact, (min(possible), max(possible)), "shared transition interval bound")
    check_replay(exact, (1, 2), "registered three-window constraint")
    return {"single_event_cases": count, "shared_event_hit_count_bounds": list(exact),
            "separate_window_bounds": [list(action_interval_bounds((r, r), (a, a), limits)) for r, a in windows]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--two-tank", type=Path, required=True)
    parser.add_argument("--three-tank", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    verify_file(args.two_tank, plan["archives"]["two_tank"])
    verify_file(args.three_tank, plan["archives"]["three_tank"])
    result = {"protocol_sha256": sha256(raw).hexdigest(), "exact_controls": exact_controls(plan),
              "two_tank": two_tank_summary(args.two_tank), "three_tank": three_tank_summary(args.three_tank, plan)}
    if args.stage == "verify":
        check_replay(read_json(REPORT.read_bytes()), result, "action-clock archive qualification")
    else:
        write_frozen(REPORT, result)
    print(result["two_tank"]["total"], {k: r["registered_margins_ms"]["25"]
                                       for k, r in result["three_tank"]["trials"].items()})


if __name__ == "__main__":
    main()
