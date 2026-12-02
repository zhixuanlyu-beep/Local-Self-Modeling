"""Audit independent load during measured parallel-robot motion."""

import argparse
from collections import Counter
from csv import DictReader
from hashlib import sha256
from io import TextIOWrapper
import json
from math import hypot, isfinite
from pathlib import Path
from zipfile import ZipFile

from .evidence import check_replay

ROOT = Path(__file__).resolve().parents[1]
STEM = "hardware-motion-load-overlap"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"

LABELS = ("collided_body", "chain", "link", "location")


def check_archive(path, expected):
    with path.open("rb") as stream:
        found = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            found.update(block)
    check_replay(found.hexdigest(), expected, f"{path.name} archive checksum")


def audit_classification_headers(plan, archive):
    check_archive(archive, plan["classification_archive_sha256"])
    result = {}
    with ZipFile(archive) as zipfile:
        for name in plan["classification_headers"]:
            with zipfile.open(name) as stream:
                header = stream.readline().decode("utf-8-sig").strip().split(",")
            result[name] = {
                "columns": len(header),
                "has_measured_force": any(k.startswith(("F_ext_fts_", "tau_ext_fts_")) for k in header),
                "has_estimated_force": any(k.startswith("F_ext_est_") for k in header),
            }
    return result


def load_runs(plan, archive, locations):
    check_archive(archive, plan["force_archive_sha256"])
    runs = []
    label, points, previous, index = None, [], None, -1
    with ZipFile(archive) as zipfile, TextIOWrapper(zipfile.open(plan["force_member"]), encoding="utf-8-sig") as stream:
        for row in DictReader(stream):
            time = float(row["t_s"])
            if time == 0:
                if points:
                    runs.append((label, points))
                label = tuple(row[key] for key in LABELS)
                points, previous, index = [], None, -1
            index += 1
            if abs(time*1000-index) > 1e-7 or label != tuple(row[key] for key in LABELS):
                raise ValueError(f"invalid retained time grid or labels around {label}, sample {index}")
            if label[-1] not in locations:
                continue
            command = tuple(float(row[f"x_des_m_rad_{i}"]) for i in (1, 2))
            command_speed = 1000*hypot(*(a-b for a, b in zip(command, previous, strict=True))) if previous else 0.
            previous = command
            selected = (
                hypot(*(float(row[f"F_ext_est_mobPlat_CS0_N_Nm_{i}"]) for i in (1, 2))),
                hypot(*(float(row[f"F_ext_fts_proj_mobPlat_CS0_N_Nm_{i}"]) for i in (1, 2))),
                hypot(*(float(row[f"xd_ms_rads_{i}"]) for i in (1, 2))),
                command_speed,
            )
            if not all(map(isfinite, selected)):
                raise ValueError(f"nonfinite load or motion at {label}, sample {index}")
            points.append(selected)
    if points:
        runs.append((label, points))
    return runs


def longest_overlap(points, start, end, shift, limit, minimum_speed, channel):
    longest = current = 0
    for i in range(start, end):
        if points[i][channel] >= minimum_speed and points[i+shift][1] >= limit:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def score_run(plan, label, points):
    offsets = plan["relative_offsets_samples"]
    margin = max(offsets)
    n = plan["window_samples"]
    minimum = plan["minimum_consecutive_overlap"]
    delta = plan["force_separation_n"]
    speed = plan["minimum_speed_m_per_s"]
    results = {}
    for threshold in plan["thresholds_n"]:
        quiet = 0
        tables = {str(r): dict.fromkeys(("actual_robust", "actual_possible", "command_robust", "command_possible"), 0)
                  for r in offsets}
        examples = []
        for start in range(n, len(points)-n-margin+1, n):
            end = start+n
            if any(points[t][0] >= threshold-delta for t in range(start, end)):
                continue
            quiet += 1
            bounds = [[longest_overlap(points, start, end, shift, threshold+delta, speed, channel)
                       for shift in range(-margin, margin+1)] for channel in (2, 3)]
            for r in offsets:
                table = tables[str(r)]
                for name, series in zip(("actual", "command"), bounds, strict=True):
                    restricted = series[margin-r:margin+r+1]
                    table[f"{name}_robust"] += int(min(restricted) >= minimum)
                    table[f"{name}_possible"] += int(max(restricted) >= minimum)
            if min(bounds[0]) >= minimum and len(examples) < 3:
                examples.append({"begin_ms": start, "end_ms_exclusive": end,
                                 "longest_by_shift": bounds,
                                 "max_internal_estimate_n": max(p[0] for p in points[start:end]),
                                 "max_direct_force_n": max(p[1] for p in points[start:end]),
                                 "max_actual_speed_m_per_s": max(p[2] for p in points[start:end])})
        results[str(threshold)] = {"quiet_windows": quiet, "outcomes": tables, "examples": examples}
    return {"physical_labels": label, "samples": len(points), "results": results,
            "peak_channels": [max(p[i] for p in points) for i in range(4)]}


def collect(plan, archive, locations):
    return {f"body_{label[0]}_location_{label[-1]}": score_run(plan, list(label), points)
            for label, points in load_runs(plan, archive, locations)}


def assess(plan, archive, frozen):
    trials = collect(plan, archive, plan["holdout_locations"])
    primary, offset = str(plan["primary_threshold_n"]), str(plan["primary_offset_samples"])
    robust = [key for key, trial in trials.items()
              if trial["results"][primary]["outcomes"][offset]["actual_robust"] > 0]
    limits = frozen["prediction"]
    gates = {"enough_distinct_runs": len(trials) >= limits["minimum_holdout_runs"],
             "robust_missed_load": len(robust) >= limits["minimum_runs_with_robust_missed_load"],
             "classification_is_not_an_independent_source": all(
                 not item["has_measured_force"] for item in frozen["classification_headers"].values())}
    return {"holdout": trials, "primary_robust_runs": robust, "gates": gates, "accepted": all(gates.values())}


def write_frozen(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--force", type=Path, required=True)
    parser.add_argument("--classification", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = json.loads(raw), sha256(raw).hexdigest()
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "prediction": plan["gates"],
                   "classification_headers": audit_classification_headers(plan, args.classification),
                   "calibration": collect(plan, args.force, [plan["calibration_location"]])}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = json.loads(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "motion/load calibration freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "motion/load calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(), **assess(plan, args.force, frozen)}
    if args.stage == "verify":
        check_replay(report, json.loads(REPORT.read_bytes()), "motion/load holdout replay")
    else:
        write_frozen(REPORT, report)
    print(report["gates"])


if __name__ == "__main__":
    main()
