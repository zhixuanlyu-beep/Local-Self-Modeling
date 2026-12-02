"""Check whether independent wrist-load recordings support interval retention."""

import argparse
from collections import Counter
from csv import DictReader
from hashlib import md5, sha256
from io import StringIO
from itertools import groupby, pairwise
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import median

from .evidence import check_replay

ROOT = Path(__file__).resolve().parents[1]
STEM = "hardware-wrench-retention"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def force_samples(directory, spec):
    name, expected = spec
    raw = (directory / name).read_bytes()
    check_replay(md5(raw).hexdigest(), expected, f"{name} publisher checksum")
    rows = DictReader(StringIO(raw.decode("utf-8-sig")))
    samples = [(int(row["t"]), hypot(*(float(row[k]) for k in ("fx", "fy", "fz")))) for row in rows]
    if len(samples) < 2 or any(not isfinite(y) for _, y in samples):
        raise ValueError(f"{name} has missing or nonfinite force readings")
    start = samples[0][0]
    samples = [(t-start, y) for t, y in samples]
    if any(a[0] >= b[0] for a, b in pairwise(samples)):
        raise ValueError(f"{name} force timestamps are not strictly increasing")
    return samples, sha256(raw).hexdigest()


def calibrate(plan, directory):
    samples, digest = force_samples(directory, plan["files"]["baseline"])
    center = median(y for _, y in samples)
    residual = sorted(abs(y-center) for _, y in samples)
    index = plan["baseline_band_quantile"]*(len(residual)-1)
    lo, hi = int(index), min(int(index)+1, len(residual)-1)
    width = residual[lo]+(residual[hi]-residual[lo])*(index-lo)
    width = max(plan["minimum_half_band_n"], width+plan["baseline_band_padding_n"])
    rates = [(b[1]-a[1])*1_000_000/(b[0]-a[0]) for a, b in pairwise(samples)]
    factor = plan["slew_calibration_multiplier"]
    return {
        "baseline_sha256": digest, "samples": len(samples), "duration_us": samples[-1][0], "center_n": center,
        "band_n": [center-width, center+width], "candidate_slew_n_per_second": [max(0., -min(rates))*factor,
                                                                               max(0., max(rates))*factor],
    }


def upper_tent(left, right, duration, rise, fall):
    position = min(duration, max(0., (right+fall*duration-left)/(rise+fall))) if rise+fall else 0.
    return min(left+rise*position, right+fall*(duration-position))


def cone_range(start, end, duration, error, fall, rise):
    return (-upper_tent(-start+error, -end+error, duration, fall, rise),
            upper_tent(start+error, end+error, duration, rise, fall))


def fits_slew(samples, error, fall, rise):
    # The two running extrema impose all earlier-to-current differences.
    floor = float("-inf")
    ceiling = float("inf")
    origin = samples[0][0]
    for tick, y in samples:
        t = (tick-origin)/1_000_000
        floor = max(floor, y-error+fall*t)
        ceiling = min(ceiling, y+error-rise*t)
        if y+error < floor-fall*t-1e-12 or y-error > ceiling+rise*t+1e-12:
            return False
    return True


def score_windows(samples, plan, frozen, duration_ms):
    duration = 1000*duration_ms
    gap = 1000*plan["maximum_read_gap_ms"]
    fall, rise = frozen["candidate_slew_n_per_second"]
    low, high = frozen["band_n"]
    error = plan["hypothetical_force_error_n"]
    counts = Counter()
    missed, refuted = [], []

    def inside(y):
        return low < y-error and y+error < high

    for index, group in groupby(samples, key=lambda row: row[0]//duration):
        points = list(group)
        begin, first = points[0]
        end, last = points[-1]
        if (len(points) < plan["minimum_retained_samples"] or begin-index*duration > gap
                or (index+1)*duration-end > gap or max(b[0]-a[0] for a, b in pairwise(points)) > gap):
            counts["ineligible"] += 1
            continue
        counts["eligible"] += 1
        excursion = next(((t, y) for t, y in points[1:-1] if y+error <= low or y-error >= high), None)
        feasible_ends = fits_slew((points[0], points[-1]), error, fall, rise)
        lower, upper = cone_range(first, last, (end-begin)/1_000_000, error, fall, rise)
        cone = feasible_ends and lower > low and upper < high
        rates_fit = fits_slew(points, error, fall, rise)
        both = inside(first) and inside(last)
        for flag, predicate in (
            ("first_accept", inside(first)), ("ends_accept", both), ("cone_accept", cone),
            ("definite_interior_excursion", excursion is not None), ("slew_refuted", not rates_fit),
            ("first_misses_excursion", inside(first) and excursion is not None),
            ("ends_miss_excursion", both and excursion is not None),
            ("cone_misses_excursion", cone and excursion is not None),
            ("cone_admits_refuted_slew", cone and not rates_fit),
        ):
            counts[flag] += int(predicate)
        if both and excursion is not None and len(missed) < 4:
            missed.append({
                "first": list(points[0]), "last": list(points[-1]), "excursion": list(excursion), "cone": cone,
            })
        if not rates_fit and len(refuted) < 4:
            refuted.append({"begin_us": begin, "end_us": end, "samples": len(points)})
    return {"counts": dict(counts), "endpoint_examples": missed, "rate_examples": refuted}


def assess(plan, directory, frozen):
    records = {}
    for name in ("vibration", "contact"):
        samples, digest = force_samples(directory, plan["files"][name])
        records[name] = {
            "sha256": digest, "samples": len(samples), "duration_us": samples[-1][0],
            "period_median_us": median(b[0]-a[0] for a, b in pairwise(samples)),
            "min_force_n": min(y for _, y in samples), "max_force_n": max(y for _, y in samples),
            "windows": {str(t): score_windows(samples, plan, frozen, t) for t in plan["window_ms"]},
        }
    limits = plan["gates"]
    gates = {
        "enough_eligible_each_profile_and_duration": all(
            row["counts"].get("eligible", 0) >= limits["minimum_eligible_per_profile"]
            for rec in records.values() for row in rec["windows"].values()),
        "contact_interior_excursions_with_accepted_endpoints": max(
            row["counts"]["ends_miss_excursion"] for row in records["contact"]["windows"].values()
        ) >= limits["minimum_contact_excursions_with_accepted_endpoints"],
        "baseline_slew_refuted": any(row["counts"]["slew_refuted"] > 0 for rec in records.values()
                                    for row in rec["windows"].values()),
    }
    return {"records": records, "gates": gates, "accepted": all(gates.values())}


def write_frozen(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = json.loads(raw), sha256(raw).hexdigest()
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, **calibrate(plan, args.dataset)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = json.loads(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "wrist-load calibration freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "wrist-load calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(), **assess(plan, args.dataset, frozen)}
    if args.stage == "verify":
        check_replay(report, json.loads(REPORT.read_bytes()), "wrist-load holdout replay")
    else:
        write_frozen(REPORT, report)
    print(report["gates"])


if __name__ == "__main__":
    main()
