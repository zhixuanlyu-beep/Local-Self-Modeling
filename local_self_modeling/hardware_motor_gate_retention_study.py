"""Compare gate-driver inputs and rotor evidence on one physical recorder."""

import argparse
from collections import Counter
from csv import DictReader, reader
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
from statistics import median

from .evidence import check_replay
from .hardware_vibrobox_archive import fetch_members

ROOT = Path(__file__).resolve().parents[1]
STEM = "hardware-motor-gate-retention"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"

HALL_CYCLE = {value: i for i, value in enumerate((1, 3, 2, 6, 4, 5))}


def clock_reader():
    second = ""
    base = 0

    def timestamp(value):
        nonlocal second, base
        if value[:19] != second:
            second = value[:19]
            base = int(datetime.fromisoformat(second).replace(tzinfo=timezone.utc).timestamp())*1_000_000_000
        fraction = value[19:-6]
        if not value.endswith("+00:00") or (fraction and not fraction.startswith(".")):
            raise ValueError("expected the declared UTC digital timestamp")
        return base+int(fraction[1:].ljust(9, "0"))

    return timestamp


def hall_step(previous, current):
    if previous not in HALL_CYCLE or current not in HALL_CYCLE:
        return 0
    step = (HALL_CYCLE[current]-HALL_CYCLE[previous]) % 6
    return {1: 1, 5: -1}.get(step, 0)


def summarize_episode(start, end, events, censored):
    direction = streak = longest = 0
    legal = []
    for t, previous, current in events:
        if not start < t < end:
            continue
        step = hall_step(previous, current)
        if step == 0:
            streak = 0
        else:
            streak = streak+1 if step == direction else 1
            longest = max(longest, streak)
            legal.append([t-start, previous, current])
        direction = step
    return {"start_ns": start, "duration_ns": end-start, "censored": censored, "max_coherent_steps": longest,
            "legal_hall_transitions": len(legal), "last_hall_ns_after_low": legal[-1][0] if legal else None,
            "events": [[t-start, before, after] for t, before, after in events if start < t < end]}


def read_digital(path, plan):
    limit = min(plan["minimum_all_off_ms"])*1_000_000
    previous_on, prior_hall, previous_fault = None, None, None
    earliest = start = None
    count = faults = 0
    events, episodes = [], []
    parse_timestamp = clock_reader()
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = reader(stream)
        header = next(rows)
        check_replay(header[:7], ["Time [s]", "Hall Sensor A", "Hall Sensor B", "Hall Sensor C",
                                 "INHA", "INHB", "INHC"], "digital probe columns")
        check_replay(header[-1], "nFault", "active-low fault probe")
        last_seen = ""
        for stamp, a, b, c, u, v, w, _, fault in rows:
            count += 1
            if stamp < last_seen:
                raise ValueError("digital timestamps decrease")
            last_seen = stamp
            on = u == "1" or v == "1" or w == "1"
            hall = 4*(a == "1")+2*(b == "1")+(c == "1")
            if previous_fault == "1" and fault == "0":
                faults += 1
            previous_fault = fault
            if previous_on is None:
                earliest = parse_timestamp(stamp)
            elif previous_on and not on:
                start = parse_timestamp(stamp)-earliest
                events = []
            elif on and not previous_on and start is not None:
                stop = parse_timestamp(stamp)-earliest
                if stop-start >= limit:
                    episodes.append(summarize_episode(start, stop, events, False))
                start = None
            if start is not None and hall != prior_hall:
                events.append((parse_timestamp(stamp)-earliest, prior_hall, hall))
            previous_on, prior_hall = on, hall
    elapsed = parse_timestamp(last_seen)-earliest
    if start is not None and elapsed-start >= limit:
        episodes.append(summarize_episode(start, elapsed, events, True))
    return {"rows": count, "duration_ns": elapsed, "nfault_falling_edges": faults,
            "episodes": episodes,
            "by_minimum_ms": {
                str(t): {
                    "gate_low": sum(ep["duration_ns"] >= t*1_000_000 for ep in episodes),
                    "with_motion": sum(ep["duration_ns"] >= t*1_000_000
                                       and ep["max_coherent_steps"] >= plan["minimum_coherent_hall_steps"]
                                       for ep in episodes),
                } for t in plan["minimum_all_off_ms"]
            }}


def read_telemetry(msp, encoder, plan):
    with msp.open(encoding="utf-8-sig") as stream:
        rows = list(DictReader(stream))
    states = Counter(row["state"] for row in rows)
    codes = Counter(row["fault"] for row in rows)
    with encoder.open(encoding="utf-8-sig") as stream:
        direct = [(int(row["ms"]), int(row["encoder_count_unwrapped"])) for row in DictReader(stream)]
    steps = [((b-a+(1 << 31)) % (1 << 32))-(1 << 31) for (_, a), (_, b) in pairwise(direct)]
    durations = [b-a for (a, _), (b, _) in pairwise(direct)]
    return {"msp_rows": len(rows), "states": dict(states), "fault_codes": dict(codes),
            "direct_encoder_rows": len(direct), "median_encoder_period_ms": median(durations),
            "encoder_steps": {"nonzero": sum(n != 0 for n in steps),
                              "signed_revolutions": sum(steps)/plan["reference_encoder_cpr"]}}


def member_paths(plan, split, dataset):
    for key in split:
        base = plan["root"]+plan["runs"][key]+"/"
        paths = []
        for filename in ("digital.csv.gz", "msp.csv", "f280.csv"):
            name = base+filename
            path = dataset/name
            with path.open("rb") as stream:
                digest = sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            check_replay(digest.hexdigest(), plan["members"][name]["sha256"], f"{filename} source integrity")
            paths.append(path)
        yield key, paths


def collect(plan, split, dataset):
    return {key: {"digital": read_digital(probe, plan), "telemetry": read_telemetry(msp, encoder, plan)}
            for key, (probe, msp, encoder) in member_paths(plan, split, dataset)}


def fetch(plan, split, dataset):
    folders = [plan["root"]+plan["runs"][key]+"/" for key in split]
    entries = {name: data for name, data in plan["members"].items() if name.startswith(tuple(folders))}
    for name in entries:
        (dataset/name).parent.mkdir(parents=True, exist_ok=True)
    fetch_members(dataset, plan["archive"], entries)


def assess(plan, holdout):
    primary = str(min(plan["minimum_all_off_ms"]))
    limits = plan["gates"]
    return {
        "software_stall": sum(record["telemetry"]["fault_codes"].get("4", 0) > 0 for record in holdout.values())
                          >= limits["minimum_holdouts_with_software_stall"],
        "same_clock_gate_low_rotor_motion": sum(record["digital"]["by_minimum_ms"][primary]["with_motion"] > 0
                                               for record in holdout.values())
                                           >= limits["minimum_holdouts_with_same_clock_motion_after_gate_low"],
    }


def write_frozen(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "calibrate", "validate", "verify"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", choices=("calibration", "holdout", "all"), default="all")
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = json.loads(raw), sha256(raw).hexdigest()
    calibration = ["calibration"]
    holdout = [key for key in plan["runs"] if key != "calibration"]
    if args.stage == "fetch":
        fetch(plan, {"calibration": calibration, "holdout": holdout, "all": calibration+holdout}[args.split], args.dataset)
        return
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "calibration": collect(plan, calibration, args.dataset)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = json.loads(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "motor calibration freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "motor calibration replay")
    rows = collect(plan, holdout, args.dataset)
    gates = assess(plan, rows)
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(), "holdout": rows, "gates": gates,
              "accepted": all(gates.values())}
    if args.stage == "verify":
        check_replay(report, json.loads(REPORT.read_bytes()), "motor holdout replay")
    else:
        write_frozen(REPORT, report)
    print(gates)


if __name__ == "__main__":
    main()
