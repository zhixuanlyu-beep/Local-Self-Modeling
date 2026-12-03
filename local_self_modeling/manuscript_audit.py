"""Check the manuscript tables by forward mass transport and recorded counts.

This checker uses only the standard library and does not import the study
implementations. It checks recorded simulator counts, not simulator dynamics.
"""

from base64 import b64decode
from bisect import bisect_left, bisect_right
from collections import Counter
from csv import reader
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, groupby, product
import json
from math import ceil, comb, exp, floor, isclose, log, prod, sqrt, tanh
from pathlib import Path
from statistics import NormalDist, mean, median

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("alternate", "learn_then_probe", "likelihood", "revisable_after_warmup")


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def audit_motor_gate_retention(dataset=None):
    from calendar import timegm
    from functools import lru_cache
    from time import strptime

    stem = "hardware-motor-gate-retention"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "gate experiment preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "gate calibration freeze")

    # Identical sector observations on a constant and an out-and-back trajectory.
    for t in (Fraction(k, 16) for k in range(17)):
        steady, moving = Fraction(1, 2), Fraction(1, 2)+min(t, 1-t)/2
        check(floor(steady), floor(moving), "hidden movement within a sector")

    order = (1, 5, 4, 6, 2, 3)
    direction = {(a, b): sign for i, a in enumerate(order) for b, sign in
                 ((order[(i+1) % 6], 1), (order[(i-1) % 6], -1))}

    @lru_cache(maxsize=360)
    def second(stamp):
        return timegm(strptime(stamp.decode(), "%Y-%m-%dT%H:%M:%S")) * 10**9

    def nanos(raw):
        return second(raw[:19])+int(raw[20:29])

    def raw_intervals(path, expected):
        intervals, transitions = [], []
        gate_on = False
        start, previous_hall, previous_fault = None, None, None
        rows = faults = 0
        cutoff = min(plan["minimum_all_off_ms"])*10**6
        with gzip.open(path, "rb") as stream:
            stream.readline()
            for line in stream:
                stamp, a, b, c, u, v, w, _, fault = line.strip().split(b",")
                if rows == 0:
                    origin = nanos(stamp)
                rows += 1
                hall = (int(a) << 2) | (int(b) << 1) | int(c)
                if previous_hall is not None and hall != previous_hall:
                    transitions.append((nanos(stamp)-origin, previous_hall, hall))
                previous_hall = hall
                faults += int(previous_fault == b"1" and fault == b"0")
                previous_fault = fault
                active = (u, v, w) != (b"0", b"0", b"0")
                if active != gate_on:
                    if gate_on:
                        start = stamp
                    elif start is not None:
                        start_tick = nanos(start)
                        stop_tick = nanos(stamp)
                        if stop_tick-start_tick >= cutoff:
                            intervals.append((start_tick-origin, stop_tick-origin, False))
                        start = None
                    gate_on = active
        last = nanos(stamp)-origin
        if start is not None and last-(nanos(start)-origin) >= cutoff:
            intervals.append((nanos(start)-origin, last, True))
        check(rows, expected["rows"], "complete independent digital row count")
        check(last, expected["duration_ns"], "full digital span")
        check(faults, expected["nfault_falling_edges"], "hardware fault signal transitions")
        check(len(intervals), len(expected["episodes"]), "all long gate intervals verified directly")
        for (a, b, right_censored), e in zip(intervals, expected["episodes"], strict=True):
            check((a, b-a, right_censored), (e["start_ns"], e["duration_ns"], e["censored"]),
                  "source-derived gate low boundaries")
            actual = [[t-a, x, y] for t, x, y in transitions if a < t < b]
            check(actual, e["events"], "Hall transitions independently joined to gate intervals")

    runs = {**frozen["calibration"], **report["holdout"]}
    episodes = 0
    for name, row in runs.items():
        digital = row["digital"]
        for ep in digital["episodes"]:
            signs = [direction.get((a, b), 0) for _, a, b in ep["events"]]
            longest = max((sum(1 for _ in g) for sign, g in groupby(signs) if sign), default=0)
            legal = [t for (t, _, _), sign in zip(ep["events"], signs, strict=True) if sign]
            check(longest, ep["max_coherent_steps"], "physical Gray-cycle streak")
            check(len(legal), ep["legal_hall_transitions"], "recorded legal Hall edges")
            check(legal[-1] if legal else None, ep["last_hall_ns_after_low"], "last valid Hall edge")
            check(all(0 < t < ep["duration_ns"] for t, _, _ in ep["events"]), True, "strict interior times")
            episodes += 1
        for threshold in plan["minimum_all_off_ms"]:
            selected = [ep for ep in digital["episodes"] if ep["duration_ns"] >= threshold*10**6]
            check(digital["by_minimum_ms"][str(threshold)], {
                "gate_low": len(selected),
                "with_motion": sum(e["max_coherent_steps"] >= plan["minimum_coherent_hall_steps"] for e in selected),
            }, "rebuild threshold sensitivity")
        if dataset is not None:
            prefix = plan["root"]+plan["runs"][name]+"/"
            path = Path(dataset) / (prefix+"digital.csv.gz")
            check(sha256(path.read_bytes()).hexdigest(), plan["members"][prefix+"digital.csv.gz"]["sha256"],
                  "pinned independent digital source")
            raw_intervals(path, digital)
    cutoff = str(min(plan["minimum_all_off_ms"]))
    limits = plan["gates"]
    holdout = report["holdout"].values()
    check(report["gates"], {
        "software_stall": sum(row["telemetry"]["fault_codes"].get("4", 0) > 0 for row in holdout)
                          >= limits["minimum_holdouts_with_software_stall"],
        "same_clock_gate_low_rotor_motion": sum(row["digital"]["by_minimum_ms"][cutoff]["with_motion"] > 0
                                              for row in holdout)
                                          >= limits["minimum_holdouts_with_same_clock_motion_after_gate_low"],
    }, "keep tested software flag and failed physical criterion distinct")
    check(report["accepted"], all(report["gates"].values()), "preserve negative hardware result")
    return len(runs), episodes


def audit_motion_load_overlap(data_archive=None, classification_archive=None):
    from io import TextIOWrapper
    from zipfile import ZipFile

    stem = "hardware-motion-load-overlap"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "motion/load preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "motion/load calibration freeze")

    motion, load = {1, 2, 3}, {2}
    overlaps = [motion & {j-d for j in load} for d in (-1, 0, 1)]
    check(all(overlaps), True, "all shared offsets place the event in the motion interval")
    check(set.intersection(*overlaps), set(), "no individual row certifies every offset")
    first, last = 1, 3
    record = ("same_setpoint", "same_effective_trajectory", "same_load")
    worlds = [(record, t, 2 < t) for t in (first, last)]
    check(worlds[0][0], worlds[1][0], "hidden commit can preserve all sampled fields")
    check((worlds[0][2], worlds[1][2]), (False, True), "hidden commit changes load precedence")

    primary, offset = str(plan["primary_threshold_n"]), str(plan["primary_offset_samples"])
    hits = [k for k, v in report["holdout"].items() if v["results"][primary]["outcomes"][offset]["actual_robust"]]
    check(hits, report["primary_robust_runs"], "count distinct runs satisfying the fixed primary test")
    check(report["gates"]["robust_missed_load"], len(hits) >= plan["gates"]["minimum_runs_with_robust_missed_load"],
          "preserve primary population failure")
    check(report["accepted"], all(report["gates"].values()), "preserved hardware acceptance logic")
    summaries = {**frozen["calibration"], **report["holdout"]}
    outcomes = 0
    for row in summaries.values():
        for obj in row["results"].values():
            old_min, old_max = {}, {}
            for r in plan["relative_offsets_samples"]:
                values = obj["outcomes"][str(r)]
                for method in ("actual", "command"):
                    lo, hi = values[f"{method}_robust"], values[f"{method}_possible"]
                    check(0 <= lo <= hi <= obj["quiet_windows"], True, "recorded overlap-count support")
                    check(lo <= old_min.get(method, lo) and hi >= old_max.get(method, hi),
                          True, "widening clock uncertainty contracts and expands the two event counts")
                    old_min[method], old_max[method] = lo, hi
                outcomes += 1

    if classification_archive is not None:
        check(sha256(Path(classification_archive).read_bytes()).hexdigest(), plan["classification_archive_sha256"],
              "pinned classification source")
        with ZipFile(classification_archive) as archive:
            for name, archived in frozen["classification_headers"].items():
                with archive.open(name) as stream:
                    fields = stream.readline().decode().strip().split(",")
                check(len(fields), archived["columns"], "actual published classification header")
                check(any("fts" in k for k in fields), False, "direct measurement absent in classification resource")

    def verify_run(key, samples):
        expected = summaries[key]
        check(len(samples), expected["samples"], "registered samples per run")
        span = plan["window_samples"]
        pad = max(plan["relative_offsets_samples"])
        sep = plan["force_separation_n"]
        movement = plan["minimum_speed_m_per_s"]
        for threshold in plan["thresholds_n"]:
            quiet = [range(t, t+span) for t in range(span, len(samples)-span-pad+1, span)
                     if max(samples[i][0] for i in range(t, t+span)) < threshold-sep]
            recorded = expected["results"][str(threshold)]
            check(len(quiet), recorded["quiet_windows"], "independently reconstructed eligibility")
            for r in plan["relative_offsets_samples"]:
                counts = {}
                for channel, method in ((2, "actual"), (3, "command")):
                    yes = []
                    for window in quiet:
                        by_shift = []
                        for delta in range(-r, r+1):
                            selected = [i for i in window if samples[i][channel] >= movement
                                        and samples[i+delta][1] >= threshold+sep]
                            longest = max((sum(1 for _ in group)
                                           for _, group in groupby(enumerate(selected), key=lambda pair: pair[1]-pair[0])),
                                          default=0)
                            by_shift.append(longest >= plan["minimum_consecutive_overlap"])
                        yes.append(by_shift)
                    counts[f"{method}_robust"] = sum(all(row) for row in yes)
                    counts[f"{method}_possible"] = sum(any(row) for row in yes)
                check(counts, recorded["outcomes"][str(r)], f"{key} independent trial/raw counts")

    if data_archive is not None:
        check(sha256(Path(data_archive).read_bytes()).hexdigest(), plan["force_archive_sha256"], "pinned force source")
        with ZipFile(data_archive) as archive, TextIOWrapper(archive.open(plan["force_member"]), encoding="utf-8") as stream:
            rows = reader(stream)
            column = {name: j for j, name in enumerate(next(rows))}
            pairs = [(column[f"{prefix}_1"], column[f"{prefix}_2"]) for prefix in (
                "F_ext_est_mobPlat_CS0_N_Nm", "F_ext_fts_proj_mobPlat_CS0_N_Nm", "xd_ms_rads", "x_des_m_rad")]
            samples = []
            for row in rows:
                t = round(1000*float(row[column["t_s"]]))
                if t == 0:
                    if samples:
                        verify_run(key, samples)
                    key = f'body_{row[column["collided_body"]]}_location_{row[column["location"]]}'
                    samples, old = [], None
                check(t, len(samples), "direct indexed trace time")
                a, b, c, desired = [tuple(float(row[i]) for i in pair) for pair in pairs]
                diff = [1000*(x-y) for x, y in zip(desired, old, strict=True)] if old is not None else (0, 0)
                samples.append(tuple(sqrt(sum(x*x for x in v)) for v in (a, b, c, diff)))
                old = desired
            verify_run(key, samples)
    return len(summaries), outcomes


def audit_wrench_retention(dataset=None):
    stem = "hardware-wrench-retention"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(sha256(protocol).hexdigest(), frozen["protocol_sha256"], "wrench preregistration")
    check(sha256(calibration).hexdigest(), report["calibration_sha256"], "wrench calibration freeze")
    fall, rise = frozen["candidate_slew_n_per_second"]
    low, high = frozen["band_n"]
    e = plan["hypothetical_force_error_n"]
    gap = plan["maximum_read_gap_ms"]*1000

    # Piecewise-linear rational alternatives to a constant trajectory.
    for up, down in product((1, 2, 3), repeat=2):
        t = Fraction(down, up+down)
        peak = t*up
        check(peak, (1-t)*down, "same endpoints with a positive interior excursion")
        check(max(min(up*x, down*(1-x)) for x in (0, t, 1)), peak,
              "asymmetric endpoint peak attained exactly")

    def raw_samples(profile, digest):
        filename = plan["files"][profile][0]
        raw = (Path(dataset) / filename).read_bytes()
        check(sha256(raw).hexdigest(), digest, f"{profile} exact source")
        rows = reader(raw.decode("utf-8-sig").splitlines())
        check(next(rows)[:4], ["t", "fx", "fy", "fz"], "published wrench fields")
        samples = [(int(t), sqrt(sum(float(z)**2 for z in (x, y, z)))) for t, x, y, z, *_ in rows]
        origin = samples[0][0]
        return [(t-origin, f) for t, f in samples]

    def direct_counts(samples, window):
        width = window*1000
        buckets = {}
        for t, f in samples:
            buckets.setdefault(t//width, []).append((t, f))
        counts = Counter()
        for k, points in buckets.items():
            ta, a = points[0]
            tb, b = points[-1]
            gaps = [t1-t0 for (t0, _), (t1, _) in zip(points[:-1], points[1:], strict=True)]
            if len(points) < plan["minimum_retained_samples"] or max([ta-k*width, (k+1)*width-tb, *gaps]) > gap:
                counts["ineligible"] += 1
                continue
            counts["eligible"] += 1
            first, last = low+e < a < high-e, low+e < b < high-e
            missed = any(y <= low-e or y >= high+e for _, y in points[1:-1])
            elapsed = (tb-ta)/1e6
            upper = min(elapsed, max(0, (b-a+fall*elapsed)/(rise+fall)))
            lower = min(elapsed, max(0, (a-b+rise*elapsed)/(rise+fall)))
            top = min(a+e+rise*upper, b+e+fall*(elapsed-upper))
            bottom = max(a-e-fall*lower, b-e-rise*(elapsed-lower))
            invalid = any(y-x > 2*e+rise*(t-s)/1e6+1e-12 or x-y > 2*e+fall*(t-s)/1e6+1e-12
                          for (s, x), (t, y) in combinations(points, 2))
            consistent_ends = -fall*elapsed-2*e <= b-a <= rise*elapsed+2*e
            cone = consistent_ends and bottom > low and top < high
            for label, value in (
                ("first_accept", first), ("ends_accept", first and last), ("cone_accept", cone),
                ("definite_interior_excursion", missed), ("slew_refuted", invalid),
                ("first_misses_excursion", first and missed), ("ends_miss_excursion", first and last and missed),
                ("cone_misses_excursion", cone and missed), ("cone_admits_refuted_slew", cone and invalid),
            ):
                counts[label] += int(value)
        return dict(counts)

    if dataset is not None:
        baseline = raw_samples("baseline", frozen["baseline_sha256"])
        center = median(y for _, y in baseline)
        check(isclose(center, frozen["center_n"], abs_tol=1e-12), True, "independent raw baseline median")
        check(len(baseline), frozen["samples"], "baseline size")
        deviations = sorted(abs(y-center) for _, y in baseline)
        position = (len(deviations)-1)*plan["baseline_band_quantile"]
        i, j = floor(position), ceil(position)
        quantile = (1-(position-i))*deviations[i]+(position-i)*deviations[j]
        width = max(quantile+plan["baseline_band_padding_n"], plan["minimum_half_band_n"])
        for observed, expected in ((low, center-width), (high, center+width)):
            check(isclose(observed, expected, abs_tol=1e-12), True, "independent baseline force band")
        slopes = [(y-x)*1e6/(t-s) for (s, x), (t, y) in zip(baseline[:-1], baseline[1:], strict=True)]
        factor = plan["slew_calibration_multiplier"]
        for observed, expected in ((fall, factor*max(0., -min(slopes))), (rise, factor*max(0., max(slopes)))):
            check(isclose(observed, expected, abs_tol=1e-9), True, "independent baseline slew candidate")
    windows = examples = 0
    for profile, data in report["records"].items():
        samples = raw_samples(profile, data["sha256"]) if dataset is not None else None
        by_tick = dict(samples) if samples is not None else None
        for duration, row in data["windows"].items():
            counts = row["counts"]
            if samples is not None:
                check(direct_counts(samples, int(duration)), counts, f"{profile}/{duration} raw pair audit")
            check(0 <= counts["ends_miss_excursion"] <= min(counts["ends_accept"], counts["definite_interior_excursion"]),
                  True, "endpoint false acceptance count")
            for record in row["endpoint_examples"]:
                (a, x), (t, y), (b, z) = (record[k] for k in ("first", "excursion", "last"))
                check(a < t < b, True, "missed excursion occurs between timestamps")
                check(all(low+e < target < high-e for target in (x, z)), True, "both accepted endpoints")
                check(y <= low-e or y >= high+e, True, "recorded load outside even with allowed error")
                if by_tick is not None:
                    for tick, value in ((a, x), (t, y), (b, z)):
                        check(isclose(by_tick[tick], value, abs_tol=1e-12), True, "example reproduced from raw measurement")
                examples += 1
            windows += 1
    check(report["accepted"], all(report["gates"].values()), "retain the failed hardware coverage gate")
    return windows, examples


def log3_increment(probability, reference):
    factor = probability / reference
    return {Fraction(1, 3): -1, Fraction(1): 0, Fraction(3): 1}[factor]


def forward_crossings(ticks, scores_by_outcome, world, policy, warm_steps, threshold, limit):
    # Completed states at clock n have weights in integer units of 4**-n.
    pending = [Counter() for _ in range(limit + 1)]
    pending[0][(0, 0, 0, None)] = 1
    absorbed = [0] * (limit + 1)
    for now, bucket in enumerate(pending):
        for (first, second, progress, locked), mass in bucket.items():
            leader = int(second > first)
            next_progress = progress
            if policy == "alternate":
                mode, next_progress = progress, 1 - progress
            elif policy == "likelihood":
                mode = leader
            elif progress < warm_steps:
                mode, next_progress = progress % 2, progress + 1
            elif policy == "learn_then_probe":
                locked = leader if locked is None else locked
                mode = locked
            else:
                mode = leader

            for outcome, probability in enumerate((1 - world[mode], world[mode])):
                duration = ticks[mode][outcome]
                arrival = now + duration
                if arrival > limit:
                    continue
                a, b = scores_by_outcome[mode, outcome]
                weight = mass * int(4 * probability) * 4 ** (duration - 1)
                if max(first + a, second + b) >= threshold:
                    absorbed[arrival] += weight
                else:
                    pending[arrival][first + a, second + b, next_progress, locked] += weight
        bucket.clear()

    cumulative = 0
    result = []
    for elapsed, hits in enumerate(absorbed):
        cumulative = 4 * cumulative + hits
        result.append(Fraction(cumulative, 4**elapsed))
    return result


def audit_exact_table():
    plan = json.loads((ROOT / "experiments/revisable-certification.json").read_bytes())
    inherited = json.loads((ROOT / "experiments" / plan["inherited_protocol"]).read_bytes())
    with gzip.open(ROOT / "results/revisable-certification.json.gz", "rt") as handle:
        recorded = json.load(handle)["case"]
    spec = plan["main"]
    worlds = [[Fraction(*p) for p in row] for row in spec["nulls"] + spec["restored"]]
    check(len(worlds), 3, "single failed and two restored types")
    check(all(p in (Fraction(1, 4), Fraction(3, 4)) for row in worlds for p in row),
          True, "quarter probabilities")
    score_changes = {}
    for mode in range(2):
        for positive in (0, 1):
            laws = [row[mode] if positive else 1 - row[mode] for row in worlds]
            score_changes[mode, positive] = tuple(log3_increment(p, laws[0]) for p in laws[1:])
    budget = Fraction(*inherited["per_round_false_budget"])
    target = Fraction(*plan["target_uniform_power"])
    threshold = next(s for s in range(1, 100) if 3**s * budget >= 2)
    check(threshold, recorded["threshold_log3"], "exact threshold")
    deadlines = {}
    for policy in POLICIES:
        false, *detect = [
            forward_crossings(spec["ticks"], score_changes, world, policy,
                              2 * spec["warmup_per_action"], threshold, plan["deadline_search_limit"])
            for world in worlds
        ]
        check(max(false) <= budget, True, f"{policy} common false budget")
        deadline = next((tick for tick, powers in enumerate(zip(*detect)) if min(powers) >= target), None)
        visible = plan["first_pass_deadlines"]
        select = [{str(n): str(row[n]) for n in visible} for row in (false, *detect)]
        check({"false": select[:1], "detect": select[1:], "first_deadline_at_target": deadline},
              recorded["policies"][policy], policy)
        deadlines[policy] = deadline
    return deadlines


def wilson(successes, trials, z):
    if not trials:
        return 0.0, 1.0
    center = (successes + z*z / 2) / (trials + z*z)
    radius = z * sqrt(successes * (trials - successes) / trials + z*z / 4) / (trials + z*z)
    return max(0.0, center - radius), min(1.0, center + radius)


def deadlines_from_counts(runs, z, target):
    n = runs["repetitions"]
    types = [rows for world, rows in runs["worlds"].items() if world != "failed"]
    curves = {
        policy: [min(wilson(count, n, z)[0] for count in counts)
                 for counts in zip(*(row[policy]["by_clock"] for row in types), strict=True)]
        for policy in types[0]
    }
    deadlines = {name: next((tick for tick, power in enumerate(curve) if power >= target), None)
                 for name, curve in curves.items()}
    return deadlines, curves["revise"]


def audit_simulator_table():
    raw_plan = (ROOT / "experiments/external-revisable-certification.json").read_bytes()
    plan = json.loads(raw_plan)
    raw_calibration = (ROOT / "results/external-revisable-certification-calibration.json").read_bytes()
    calibration = json.loads(raw_calibration)
    validation = json.loads((ROOT / "results/external-revisable-certification.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), calibration["protocol_sha256"], "calibration protocol hash")
    check(sha256(raw_calibration).hexdigest(), validation["calibration_sha256"], "frozen calibration hash")
    check(set(validation["plants"]), set(plan["probes"]), "registered simulators")
    power, z = plan["target_power"], plan["interval_z"]
    results = {}
    for name, plant in validation["plants"].items():
        frozen = calibration["plants"][name]
        fitted_deadlines, fitted_curve = deadlines_from_counts(frozen["runs"], z, power)
        fitted = fitted_deadlines["revise"]
        freeze_threshold = power + plan["freeze_power_margin"]
        deadline = next(tick for tick, lower in enumerate(fitted_curve) if lower >= freeze_threshold)
        check(fitted, frozen["calibration_deadline"], f"{name} fitted deadline")
        check(deadline, frozen["frozen_deadline"], f"{name} frozen deadline")
        deadlines, curve = deadlines_from_counts(plant["runs"], z, power)
        check(deadlines, plant["deadlines"], f"{name} validation deadlines")
        check(isclose(curve[deadline], plant["lower_power_at_frozen_deadline"], abs_tol=1e-12),
              True, f"{name} frozen power")

        recovered = locked = misclassified = 0
        margins = []
        recorded_prefix = {row["world"]: row for row in plant["wrong_prefix"]}
        for world, rows in plant["runs"]["worlds"].items():
            if world == "failed":
                continue
            revision, latch = (rows[policy]["wrong_prefix"] for policy in ("revise", "lock"))
            prefix_count = revision["prefix_count"]
            check(prefix_count, latch["prefix_count"], f"{name} {world} common prefix count")
            check(prefix_count, recorded_prefix[world]["counts"], f"{name} {world} recorded prefix count")
            revisable_hits, locked_hits = revision["crossed_by_horizon"], latch["crossed_by_horizon"]
            margin = wilson(revisable_hits, prefix_count, z)[0] - wilson(locked_hits, prefix_count, z)[1]
            check(isclose(margin, recorded_prefix[world]["difference_between_bounds"], abs_tol=1e-12),
                  True, f"{name} {world} recovery margin")
            margins.append((prefix_count, margin))
            misclassified += prefix_count
            recovered += revisable_hits
            locked += locked_hits

        # The probability inputs come from the recorded simulator outputs.
        envelopes = []
        for (failed, _), model, recorded_factor in zip(
            plant["bit_probabilities"], frozen["coefficients"],
            plant["maximum_expected_factors_under_actual_null"], strict=True
        ):
            low, high = (exp(score / plan["score_units"]) for score in model["scores"])
            worst_factor = max(low + p * (high - low) for p in failed)
            check(isclose(worst_factor, recorded_factor, rel_tol=0, abs_tol=1e-12), True,
                  f"{name} expected null factor")
            envelopes.append(max(failed) <= model["upper_null_probability"] and worst_factor <= 1)
        gates = {
            "held_out_null_envelope": all(envelopes),
            "meets_frozen_90_percent": curve[deadline] >= power,
            "forecast_accuracy": abs(deadlines["revise"] - fitted)
            <= max(3, ceil(plan["maximum_relative_forecast_error"] * fitted)),
            "gain_over_alternation": deadlines["alternate"] - deadlines["revise"] >= plan["minimum_clock_gain"],
            "recovers_from_misleading_prefix": all(n >= plan["minimum_wrong_prefix_size"]
                                                 and m >= plan["minimum_recovery_gain"] for n, m in margins),
        }
        check(plant["gates"], gates, f"{name} recorded gates")
        check(plant["accepted"] and all(gates.values()), True, f"{name} passes recorded gates")
        results[name] = (deadline, round(curve[deadline], 6), deadlines, misclassified, recovered, locked)
    return results


def audit_event_time_tables():
    results = {}
    editions = (
        ("external-event-time-certification", "external-event-time-calibration", "external-event-time-certification"),
        ("external-event-time-cartpole-followup", "external-event-time-cartpole-calibration",
         "external-event-time-cartpole-followup"),
    )
    for protocol_name, calibration_name, report_name in editions:
        raw_plan = (ROOT / f"experiments/{protocol_name}.json").read_bytes()
        raw_calibration = (ROOT / f"results/{calibration_name}.json").read_bytes()
        plan, calibration = json.loads(raw_plan), json.loads(raw_calibration)
        report = json.loads((ROOT / f"results/{report_name}.json").read_bytes())
        check(sha256(raw_plan).hexdigest(), calibration["protocol_sha256"], "event-time protocol hash")
        check(sha256(raw_calibration).hexdigest(), report["calibration_sha256"], "event-time frozen calibration hash")
        check(set(report["plants"]), set(plan["plants"]), "registered event-time simulators")
        power, z = plan["target_power"], plan["interval_z"]
        for plant, row in report["plants"].items():
            locked = calibration["plants"][plant]
            if "failure" in locked:
                check(row, locked, f"{plant} calibration failure retained")
                continue
            # Build the completion CDF from independent comparator-failure probabilities.
            for archive in (locked, row):
                for modes, sensors, probabilities in zip(
                    archive["reads"], locked["sensors"], archive["probabilities"], strict=True
                ):
                    comparator = NormalDist(mu=sensors["threshold"], sigma=sensors["sigma"])
                    for state, laws in zip(modes, probabilities, strict=True):
                        for reads, law in zip(state, laws, strict=True):
                            survival = 1.0
                            cdf = 0.0
                            for read, probability in zip(reads, law[:-1], strict=True):
                                survival *= 1 - comparator.cdf(read)
                                cdf += probability
                                check(abs(cdf - (1 - survival)) <= 1e-9, True, f"{plant} completion CDF")
                            check(abs(survival - law[-1]) <= 1e-9, True, f"{plant} timeout mass")

            fit, fit_curve = deadlines_from_counts(locked["runs"], z, power)
            frozen = next((t for t, lower in enumerate(fit_curve)
                           if lower >= power + plan["freeze_power_margin"]), None)
            check(frozen, locked["frozen_deadline"], f"{plant} frozen event-time deadline")
            check(fit["revise"], locked["forecast_deadline"], f"{plant} event-time forecast")
            clocks, curve = deadlines_from_counts(row["runs"], z, power)
            check(clocks, row["deadlines"], f"{plant} event-time deadlines")
            frozen_power = curve[frozen] if frozen is not None else None
            if frozen_power is None:
                check(row["power_at_frozen_deadline"], None, f"{plant} missing frozen power")
            else:
                check(isclose(frozen_power, row["power_at_frozen_deadline"], rel_tol=0, abs_tol=1e-12),
                      True, f"{plant} event-time frozen power")
            null_safe, variable = True, True
            for (failed, restored), factors, expected in zip(
                row["probabilities"], locked["models"], row["maximum_null_factors"], strict=True
            ):
                weights = [exp(s / plan["score_units"]) for s in factors["scores"]]
                worst = max(sum(p * w for p, w in zip(item, weights, strict=True)) for item in failed)
                check(abs(worst - expected) <= 1e-12, True, f"{plant} duration-based null factor")
                null_safe &= worst <= 1 and all(p <= q for item in failed for p, q in zip(item, factors["null_upper"]))
                variable &= all(sum(mean(b) >= plan["minimum_mixture_bin_mass"]
                                    for b in zip(*world, strict=True)) >= 2 for world in (failed, restored))
            margins = []
            for prefix in row["misleading_prefix"]:
                policies = row["runs"]["worlds"][prefix["world"]]
                revise, lock = (policies[p]["wrong_prefix"] for p in ("revise", "lock"))
                size = prefix["cases"]
                check((revise["prefix_count"], lock["prefix_count"]), (size, size), f"{plant} prefix size")
                revised_hits, locked_hits = revise["crossed_by_horizon"], lock["crossed_by_horizon"]
                check((revised_hits, locked_hits), (prefix["revised_hits"], prefix["locked_hits"]),
                      f"{plant} prefix outcomes")
                margin = wilson(revised_hits, size, z)[0] - wilson(locked_hits, size, z)[1]
                check(abs(margin - prefix["gain_between_bounds"]) <= 1e-12, True, f"{plant} prefix margin")
                margins.append((size, margin))
            gates = {
                "held_out_null_envelope": null_safe,
                "stochastic_completion": variable,
                "meets_frozen_power": frozen_power is not None and frozen_power >= power,
                "forecast_accuracy": clocks["revise"] is not None and fit["revise"] is not None
                and abs(clocks["revise"] - fit["revise"])
                <= max(3, ceil(plan["maximum_relative_forecast_error"] * fit["revise"])),
                "gain_over_alternation": clocks["alternate"] is not None and clocks["revise"] is not None
                and clocks["alternate"] - clocks["revise"] >= plan["minimum_clock_gain"],
                "recovers_from_misleading_prefix": all(n >= plan["minimum_wrong_prefix_size"]
                                                    and m >= plan["minimum_recovery_gain"] for n, m in margins),
            }
            check(gates, row["gates"], f"{plant} event-time gates")
            check(all(gates.values()), row["accepted"], f"{plant} accepted event-time results")
            results[plant] = (frozen, frozen_power, clocks)
    return results


def audit_physical_radial_tables():
    protocol = (ROOT / "experiments/external-radial-geometry.json").read_bytes()
    raw_calibration = (ROOT / "results/external-radial-geometry-calibration.json").read_bytes()
    plan, calibration = json.loads(protocol), json.loads(raw_calibration)
    validation = json.loads((ROOT / "results/external-radial-geometry.json").read_bytes())
    check(sha256(protocol).hexdigest(), calibration["protocol_sha256"], "physical geometry protocol hash")
    check(sha256(raw_calibration).hexdigest(), validation["calibration_sha256"], "physical geometry lock hash")

    def center(readings):
        return [mean(row["early"]) for row in readings]

    checked = 0
    for archive in (calibration, validation):
        for name, plant in archive["plants"].items():
            if "failure" in plant:
                continue
            stable = center(plant["anchor"])
            for check_row in plant["pairs"]:
                healthy = center(check_row["restored_witness"])
                for label in ("tangent", "transverse"):
                    failed = center(plant[f"{label}_failure"])
                    differences = [
                        p + check_row["fraction"] * (q - p) - r
                        for p, q, r in zip(healthy, failed, stable, strict=True)
                    ]
                    recorded = check_row[label]
                    distance = max(map(abs, differences))
                    check(abs(distance - recorded["distance_sup"]) <= 2e-12, True, f"{name} witness distance")
                    normalized = max((z / sqrt(p - p*p))**2 for z, p in zip(differences, stable, strict=True))
                    limit = floor(2 * plan["transcript_tv_budget"]**2 / normalized)
                    check(limit, recorded["pinsker_horizon"], f"{name} information horizon")
                    checked += 1
    return checked


def audit_curve_policy_tables():
    raw_plan = (ROOT / "experiments/external-curve-certification.json").read_bytes()
    raw_training = (ROOT / "results/external-curve-certification-calibration.json").read_bytes()
    plan, training = json.loads(raw_plan), json.loads(raw_training)
    validation = json.loads((ROOT / "results/external-curve-certification.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), training["protocol_sha256"], "curve policy registration hash")
    check(sha256(raw_training).hexdigest(), validation["calibration_sha256"], "curve policy calibration lock")
    pairs, intervals = 0, 0
    for archive in (training, validation):
        for name, plant in archive["plants"].items():
            if "failure" in plant:
                continue
            laws = plant["laws"]
            for failure in ("tangent", "transverse"):
                q0, q1 = laws[f"{failure}_failed"]
                rays = [(p0 - q0, p1 - q1) for p0, p1 in laws["family"]]
                slopes = [(x0*y1 - x1*y0) / (x0*y0)
                          for (x0, x1), (y0, y1) in combinations(rays, 2)]
                limit = plan["slope_order_tolerance"]
                ordered = min(slopes) > limit or max(slopes) < -limit
                check(ordered, plant["radial_order"][failure]["ordered"], f"{name} all ray pairs")
                pairs += len(slopes)
            for horizon in plant["empirical"].values():
                for condition in horizon.values():
                    for method in ("family", "anchor_only"):
                        result = condition[method]
                        check(result["false"] <= min(result["published"], condition["examined_while_failed"]),
                              True, f"{name} false publication counts")
                        for kind, count in (("publication", "published"), ("false", "false")):
                            expected = wilson(result[count], plan["repetitions"], plan["interval_z"])
                            check(all(abs(a - b) <= 1e-12 for a, b in zip(expected, result[f"{kind}_interval"])),
                                  True, f"{name} {method} {kind} bounds")
                            intervals += 1
    return {"distinct_ray_pairs": pairs, "probability_intervals": intervals}


def audit_augmentation_tables():
    raw_plan = (ROOT / "experiments/external-reference-augmentation.json").read_bytes()
    raw_fit = (ROOT / "results/external-reference-augmentation-calibration.json").read_bytes()
    plan, calibration = json.loads(raw_plan), json.loads(raw_fit)
    validation = json.loads((ROOT / "results/external-reference-augmentation.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), calibration["protocol_sha256"], "augmentation plan hash")
    check(sha256(raw_fit).hexdigest(), validation["calibration_sha256"], "augmentation calibration lock")
    comparisons = 0
    for archive in (calibration, validation):
        for name, plant in archive["plants"].items():
            if "failure" in plant:
                continue
            for case, laws in plant["laws"].items():
                low0, high1, low1 = laws["early_offsets"]
                check(all(h <= l for h, l in zip(high1, low1, strict=True)), True, f"{name} nested flag")
                if case.startswith("restored"):
                    check(all(abs(a - b) <= plan["restored_alignment_tolerance"]
                              for a, b in zip(low0, low1, strict=True)), True, f"{name} restored flag")
            for horizon in plant["empirical"].values():
                for group in horizon.values():
                    for count in ("published", "false"):
                        check(group["augmented"][count] <= min(group["curve_only"][count],
                                                               group["contrast_only"][count]),
                              True, f"{name} subset of both checks")
                    for policy in group.values():
                        for key, count in (("publication", "published"), ("false", "false")):
                            interval = wilson(policy[count], plan["repetitions"], plan["interval_z"])
                            check(all(abs(a - b) <= 1e-12 for a, b in zip(interval, policy[f"{key}_interval"])),
                                  True, f"{name} paired policy interval")
                            comparisons += 1
    return comparisons


def audit_learned_reference_tables():
    experiments = (
        ("external-learned-reference", "external-learned-reference-calibration", "external-learned-reference"),
        ("external-learned-reference-tank-followup", "external-learned-reference-tank-calibration",
         "external-learned-reference-tank-followup"),
    )
    comparisons = 0
    for design, locked, result in experiments:
        raw_plan = (ROOT / f"experiments/{design}.json").read_bytes()
        raw_calibration = (ROOT / f"results/{locked}.json").read_bytes()
        plan, calibration = json.loads(raw_plan), json.loads(raw_calibration)
        holdout = json.loads((ROOT / f"results/{result}.json").read_bytes())
        check(sha256(raw_plan).hexdigest(), calibration["protocol_sha256"], "learned reference protocol")
        check(sha256(raw_calibration).hexdigest(), holdout["calibration_sha256"], "learned reference lock")
        for archive in (calibration, holdout):
            for name, plant in archive["plants"].items():
                if "failure" in plant:
                    continue
                a, m, b = (plant["laws"][label]["mean"] for label in ("low", "middle", "high"))
                t = (m[0] - a[0]) / (b[0] - a[0])
                check(0 <= t <= 1 and abs(m[1] - a[1] - t * (b[1] - a[1]))
                      <= plan["maximum_restored_segment_distance"], True, f"{name} middle interpolation")
                for budget in plant["runs"].values():
                    for case, models in budget.items():
                        for strategy in models.values():
                            if case != "mixed":
                                check(strategy["false"], 0, f"{name} stable truth")
                            for event, key in (("publication", "published"), ("false", "false")):
                                expected = wilson(strategy[key], plan["repetitions"], plan["interval_z"])
                                check(all(abs(x - y) <= 1e-12 for x, y in zip(
                                    expected, strategy[f"{event}_interval"])), True, f"{name} learned policy interval")
                                comparisons += 1
                if "gates" in plant:
                    smallest = plant["runs"][str(plan["training_budgets"][0])]["mixed"]["segment"]
                    check(smallest["false_interval"][0] >= plan["minimum_low_budget_failure_risk"],
                          plant["gates"]["small_training_leaves_risk"], f"{name} low-budget prediction")
    return comparisons


def audit_paired_readout_tables():
    raw_plan = (ROOT / "experiments/external-paired-readouts.json").read_bytes()
    raw_frozen = (ROOT / "results/external-paired-readouts-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    holdout = json.loads((ROOT / "results/external-paired-readouts.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "paired readout protocol")
    check(sha256(raw_frozen).hexdigest(), holdout["calibration_sha256"], "paired readout lock")
    policies = frozen["policy_order"]
    intervals = prefixes = 0

    for archive in (frozen, holdout):
        for name, plant in archive["plants"].items():
            if "failure" in plant:
                check(plant, frozen["plants"][name], "propagated paired readout calibration failure")
                continue
            locked = frozen["plants"][name]
            check(plant["gains"]["matched"], locked["gains"]["matched"], "unchanged pure comparator gain")
            settings = plan["plants"][name]
            lo, hi = settings["restored_rate_interval"]
            tolerance = settings["drift_bound"]**2 / 4 + settings["covariance_bound"]
            for world, (restored, failed) in plant["joint"].items():
                law = [p + q for p, q in zip(restored, failed, strict=True)]
                check(abs(sum(law) - 1) < 1e-12 and min(restored + failed) >= 0, True, "pair and truth distribution")
                check(abs(sum(failed) - (plan["failure_probability"] if world.endswith("_fault") else 0)) < 1e-12,
                      True, "final truth weight")
                first, second = sum(law[2:]), law[1] + law[3]
                signed_covariance = law[0] * law[3] - law[1] * law[2]
                calculated = {"first": first, "second": second, "covariance": signed_covariance}
                for key, value in calculated.items():
                    check(abs(plant["moments"][world][key] - value) < 1e-12, True, f"{name} {world} {key}")
            archived_error = 0
            for horizon, worlds in plant["evaluation"].items():
                h = int(horizon)
                margin = plan["moment_margin_in_sqrt_h"] / sqrt(h)
                for world, row in worlds.items():
                    for time, counts, final, decisions in row["scalar_audit_prefix"]:
                        check(sum(counts), time, "paired short-record count")
                        check((h + 1) // 2 <= time <= h and counts[final % 4] >= 1, True, "terminal pair present")
                        check(plant["joint"][world][final // 4][final % 4] > 0, True, "terminal pair has support")
                        n00, n01, n10, n11 = counts
                        marginal = (n10 + n11) / time
                        # With pooled marginals, the covariance equals the
                        # cross-product ratio numerator minus their squared imbalance.
                        cross = abs(4 * (n00 * n11 - n01 * n10) - (n10 - n01)**2) / (4 * time**2)
                        marginal_ok = lo - margin <= marginal <= hi + margin
                        calculated = [marginal_ok, marginal_ok and cross <= margin, marginal_ok and cross <= margin + tolerance]
                        check(calculated, decisions, f"{name} {world} paired decision")
                        prefixes += 1
                    for policy in policies:
                        tallies = row[policy]
                        check(tallies["false"] <= min(tallies["published"], row["actual_final_failures"]),
                              True, "paired certification count bounds")
                        if not world.endswith("_fault"):
                            check(row["actual_final_failures"], 0, "pure restoration")
                        for event, count in (("publication", "published"), ("false", "false")):
                            expected = wilson(tallies[count], plan["repetitions"], plan["interval_z"])
                            check(all(abs(x - y) < 1e-12 for x, y in zip(expected, tallies[f"{event}_interval"])),
                                  True, "paired certification interval")
                            error = abs(tallies[count] - locked["evaluation"][horizon][world][policy][count])
                            archived_error = max(archived_error, error / plan["repetitions"])
                            intervals += 1
            if "gates" in plant:
                check(abs(archived_error - plant["largest_absolute_forecast_error"]) < 1e-12, True, "paired forecast error")
                check(archived_error <= plan["maximum_forecast_error"], plant["gates"]["forecast_accuracy"], "paired forecast gate")
                check(all(plant["gates"].values()), plant["accepted"], "paired gate aggregation")
    return intervals, prefixes


def audit_paired_deadline_tables():
    raw_plan = (ROOT / "experiments/external-paired-readout-deadline.json").read_bytes()
    raw_frozen = (ROOT / "results/external-paired-readout-deadline-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    prior = json.loads((ROOT / plan["prior_protocol"]["file"]).read_bytes())
    holdout = json.loads((ROOT / "results/external-paired-readout-deadline.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "deadline protocol")
    check(sha256(raw_frozen).hexdigest(), holdout["calibration_sha256"], "deadline forecast freeze")
    beta = plan["mean_error_budget"] + plan["cross_moment_error_budget"]
    count = 0

    for archive in (frozen, holdout):
        for name, plant in archive["plants"].items():
            if "failure" in plant:
                continue
            witness = plant["information_control"]
            restored, operating = witness["null_pairs"], witness["protected_pairs"]
            rate = plant["rates"]["failed"]
            failure = prior["failure_probability"]
            failed = [failure * mass for mass in ((1 - rate)**2, rate * (1 - rate), rate * (1 - rate), rate**2)]
            divergence = sum(p * log(p / q) for p, q in zip(restored, operating, strict=True))
            check(abs(divergence - witness["kl_per_block"]) < 1e-12, True, "paired information divergence")
            for label, row in witness["horizons"].items():
                h = int(label)
                budget = ((h + (h + 1) // 2) / 2 - 1) * divergence
                expected = 0.0
                for mass, fault, recorded in zip(restored, failed, row["conditional_acceptance_lower"], strict=True):
                    guaranteed = max(0, 1 - beta / mass)
                    low, high = 0.0, guaranteed
                    for _ in range(100):
                        if high == low:
                            break
                        guess = (low + high) / 2
                        binary = guaranteed * log(guaranteed / guess) + (1 - guaranteed) * log(
                            (1 - guaranteed) / (1 - guess))
                        if binary > budget:
                            low = guess
                        else:
                            high = guess
                    check(abs(high - recorded) < 3e-10, True, f"{name} conditional information bound")
                    expected += fault * high
                    count += 1
                check(abs(expected - row["false_at_issuance_lower"]) < 3e-10, True, "paired information risk floor")
    return count


def decimal_binomial(count, p):
    mass = (1 - p)**count
    weights = [mass]
    odds = p / (1 - p)
    for k in range(count):
        mass = mass * odds * (count - k) / (k + 1)
        weights.append(mass)
    return weights


def decimal_paired_tails(horizon, restored, operating, fault, thresholds):
    def collapse(law):
        return law[0], law[1] + law[2], law[3]

    restored, operating, fault = map(collapse, (restored, operating, fault))
    scores = [(r / q).ln() for r, q in zip(restored, operating, strict=True)]
    terminal = [(r / d).ln() for r, d in zip(restored, fault, strict=True)]
    start = (horizon + 1) // 2 - 1
    totals = [[Decimal(0), Decimal(0)] for _ in thresholds]
    step = scores[2] - scores[1]
    for measure, (prefix, end) in enumerate(((restored, restored), (operating, fault))):
        conditional = prefix[2] / (1 - prefix[0])
        tails = []
        for n in range(horizon):
            weights = decimal_binomial(n, conditional)
            if step > 0:
                weights.reverse()
            cumulative = [Decimal(0)]
            for weight in weights:
                cumulative.append(cumulative[-1] + weight)
            tails.append(cumulative)
        for n in range(start, horizon):
            for zero, weight in enumerate(decimal_binomial(n, prefix[0])):
                rest = n - zero
                offset = zero * scores[0] + rest * scores[1]
                for i, threshold in enumerate(thresholds):
                    for j, tip in enumerate(terminal):
                        cutoff = (threshold - tip - offset) / step
                        if step > 0:
                            count = rest + 1 - int(cutoff.to_integral_value(rounding=ROUND_CEILING))
                        else:
                            count = 1 + int(cutoff.to_integral_value(rounding=ROUND_FLOOR))
                        totals[i][measure] += weight * end[j] * tails[rest][min(rest + 1, max(0, count))]
    return [[p / (horizon - start), q / (horizon - start)] for p, q in totals]


def audit_paired_frontier():
    raw_plan = (ROOT / "experiments/paired-readout-information-frontier.json").read_bytes()
    raw_frozen = (ROOT / "results/paired-readout-information-frontier-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    results = json.loads((ROOT / "results/paired-readout-information-frontier.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "frontier protocol")
    check(sha256(raw_frozen).hexdigest(), results["calibration_sha256"], "frontier predictions")
    h = plan["primary_horizon"]
    plant = results["plants"]["cartpole"]
    result = plant["frontiers"][str(h)]["all"]
    with localcontext() as context:
        context.prec = 48
        restored, operating, fault = [[Decimal(str(p)) for p in plant[k]]
                                      for k in ("restored", "operating", "terminal_failure")]
        restored = [p / sum(restored) for p in restored]
        operating = [p / sum(operating) for p in operating]
        lo, hi = map(lambda x: Decimal(str(x)), result["thresholds"])
        separation = Decimal("1e-8")
        lo, hi = lo - separation, hi + separation
        (power_lo, false_lo), (power_hi, false_hi) = decimal_paired_tails(h, restored, operating, fault, (lo, hi))
        target = Decimal(plan["power_requirement"][0]) / plan["power_requirement"][1]
        check(power_hi <= target <= power_lo, True, "independent decimal frontier threshold bracket")
        lower = max(false_lo + (-lo).exp() * (target - power_lo), false_hi + (-hi).exp() * (target - power_hi))
        upper = false_hi + (target - power_hi) * (false_lo - false_hi) / (power_lo - power_hi)
        report_lo, report_hi = Decimal(str(result["lower"])), Decimal(str(result["upper"]))
        check(lower <= report_hi and report_lo <= upper and upper - lower < Decimal("1e-8"),
              True, "independent decimal information-risk bracket")
        return float(lower), float(upper)


def audit_paired_terminal_evidence():
    raw_plan = (ROOT / "experiments/external-paired-terminal-evidence.json").read_bytes()
    raw_frozen = (ROOT / "results/external-paired-terminal-evidence-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    holdout = json.loads((ROOT / "results/external-paired-terminal-evidence.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "terminal-evidence protocol")
    check(sha256(raw_frozen).hexdigest(), holdout["calibration_sha256"], "terminal-evidence prediction freeze")
    n = plan["repetitions"]
    deadline = json.loads((ROOT / plan["deadline_protocol"]["file"]).read_bytes())
    prior = json.loads((ROOT / deadline["prior_protocol"]["file"]).read_bytes())
    search = frozen["cartpole_calibration_search"]
    selected = min(search, key=lambda key: (search[key], float(key)))
    check(float(selected), holdout["terminal_lambda_times_sqrt_n"], "frozen terminal weight")
    intervals = contrasts = 0
    for report in (frozen, holdout):
        for name, plant in report["plants"].items():
            if "failure" in plant:
                continue
            check(plant["gains"]["matched"], frozen["plants"][name]["gains"]["matched"], "frozen comparator gain")
            for cases in plant["metrics"].values():
                for case, row in cases.items():
                    for method in ("old", "static", "weighted"):
                        if not case.endswith("_fault"):
                            check(row[method]["false"], 0, "terminal evidence pure case")
                        for key, counts in (("publication_interval", "published"), ("false_interval", "false")):
                            expected = wilson(row[method][counts], n, prior["interval_z"])
                            check(all(abs(x - y) < 1e-12 for x, y in zip(expected, row[method][key])),
                                  True, "terminal evidence interval")
                            intervals += 1
                    paired = row["paired_false"]
                    a, b = paired["only_static"], paired["only_weighted"]
                    check(a - b, row["static"]["false"] - row["weighted"]["false"], "paired terminal evidence counts")
                    p = sum(comb(a + b, k) for k in range(a, a + b + 1)) / 2**(a + b)
                    check(abs(paired["weighted_improvement_p"] - p) < 1e-12, True, "exact paired tail probability")
                    contrasts += 1
    return intervals, contrasts


def audit_composite_power_certificates():
    raw_plan = (ROOT / "experiments/paired-readout-composite-power.json").read_bytes()
    raw_frozen = (ROOT / "results/paired-readout-composite-power-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    holdout = json.loads((ROOT / "results/paired-readout-composite-power.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "composite power protocol")
    check(sha256(raw_frozen).hexdigest(), holdout["calibration_sha256"], "composite power prediction freeze")
    contract = json.loads((ROOT / plan["sources"]["model_contract"]["file"]).read_bytes())
    expected_radius = 2 * contract["failure_probability"] * sqrt(
        log(12 / plan["familywise_error"]) / (2 * plan["evaluation_repetitions"]))
    checked = 0
    for archive in (frozen, holdout):
        for name, plant in archive["plants"].items():
            check(plant["multipliers"], frozen["plants"][name]["multipliers"], "unchanged composite multipliers")
            settings = contract["plants"][name]
            low, high = settings["restored_rate_interval"]
            for row in plant["comparators"].values():
                a, b = row["band"]
                check(low - 1e-12 <= a < b <= high + 1e-12 and b - a <= settings["drift_bound"] + 1e-12,
                      True, "admissible phase rate band")
                for mean, (zero, discordant, both) in zip(row["means"], row["laws"], strict=True):
                    check(a <= mean <= b and min(zero, discordant, both) > 0, True, "admissible comparator")
                    expected = mean * (a + b) - a * b + settings["covariance_bound"]
                    check(abs(both - expected) < 1e-12 and abs(both + discordant / 2 - mean) < 1e-12,
                          True, "reconstructed comparator pair probabilities")
                    checked += 1
            for label, data in plant["certificate_values"].items():
                check(min(plant["multipliers"][label]["weights"]) >= 0, True, "nonnegative certificate multipliers")
                check(abs(data["lower"] - (data["estimate"] - expected_radius)) < 1e-12 and
                      abs(data["upper"] - (data["estimate"] + expected_radius)) < 1e-12,
                      True, "composite simultaneous confidence bounds")
                if "outcomes" in plant and label != "matched":
                    key = "iid_bound_exceeds_matched_optimum" if label == "iid" else "full_bound_exceeds_matched_optimum"
                    check(data["lower"] > plant["matched_oracle"]["upper"], plant["outcomes"][key],
                          "matched-comparator comparison")
    return checked


def audit_deterministic_composite():
    raw_plan = (ROOT / "experiments/paired-readout-deterministic-composite.json").read_bytes()
    raw_frozen = (ROOT / "results/paired-readout-deterministic-composite-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    held = json.loads((ROOT / "results/paired-readout-deterministic-composite.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "deterministic composite protocol")
    check(sha256(raw_frozen).hexdigest(), held["calibration_sha256"], "deterministic composite predictions")
    row = held["cartpole"]
    joint = row["joint"]
    weights = joint["multipliers"]
    check(weights, frozen["cartpole"]["joint"]["multipliers"], "unchanged finite-class multipliers")
    q, d = row["operating_probability"], row["terminal_failure_subprobability"]
    normal = row["normal_probabilities"]
    laws, ends = [*normal, q], [*normal, d]
    active = [i for i, weight in enumerate(weights) if weight > 0]
    score = {i: [log(p / r) for p, r in zip(normal[i], q, strict=True)] for i in active}
    step = [score[i][2] - score[i][1] for i in active]
    check(all(x < 0 for x in step), True, "monotone mixed likelihood in count 11")
    final = [[log(weights[i] * normal[i][symbol] / d[symbol]) for i in active] for symbol in range(3)]
    horizon = plan["horizon"]
    first_time = (horizon + 1) // 2
    tails = []
    for law in laws:
        all_lengths = []
        for length in range(horizon):
            masses = decimal_binomial(length, law[2] / (1 - law[0]))
            cumulative = [0.0]
            for value in reversed(masses):
                cumulative.append(cumulative[-1] + value)
            all_lengths.append(list(reversed(cumulative)))
        tails.append(all_lengths)
    rejected = [0.0] * len(laws)
    for n in range(first_time - 1, horizon):
        prefix_weights = [decimal_binomial(n, law[0]) for law in laws]
        for zeros in range(n + 1):
            remaining = n - zeros
            offset = [zeros * score[i][0] + remaining * score[i][1] for i in active]
            for symbol, likelihood in enumerate(final):
                base = [a + b for a, b in zip(offset, likelihood, strict=True)]
                left, right = 0, remaining + 1
                while left < right:
                    middle = (left + right) // 2
                    if sum(exp(a + b * middle) for a, b in zip(base, step, strict=True)) < 1:
                        right = middle
                    else:
                        left = middle + 1
                for i, end in enumerate(ends):
                    rejected[i] += prefix_weights[i][zeros] * end[symbol] * tails[i][remaining][left]
    rejected = [value / (horizon - first_time + 1) for value in rejected]
    beta = 1 - plan["power_requirement"]
    dual = sum(d) - rejected[-1] + sum(w * (p - beta) for w, p in zip(weights, rejected[:-1], strict=True))
    check(abs(dual - plan["numerical_guard"] - joint["lower"]) < 3e-9, True,
          "untrimmed independent binomial dual")
    check(abs(max(rejected[:-1]) - joint["unthinned_maximum_rejection"]) < 3e-9, True,
          "untrimmed independent normal rejection")
    strongest_upper = max(item["upper"] for item in row["individuals"])
    check(joint["lower"] > strongest_upper, row["gap"]["positive"], "positive extra finite-class cost")
    return dual


def audit_adaptive_restoration():
    raw_plan = (ROOT / "experiments/paired-readout-adaptive-restoration.json").read_bytes()
    raw_frozen = (ROOT / "results/paired-readout-adaptive-restoration-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    held = json.loads((ROOT / "results/paired-readout-adaptive-restoration.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "adaptive restoration protocol")
    check(sha256(raw_frozen).hexdigest(), held["calibration_sha256"], "adaptive selector freeze")
    tolerance = plan["numerical_tolerance"]
    exact = Fraction(frozen["short_control"]["exact_worst_miss"])
    check(abs(float(exact) - frozen["short_control"]["forward_miss"]) < tolerance, True, "short adaptive transport")
    for archive in (frozen, held):
        for row in archive["policies"].values():
            counts = row["high_endpoint_choice_count_by_depth"]
            check(len(counts), plan["horizon"], "adaptive selector covers every depth")
            check(all(0 <= k <= (n + 1) * (n + 2) // 2 for n, k in enumerate(counts)),
                  True, "adaptive selectors use count states")
            check(row["forward_backward_difference"] <= tolerance, True, "adaptive forward and backward match")
            powers = row["power"]
            optimum = powers["adaptive_optimum"]
            check(all(0 <= value <= 1 and optimum <= value + tolerance for value in powers.values()),
                  True, "adaptive class contains each evaluated selector")
    finite = held["policies"]["finite_grid"]["power"]["frozen_calibration_selector"]
    weighted = held["policies"]["terminal_weighted"]["power"]["adaptive_optimum"]
    check(finite <= plan["maximum_finite_rule_adaptive_power"],
          held["gates"]["finite_policy_fails_under_frozen_adaptation"], "adaptive counterexample gate")
    check(weighted >= plan["guaranteed_power"] - tolerance, held["gates"]["composite_policy_retains_guarantee"],
          "uniform power check")
    return finite, weighted


def audit_adaptive_risk_increment():
    raw_plan = (ROOT / "experiments/paired-readout-adaptive-certificate.json").read_bytes()
    raw_frozen = (ROOT / "results/paired-readout-adaptive-certificate-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    report = json.loads((ROOT / "results/paired-readout-adaptive-certificate.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "adaptive risk protocol")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "adaptive risk prediction freeze")
    candidate = max(frozen["training_candidates"], key=lambda x: x["one_sided_lower"])
    choice = {key: candidate[key] for key in ("fraction", "weight")}
    check(choice, report["frozen_candidate"], "selected adaptive certificate")
    check(frozen["frozen_candidate"], choice, "adaptive candidate remains frozen")
    adaptive = json.loads((ROOT / plan["inputs"]["adaptive_protocol"]["file"]).read_bytes())
    validation = json.loads((ROOT / adaptive["inputs"]["finite_validation"]["file"]).read_bytes())["cartpole"]
    held = report["held_out"]
    check(held["finite_grid_feasible_upper"], validation["joint"]["upper"], "finite benchmark")
    check(held["previous_lower"], validation["joint"]["lower"], "baseline lower")
    weight = choice["weight"]
    for row in (frozen["forecast"], held):
        inc = row["increment"]
        check(inc["paths"], plan["evaluation_paths"], "adaptive integration sample count")
        expected = weight * sqrt(-log(1 - plan["coverage"]) / (2 * inc["paths"]))
        check(abs(inc["hoeffding_margin"] - expected) < 1e-12, True, "one-sided adaptive confidence radius")
        check(abs(inc["one_sided_lower"] - inc["estimate"] + expected) < 1e-12,
              True, "confidence bound on the adaptive increment")
        check(abs(row["previous_lower"] + max(0, inc["one_sided_lower"]) - row["new_adaptive_lower"]) < 1e-12,
              True, "adaptive compound lower bound")
        check(row["new_adaptive_lower"] > row["finite_grid_feasible_upper"], row["exceeds_finite_grid_optimum"],
              "adaptive lower bound versus the finite feasible policy")
    return held["new_adaptive_lower"] - held["finite_grid_feasible_upper"]


def audit_optional_timing():
    raw_plan = (ROOT / "experiments/paired-readout-optional-timing.json").read_bytes()
    raw_frozen = (ROOT / "results/paired-readout-optional-timing-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    held = json.loads((ROOT / "results/paired-readout-optional-timing.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "optional timing protocol")
    check(sha256(raw_frozen).hexdigest(), held["calibration_sha256"], "optional timing predictions")
    data = json.loads((ROOT / plan["inputs"]["validation"]["file"]).read_bytes())
    contract = json.loads((ROOT / plan["inputs"]["contract"]["file"]).read_bytes())
    check(Fraction(frozen["short_control"]["equal_law_exact_cost"]), Fraction(7, 256), "exact stopping portion")
    checked = 0
    for plant, waits in held["plants"].items():
        a = contract["plants"][plant]["restored_rate_interval"][0]
        d = contract["plants"][plant]["failed_rate_interval"][1]
        eta = contract["plants"][plant]["covariance_bound"]
        q11 = data["plants"][plant]["operating"][-1]
        f11 = data["plants"][plant]["terminal_failure"][-1]
        for horizon, case in waits.items():
            policy = case["uniform_normal_rule"]
            known = case["known_law"]
            rule = known["selected_rule"]
            locked = frozen["plants"][plant][horizon]["known_law"]["selected_rule"]
            check((rule["symbol"], rule["waiting_blocks"]), (locked["symbol"], locked["waiting_blocks"]),
                  "unchanged optional timing parameters")
            check(known["lower"] <= known["upper"], True, "optional bounds remain ordered")
            m = policy["blocks"]
            gamma, omega = max(a*a - eta, 2*a - 1, 0), min(d*d + eta, d)
            witness = policy["all_failed_witness"]
            check(abs(sum(witness) - 1) < 1e-12 and min(witness) >= 0, True, "failed witness has valid mass")
            check(abs(witness[2] + witness[3] - d) < 1e-12 and abs(witness[3] - d*d) <= eta + 1e-12,
                  True, "failed witness obeys marginal and covariance limits")
            expected = {
                "guaranteed_power": 1 - (1 - gamma)**m,
                "fixed_schedule_false_risk": f11 / q11 * (1 - (1 - q11)**m),
                "worst_contract_false_risk": 1 - (1 - omega)**m,
            }
            for key, value in expected.items():
                check(isclose(policy[key], value, rel_tol=1e-10), True, "independent waiting probability")
                checked += 1
    return checked


def audit_action_gap():
    raw_plan = (ROOT / "experiments/external-paired-action-gap.json").read_bytes()
    raw_frozen = (ROOT / "results/external-paired-action-gap-calibration.json").read_bytes()
    plan, frozen = json.loads(raw_plan), json.loads(raw_frozen)
    held = json.loads((ROOT / "results/external-paired-action-gap.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), frozen["protocol_sha256"], "action-gap protocol")
    check(sha256(raw_frozen).hexdigest(), held["calibration_sha256"], "action-gap prediction freeze")
    checked = 0
    for archive in (frozen, held):
        for name, row in archive["plants"].items():
            if "failure" in row:
                continue
            m = row["candidate_count"]
            for gain, by_horizon in row["outcomes"].items():
                law = row["healthy_read_and_action_diagnostic"][gain]
                p = mean(law["by_offset"])**2
                check(abs(law["mean"] - mean(law["by_offset"])) < 1e-12, True, "action-gap offset mean")
                healthy_power = 1 - (1 - p)**m
                for h, budgets in by_horizon.items():
                    horizon = int(h)
                    slots = horizon - (horizon + 1) // 2 + 1
                    total = comb(slots, m)
                    for j, caps in budgets.items():
                        budget = int(j)
                        # Condition on the total number of good receipts, rather than the rank of issuance.
                        expected = 1 - comb(slots - budget, m) / total
                        private = expected
                        for k in range(budget):
                            probability = comb(slots, k) * p**k * (1 - p)**(slots - k)
                            private += probability * (1 - comb(slots - k, m) / total - expected)
                        check(abs(caps["1.0"]["reactive_private"] - private) < 2e-12,
                              True, "independent private worst case")
                        for cap, result in caps.items():
                            check(abs(result["normal_power"] - healthy_power) < 2e-12 and
                                  abs(result["revealed_intent"] - float(cap) * healthy_power) < 2e-12,
                                  True, "independent disclosed failure time")
                            check(result["reactive_private"] <= min(float(cap), private) + 2e-12,
                                  True, "capped private risk envelope")
                            checked += 1
    return checked


def audit_hardware_action_clock():
    raw_plan = (ROOT / "experiments/hardware-action-clock-qualification.json").read_bytes()
    plan = json.loads(raw_plan)
    data = json.loads((ROOT / "results/hardware-action-clock-qualification.json").read_bytes())
    check(sha256(raw_plan).hexdigest(), data["protocol_sha256"], "hardware action-clock protocol")
    two = data["two_tank"]
    metrics = two["total"]
    for metric, total in metrics.items():
        check(sum(row[metric] for row in two["trials"].values()), total, "independent two-tank sum")
    check(metrics["nominal_one_second_intervals"], metrics["rows"] - len(two["trials"]), "contiguous nominal clock")
    three = data["three_tank"]
    for row in three["trials"].values():
        collocated = row["common_system_loop_seconds"]
        for margin in plan["logged_order_margins_ms"]:
            clock = row["registered_margins_ms"][str(margin)]
            cells = clock["order_pairs_loop_then_measurement"]
            check(sum(cells.values()), collocated, "hardware clock row count")
            unchanged = sum(count for key, count in cells.items() if len(set(key.split("/"))) == 1)
            check(collocated - unchanged, clock["changed"], "hardware order change")
    shared = plan["shared_switch_control"]
    lower, upper = shared["last_good"], shared["first_failed"]
    windows = shared["exact_action_windows"]
    values = [sum(read < Fraction(t, 8) <= commit for read, commit in windows)
              for t in range(lower * 8 + 1, upper * 8 + 1)]
    check([min(values), max(values)], data["exact_controls"]["shared_event_hit_count_bounds"], "shared hardware switch")
    return metrics["command_changes_under_same_wall_clock"], sum(
        row["registered_margins_ms"]["25"]["changed"] for row in three["trials"].values())


def audit_silent_action_minimax():
    raw_plan = (ROOT / "experiments/silent-action-gap-minimax.json").read_bytes()
    plan = json.loads(raw_plan)
    with gzip.open(ROOT / "results/silent-action-gap-minimax.json.gz", "rt") as stream:
        data = json.load(stream)
    check(sha256(raw_plan).hexdigest(), data["protocol_sha256"], "silent action protocol")
    short = data["short_exact"]
    mix = short["fault_mixture"]
    context = plan["short_exact"]
    check(sum(Fraction(row["weight"]) for row in mix), Fraction(1), "independent short fault-mixture mass")
    targets = [sum(Fraction(row["weight"]) * Fraction(row["risks"][t]) for row in mix)
               for t in range(context["horizon"])]
    check(min(targets), Fraction(short["value"]), "independent rational short lower bound")
    for row in data["grid"]:
        m = row["budget"]
        rho, ell = row["cap"], row["exposure"]
        weights = row["action_weights"]
        check(abs(sum(weights) - 1) < plan["tolerance"] and min(weights) >= 0, True, "valid private schedule")
        future = [0.0] * (m + 1)
        for w in reversed(weights):
            updated = [0.0] * (m + 1)
            for spent in range(m):
                leak_cost = ell * w * rho
                hold = future[spent]
                use = (1 - rho) * hold + rho * ((1 - ell) * w + future[spent + 1])
                updated[spent] = leak_cost + max(hold, use)
            future = updated
        check(abs(future[0] - row["upper"]) < plan["tolerance"], True, "scalar private schedule response")
        check(abs(row["lower"] - row["upper"]) < plan["tolerance"], True, "matching finite value")
        if m == 1:
            cap, leak = Fraction(str(rho)), Fraction(str(ell))
            h = row["horizon"]
            if leak == 1:
                expected = cap
            elif leak == 0:
                expected = cap / (1 + (h - 1) * cap)
            else:
                growth = 1 + leak * cap / (1 - leak)
                expected = leak * cap / (1 - (1 - leak) / growth**(h - 1))
            check(abs(float(expected) - row["lower"]) < plan["tolerance"], True, "exact finite closed form")
    return len(data["grid"]), short["value"]


def audit_noisy_action_intent():
    raw_plan = (ROOT / "experiments/noisy-action-intent-minimax.json").read_bytes()
    plan = json.loads(raw_plan)
    with gzip.open(ROOT / "results/noisy-action-intent-minimax.json.gz", "rt") as stream:
        data = json.load(stream)
    check(sha256(raw_plan).hexdigest(), data["protocol_sha256"], "noisy action protocol")
    short, settings = data["exact_short"], plan["short"]
    horizon = settings["horizon"]
    cap = Fraction(*settings["cap"])
    masks = tuple(product((0, 1), repeat=len(settings["intent"])))
    probabilities = {}
    for mask in masks:
        probabilities[mask] = tuple(
            cap * sum(Fraction(*entry) for flag, entry in zip(mask, settings[name], strict=True) if flag)
            for name in ("no_intent", "intent")
        )
    responses = set()
    for schedule in product(masks, repeat=horizon):
        available = Fraction(1)
        risk = []
        for mask in schedule:
            spend, actual = probabilities[mask]
            risk.append(available * actual)
            available *= 1 - spend
        responses.add(tuple(risk))
    check(len(masks)**horizon, short["extreme_responses"], "number of extremal mark schedules")
    weights = tuple(map(Fraction, short["weights"]))
    check(sum(weights) == 1 and min(weights) >= 0, True, "rational private schedule")
    upper = max(sum(w * risk for w, risk in zip(weights, row, strict=True)) for row in responses)
    mix = [(Fraction(row["weight"]), tuple(map(Fraction, row["risks"])))
           for row in short["attaining_fault_mixture"]]
    check(all(w >= 0 and row in responses for w, row in mix), True, "realizable rational fault mixture")
    check(sum(w for w, _ in mix), Fraction(1), "fault mixture probability")
    lower = min(sum(w * row[t] for w, row in mix) for t in range(horizon))
    check((lower, upper), (Fraction(short["value"]),) * 2, "rational interval for the game")

    tolerance = plan["tolerance"]
    for name, channel in plan["channels"].items():
        p0 = [Fraction(str(q)) for q in channel["no_intent"]]
        p1 = [Fraction(str(q)) for q in channel["intent"]]
        observed = data["channels"][name]
        singular_mass = sum(b for a, b in zip(p0, p1, strict=True) if a == 0)
        expected_floor = Fraction(str(plan["power"])) * Fraction(str(plan["rho"])) * singular_mass
        check(Fraction(str(observed["long_limit"])), expected_floor, "singular risk floor")
        variation = sum(abs(a - b) for a, b in zip(p0, p1, strict=True)) / 2
        check(Fraction(str(observed["total_variation"])), variation, "registered channel total variation")
        for row in observed["finite"].values():
            bounds = row["roc_bounds"]
            check(bounds["lower"] - tolerance <= row["risk"] <= row["uniform"] + tolerance
                  and row["uniform"] <= bounds["upper"] + tolerance,
                  True, "finite value and uniform schedule lie in the ROC bracket")
    return len(data["channels"]), short["value"]


def audit_intent_leakage_identification():
    raw_plan = (ROOT / "experiments/intent-leakage-identification.json").read_bytes()
    plan = json.loads(raw_plan, parse_float=Decimal)
    with gzip.open(ROOT / "results/intent-leakage-identification.json.gz", "rt") as stream:
        data = json.load(stream, parse_float=Decimal)
    check(sha256(raw_plan).hexdigest(), data["protocol_sha256"], "risk calibration protocol")
    limits = [(h, j) for h, j in product(plan["horizons"], plan["budgets"])]
    check([(row["horizon"], row["budget"]) for row in data["cases"]], limits, "registered calibration grid")
    beta = plan["error"]
    tolerance = Decimal("1e-12")

    def binomial_below_at(n, t, a):
        masses = [comb(n, i) * a**i * (1 - a)**(n - i) for i in range(t + 1)]
        return sum(masses[:-1]), masses[-1]

    with localcontext() as context:
        context.prec = 45
        for row in data["cases"]:
            u = Decimal(row["budget"]) / (plan["rho"] * row["horizon"])
            left = plan["high_risk_rate_multiplier"] * u
            right = plan["low_risk_rate_multiplier"] * u
            n_struct = row["minimum_structural_samples"]
            check((1 - right)**n_struct <= beta / (1 - beta) < (1 - right)**(n_struct - 1),
                  True, "two-point structural sample threshold")
            n_comp = row["minimum_composite_samples"]
            for n, key, should_pass in ((n_comp, "optimal_at_minimum", True),
                                        (n_comp - 1, "optimal_at_predecessor", False)):
                rule = row[key]
                t, tie = rule["threshold"], rule["tie_low_risk"]
                below, at = binomial_below_at(n, t, left)
                check(1 - below - at <= beta <= 1 - below and 0 <= tie <= 1,
                      True, "count threshold brackets target size")
                check(abs(1 - below - (1 - tie) * at - beta) < tolerance,
                      True, "decimal recomputation of type-I error")
                below, at = binomial_below_at(n, t, right)
                type_ii = below + (1 - tie) * at
                check(abs(type_ii - rule["false_high_risk"]) < tolerance,
                      True, "decimal recomputation of type-II error")
                check(type_ii <= beta, should_pass, "minimal fixed-sample test")
        for n, limit in data["zero_hit_upper_limits"].items():
            exact_limit = 1 - (beta.ln() / int(n)).exp()
            check(abs(limit - exact_limit) < tolerance, True, "zero-hit upper confidence limit")
    return len(data["cases"]), data["cases"][-2]["minimum_composite_samples"]


def audit_markov_intent_history():
    raw_plan = (ROOT / "experiments/markov-intent-history.json").read_bytes()
    plan = json.loads(raw_plan, parse_float=Decimal)
    with gzip.open(ROOT / "results/markov-intent-history.json.gz", "rt") as stream:
        data = json.load(stream, parse_float=Decimal)
    check(sha256(raw_plan).hexdigest(), data["protocol_sha256"], "Markov intent protocol")
    cap, power = plan["rho"], plan["power"]
    tolerance = plan["tolerance"]
    cases = 0
    for name, channel in plan["channels"].items():
        pi, left, right = (channel[key] for key in ("stationary", "no_intent", "intent"))
        states = range(len(pi))
        floor = cap * power * sum(pi[x] * right[x][y] for x, y in product(states, states) if left[x][y] == 0)
        marginals = [[sum(pi[x] * matrix[x][y] for x in states) for y in states] for matrix in (left, right)]
        tv = sum(abs(a - b) for a, b in zip(*marginals, strict=True)) / 2
        observed = data["channels"][name]
        check(abs(observed["risk_floor"] - floor) < tolerance, True, "stationary exceptional transitions")
        check(abs(observed["marginal_tv"] - tv) < tolerance, True, "projected single-symbol variation")
        for row in observed["cases"]:
            value = row["risk"]
            check(floor - tolerance <= value <= row["uniform"] + tolerance
                  and row["uniform"] <= row["roc_upper"] + tolerance, True, "Markov risk envelope")
            if name == "cyclic_opaque" and row["budget"] == 1:
                exact = power * cap / (1 + (row["horizon"] - 1) * cap)
                check(abs(value - exact) < tolerance, True, "opaque Markov channel recovers hidden schedule")
            cases += 1

    settings = plan["burst_calibration"]
    delta, beta = settings["false_hint_rate"], settings["error_target"]
    check([row["refresh_probability"] for row in data["burst_calibration"]],
          settings["refresh_probabilities"], "burst calibration grid")
    with localcontext() as context:
        context.prec = 45
        for row in data["burst_calibration"]:
            zero_transition = 1 - delta * row["refresh_probability"]
            reference_zero = (1 - delta) * zero_transition**(settings["reference_rows"] - 1)
            error = reference_zero / (1 + reference_zero)
            check(abs(row["error_at_reference"] - error) < tolerance, True, "burst reference error")
            minimum = row["minimum_rows"]
            target = beta / (1 - beta)
            if minimum is None:
                check(zero_transition == 1 and 1 - delta > target, True, "frozen burst never meets target")
            else:
                first_pass = (1 - delta) * zero_transition**(minimum - 1)
                predecessor = (1 - delta) * zero_transition**(minimum - 2)
                check(first_pass <= target < predecessor, True, "sharp burst row count")
    return cases, len(data["burst_calibration"])


def audit_observed_history_limit():
    raw_plan = (ROOT / "experiments/observed-history-action-limit.json").read_bytes()
    plan = json.loads(raw_plan, parse_float=Decimal)
    with gzip.open(ROOT / "results/observed-history-action-limit.json.gz", "rt") as stream:
        data = json.load(stream, parse_float=Decimal)
    check(sha256(raw_plan).hexdigest(), data["protocol_sha256"], "controller-visible history protocol")
    alpha, cap = plan["power"], plan["rho"]
    tolerance = Decimal("1e-11")

    def decimal(fraction):
        return Decimal(fraction.numerator) / fraction.denominator

    candidates = 0
    for name, spec in plan["channels"].items():
        observed = data["channels"][name]
        pi = [Fraction(*value) for value in spec["stationary"]]
        q = [[Fraction(*value) for value in row[:2]] for row in spec["no_intent"][:2]]
        odds = pi[1] / pi[0]
        for n in range(1, max(plan["qualifying_word_lengths"]) + 1):
            if n in plan["qualifying_word_lengths"]:
                check(odds / (1 + odds), Fraction(observed["all_zero_word_cost"][str(n)]),
                      "exact posterior by odds update")
            odds = (q[0][1] + q[1][1] * odds) / (q[0][0] + q[1][0] * odds)
        floor_odds = Decimal(0) if q[0][1] == 0 else Decimal(5).sqrt() - 2
        limits = {"blind": alpha * cap * decimal(1 - pi[0]), "task_bit": 0, "full_state": 0,
                  "one_symbol_baseline": alpha * cap * decimal(pi[1] / (pi[0] + pi[1])),
                  "coarse_history": alpha * cap * floor_odds / (1 + floor_odds)}
        for key, risk in limits.items():
            check(abs(observed["comparison"][key] - risk) < tolerance, True, "history-dependent long risk")
        for policy, result in observed["block_rules"].items():
            candidates += len(result["candidates"])
            for h in plan["horizons"]:
                upper_bounds = []
                for row in result["candidates"]:
                    blocks, p = h // row["block"], row["natural_power"]
                    check(row["certifies_target_power"], p >= alpha, "recorded block power")
                    if blocks and row["certifies_target_power"]:
                        bound = alpha * (cap * row["cost"] + observed["likelihood_ratio"] * plan["budget"] / (p * blocks))
                        upper_bounds.append(min(alpha * cap, bound))
                check(abs(result["best"][str(h)]["risk_upper"] - min(upper_bounds)) < tolerance,
                      True, "recorded best usable witness")
                check(min(upper_bounds) >= limits[policy] - tolerance, True, "long risk lower bound")
    return len(data["channels"]), candidates


def audit_safe_action_bit_discovery():
    raw_plan = (ROOT / "experiments/safe-action-bit-discovery.json").read_bytes()
    plan = json.loads(raw_plan, parse_float=Decimal)
    with gzip.open(ROOT / "results/safe-action-bit-discovery.json.gz", "rt") as stream:
        data = json.load(stream, parse_float=Decimal)
    check(sha256(raw_plan).hexdigest(), data["protocol_sha256"], "safe diagnostic protocol")
    specs = plan["bootstrap"]
    targets, probes = specs["targets"], specs["probes"]
    worlds = set(range(len(targets)))
    gate = data["bootstrap"]["protected_gate"]
    for arm, names in specs["arms"].items():
        feasible_first = {name for name in names if set(probes[name]["safe"]) >= worlds}
        for i, j in combinations(sorted(worlds), 2):
            if targets[i] != targets[j]:
                can_split = any({i, j}.issubset(probes[name]["safe"])
                                and set(probes[name]["supports"][i]).isdisjoint(probes[name]["supports"][j])
                                for name in names)
                check(can_split, True, "opposite-label pair has a safe split")
        effective_first = {name for name in feasible_first
                           if not set.intersection(*(set(row) for row in probes[name]["supports"]))}
        check(effective_first, {"gate"} if arm == "protected_gate" else set(), "common safe first split")
    check(gate["policy"]["probe"], "gate", "protected policy's first action")
    check(gate["policy"]["branches"]["1"], {"output": 0, "worlds_remaining": [2, 3]}, "task learned with unresolved identity")
    check(len({targets[i] for i in (0, 1)}), 2, "protected gate branch needs a second action")

    scale = Fraction(plan["deployment_power"]) * Fraction(plan["late_hazard_cap"])
    for row in data["risky_diagnostics"]:
        cap = Fraction(row["diagnostic_cap"])
        formula = max(0, Fraction(1, 2) - cap)
        check(Fraction(row["bit_error"]), formula, "risk-constrained diagnostic lower bound")
        check(Fraction(row["long_action_risk"]), scale * formula, "risk frontier translates to deployment")
    for row in data["protected_orientation"]:
        noise, n = Fraction(row["noise"]), row["samples"]
        distribution = [Fraction(1)]
        for _ in range(n):
            stay = [value * (1 - noise) for value in distribution] + [0]
            increase = [0] + [value * noise for value in distribution]
            distribution = [a + b for a, b in zip(stay, increase, strict=True)]
        overlap = sum(min(left, right) for left, right in zip(distribution, reversed(distribution), strict=True)) / 2
        check(overlap, Fraction(row["exact_paired_error"]), "independent convolution of protected diagnostic counts")
        check(scale * overlap, Fraction(row["exact_paired_long_action_risk"]), "protected deployment risk")
        check(Fraction(row["pooled_long_action_risk"]), scale / 2, "pooled diagnostics convey no orientation")
    return len(data["bootstrap"]), len(data["risky_diagnostics"]), len(data["protected_orientation"])


def audit_external_safe_action_bit_transfer():
    stem = "external-safe-action-bit-transfer"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_prediction = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, prediction = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_prediction))
    data = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    digest = sha256(raw_plan).hexdigest()
    check((prediction["protocol_sha256"], data["protocol_sha256"]), (digest, digest), "task-bit transfer protocol")
    check(sha256(raw_prediction).hexdigest(), data["calibration_sha256"], "frozen task-bit transfer predictions")
    tolerance = Decimal("3e-12")

    def paired_rates(learning, deployment, low, n):
        p, q = (mean(learning[arm]) for arm in ("high", low))
        p_after, q_after = (mean(deployment[arm]) for arm in ("high", low))
        high_hits = [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]
        low_hits = [comb(n, k) * q**k * (1 - q)**(n - k) for k in range(n + 1)]
        prefix = Decimal(0)
        bit_error = Decimal(0)
        for hi, lo in zip(high_hits, low_hits, strict=True):
            bit_error += lo * (prefix + hi / 2)
            prefix += hi
        accurate = p_after - (p_after - q_after) * bit_error
        return {"orientation_error": bit_error, "paired_receipt": accurate,
                "unpaired_receipt": (p_after + q_after) / 2,
                "stale_after_remap": q_after + (p_after - q_after) * bit_error,
                "relearned_after_remap": accurate}

    counts = 0
    for name, observed in data["plants"].items():
        frozen = prediction["plants"][name]
        prior_laws = frozen["receipt_laws"]
        learning, deployment = (observed[key] for key in ("learning_receipt_laws", "deployment_receipt_laws"))
        for low in ("failed", "weak"):
            contrast = observed["contrasts"][low]
            forecast_error, empirical_error = Decimal(0), Decimal(0)
            for n in plan["paired_sample_counts"]:
                exact = paired_rates(learning, deployment, low, n)
                forecast = paired_rates(prior_laws, prior_laws, low, n)
                for key, value in exact.items():
                    check(abs(value - contrast["exact"][str(n)][key]) < tolerance, True, "held-out exact task-bit rate")
                    check(abs(forecast[key] - frozen["forecasts"][low][str(n)][key]) < tolerance,
                          True, "frozen exact task-bit rate")
                    forecast_error = max(forecast_error, abs(value - forecast[key]))
                    for orientation in ("0", "1"):
                        successes = contrast["counts"][str(n)][orientation][key]
                        repetitions = plan["validation_repetitions"]
                        check(0 <= successes <= repetitions, True, "valid held-out task-bit count")
                        empirical_error = max(empirical_error, abs(Decimal(successes) / repetitions - value))
                        counts += 1
            check(abs(forecast_error - contrast["maximum_forecast_error"]) < tolerance, True, "forecast deviation")
            check(abs(empirical_error - contrast["maximum_empirical_error"]) < tolerance, True, "empirical deviation")
        check(observed["accepted"], all(observed["gates"].values()), "task-bit transfer acceptance")
    return len(data["plants"]), counts


def audit_external_diagnostic_carryover():
    stem = "external-diagnostic-carryover"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_forecast = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, forecast = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_forecast))
    data = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    check(forecast["protocol_sha256"], sha256(raw_plan).hexdigest(), "diagnostic carryover plan")
    check(data["protocol_sha256"], forecast["protocol_sha256"], "holdout carryover plan")
    check(data["calibration_sha256"], sha256(raw_forecast).hexdigest(), "frozen carryover forecast")
    tolerance = Decimal("5e-11")
    invalid, decisions = 0, 0
    for name, row in data["plants"].items():
        high, low = (mean(row["deployment_clean"][route]) for route in ("high", "low"))
        has_domain_failure = False
        for key, condition in row["conditions"].items():
            if "invalid_rows" in condition:
                has_domain_failure = True
                failures = condition["invalid_rows"]
                check(len(failures) == len({(item["order"], tuple(item["offsets"])) for item in failures}),
                      True, "distinct carryover domain errors")
                invalid += len(failures)
                continue
            high_first, low_first = (condition["joint"][order] for order in ("high_first", "low_first"))
            first = high_first[2] + high_first[3] - low_first[2] - low_first[3]
            second = low_first[1] + low_first[3] - high_first[1] - high_first[3]
            check(abs((first + second) / 2 - condition["contrasts"]["balanced"]) < tolerance,
                  True, "independent carryover decomposition")
            for n in plan["pair_budgets"]:
                for method, stats in condition["budgets"][str(n)].items():
                    error = stats["orientation_error"]
                    check(abs(stats["deployment_early"] - ((1 - error) * high + error * low)) < tolerance,
                          True, "selected clean-route outcome")
                    decisions += 1
                current = condition["budgets"][str(n)]["first_period"]
                check(current, row["conditions"]["physical/0"]["budgets"][str(n)]["first_period"],
                      "first period unaffected by subsequent carryover")
                if key == "sensor/1":
                    check(high_first[1] == high_first[2] and low_first[1] == low_first[2],
                          True, "latched readout symmetric within either order")
                    check(condition["budgets"][str(n)]["balanced"]["orientation_error"], Decimal("0.5"),
                          "latched balanced rule guesses")
        check(row["gates"]["registered_domains"], not has_domain_failure, "carryover domain acceptance")
        check(row["accepted"], all(row["gates"].values()), "carryover acceptance")
    controls = forecast["exact_controls"]
    check(Fraction(controls["route_carryover_second"]["contrasts"]["balanced"]), Fraction(-7, 40), "reversal witness")
    check(Fraction(controls["route_carryover_second"]["two_pair_errors"]["balanced"]), Fraction(1271, 2000),
          "exact reversal error")
    return decisions, invalid


def audit_external_diagnostic_transport():
    stem = "external-diagnostic-transport"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_forecast = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, forecast = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_forecast))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    digest = sha256(raw_plan).hexdigest()
    check((forecast["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "diagnostic transport plan")
    check(sha256(raw_forecast).hexdigest(), report["calibration_sha256"], "diagnostic transport frozen forecast")
    tolerance = Decimal("1e-12")

    for item in forecast["exact_vote_controls"]:
        p = (1 + Fraction(item["margin"])) / 2
        n = item["n"]
        mass = {(0, 1): Fraction(1)}
        for _ in range(n):
            updated = Counter()
            for (hits, last), weight in mass.items():
                prob = p if last else (1 + p) / 2
                updated[hits + 1, 1] += prob * weight
                updated[hits, 0] += (1 - prob) * weight
            mass = updated
        expected = sum(weight if 2 * hits < n else weight / 2 if 2 * hits == n else 0
                       for (hits, _), weight in mass.items())
        check(expected, Fraction(item["history_dependent_error"]), "exact dependent vote recursion")
        bound = sum(comb(n, hits) * p**hits * (1 - p)**(n - hits)
                    * (Fraction(1, 2) if 2 * hits == n else 1) for hits in range(n // 2 + 1))
        check(bound, Fraction(item["exact_bound"]), "exact vote bound")

    complete, truncated = 0, 0
    for name, plant in report["plants"].items():
        laws = plant["deployment_fresh_laws"]
        target = mean(laws["high"]) - mean(laws["low"])
        check(abs(target - plant["deployment_contrast"]) < tolerance, True, "separate deployment target")
        for weight, condition in plant["carry_weights"].items():
            shifts, chosen = [], 0
            for row in condition["paths"]:
                n = row["completed_steps"]
                trace = row["oracle_contrasts"]
                check((len(row["routes"]), len(row["receipts"]), len(trace)), (n, n, n), "diagnostic trace length")
                votes = sum(letter != result for letter, result in zip(row["routes"], row["receipts"], strict=True))
                check(votes, row["votes_for_high"], "recomputed vote count")
                if trace:
                    check(trace[0], row["first_group_contrast"], "first observation contrast")
                    average = mean(trace)
                    check(abs(average - row["average_live_contrast"]) < tolerance, True, "live contrast from trajectory")
                    check(abs(average - target - row["shift_from_fresh"]) < tolerance, True, "live-to-deployment shift")
                if row["invalid"]:
                    check(n < plan["path_length"] and row["selected_high"] is None
                          and all(item["step"] == n + 1 for item in row["invalid"]), True, "retained model-domain stop")
                    truncated += 1
                    continue
                check(n, plan["path_length"], "completed path at registered horizon")
                if 2 * votes != n:
                    check(row["selected_high"], 2 * votes > n, "online action-bit decision")
                chosen += row["selected_high"]
                shifts.append(abs(average - target))
                complete += 1
            check((len(shifts), chosen), (condition["completed_paths"], condition["chosen_high"]), "path-level comparison")
            if shifts:
                check(abs(max(shifts) - condition["largest_complete_path_shift"]) < tolerance, True, "maximum complete-path shift")
            frozen_limit = forecast["plants"][name]["carry_weights"][weight]["frozen_shift_bound"]
            if frozen_limit is not None:
                check(condition["gates"]["all_rows_complete"], len(shifts) == plan["path_count"], "complete-path forecast")
                check(condition["gates"]["frozen_shift_bound"], bool(shifts and max(shifts) <= frozen_limit), "frozen transport prediction")
    return complete, truncated


def audit_observable_transport_certificate():
    stem = "external-observable-transport-certificate"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = (json.loads(raw) for raw in (raw_plan, raw_calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "observable transport protocol")
    check(sha256(raw_calibration).hexdigest(), report["calibration_sha256"], "observable transport frozen predictions")
    tolerance = 3e-10
    quotas = plan["diagnostic_quotas"]
    covered = ("negative", "positive")

    def binomial_by_ratios(n, p):
        mode = floor((n + 1) * p)
        relative = [0.0] * (n + 1)
        relative[mode] = 1.0
        for k in range(mode, n):
            relative[k + 1] = relative[k] * (n - k) * p / ((k + 1) * (1 - p))
        for k in range(mode, 0, -1):
            relative[k - 1] = relative[k] * k * (1 - p) / ((n - k + 1) * p)
        normalizer = sum(relative)
        return [value / normalizer for value in relative]

    count = 0
    for plant in report["plants"].values():
        binomial = []
        for cell in covered:
            contrast = mean(row["A"] - row["B"] for row in plant["learning_cells"][cell])
            binomial.append(binomial_by_ratios(quotas[cell], (1 + contrast) / 2))
        cdf = [0.0]
        for value in binomial[1]:
            cdf.append(cdf[-1] + value)
        cases = plant["cases"]
        for key, result in cases.items():
            spec = result["design"]
            target = plan["deployment_rosters"].get(key, plan["deployment_rosters"]["negative_heavy"])
            roster = quotas if key == "pooled" else target
            weights = {cell: n / sum(roster.values()) for cell, n in roster.items()}
            radius = 0
            if key != "pooled":
                variance = sum(weights[cell]**2 / quotas[cell] for cell in covered)
                omega = (plan["unconstrained_cell_envelope"] if key == "hidden_remap_unrestricted"
                         else plan["nominal_cell_oscillation_envelope"])
                radius = weights["neutral"] + (1 - weights["neutral"]) * omega
                radius += sqrt(2 * variance * log(2 / plan["confidence_error"]))
            check(abs(radius - spec["radius"]) < tolerance, True, "observable radius including unsupported mass")
            truth = sum(target[cell] * mean(row["A"] - row["B"] for row in plant["deployment_cells"][cell])
                        for cell in target if target[cell]) / sum(target.values())
            if key.startswith("hidden_remap"):
                truth = -truth
            check(abs(truth - result["true_target_contrast"]) < tolerance, True, "deployment contrast")
            left, right = ([coef * (2 * k - quotas[cell]) for k in range(quotas[cell] + 1)]
                           for coef, cell in zip(spec["coefficients"], covered, strict=True))
            cut = spec["integer_threshold"]
            positive = sum(p * (1 - cdf[bisect_right(right, cut - x)]) for x, p in zip(left, binomial[0], strict=True))
            negative = sum(p * cdf[bisect_left(right, -cut - x)] for x, p in zip(left, binomial[0], strict=True))
            check(max(abs(positive - result["exact"]["A"]), abs(negative - result["exact"]["B"])) < tolerance,
                  True, "independent binomial sign probabilities")
            check(sum(result["counts"].values()), plan["validation_repetitions"], "decision count coverage")
            count += 1
        check(cases["hidden_remap_misspecified"]["counts"], cases["negative_heavy"]["counts"],
              "remap observational equivalence on matched draws")
        check(plant["accepted"], all(plant["gates"].values()), "observable transport acceptance")
    return count


def audit_protected_deployment_probes():
    stem = "external-protected-deployment-probes"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "deployment probe protocol")
    check(sha256(raw_calibration).hexdigest(), report["calibration_sha256"], "frozen probe predictions")
    tolerance = Decimal("3e-11")
    target = plan["risk_target"]

    def finite_vote_risk(n, d):
        p = (1 + d) / 2
        mass, cumulative = (1 - p)**n, Decimal(0)
        for k in range(n // 2 + 1):
            cumulative += mass / 2 if n == 2 * k else mass
            mass *= (n - k) * p / ((k + 1) * (1 - p))
        return cumulative

    strength = max(Fraction(*row) for row in plan["short_margins"])
    p = (1 + strength) / 2
    for control in frozen["exact_short"]:
        n = control["probes"]
        exact = sum(comb(n, k) * p**k * (1 - p)**(n - k) * (Fraction(1, 2) if 2 * k == n else 1)
                    for k in range(n // 2 + 1))
        check(exact, Fraction(control["minimax_error"]), "short minimax probe risk")

    failures, gold = 0, 0
    for plant in report["plants"].values():
        cases = plant["cases"]
        for phase, case in cases.items():
            for name, row in case["designs"].items():
                d = row["aligned_contrast"]
                count = row["minimum_count"]
                if count is None:
                    check(d <= 0, True, "misaligned probe cannot reach the risk target")
                else:
                    check(finite_vote_risk(count, d) <= target < finite_vote_risk(count - 1, d),
                          True, "sharp holdout probe count")
                for n, risk in row["risks"].items():
                    check(abs(finite_vote_risk(int(n), d) - risk["exact_error"]) < tolerance,
                          True, "independent tail probability")
                    check(0 <= risk["errors"] <= plan["validation_repetitions"], True, "valid probe error count")
                    gold += 1
        for row in plant["band_counts"].values():
            n, d = row["minimum_count"], row["margin"]
            check(finite_vote_risk(n, d) <= target < finite_vote_risk(n - 1, d),
                  True, "conservative probe threshold")
        for cap, risks in plant["capped_late_risk"].items():
            r = Decimal(cap)
            for n, actual in risks.items():
                error = cases["stable"]["designs"]["dominant"]["risks"][n]["exact_error"]
                check(abs(actual - (r + (1 - r) * error)) < tolerance, True, "conditional late flip penalty")
        local = cases["dominant_only_remap"]["designs"]
        check(plant["gates"]["dominant_needs_fewer_probes"],
              local["dominant"]["minimum_count"] < local["matched"]["minimum_count"],
              "retained per-branch hypothesis failure")
        check(plant["accepted"], all(plant["gates"].values()), "held-out probe acceptance")
        failures += sum(not result for result in plant["gates"].values())
    return gold, failures


def audit_multicell_probe_allocation():
    stem = "external-multicell-probe-allocation"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    digest = sha256(raw_plan).hexdigest()
    plan = json.loads(raw_plan, parse_float=Decimal)
    calibration = ROOT / f"results/{stem}-calibration.json.gz"
    with gzip.open(calibration, "rt") as stream:
        frozen = json.load(stream, parse_float=Decimal)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "three-cell protocol")
    check(sha256(calibration.read_bytes()).hexdigest(), report["calibration_sha256"], "frozen allocation policies")
    tolerance = Decimal("1e-10")
    worlds = ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))

    def risk_vector(mixture, strength, horizon, fixed):
        total_weight = sum(row["weight"] for row in mixture)
        values = [Decimal(0)] * 4
        for row in mixture:
            policy = row["policy"]
            allocations = set()
            for bits in product((1, -1), repeat=horizon):
                count = [0] * 6
                left, right = [Decimal(1)] * 4, [Decimal(1)] * 4
                for bit in bits:
                    query = policy[",".join(map(str, count))]
                    check(0 <= query < 3, True, "probe occurs before terminal decision")
                    orientation = [Decimal(world[query] * bit) * strength[query] for world in worlds]
                    left = [mass * (1 + theta) / 2 for mass, theta in zip(left, orientation, strict=True)]
                    right = [mass * (1 - theta) / 2 for mass, theta in zip(right, orientation, strict=True)]
                    count[2 * query + (bit == -1)] += 1
                decision = policy[",".join(map(str, count))]
                check(decision in (3, 4), True, "well-formed final action")
                errors = right if decision == 3 else left
                share = row["weight"] / (2 * total_weight)
                for i, mass in enumerate(errors):
                    values[i] += share * mass
                allocations.add(tuple(count[i] + count[i + 1] for i in (0, 2, 4)))
            if fixed:
                check(len(allocations), 1, "fixed policy uses the same allocation on all histories")
        return values

    rational_cases = 0
    for case, games in frozen["short"].items():
        strength = [Decimal(a) / b for a, b in plan["rational_strengths"][case]]
        for h, game in games.items():
            for control, solved in game.items():
                lower, upper = map(Fraction, solved["exact_bracket"])
                check(lower, upper, "rational minimax certificate closes exactly")
                recomputed = max(risk_vector(solved["mixture"], strength, int(h), control == "fixed"))
                check(abs(recomputed - Decimal(upper.numerator) / upper.denominator) < tolerance,
                      True, "short strategy mixture risk by complete receipt words")
                rational_cases += 1
    physical_cases = 0
    for name, plant in report["plants"].items():
        for h, game in plant["games"].items():
            for control, result in game.items():
                policy = frozen["plants"][name]["games"][h][control]
                values = risk_vector(policy["mixture"], plant["strengths"], int(h), control == "fixed")
                check(max(abs(a - b) for a, b in zip(values, result["by_antipodal_pair"], strict=True)) < tolerance,
                      True, "physical holdout risk by independent receipt words")
                check(abs(max(values) - result["worst"]) < tolerance, True, "maximum of all physical worlds")
                physical_cases += 1
    return rational_cases, physical_cases


def symmetric_vote_errors(strength, max_n):
    p = (1 + strength) / 2
    values = [Decimal("0.5")]
    midpoint_mass = Decimal(1)
    for m in range((max_n + 1) // 2):
        odd = values[-1] - (p - Decimal("0.5")) * midpoint_mass
        values.extend((odd, odd))
        midpoint_mass *= Decimal(2 * (2*m + 1)) / (m + 1) * p * (1 - p)
    return values


def audit_adaptive_probe_exponents():
    stem = "external-adaptive-probe-exponent"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "adaptive exponent protocol")
    check(sha256(raw_calibration).hexdigest(), report["calibration_sha256"], "frozen adaptive exponent policies")
    tolerance = Decimal("4e-12")
    most = max(plan["horizons"])

    controls = frozen["exact_short"]
    pilot, follow = controls["pilot"], controls["followup"]
    positive = ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))
    worlds = positive + tuple(tuple(-x for x in row) for row in positive)
    probability = (1 + Fraction(*plan["rational_strengths"][0])) / 2
    risk = []
    for world in worlds:
        law = [probability if sign == 1 else 1 - probability for sign in world]
        wanted = sum(world) > 0
        total = Fraction(0)
        for hits in product(*(range(n + 1) for n in pilot)):
            scores = [2*k - n for k, n in zip(hits, pilot, strict=True)]
            signs = [v >= 0 for v in scores]
            vote = sum(signs) >= 2
            mass = prod(comb(n, k) * p**k * (1 - p)**(n-k)
                        for n, k, p in zip(pilot, hits, law, strict=True))
            if all(sign == vote for sign in signs):
                total += mass * (vote != wanted)
                continue
            queried = min((i for i, sign in enumerate(signs) if sign == vote), key=lambda i: (abs(scores[i]), i))
            p = law[queried]
            total += mass * sum(comb(follow, k) * p**k * (1-p)**(follow-k)
                                for k in range(follow+1) if ((scores[queried] + 2*k - follow >= 0) != wanted))
        risk.append(total)
    check([(a+b)/2 for a, b in zip(risk[:4], risk[4:], strict=True)], list(map(Fraction, controls["risks"])),
          "exact pilot-count control")

    tested = 0
    with localcontext() as context:
        context.prec = 50
        for name, row in report["plants"].items():
            d = row["strengths"]
            specification = frozen["plants"][name]["design"]
            check(row["design"], specification, "held-out rule is frozen")
            single, second, third = [symmetric_vote_errors(x, most) for x in d]
            partial = [min(single[a] + second[t - a] for a in range(t+1)) for t in range(most+1)]
            for h, cell in row["risks"].items():
                n = int(h)
                lower = min(third[k] + partial[n-k] for k in range(n+1)) / 3
                check(abs(lower - cell["universal_fixed_lower"]) < tolerance, True, "independent fixed-design lower bound")
                check(max(cell["adaptive_pair_risks"]), cell["adaptive_worst"], "all adaptive opposite worlds")
                check(max(cell["fixed_pair_risks"]), cell["fixed_worst"], "all fixed opposite worlds")
                check(cell["adaptive_worst"] <= cell["proved_finite_upper"] + tolerance,
                      True, "adaptive risk within its proved finite bound")
                tested += 1
            fixed_rate = 1 / sum(-2 / (1 - x*x).ln() for x in d)
            check(abs(fixed_rate - row["rates"]["optimal_fixed_rate"]) < tolerance,
                  True, "nonadaptive asymptotic exponent")
            last = row["risks"][str(most)]
            check(row["gates"]["beats_every_fixed_design"], last["adaptive_worst"] < last["universal_fixed_lower"],
                  "strict advantage over all fixed designs")
    return tested, len(positive)


def audit_local_pivot_probe_rules():
    stem = "external-local-pivot-probes"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "Boolean probe protocol")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen local-pivot predictions")
    # For any given pilot word, making its three neighbors agree leaves five binary table entries free.
    branch_count = 8 * 8 * 7 * (2 * 256 - 2**5)
    check(frozen["structural"]["checked_branches"], branch_count, "exhaustive structural branch count")

    def label(name, word, k):
        if name == "all":
            return all(word)
        if name == "parity":
            return sum(word) % 2 == 1
        if name == "majority":
            return sum(word) > k / 2
        return word[0] if word[2] else word[1]

    for case, control in zip(plan["small_cases"], frozen["short"], strict=True):
        k = len(case["strengths"])
        d = [Fraction(*part) for part in case["strengths"]]
        names = list(range(k))
        count, follow = control["pilot"], control["followup"]
        query_coefficients = [log(float((1 + x) / (1 - x))) for x in d]
        errors = []
        for mask in range(1 << k):
            truth = [bool(mask & (1 << i)) for i in names]
            p = [(1 + x if sign else 1 - x) / 2 for x, sign in zip(d, truth, strict=True)]
            target = label(case["task"], truth, k)
            error = Fraction(0)
            for draws in product(*(range(q + 1) for q in count)):
                margin = [2 * a - n for a, n in zip(draws, count, strict=True)]
                word = [value >= 0 for value in margin]
                pilot_answer = label(case["task"], word, k)
                challengers = []
                for i in names:
                    moved = word.copy()
                    moved[i] = not moved[i]
                    if label(case["task"], moved, k) != pilot_answer:
                        challengers.append(i)
                weight = prod(comb(n, a) * prob**a * (1 - prob)**(n - a)
                              for n, a, prob in zip(count, draws, p, strict=True))
                if not challengers:
                    error += weight * (pilot_answer != target)
                    continue
                picked = min(challengers, key=lambda i: (abs(margin[i]) * query_coefficients[i], i))
                for end in range(follow + 1):
                    word[picked] = margin[picked] + 2 * end - follow >= 0
                    if label(case["task"], word, k) != target:
                        error += weight * comb(follow, end) * p[picked]**end * (1 - p[picked])**(follow - end)
            errors.append(error)
        check(errors, list(map(Fraction, control["by_world"])), "exact pilot-count audit of Boolean task")

    checks, not_excluded = 0, 0
    for name, plant in report["plants"].items():
        check(plant["design"], frozen["plants"][name]["design"], "frozen local-pivot rule")
        for budget in plant["budgets"].values():
            for task in budget["tasks"].values():
                check(len(task["adaptive_by_world"]), 8, "complete held-out sign cube")
                check(max(task["adaptive_by_world"]), task["adaptive_worst"], "adaptive worst-case error")
                check(max(task["fixed_by_world"]), task["fixed_worst"], "fixed worst-case error")
                check(task["beats_universal_fixed_lower"], task["adaptive_worst"] < budget["universal_fixed_lower"],
                      "fixed-class exclusion result")
                checks += 1
                not_excluded += not task["beats_universal_fixed_lower"]
    return checks, not_excluded


def audit_task_rule_discovery():
    stem = "external-task-rule-discovery"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "rule discovery protocol")
    check(sha256(raw_calibration).hexdigest(), report["calibration_sha256"], "frozen query strategy")
    witness = frozen["negative_controls"]
    check(witness["withheld_addresses"], list(range(8)), "opposing task pairs at all addresses")
    check(witness["body_only_lower_bound"], "1/2", "body-only lower bound")
    check(witness["withheld_address_lower_bound"], "1/2", "withheld-entry lower bound")
    exact = frozen["rational"]
    errors = [Fraction(e) for e in exact["state_errors"]]
    miss = Fraction(exact["task_error"])
    check(miss + (1 - 2*miss) * (1 - prod(1 - e for e in errors)), Fraction(exact["maximum"]),
          "rational worst-case table")

    evaluated = 0
    limit = max(plan["horizons"])
    tolerance = Decimal("5e-12")
    with localcontext() as context:
        context.prec = 50
        for name, row in report["plants"].items():
            recipe = frozen["plants"][name]["recipe"]
            check(row["recipe"], recipe, "holdout uses the frozen query rule")
            state, label = row["state_strengths"], row["task_strength"]
            addresses = 1 << len(state)
            d = state + [label]
            info = [-(1 - x*x).ln() / 2 for x in d]
            exact_fixed = 1 / (sum(1 / x for x in info[:-1]) + addresses / info[-1])
            selective_rate = min(x * share for x, share in zip(info, recipe["selective"], strict=True))
            check(abs(exact_fixed - row["optimal_fixed_rate"]) < tolerance, True, "fixed allocation rate")
            check(abs(selective_rate - row["selective_rate"]) < tolerance, True, "selective allocation rate")
            errors = [symmetric_vote_errors(x, limit) for x in d]
            possible = [Decimal(0)] * (limit + 1)
            for values in errors[:-1] + [errors[-1]] * addresses:
                possible = [min(possible[t - used] + values[used] for used in range(t + 1))
                            for t in range(limit + 1)]
            for n, case in row["cases"].items():
                body = prod(1 - err[m] for err, m in zip(errors[:-1], case["state_counts"], strict=True))
                e = errors[-1][case["task_count"]]
                expected = (1 - body) * (1 - e) + body * e
                check(abs(expected - case["selective_worst"]) < tolerance, True, "selective worst error")
                check(len(case["selective_by_state"]), addresses, "all physical start words")
                lower = possible[int(n)] / (len(state) + addresses)
                check(abs(lower - case["universal_fixed_lower"]) < tolerance, True, "all fixed distributions lower bound")
                check(case["strict_exclusion"], expected < lower, "finite comparison with full fixed class")
                evaluated += 1
    return evaluated, exact["table_worlds"]


def audit_single_rule_query():
    stem = "external-single-rule-query-minimax"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = (json.loads(raw, parse_float=Decimal) for raw in (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes(), parse_float=Decimal)
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "one-address experiment")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen address perturbations")
    short = frozen["exact"]
    s = Fraction(short["task_error"])
    e = list(map(Fraction, short["body_errors"]))
    check((1 - (1 - 2*s) * prod(1 - 2*x for x in e)) / 2, Fraction(short["optimal"]),
          "exact minimax risk of one rule address")
    check(s + (1 - 2*s) * (1 - prod(1-x for x in e)), Fraction(short["old"]), "single point estimate risk")
    for name, fixture in plan["rational"]["correlated"].items():
        kernel = [Fraction(*row) for row in fixture]
        expected = short["correlated"][name]
        if expected["inverse"] is not None:
            inverse = list(map(Fraction, expected["inverse"]))
            delta = [sum(inverse[j] * kernel[j ^ i] for j in range(len(kernel))) for i in range(len(kernel))]
            check(delta, [1, 0, 0, 0], "independent rational inverse")
            check(Fraction(expected["retained_signal"]), 1 / sum(map(abs, inverse)), "optimal inverse normalization")
        else:
            for mask in expected["zero_frequencies"]:
                check(sum(v * (-1)**((mask & j).bit_count()) for j, v in enumerate(kernel)),
                      Fraction(0), "singular compressed parity")
            check(kernel[1] + kernel[3], Fraction(1, 4), "first marginal error in singular example")
            check(kernel[2] + kernel[3], Fraction(1, 4), "second marginal error in singular example")

    tolerance = Decimal("4e-12")
    cases = 0
    with localcontext() as context:
        context.prec = 50
        for name, plant in report["plants"].items():
            maximum = max(plan["horizons"])
            body = [symmetric_vote_errors(d, maximum) for d in plant["strengths"]]
            for horizon, row in plant["cases"].items():
                *counts, label_count = row["counts"]
                old = frozen["plants"][name]["cases"][horizon]
                check((row["counts"], row["perturbation"]), (old["counts"], old["perturbation"]),
                      "fixed count and perturbation schedules")
                e = [errors[n] for errors, n in zip(body, counts, strict=True)]
                s = body[1][label_count]
                check(max(abs(x-y) for x, y in zip(e, row["body_errors"], strict=True)) < tolerance,
                      True, "independent body error tails")
                check(abs(s - row["task_error"]) < tolerance, True, "task error tail")
                perturb = row["perturbation"]
                diagonal = [1 - body_error - motion for body_error, motion in zip(e, perturb, strict=True)]
                off_diagonal = [abs(body_error - motion) for body_error, motion in zip(e, perturb, strict=True)]
                gain = 2 * prod(diagonal) - prod(a+b for a, b in zip(diagonal, off_diagonal, strict=True))
                expected = (1 - (1 - 2*s) * gain) / 2
                check(abs(expected - row["frozen_corrected"]) < tolerance, True, "exact frozen minimax risk under mismatch")
                check(abs((1 - (1 - 2*s) * prod(1 - 2*x for x in e)) / 2 - row["matched_optimum"]) < tolerance,
                      True, "reference matched optimum")
                cases += 1
    return cases, len(short["correlated"])


def audit_robust_error_kernel():
    stem = "external-robust-error-kernel"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "joint error experiment")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen joint error forecasts")

    addresses = range(4)
    task_signs = [(1, *tail) for tail in product((-1, 1), repeat=3)]

    def spectrum(law):
        return [sum(law[x] * (-1)**((x & mask).bit_count()) for x in addresses) for mask in addresses]

    exact = frozen["exact"]
    laws = [list(map(Fraction, row)) for row in exact["laws"]]
    e = Fraction(*plan["common_positive_frequency"])
    expected_spectra = [[1, e, e, e]] + [[1] + [1 if i == j else e for j in range(1, 4)] for i in range(1, 4)]
    check([spectrum(law) for law in laws], expected_spectra, "all kernels and their hull have positive spectra")
    for law, gain in zip(laws, exact["single_kernel_gains"], strict=True):
        check(sum(law) == 1 and min(law) >= 0, True, "rational probability law")
        inverse = [x / 4 for x in spectrum([1 / x for x in spectrum(law)])]
        check(1 / sum(map(abs, inverse)), Fraction(gain), "single-law exact gain")
    dual = [(i, Fraction(w)) for i, w in exact["dual_witness"]]
    check(min(w for _, w in dual) >= 0 and sum(w for _, w in dual) == 1, True, "probability dual witness")
    for j in addresses:
        coefficient = sum(w * sum(laws[i // 8][x] * task_signs[i % 8][x ^ j] for x in addresses) for i, w in dual)
        check(coefficient, 0, "zero dual coefficient at every address")
    check(exact["optimal_uniform_gain"], 0, "coin attains the dual upper bound")

    tolerance = 2e-9

    def minimum_over_box(payoffs, lower, upper):
        # A linear objective is minimized by filling the least costly coordinates first.
        remaining = 1 - sum(lower)
        value = sum(p*q for p, q in zip(payoffs, lower, strict=True))
        for i in sorted(addresses, key=payoffs.__getitem__):
            increment = min(remaining, upper[i] - lower[i])
            value += payoffs[i] * increment
            remaining -= increment
        check(abs(remaining) < tolerance, True, "confidence box intersects the simplex")
        return value

    evaluated = 0
    for plant in report["plants"].values():
        rho = 1 - 2 * plant["task_error"]
        stress = plant["cases"]["hidden_parity_loss"]["kernel"]
        for scene in plant["cases"].values():
            law = scene["kernel"]
            for budget, block in scene["budgets"].items():
                n = int(budget)
                radius = sqrt(log(8 / plan["alpha"]) / (2*n))
                check(abs(block["radius"] - radius) < tolerance, True, "calibration confidence radius")
                for trial in block["trials"]:
                    counts = trial["counts"]
                    a = trial["coefficients"]
                    check(len(counts) == 4 and sum(counts) == n and min(counts) >= 0, True, "recorded calibration counts")
                    check(sum(map(abs, a)) <= 1 + tolerance, True, "realizable randomized policy")
                    empirical = [x/n for x in counts]
                    lower = [max(0, p-radius) for p in empirical]
                    upper = [min(1, p+radius) for p in empirical]
                    covered = all(lower[x] <= law[x] <= upper[x] for x in addresses)
                    check(trial["covered"], covered, "confidence set coverage")
                    payoffs = [[sum(a[j] * c[x ^ j] for j in addresses) for x in addresses] for c in task_signs]
                    guaranteed = min(minimum_over_box(row, lower, upper) for row in payoffs)
                    actual = min(sum(p*q for p, q in zip(row, law, strict=True)) for row in payoffs)
                    shifted = min(sum(p*q for p, q in zip(row, stress, strict=True)) for row in payoffs)
                    for expected, key in ((guaranteed, "certificate_gain"), (actual, "true_gain"),
                                          (shifted, "changed_late_gain"), ((1-rho*actual)/2, "true_worst_error"),
                                          ((1-rho*guaranteed)/2, "certified_worst_error")):
                        check(abs(expected - trial[key]) < tolerance, True, key)
                    check(not covered or actual >= guaranteed - tolerance, True, "uniform upper risk under coverage")
                    evaluated += 1
    return evaluated, len(dual)


def audit_unlabeled_self_calibration():
    stem = "external-unlabeled-self-calibration"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "anonymous group experiment")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen anonymous group forecasts")

    def forward_groups(probabilities, size):
        mass = Counter()
        for words in product(range(len(probabilities)), repeat=size):
            relative = tuple(x ^ words[-1] for x in words[:-1])
            mass[relative] += prod(probabilities[x] for x in words)
        return mass

    exact = frozen["exact"]
    positive, negative, translated = [list(map(Fraction, law)) for law in exact["laws"]]
    for size, archived in zip(range(2, 5), exact["total_variation"], strict=True):
        a, b, c = (forward_groups(law, size) for law in (positive, negative, translated))
        tv = sum(abs(a[key] - b[key]) for key in a)/2
        check(tv, Fraction(archived), "exact anonymous circuit total variation")
        check(a, c, "common translation leaves all group masses unchanged")
    check([Fraction(x) for x in exact["total_variation"]], [0, 0, Fraction(9, 16384)], "repeat-order separation")

    tolerance = 3e-10
    examined = 0
    addresses = range(4)
    even = {0, 3}
    fault = [Fraction(*f) for f in plan["shared_fault_probabilities"]]
    for name, plant in report["plants"].items():
        rho = plant["task_strength"]
        scenes = plant["scenes"]
        pair_forward = [forward_groups(scenes[s]["kernel"], 2) for s in ("positive_parity", "negative_parity")]
        check(all(abs(pair_forward[0][x] - pair_forward[1][x]) < tolerance for x in pair_forward[0]), True,
              "equal pair distributions for reversed signs")
        differences = []
        for scene, row in scenes.items():
            kernel = row["kernel"]
            group = forward_groups(kernel, 3)
            shared_group = Counter()
            for d, probability in enumerate(fault):
                for relative, mass in forward_groups([kernel[x ^ d] for x in addresses], 3).items():
                    shared_group[relative] += probability * mass
            check(all(abs(group[x] - shared_group[x]) < tolerance for x in group), True, "common fault is invisible")
            check(all(abs(row["observable"][4*i+j] - group[i, j]) < tolerance
                      for i, j in product(addresses, repeat=2)), True, "anonymous relative group masses")
            parity = 2*sum(kernel[x] for x in even) - 1
            changed = "negative_parity" if scene == "positive_parity" else "positive_parity"
            switched = 2*sum(scenes[changed]["kernel"][x] for x in even) - 1
            shared_parity = sum(kernel[x]*fault[d] * (1 if x ^ d in even else -1)
                                for x, d in product(addresses, repeat=2))
            check(abs(shared_parity) < tolerance, True, "single deployment parity is lost")
            expected_power = 2*sum(m for (i, _), m in group.items() if i in even) - 1
            expected_triple = 2*sum(m for (i, j), m in group.items() if (i & 1) == (j >> 1)) - 1
            for budget, block in row["budgets"].items():
                n = int(budget)
                radius = sqrt(2*log(4 / plan["alpha"]) / n)
                check(abs(block["radius"] - radius) < tolerance, True, "repeat calibration radius")
                issued = covered_count = 0
                for trial in block["trials"]:
                    counts = trial["counts"]
                    check(len(counts) == 16 and min(counts) >= 0 and sum(counts) == n, True, "anonymous group counts")
                    power = 2*sum(counts[4*i+j] for i in even for j in addresses)/n - 1
                    triple = 2*sum(counts[4*i+j] for i, j in product(addresses, repeat=2) if (i & 1) == (j >> 1))/n - 1
                    covered = max(abs(power-expected_power), abs(triple-expected_triple)) <= radius
                    orientation = 0 if power <= radius or abs(triple) <= radius else (1 if triple > 0 else -1)
                    bound = 0.5 if not orientation else (1 - rho*sqrt(power-radius))/2
                    risk = (1 - rho*orientation*parity)/2
                    fields = {"pair_power": power, "triple": triple, "risk_bound": bound, "actual_risk": risk,
                              "switched_risk": (1 - rho*orientation*switched)/2,
                              "shared_fault_risk": (1 - rho*orientation*shared_parity)/2}
                    for key, value in fields.items():
                        check(abs(value - trial[key]) < tolerance, True, key)
                    check((trial["covered"], trial["orientation"]), (covered, orientation), "anonymous decision certificate")
                    check(not covered or risk <= bound + tolerance, True, "deployed risk is within certificate")
                    issued += bool(orientation)
                    covered_count += covered
                    examined += 1
                check((block["issued"], block["covered"]), (issued, covered_count), "seeded group certificate totals")
                differences.append(abs(issued - frozen["plants"][name]["scenes"][scene]["budgets"][budget]["issued"]))
        check(plant["forecast_max_fraction_error"], max(differences)/plan["repetitions"], "holdout forecast discrepancy")
    return examined, exact["total_variation"]


def audit_fault_selective_interventions():
    stem = "external-fault-selective-interventions"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "fault-selective protocol")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen fault-selective forecasts")

    def transpose(mask, rows):
        return (rows[0] if mask & 1 else 0) ^ (rows[1] if mask & 2 else 0)

    def compatible(state, bus, drift, task_mask, fault_mask=0):
        selected = {}
        for word in product(range(4), repeat=len(state)):
            signal = tuple(transpose(w, a) for w, a in zip(word, state, strict=True))
            if drift and any(x not in (0, plan["task_mask"]) for x in signal):
                continue
            combined = offset = 0
            for x, w, b in zip(signal, word, bus, strict=True):
                combined ^= x
                offset ^= transpose(w, b)
            if (combined, offset) == (task_mask, fault_mask):
                selected[sum(w << (2*i) for i, w in enumerate(word))] = word
        return selected

    identity, swap = (1, 2), (2, 1)
    baseline = (identity, identity)
    switched = (identity, swap)
    triple = ((3, 2), (1, 3), identity)
    scenarios = {
        "repeat": (baseline, baseline, False, False),
        "upstream_swap": (switched, baseline, False, False),
        "downstream_swap": (switched, switched, False, False),
        "upstream_swap_task_drift": (switched, baseline, True, False),
        "three_routes_task_drift": (triple, (identity,)*3, True, False),
        "three_routes_fault_slip": (triple, (identity,)*3, True, True),
    }
    target = plan["task_mask"]
    invertible = tuple(permutation for permutation in product(range(1, 4), repeat=2) if permutation[0] != permutation[1])
    pairs = tuple(product(invertible, repeat=2))
    check(len(pairs), frozen["exact"]["checked_two_route_pairs"], "all invertible two-read sequences")
    check(not any(compatible(pair, baseline, True, target) for pair in pairs), True, "two routes cannot cancel drift")
    check(set(compatible(triple, (identity,)*3, True, target).values()), {(1, 2, 3)}, "minimal task recovery")
    for fault_mask in (1, 2, 3):
        check(bool(compatible(triple, (identity,)*3, True, 0, fault_mask)), True, "three routes identify fault characters")

    def inverse_spectrum(coefficients, width):
        return [sum((-1)**((w & y).bit_count()) * value for w, value in coefficients.items()) / width
                for y in range(width)]

    def spectra(strengths, scenario):
        state, bus, drift, slipped = scenarios[scenario]
        width = 4**len(state)
        body = (1, *strengths, prod(strengths))
        all_coefficients = {}
        for w in range(width):
            masks = [(w >> (2*i)) & 3 for i in range(len(state))]
            noise = prod(body[transpose(part, frame)] for part, frame in zip(masks, bus, strict=True))
            all_coefficients[w] = -noise if slipped and masks[-1] & 1 else noise
        valid = compatible(state, bus, drift, target)
        signed = {w: all_coefficients[w] for w in valid}
        return signed, inverse_spectrum(signed, width), inverse_spectrum(all_coefficients, width)

    strengths = [1-2*Fraction(*rate) for rate in plan["exact_independent_error"]]
    for scenario, row in frozen["exact"]["cases"].items():
        signed, law, _ = spectra(strengths, scenario)
        w, orientation = row["policy"]
        check((1-sum(map(abs, law)))/2, Fraction(row["exact_minimax_risk"]), "rational minimax risk")
        check((1-orientation*signed.get(w, 0))/2, Fraction(row["frozen_worst_risk"]), "rational frozen risk")

    tolerance = 2e-10
    examined = 0
    for name, row in report["plants"].items():
        disparities = []
        for budget, cases in row["budgets"].items():
            n = int(budget)
            strengths = [float(1-2*symmetric_vote_errors(Decimal(str(d)), n)[n]) for d in row["contrasts"]]
            for scenario, metrics in cases.items():
                predicted = frozen["plants"][name]["budgets"][budget][scenario]
                check(metrics["policy"], predicted["policy"], "frozen fault-selective policy")
                signed, law, noise = spectra(strengths, scenario)
                check(sorted(signed), metrics["compatible_masks"], "all compatible dual masks")
                check(max(abs(a-b) for a, b in zip(law, metrics["signed_law"], strict=True)) < tolerance, True,
                      "independent Fourier inversion of signed law")
                check(max(abs(a-b) for a, b in zip(noise, metrics["noise_law"], strict=True)) < tolerance, True,
                      "independent Fourier inversion of joint noise")
                w, orientation = metrics["policy"]
                retained = 0 if w is None else orientation*signed[w]
                task = row["task_strength"]
                optimum, archived = (1-abs(task)*sum(map(abs, law)))/2, (1-task*retained)/2
                check(abs(optimum-metrics["exact_minimax_risk"]) < tolerance, True, "whole transcript minimax risk")
                check(abs(archived-metrics["frozen_worst_risk"]) < tolerance, True, "frozen product worst risk")
                disparities.append(abs(archived-predicted["frozen_worst_risk"]))
                examined += 1
        check(abs(max(disparities)-row["forecast_max_absolute_risk_error"]) < tolerance, True, "forecast discrepancy")
    return examined, len(pairs)


def audit_discoverable_fault_routing():
    stem = "external-discoverable-fault-routing"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "unknown routing protocol")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "unknown routing predictions")

    squared_bias = Fraction(9, 25)
    exact = frozen["exact"]
    common_law = [(1 + squared_bias*(-1)**(tag ^ x ^ y))/8 for tag, x, y in product(range(2), repeat=3)]
    check(list(map(Fraction, exact["equivalent_without_refresh"])), common_law, "two aliased raw paired laws")
    check(sum(abs(p-Fraction(1, 8)) for p in common_law)/2, Fraction(exact["refresh_total_variation"]),
          "exact full-refresh total variation")
    check(exact["routing"], {"order_a": {"accepted": [57], "first_only": [8, 57]},
                             "order_b": {"accepted": [30], "first_only": [2, 30]},
                             "downstream": {"accepted": [], "first_only": []}}, "exact certified search sets")

    matrices = ((3, 2), (1, 3), (1, 2))
    layouts = {"order_a": (matrices, False), "order_b": (matrices[1:] + matrices[:1], False),
               "downstream": (matrices, True)}
    task = plan["task_mask"]
    width = 64
    characters = [[(-1)**((w & x).bit_count() + (x//width)) for x in range(2*width)]
                  for w in range(width)]

    def translated(mask, matrix):
        return (matrix[0] if mask & 1 else 0) ^ (matrix[1] if mask & 2 else 0)

    def arm_scores(row, total):
        return [sum(c*p for c, p in zip(row, signs, strict=True))/total for signs in characters]

    tolerance = 2e-9
    evaluated = 0
    for name, plant in report["plants"].items():
        n_votes = plan["body_votes_per_cell"]
        body = [float(1-2*symmetric_vote_errors(Decimal(str(x)), n_votes)[n_votes]) for x in plant["contrasts"]]
        partial = (1, *body, prod(body))
        rho = plant["task_strength"]
        kappa = rho * plan["anchor_strength_fraction"]
        differences = []
        for layout, row in plant["layouts"].items():
            matrices, downstream = layouts[layout]
            structural_truth = []
            for w in range(width):
                masks = [(w >> (2*i)) & 3 for i in range(3)]
                state = [translated(a, b) for a, b in zip(masks, matrices, strict=True)]
                nuisance_masks = state if downstream else masks
                nuisance = nuisance_masks[0] ^ nuisance_masks[1] ^ nuisance_masks[2]
                gain = prod(partial[x] for x in nuisance_masks)
                preserves_task = all(x in (0, task) for x in state) and (state[0] ^ state[1] ^ state[2]) == task
                structural_truth.append((gain, preserves_task, nuisance))
            actual_masks = [w for w, (_, retains_task, nuisance) in enumerate(structural_truth) if retains_task and nuisance == 0]
            check(row["valid_masks"], actual_masks, "correct nuisance-cancelling masks")
            expected = [[g*g if use and nuisance & d == 0 else 0 for g, use, nuisance in structural_truth]
                        for d in (1, 2)] + [[g*kappa if use else 0 for g, use, _ in structural_truth]]
            def worst_distance(first, second):
                return max(abs(a-b) for x, y in zip(first, second, strict=True) for a, b in zip(x[1:], y[1:], strict=True))

            check(worst_distance([arm_scores(p, 1) for p in row["laws"]], expected) < tolerance, True,
                  "intervention score law from independent dual constraints")
            for budget, block in row["budgets"].items():
                n = int(budget)
                radius = sqrt(2*log(6*(width-1)/plan["alpha"])/n)
                check(abs(radius-block["radius"]) < tolerance, True, "simultaneous score radius")
                issued = correct = miss = covered_total = 0
                for trial in block["trials"]:
                    for counts in trial["counts"]:
                        check((len(counts), sum(counts), min(counts) >= 0), (128, n, True), "paired and anchor counts")
                    first, second, anchor = observed = [arm_scores(counts, n) for counts in trial["counts"]]
                    covered = worst_distance(observed, expected) <= radius
                    check(trial["covered"], covered, "simultaneous coverage")
                    covered_total += covered
                    for key, arms in (("full", (first, second)), ("one_arm", (first,))):
                        lowers = [min(arm[w] for arm in arms)-radius for w in range(width)]
                        valid = [w for w in range(1, width) if lowers[w] > 0 and abs(anchor[w]) > radius]
                        chosen = max(valid, key=lowers.__getitem__, default=None)
                        orientation, bound, risk = 0, 0.5, 0.5
                        if chosen is not None:
                            orientation = 1 if anchor[chosen] > 0 else -1
                            bound = (1-rho*sqrt(lowers[chosen]))/2
                            gain, task_compatible, nuisance = structural_truth[chosen]
                            signed = orientation*gain if task_compatible and nuisance == 0 else -abs(gain)
                            risk = (1-rho*signed)/2
                        outcome = trial[key]
                        check((outcome["mask"], outcome["orientation"]), (chosen, orientation), key)
                        check(max(abs(bound-outcome["risk_bound"]), abs(risk-outcome["worst_risk"])) < tolerance, True,
                              "independent deployment risk and certificate")
                        if key == "full":
                            check(not covered or risk <= bound+tolerance, True, "covered full certificate is sound")
                            issued += chosen is not None
                            correct += risk < 0.5-1e-12
                        else:
                            miss += risk > 0.5+1e-12
                    evaluated += 1
                check((block["issued"], block["correct"], block["covered"], block["one_arm_worse"]),
                      (issued, correct, covered_total, miss), "unknown routing outcomes")
                forecast = frozen["plants"][name]["layouts"][layout]["budgets"][budget]["issued"]
                differences.append(abs(issued-forecast)/plan["repetitions"])
        check(max(differences), plant["forecast_max_fraction_error"], "certification fraction forecast")
    return evaluated, exact["refresh_total_variation"]


def audit_observable_refresh_coverage():
    stem = "external-observable-refresh-coverage"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "coverage witness protocol")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen coverage forecasts")

    def character(w, x):
        return (-1)**((w & x).bit_count())

    exact = frozen["exact"]
    noise = list(map(Fraction, exact["noise"]))
    amplitude = Fraction(*plan["exact_basis_noise_amplitude"])
    check([sum(p*character(j, x) for x, p in enumerate(noise)) for j in range(8)],
          [1, amplitude, amplitude, 0, amplitude, 0, 0, 0], "basis-only witness spectrum")
    check(exact["plane"], [x for x in range(8) if x.bit_count() % 2 == 0], "exact missing subspace")
    assignments = [w for w in product((1, 2, 4), repeat=3) if len(set(w)) == 3]
    total = sum(abs(sum(prod(character(w, x) for w, x in zip(frequencies, outcome, strict=True))
                        for frequencies in assignments)) for outcome in product(range(8), repeat=3))
    check(list(map(Fraction, exact["total_variation"])), [0, 0, amplitude**3 * total / (2*8**3)],
          "full joint law distances from inverse Walsh expansion")

    decoders = [((0,), {1, 2, 3}), ((0, 1), {2}), ((0, 2), {1}), ((0, 3), {3}), ((0, 1, 2, 3), set())]
    registered = ((1, 0), (2, 0), (1, 2), (1, 1), (2, 2))
    response_rows = [tuple(character(a, i)*character(b, j) for i, j in product(range(4), repeat=2))
                     for a, b in registered]
    shock = [Fraction(*v) for v in plan["parity_erasure"]]
    attenuation = [sum(p*character(w, x) for x, p in enumerate(shock)) for w in range(4)]
    tolerance = 2e-9
    n_checks = 0
    for name, plant in report["plants"].items():
        kernels = []
        for mode in ("refresh", "deployment"):
            votes = plan["witness_votes"][mode]
            diagonal = [float(1-2*symmetric_vote_errors(Decimal(str(d)), votes)[votes]) for d in plant["contrasts"]]
            strengths = (1, *diagonal, prod(diagonal))
            translation = plan["deployment_noise_translation"] if mode == "deployment" else 0
            kernels.append([a*g*character(w, translation) for w, (a, g) in enumerate(zip(attenuation, strengths, strict=True))])
        differences = []
        for label, case in plant["phases"].items():
            expected = []
            effective = [frozenset(words) for words in case["effective"]]
            physical = [frozenset(words) for words in case["physical"]]
            if label == "shared_witness_offset":
                check(frozenset(x ^ y for x, y in product(physical[0], (0, 1))), effective[0], "common offset alias")
            elif label == "projected_witness":
                check([frozenset(x & 1 for x in words) for words in physical], effective, "projected witness alias")
            else:
                check(effective, physical, "clean witness is faithful")
            for words, spectrum, archived in zip(effective, kernels, case["laws"], strict=True):
                coefficients = {(a, b): spectrum[a]*spectrum[b] if all(character(a ^ b, x) == 1 for x in words) else 0
                                for a, b in product(range(4), repeat=2)}
                distribution = [sum(p*character(a, i)*character(b, j) for (a, b), p in coefficients.items())/16
                                for i, j in product(range(4), repeat=2)]
                check(max(abs(x-y) for x, y in zip(distribution, archived, strict=True)) < tolerance, True,
                      "independent reconstruction of both witness laws")
                expected.append([coefficients[pair] for pair in registered])
            for budget, block in case["budgets"].items():
                n = int(budget)
                radius = sqrt(2*log(20/plan["alpha"])/n)
                check(abs(radius-block["radius"]) < tolerance, True, "witness concentration radius")
                outcomes = Counter()
                coverage_count = 0
                for trial in block["trials"]:
                    possibilities = []
                    covers = True
                    for counts, truth in zip(trial["counts"], expected, strict=True):
                        check((len(counts), sum(counts), min(counts) >= 0), (16, n, True), "anonymous witness counts")
                        estimates = [sum(c*sign for c, sign in zip(counts, row, strict=True))/n for row in response_rows]
                        covers &= max(abs(x-y) for x, y in zip(estimates, truth, strict=True)) <= radius
                        second_moments = [max(0, x-radius) for x in estimates[3:]]
                        squared_lower = [*second_moments, prod(second_moments)]
                        required = {j for j in range(1, 4) if abs(estimates[j-1]) > radius}
                        forbidden = {j for j in range(1, 4) if (abs(estimates[j-1])+radius)**2 < squared_lower[j-1]}
                        possibilities.append([list(words) for words, invariants in decoders
                                              if required <= invariants and not forbidden & invariants])
                    check((trial["possible"], trial["intervals_cover"]), (possibilities, covers), "retained witness subspaces")
                    results = {frozenset(v) <= frozenset(h) for h, v in product(*possibilities)}
                    verdict = "covered" if results == {True} else ("gap" if results == {False} else "unknown")
                    check(trial["verdict"], verdict, "coverage classification")
                    check(not covers or verdict == "unknown" or (verdict == "covered") == (effective[1] <= effective[0]),
                          True, "effective coverage certificate is valid")
                    outcomes[verdict] += 1
                    coverage_count += covers
                    n_checks += 1
                for verdict, count in block["verdicts"].items():
                    check(outcomes[verdict], count, "verdict totals")
                    prediction = frozen["plants"][name]["phases"][label]["budgets"][budget]["verdicts"][verdict]
                    differences.append(abs(count-prediction)/plan["repetitions"])
                check(block["intervals_cover"], coverage_count, "joint confidence coverage")
                check(block["false_physical_cover"], outcomes["covered"] * (not physical[1] <= physical[0]),
                      "all apparent physical false positives retained")
        check(max(differences), plant["forecast_max_fraction_error"], "frozen verdict forecast discrepancy")
    return n_checks, exact["total_variation"]


def audit_joint_witness_design():
    stem = "external-joint-witness-design"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "joint witness protocol")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen joint witness forecasts")
    errors = [Fraction(*p) for p in plan["exact_flip_rates"]]
    bias = [1-2*e for e in errors]
    exact = frozen["exact"]
    check({key: [Fraction(x) for x in val] for key, val in exact["total_variation"].items()},
          {"direct_pairs": [0, 0, 0], "triple": [prod(bias)/2], "mixed_pairs": [0, 0, bias[0]*bias[2]/2]},
          "total variation from independent conditional likelihood differences")
    check(sorted(x for a, b in exact["rank_two_four_dimensional_cover"] for x in (a,b,a ^ b)), list(range(1, 16)),
          "five two-dimensional subspaces partition nonzero frequencies")

    words = frozenset(range(8))

    def span(generators):
        vectors = {0}
        for g in generators:
            vectors |= {x ^ g for x in vectors}
        return frozenset(vectors)

    spaces = sorted({span(basis) for basis in product(words, repeat=3)}, key=lambda s: sum(2**x for x in s))
    check(len(spaces), 16, "all subspaces from generator triples")
    annihilators = {space: {w for w in words if all((w & x).bit_count() % 2 == 0 for x in space)} for space in spaces}
    designs = {}
    for family in ("direct_pairs", "mixed_pairs", "triple"):
        packets = []
        for rows in plan[family]:
            masks = tuple(tuple(i for i in range(len(rows)) if ((selection >> i) & 1)) for selection in range(1, 2**len(rows)))
            frequencies = []
            for indices in masks:
                w = 0
                for i in indices:
                    w ^= rows[i]
                frequencies.append(w)
            points = tuple(product(range(4), repeat=len(rows)))
            features = [tuple((-1)**sum(vox[i] % 2 for i in indices) for vox in points) for indices in masks]
            features += [tuple(1 if vox[i] in (0, 3) else -1 for vox in points) for i in range(len(rows))]
            packets.append((masks, frequencies, features, [w.bit_length()-1 for w in rows]))
        designs[family] = packets
        union = {w for _, directions, _, _ in packets for w in directions}
        check(union, set(range(1, 7 if family == "direct_pairs" else 8)), "available packet characters")

    def scores(row, features, denominator):
        return [sum(a*b for a, b in zip(row, channel, strict=True))/denominator for channel in features]

    tolerance = 3e-9
    evaluated = 0
    for name, plant in report["plants"].items():
        n_votes = plan["votes_per_bank"]
        biases = [float(1 - 2*symmetric_vote_errors(Decimal(str(x)), n_votes)[n_votes]) for x in plant["contrasts"]]
        differences = []
        for scene, row in plant["scenes"].items():
            packets = designs[row["family"]]
            actual_support = frozenset(row["effective_refresh"])
            true_coverage = frozenset(row["physical_refresh"]) == words
            expected = []
            for support, laws in zip((actual_support, words), row["laws"], strict=True):
                phase = []
                for (masks, frequencies, features, banks), law in zip(packets, laws, strict=True):
                    confidence = [biases[j] for j in banks]
                    signal = [prod(confidence[i] for i in indices) if w in annihilators[support] else 0
                              for indices, w in zip(masks, frequencies, strict=True)]
                    phase.append(signal + [x*x for x in confidence])
                    check(max(abs(x-y) for x, y in zip(scores(law, features, 1), phase[-1], strict=True)) < tolerance,
                          True, "packet score laws from independent character calculation")
                expected.append(phase)
            for budget, block in row["budgets"].items():
                n = int(budget)
                radius = sqrt(2*log(4*sum(len(features) for _, _, features, _ in packets)/plan["alpha"])/n)
                check(abs(radius - block["radius"]) < tolerance, True, "packet confidence radius")
                counts_by_result = Counter()
                covered_count = 0
                for trial in block["trials"]:
                    possible = []
                    covered = True
                    for table, phase in zip(trial["counts"], expected, strict=True):
                        required, forbidden = set(), set()
                        for counts, truth, (masks, frequencies, features, _) in zip(table, phase, packets, strict=True):
                            check((sum(counts), min(counts) >= 0), (n, True), "packet histogram")
                            observed = scores(counts, features, n)
                            covered &= max(abs(e-t) for e, t in zip(observed, truth, strict=True)) <= radius
                            gains = [max(0, a-radius) for a in observed[len(frequencies):]]
                            for w, indices, moment in zip(frequencies, masks, observed[:len(frequencies)], strict=True):
                                if abs(moment) > radius:
                                    required.add(w)
                                if (abs(moment)+radius)**2 < prod(gains[i] for i in indices):
                                    forbidden.add(w)
                        possible.append([list(sorted(s)) for s in spaces
                                         if required <= annihilators[s] and not forbidden & annihilators[s]])
                    outcomes = {set(b) <= set(a) for a, b in product(*possible)}
                    verdict = "covered" if outcomes == {True} else ("gap" if outcomes == {False} else "unknown")
                    check((trial["verdict"], trial["possible"], trial["intervals_cover"]), (verdict, possible, covered),
                          "independent joint packet decision")
                    check(not covered or verdict == "unknown" or (verdict == "covered") == (actual_support == words),
                          True, "covered witness decision")
                    counts_by_result[verdict] += 1
                    covered_count += covered
                    evaluated += 1
                check(block["intervals_cover"], covered_count, "packet confidence coverage")
                check(block["false_physical_cover"], counts_by_result["covered"] * (not true_coverage),
                      "all wrong physical interpretations retained")
                for verdict, count in block["verdicts"].items():
                    check(count, counts_by_result[verdict], "packet verdict count")
                    prediction = frozen["plants"][name]["scenes"][scene]["budgets"][budget]["verdicts"][verdict]
                    differences.append(abs(count-prediction)/plan["repetitions"])
        check(max(differences), plant["forecast_max_fraction_error"], "joint witness forecast discrepancy")
    return evaluated, exact["total_variation"]


def audit_hardware_leak_clock_alignment():
    stem = "hardware-leak-clock-alignment"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_predictions = (ROOT / f"results/{stem}-predictions.json").read_bytes()
    plan, predictions = map(json.loads, (raw_plan, raw_predictions))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(predictions["protocol_sha256"], sha256(raw_plan).hexdigest(), "hardware timing protocol")
    check(report["prediction_sha256"], sha256(raw_predictions).hexdigest(), "meter score follows frozen clocks")
    raw_model = (ROOT / plan["frozen_calibration"]).read_bytes()
    check(predictions["calibration_sha256"], sha256(raw_model).hexdigest(), "frozen local detector")
    prior = json.loads((ROOT / plan["source_protocol"]).read_bytes())
    fitted = json.loads(raw_model)
    c_left, c_right, p_left, _ = fitted["model"]["coefficients"]
    model_delay = fitted["model"]["lag"]
    window = prior["median_window_seconds"]
    thresholds = [x-1e-13 for x in fitted["thresholds"]["local"]]
    heights = {t: row for t, *row in predictions["source_heights"]}
    commands = {t: row for t, *row in predictions["source_pump_inputs"]}
    seconds = predictions["target_seconds"]
    onsets = report["meter_onsets"]
    consensus_latency = plan["correction_bound_seconds"]

    def signed_root(x):
        return sqrt(x) if x >= 0 else -sqrt(-x)

    def clock_mask(sensor, delay):
        return tuple(delay if sensor == i else 0 for i in (1, 2, 3))

    def reconstructed(t, offsets):
        values = [[], []]
        for end in range(t-window+1, t+1):
            previous = [heights[end-1+d][i] for i, d in enumerate(offsets)]
            change = [heights[end+d][i]-previous[i] for i, d in enumerate(offsets)]
            left = c_left * signed_root(previous[1]-previous[0])
            right = c_right * signed_root(previous[1]-previous[2])
            pump = commands[end-1-model_delay]
            values[0].append(left + p_left*pump[0] - change[0])
            values[1].append(-left-right-change[1])
        return sum(1 << i for i, scores in enumerate(values) if median(scores) >= thresholds[i])

    aligned = predictions["aligned_masks"]
    check([reconstructed(t, (0, 0, 0)) for t in seconds], aligned, "physical zero-delay prediction")
    for case, row in predictions["raw_pressure"].items():
        _, sensor, delay = case.split("_")
        check([reconstructed(t, clock_mask(int(sensor), -int(delay))) for t in seconds], row, "raw pressure delays")
    for d, row in predictions["downstream"].items():
        check([(x & 1) | (reconstructed(t-int(d), (0, 0, 0)) & 2) for t, x in zip(seconds, aligned, strict=True)],
              row, "delay confined to tank 2 decision score")

    def score(masks, metrics, latency):
        issued = {t: int(m) for t, m in zip(seconds, masks, strict=True) if m is not None}
        label = {t: sum(1 << i for i, at in enumerate(onsets) if t >= at) for t in seconds}
        correct = sum(label[t] == m for t, m in issued.items())
        check((metrics["seconds"], metrics["issued"], metrics["correct"], metrics["incorrect"]),
              (len(seconds), len(issued), correct, len(issued)-correct), "exact mask totals")
        check(metrics["coverage"], round(len(issued)/len(seconds), 12), "measured coverage")
        check(metrics["issued_exact_accuracy"], round(correct/len(issued), 12) if issued else None, "issued accuracy")
        for j, detail in enumerate(metrics["tanks"]):
            flag = 1 << j
            needed = prior["alarm_confirmation_seconds"]
            alarm = next((t for t in seconds if all(issued.get(t-d, 0) & flag for d in range(needed))), None)
            check(detail["target_alarm_second"], alarm, "first confirmed pressure alarm")
            released = alarm+latency if alarm is not None else None
            check(detail["release_alarm_second"], released, "physical buffered release time")
            check(detail["release_alarm_minus_meter_seconds"], None if released is None else released-onsets[j],
                  "released alarm delay against independent meter")
            positives = [bool(m & flag) for t, m in issued.items() if label[t] & flag]
            negatives = [not bool(m & flag) for t, m in issued.items() if not label[t] & flag]
            accuracy = round((mean(positives)+mean(negatives))/2, 12) if positives and negatives else None
            check(detail["balanced_accuracy"], accuracy, "meter-based balanced accuracy")
            check(detail["pre_onset_flag_fraction"], round(1-mean(negatives), 12) if negatives else None, "pre-onset errors")

    score(aligned, report["aligned"], 0)
    for family in ("raw_pressure", "downstream"):
        for case, row in predictions[family].items():
            score(row, report[family][case], 0)
    n_trajectories = 0
    for name, row in predictions["consensus"].items():
        injected = clock_mask(row["case"]["sensor"], -row["case"]["delay"])
        possible = []
        for (sensor, d), saved in zip(predictions["corrections"], row["candidate_masks"], strict=True):
            combined = tuple(a+b for a, b in zip(injected, clock_mask(sensor, d), strict=True))
            candidate = [reconstructed(t, combined) for t in seconds]
            check(candidate, saved, "independent reconstruction under each pressure clock hypothesis")
            possible.append(candidate)
            n_trajectories += 1
        accepted = [next(iter(labels)) if len(labels) == 1 else None for labels in map(set, zip(*possible, strict=True))]
        check(accepted, row["issued_masks"], "exact buffered agreement")
        score(accepted, report["consensus"][name], consensus_latency)
        check(report["consensus"][name]["issued_aligned_disagreements"],
              sum(a is not None and a != b for a, b in zip(accepted, aligned, strict=True)), "unexpected aligned disagreements")
    return len(seconds), n_trajectories


def audit_hardware_leak_clock_receipts():
    stem = "hardware-leak-clock-receipts"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-predictions.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    raw_previous = (ROOT / plan["alignment_predictions"]).read_bytes()
    previous = json.loads(raw_previous)
    check(frozen["alignment_prediction_sha256"], sha256(raw_previous).hexdigest(), "predictions use the archived clock paths")
    check(frozen["protocol_sha256"], sha256(raw_plan).hexdigest(), "sparse clock protocol")
    check(report["prediction_sha256"], sha256(raw_frozen).hexdigest(), "meter scores follow frozen receipt decisions")
    alignment = json.loads((ROOT / plan["alignment_protocol"]).read_bytes())
    previous_result = json.loads((ROOT / plan["alignment_report"]).read_bytes())
    prior = json.loads((ROOT / alignment["source_protocol"]).read_bytes())
    seconds = previous["target_seconds"]
    check(frozen["target_seconds"], seconds, "same hardware target seconds")
    check(frozen["clock_origin"], previous["clock_origin"], "same capture-clock origin")
    check(report["meter_onsets"], previous_result["meter_onsets"], "same independent meter labels")
    for clock in frozen["clock_fields"].values():
        check([row["measurement_second"] for row in clock["anchors"]], plan["capture_seconds"], "actual source measurement tags")
        check(all(row["measurement_second"] != row["loop_second"] or row["measurement_fraction"] != row["loop_fraction"]
                  for row in clock["anchors"]), True, "distinct original clock fields at receipt rows")

    horizon = alignment["correction_bound_seconds"]
    budget = plan["receipt_mismatch_budget"]
    # Each clock hypothesis induces one predicted tag delay per receipt identity.
    hypotheses = previous["corrections"]
    vectors = [(tuple(d if bank == i else 0 for i in (1, 2, 3)), d) for bank, d in hypotheses]
    width = len(plan["capture_seconds"])
    distance = min(width*sum(a != b for a, b in zip(x, y, strict=True)) for (x, _), (y, _) in combinations(vectors, 2))
    check(distance, 3, "three receipt slots per sensor give distance three")
    truth = [sum(1 << i for i, onset in enumerate(report["meter_onsets"]) if t >= onset) for t in seconds]
    cases = 0
    for name, scenario in frozen["scenarios"].items():
        source = previous["consensus"][scenario["input_case"]]
        delayed, delay = source["case"]["sensor"], source["case"]["delay"]
        expected_receipts = []
        for sensor, t in product((1, 2, 3), plan["capture_seconds"]):
            arrived = t + (delay if sensor == delayed else 0)
            wrong = plan["single_bad_receipt"]
            if name == "co_shifted_source_clock":
                reading = arrived
            elif name == "one_bad_receipt" and (sensor, t) == (wrong["sensor"], wrong["capture_second"]):
                reading = arrived-wrong["reported_delay"]
            else:
                reading = t
            expected_receipts.append((sensor, arrived, reading))
        actual = [(r["sensor"], r["arrival"], r["source_tag"]) for r in scenario["receipts"]]
        check(sorted(actual), sorted(expected_receipts), "all sparse receipt data")
        possible = {}
        for receiver in range(min(seconds[0], min(arrival for _, arrival, _ in actual)), seconds[-1]+horizon+1):
            receipts_now = [(sensor-1, end-start) for sensor, end, start in actual if end <= receiver]
            possible[str(receiver)] = [i for i, (clock, _) in enumerate(vectors)
                                       if sum(clock[sensor] != value for sensor, value in receipts_now) <= budget]
        check(scenario["viable_at_receiver"], possible, "incremental receipt filtering from scratch")
        projected = []
        for column, t in enumerate(seconds):
            candidates = [possible[str(r)] for r in range(t, t+horizon+1)]
            first = next(((r, tuple({source["candidate_masks"][i][column] for i in opts}))
                          for r, opts in enumerate(candidates, t)
                          if opts and all(t+vectors[i][1] <= r for i in opts)
                          and len({source["candidate_masks"][i][column] for i in opts}) == 1), None)
            if first is None:
                projected.append({"mask": None, "release": None, "status": "contradiction" if [] in candidates else "ambiguous"})
            else:
                projected.append({"mask": first[1][0], "release": first[0], "status": "issued"})
        check(scenario["calls"], projected, "earliest feasible release per target")
        row = report["scenarios"][name]
        counts = [(p["mask"], y, x) for p, y, x in zip(projected, truth, previous["aligned_masks"], strict=True)
                  if p["mask"] is not None]
        correct = sum(p == y for p, y, _ in counts)
        check((row["issued"], row["correct"], row["incorrect"], row["issued_aligned_disagreements"]),
              (len(counts), correct, len(counts)-correct, sum(p != y for p, _, y in counts)), "frozen receipt case scores")
        check(row["first_empty_receiver_second"], min((int(t) for t, witnesses in possible.items() if not witnesses), default=None),
              "first impossible clock")
        waiting = [p["release"]-t for t, p in zip(seconds, projected, strict=True) if p["release"] is not None]
        check(row["mean_release_lag_seconds"], round(mean(waiting), 12) if waiting else None, "actual wait before issue")
        by_time = dict(zip(seconds, projected, strict=True))
        for bank, alarm in enumerate(row["tanks"]):
            flag = 1 << bank
            length = prior["alarm_confirmation_seconds"]
            fire = []
            for t in seconds:
                run = [by_time.get(t-back) for back in range(length)]
                if all(p and p["mask"] is not None and p["mask"] & flag for p in run):
                    fire.append((max(p["release"] for p in run), t))
            check((alarm["release_alarm_second"], alarm["target_alarm_second"]), min(fire, default=(None, None)),
                  "alarms use physical release order across five flagged target seconds")
        cases += len(projected)
    return cases, distance


def audit_active_clock_marker():
    stem = "external-active-clock-marker"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, calibration = map(json.loads, (raw_plan, raw_calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((calibration["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "active time marker protocol")
    check(report["calibration_sha256"], sha256(raw_calibration).hexdigest(), "frozen time marker calibration")
    length = plan["ticks"] + 1
    examined = 0
    tolerance = 2e-10
    for name, plant in report["plants"].items():
        frozen = calibration["plants"][name]
        scale = plant["sensor_scale"]
        check(scale, frozen["sensor_scale"], "unchanged sensor scale at holdout")
        check(max(abs(x) for pair in frozen["progress"] for path in pair for x in path), scale,
              "normalization set by maximum calibration progress")
        forecasts = []
        for label, scene in plant["scenarios"].items():
            scenario = plan["cases"][label]
            common = scenario["common_physical_delay"]
            extra = scenario["report_delay"] + scenario["differential_physical_delay"]
            expected = []
            for bank, delay in enumerate((common, common+extra)):
                total = [0.0]*length
                for pair, archived in zip(plant["progress"], scene["probabilities"][bank], strict=True):
                    for label_id in (0, 1):
                        sign = (-1, 1)[label_id]
                        true_path = pair[label_id if label != "unexcited" else 0]
                        for t in range(length):
                            value = 0 if t <= delay else tanh(true_path[t-delay-1]/scale)
                            check(abs((1+sign*value)/2-archived[label_id][t]) < tolerance, True,
                                  "raw marker potential for each reset and actuation")
                            total[t] += sign*value
                expected.append([x/(2*len(plant["progress"])) for x in total])
            check(all(abs(a-b) < tolerance for x, y in zip(scene["signed_means"], expected, strict=True)
                      for a, b in zip(x, y, strict=True)), True, "signed actuation moments")
            for budget, row in scene["budgets"].items():
                n = int(budget)
                radius = sqrt(2*log(4*length/plan["alpha"])/n)
                check(abs(radius-row["radius"]) < tolerance, True, "simultaneous marker intervals")
                covered_count = 0
                outcomes = Counter()
                for trial in row["tests"]:
                    check((len(trial["allocation"]), sum(trial["allocation"]), min(trial["allocation"]) >= 0),
                          (2*len(plant["progress"]), n, True), "shared reset and actuation counts")
                    observed = []
                    for positive in trial["signed_positive_counts"]:
                        check(len(positive) == length and all(0 <= x <= n for x in positive), True, "raw signed count domain")
                        observed.append([(2*x-n)/n for x in positive])
                    covered = all(abs(a-b) <= radius for x, y in zip(observed, expected, strict=True)
                                  for a, b in zip(x, y, strict=True))
                    first, second = ([(m-radius, m+radius) for m in path] for path in observed)
                    delays = []
                    for d in plan["candidate_report_delays"]:
                        translated = [(0, 0)]*d + first[:length-d]
                        if all(max(a, c) <= min(b, e) for (a, b), (c, e) in zip(second, translated, strict=True)):
                            delays.append(d)
                    released = delays[0] if len(delays) == 1 else None
                    check((trial["covered"], trial["compatible"], trial["issued_report_delay"]), (covered, delays, released),
                          "shift compatibility via independent interval intersections")
                    if label != "differential_physical_alias" and covered:
                        check(scenario["report_delay"] in delays, True, "honest marker retains true report delay")
                    covered_count += covered
                    outcomes[released] += 1
                    examined += 1
                issued = sum(outcomes.values())-outcomes[None]
                check((row["issued"], row["correct_reports"], row["covered"], row["induced_two_tick_false_reports"]),
                      (issued, outcomes[scenario["report_delay"]], covered_count,
                       outcomes[2] if scenario["report_delay"] != 2 else 0), "marker validation counts")
                forecasts.append(abs(issued-frozen["scenarios"][label]["budgets"][budget]["issued"])/plan["repetitions"])
        scenarios = plant["scenarios"]
        check(scenarios["shared_physical"]["probabilities"][1], scenarios["report"]["probabilities"][1], "single-bank alias")
        check(scenarios["differential_physical_alias"]["probabilities"], scenarios["report"]["probabilities"], "two-bank alias")
        check(plant["forecast_max_fraction_error"], max(forecasts), "marker issuance forecast discrepancies")
    return examined


def audit_clock_crossover():
    stem = "external-clock-crossover"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_frozen = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_frozen))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "crossover protocol")
    check(sha256(raw_frozen).hexdigest(), report["calibration_sha256"], "frozen crossover forecast")
    bound = plan["max_relative_lag"]
    length = plan["ticks"]+1
    observations = 0
    for name, plant in report["plants"].items():
        scale = plant["scale"]
        check(scale, frozen["plants"][name]["scale"], "archived sensor scale")
        differences = []
        for label, scene in plant["scenarios"].items():
            specifications = plan["cases"][label]
            path_delays, receiver_delays = specifications["physical"], specifications["receiver"]
            check(scene["truth"], [path_delays[1]-path_delays[0], receiver_delays[1]-receiver_delays[0]], "causal lags")
            true_means = []
            for a, (assignment, bank_laws) in enumerate(zip(plan["assignments"], scene["laws"], strict=True)):
                means = []
                for receiver, (path, bank) in enumerate(zip(assignment, bank_laws, strict=True)):
                    lag = path_delays[path] + receiver_delays[receiver] + specifications["start"][a]
                    lag += specifications["interaction"][path][receiver]
                    check(scene["arrivals"][a][receiver], lag, "physical marker timing")
                    potential = [[] for _ in range(length)]
                    for reset, progress in enumerate(plant["progress"]):
                        for mode, response in enumerate(progress):
                            for tick, pool in enumerate(potential):
                                m = 0 if tick <= lag else (2*mode-1)*tanh(response[tick-lag-1]/scale)
                                pool.append(m)
                                check(abs((1+m)/2-bank[reset][mode][tick]) < 4e-11, True, "raw two-receiver law")
                    means.append([mean(pool) for pool in potential])
                true_means.append(means)
            for budget, block in scene["budgets"].items():
                n = int(budget)
                radius = sqrt(2*log(16*length/plan["alpha"])/n)
                check(abs(radius-block["radius"]) < 2e-12, True, "simultaneous coverage across all assignments")
                counted = {test: Counter() for test in ("crossed", "full")}
                coverage_count = 0
                for row in block["trials"]:
                    check([sum(counts) for counts in row["allocation"]], [n]*4, "shared trial allocation")
                    shifts = []
                    covered = True
                    for pair, reference in zip(row["signed_positive_counts"], true_means, strict=True):
                        observed = [[(2*count-n)/n for count in bank] for bank in pair]
                        covered &= all(abs(x-y) <= radius for p, q in zip(observed, reference, strict=True)
                                       for x, y in zip(p, q, strict=True))
                        intervals = [[(x-radius, x+radius) for x in bank] for bank in observed]
                        compatible_shifts = []
                        for d in range(-bound, bound+1):
                            early, late = intervals if d >= 0 else intervals[::-1]
                            step = abs(d)
                            translated = [(0, 0)]*step + early[:length-step]
                            if all(max(a, c) <= min(b, e) for (a,b), (c,e) in zip(late, translated, strict=True)):
                                compatible_shifts.append(d)
                        shifts.append(compatible_shifts)
                    check((shifts,covered), (row["relative_sets"], row["covered"]), "independent interval shift reconstruction")
                    coverage_count += covered
                    paired = []
                    for forward, reverse in product(*shifts[:2]):
                        if (forward+reverse) % 2 == 0:
                            paired.append([(forward-reverse)//2, (forward+reverse)//2])
                    aligned = [v for v in paired if v[1] in shifts[2] and v[1] in shifts[3]]
                    for test, result in (("crossed", paired), ("full", aligned)):
                        kept = sorted(result)
                        check(kept, row[test], "paired integer differences via inverse matrix")
                        status = "rejected" if not kept else "unresolved"
                        if len(kept) == 1:
                            status = "correct" if kept[0] == scene["truth"] else "false"
                        counted[test][status] += 1
                    observations += 1
                check(coverage_count, block["covered"], "crossover simultaneous coverage")
                for test, outcomes in block["outcomes"].items():
                    for status, count in outcomes.items():
                        check(count, counted[test][status], "audited crossover outcomes")
                        prediction = frozen["plants"][name]["scenarios"][label]["budgets"][budget]["outcomes"][test][status]
                        differences.append(abs(count-prediction)/plan["repetitions"])
        cases = plant["scenarios"]
        check(cases["hidden_interaction"]["laws"][:2], cases["stable_both"]["laws"][:2], "two crossed assignments alias exactly")
        check(cases["common_receiver_physical_lag"]["laws"], cases["stable_both"]["laws"], "all four assignments alias exactly")
        check(max(differences), plant["forecast_max_fraction_error"], "forecast comparison")
    return observations


def audit_clock_boundary_taps():
    stem = "external-clock-boundary-taps"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    raw_calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (raw_plan, raw_calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    digest = sha256(raw_plan).hexdigest()
    check((frozen["protocol_sha256"], report["protocol_sha256"]), (digest, digest), "physical boundary timing protocol")
    check(sha256(raw_calibration).hexdigest(), report["calibration_sha256"], "boundary-tap calibration archive")
    m = len(plan["tap_lag"])
    edges = tuple(product(range(2), range(2, 2+m)))
    cuts = []
    for mask in range(1 << m):
        side = {0} | {i+2 for i in range(m) if mask & (1 << i)}
        cuts.append({e for e in edges if (e[0] in side) != (e[1] in side)})
    check(min(map(len, cuts)), m, "inter-receiver minimum cut")
    check({e for e in edges if e[0] == 1} in cuts, True, "coherent fault covers an identifying cut")

    bound, fault = plan["relative_bound"], plan["fault_budget"]
    length = plan["ticks"]+1
    measured = 0
    for model, plant in report["plants"].items():
        check(plant["scale"], frozen["plants"][model]["scale"], "fixed sensor gain")
        discrepancies = []
        for name, case in plant["cases"].items():
            means = [[[mean(2*p-1 for reset in bank for p in (reset[0][t], reset[1][t])) for t in range(length)]
                      for bank in pair] for pair in case["laws"]]
            for budget, block in case["budgets"].items():
                n = int(budget)
                radius = sqrt(2*log(8*m*length/plan["alpha"])/n)
                check(abs(radius-block["radius"]) < 2e-12, True, "simultaneous marker radius")
                aggregate = {key: Counter() for key in ("two", "full")}
                cover_count = 0
                for entry in block["trials"]:
                    check([sum(row) for row in entry["allocation"]], [n]*(2*m), "shared gain groups per edge")
                    options = []
                    covered = True
                    for observed, known in zip(entry["signed_positive_counts"], means, strict=True):
                        values = [[(2*x-n)/n for x in counts] for counts in observed]
                        covered &= all(abs(x-y) <= radius for a, b in zip(values, known, strict=True)
                                       for x, y in zip(a, b, strict=True))
                        intervals = [[(x-radius, x+radius) for x in bank] for bank in values]
                        valid = []
                        for d in range(-bound, bound+1):
                            early, late = intervals if d >= 0 else intervals[::-1]
                            step = abs(d)
                            shifted = [(0, 0)]*step + early[:length-step]
                            if all(max(w, y) <= min(x, z) for (w, x), (y, z) in zip(shifted, late, strict=True)):
                                valid.append(d)
                        options.append(valid)
                    check((covered, options), (entry["covered"], entry["edge_options"]), "paired timing intervals")
                    cover_count += covered
                    for key, taps in (("two", 2), ("full", m)):
                        possible = set()
                        available = options[:taps]+options[m:m+taps]
                        for drop in (set(v) for k in range(fault+1) for v in combinations(range(2*taps), k)):
                            for d in range(-2*bound, 2*bound+1):
                                consistent = True
                                for tap in range(taps):
                                    g = [{(d if j >= taps else 0)-w for w in available[j]}
                                         for j in (tap, taps+tap) if j not in drop]
                                    consistent &= not g or bool(set.intersection(*g))
                                if consistent:
                                    possible.add(d)
                        check(sorted(possible), entry[key], "enum of allowed edge deletions and tap delays")
                        if len(possible) == 1:
                            status = "correct" if case["truth"] in possible else "false"
                        else:
                            status = "unresolved" if possible else "rejected"
                        aggregate[key][status] += 1
                    measured += 1
                check(cover_count, block["covered"], "coverage count")
                for key, outcomes in block["outcomes"].items():
                    for status, count in outcomes.items():
                        check(count, aggregate[key][status], "boundary timing score")
                        pred = frozen["plants"][model]["cases"][name]["budgets"][budget]["outcomes"][key][status]
                        discrepancies.append(abs(count-pred)/plan["repetitions"])
        cases = plant["cases"]
        pick = (0, 1, m, m+1)
        check([cases["one_bad_edge"]["laws"][i] for i in pick], [cases["two_tap_alternative"]["laws"][i] for i in pick],
              "raw two-tap alias")
        check(cases["coherent_receiver_failure"]["laws"], cases["healthy_alternative"]["laws"], "raw coherent-fault alias")
        check(plant["forecast_max_fraction_error"], max(discrepancies), "frozen boundary forecast")
    return measured, m


def audit_second_order_controlled_certification():
    stem = "second-order-controlled-certification"
    raw_plan = (ROOT / f"experiments/{stem}.json").read_bytes()
    plan = json.loads(raw_plan)
    result = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(result["protocol_sha256"], sha256(raw_plan).hexdigest(), "controlled dispersion protocol")
    horizon, cutoff = plan["exact_short_horizon"], plan["exact_short_likelihood_threshold_bits"]
    rate = Fraction(*plan["common_information_bits_per_tick"])
    audited = 0
    for model, raw in plan["models"].items():
        actions = [{(t, s): Fraction(p, q) for s, t, p, q in table} for table in raw.values()]
        max_step = max(abs(s) for action in actions for _, s in action)
        variances, branches = [], []
        for a in actions:
            length = sum(t*p for (t, _), p in a.items())
            check(sum(a.values()), 1, "valid restored mass")
            check(sum(p*Fraction(2)**(-s) for (_, s), p in a.items()), 1, "valid failure mass")
            check(sum(s*p for (_, s), p in a.items())/length, rate, "tied physical information rates")
            variances.append(sum(p*(s-rate*t)**2 for (t, s), p in a.items())/length)
            time_tables = []
            for remain in range(horizon+1):
                seen = {(t, s): p for (t, s), p in a.items() if t <= remain}
                pending = sum(p for (t, _), p in a.items() if t > remain)
                null = sum(p*Fraction(2)**(-s) for (t, s),p in a.items() if t > remain)
                time_tables.append((seen, pending, null))
            branches.append(time_tables)
        row = result["models"][model]
        check([str(v) for v in variances], row["variance_bits_squared_per_tick"], "duration-adjusted dispersion")
        limit = max_step * horizon
        value = {(horizon, x): Fraction(x >= cutoff) for x in range(-limit, limit + 1)}
        choices = {}
        for elapsed in range(horizon - 1, -1, -1):
            remain = horizon - elapsed
            limit = max_step * elapsed
            for x in range(-limit, limit + 1):
                totals = []
                for bank in branches:
                    completes, pending, null = bank[remain]
                    finish = sum(p*value[elapsed+t,x+s] for (t,s),p in completes.items())
                    totals.append(finish + (pending if pending >= null * Fraction(2)**(cutoff-x) else 0))
                value[elapsed,x] = max(totals)
                choices[elapsed,x] = totals.index(max(totals))

        def forward(schedule):
            mass = [{(0, 0): Fraction(1)}] + [{} for _ in range(horizon)]
            success = Fraction(0)
            for elapsed, layer in enumerate(mass):
                for (s, step), p in layer.items():
                    if elapsed == horizon:
                        success += p * (s >= cutoff)
                        continue
                    chosen = choices[elapsed,s] if schedule is None else schedule[step]
                    completes, open_case, null_open = branches[chosen][horizon-elapsed]
                    if open_case >= null_open * Fraction(2)**(cutoff-s):
                        success += p*open_case
                    for (t, score), q in completes.items():
                        future = mass[elapsed+t]
                        key = (s+score, step+1)
                        future[key] = future.get(key, 0)+p*q
            return success

        check(forward(None), Fraction(row["exact_short"]["optimal"]), "exact forward selected-policy probability")
        check(max(map(forward, product(range(len(actions)), repeat=horizon))), Fraction(row["exact_short"]["best_fixed"]),
              "all preassigned short-clock sequences enumerated independently")
        check(forward(row["exact_short"]["best_sequence"]), Fraction(row["exact_short"]["best_fixed"]), "saved best sequence")
        audited += len(actions)**horizon
    return audited


def audit_external_equal_rate_certification():
    stem = "external-equal-rate-certification"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration_raw = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan = json.loads(protocol)
    calibration = json.loads(calibration_raw)
    holdout = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(calibration["protocol_sha256"], sha256(protocol).hexdigest(), "equal-rate protocol digest")
    check(holdout["calibration_sha256"], sha256(calibration_raw).hexdigest(), "equal-rate calibration digest")
    k = plan["native_runs_per_block"]
    release = 1 / k
    thresholds = plan["acceptance"]
    audited = 0
    for name, observed in holdout["plants"].items():
        frozen = calibration["plants"][name]
        if "calibration_failure" in observed:
            check(observed["calibration_failure"], frozen["failure"], "retained equal-rate calibration failure")
            continue
        if "failure" in observed:
            check(bool(observed["failure"]), True, "retained equal-rate holdout failure")
            continue
        p0, p1 = observed["bit_probabilities"]["mean"]
        actual_misses = log((1 - p1) / (1 - p0))
        actual_hits = log(p1 / p0)
        actual_mean = p1 * actual_hits + (1 - p1) * actual_misses
        low_variance = p1 * (1 - p1) * (actual_hits - actual_misses)**2
        dispersion_ratio = sqrt(1 + (k - 1) * actual_mean**2 / low_variance)
        check(isclose(observed["model"]["sd_ratio"], dispersion_ratio, abs_tol=1e-11), True, "equal-rate dispersion")
        frozen_miss, frozen_hit = frozen["model"]["scores"]
        for horizon in plan["horizons"]:
            label = str(horizon)
            row = observed["horizons"][label]
            cutoff = frozen["cutoffs"][label]
            dual = cutoff + row["dual_log_multiplier_shift"]
            tail, excess = [], []
            for delivered in range(k * horizon + 1):
                tail_mass = excess_mass = 0.0
                for hits in range(delivered + 1):
                    misses = delivered - hits
                    trained_score = misses * frozen_miss + hits * frozen_hit
                    actual_score = misses * actual_misses + hits * actual_hits
                    if trained_score >= cutoff or actual_score > dual:
                        log_mass = log(comb(delivered, hits)) + hits * log(p1) + misses * log(1 - p1)
                        mass = exp(log_mass)
                        if trained_score >= cutoff:
                            tail_mass += mass
                        if actual_score > dual:
                            excess_mass += mass * (1 - exp(dual - actual_score))
                tail.append(tail_mass)
                excess.append(excess_mass)
            best_tail = best_excess = 0.0
            for high in range(horizon + 1):
                tail_mass = excess_mass = 0.0
                for batches in range(high + 1):
                    delivered = horizon - high + k * batches
                    mass = comb(high, batches) * release**batches * (1 - release)**(high - batches)
                    tail_mass += mass * tail[delivered]
                    excess_mass += mass * excess[delivered]
                best_tail = max(best_tail, tail_mass)
                best_excess = max(best_excess, excess_mass)
            dual_bound = min(1.0, exp(row["feedback_log_false_risk"] + dual) + best_excess
                             + thresholds["numerical_bound_margin"])
            for value, expected in ((best_tail, row["best_preassigned_power"]),
                                    (dual_bound, row["equal_false_risk_preassigned_power_bound"])):
                check(isclose(value, expected, abs_tol=1e-11), True, "independent binomial and dual sum")
            audited += horizon + 1
        last = str(max(plan["horizons"]))
        forecast, result = frozen["forecasts"][last], observed["horizons"][last]
        gain_error = abs(result["shared_cutoff_gain"] - forecast["shared_cutoff_gain"])
        power_error = abs(result["feedback_power"] - forecast["feedback_power"])
        rebuilt = {
            "separated_variances": dispersion_ratio >= thresholds["minimum_restored_sd_ratio"],
            "predicted_gain": forecast["shared_cutoff_gain"] >= thresholds["minimum_predicted_shared_cutoff_gain"],
            "held_out_gain": result["shared_cutoff_gain"] >= thresholds["minimum_held_out_shared_cutoff_gain"],
            "power_prediction": power_error <= thresholds["maximum_held_out_power_prediction_error"],
            "gain_prediction": gain_error <= thresholds["maximum_held_out_gain_prediction_error"],
            "gain_at_equal_false_risk": result["equal_false_risk_gain_lower_bound"] >= thresholds["minimum_held_out_equal_false_risk_gain"],
        }
        check(rebuilt, observed["gates"], "equal-rate acceptance gates")
        check(all(rebuilt.values()), observed["accepted"], "equal-rate plant disposition")
    return audited


def audit_external_random_clock_equal_rate():
    stem = "external-random-clock-equal-rate"
    plan_raw = (ROOT / f"experiments/{stem}.json").read_bytes()
    frozen_raw = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = json.loads(plan_raw), json.loads(frozen_raw)
    check(frozen["protocol_sha256"], sha256(plan_raw).hexdigest(), "random clock protocol linkage")
    check(report["calibration_sha256"], sha256(frozen_raw).hexdigest(), "random clock calibration linkage")
    k = plan["native_runs_per_block"]

    def terminal_clocks(deadline, short, long, p):
        live = {(0, 0): 1.0}
        terminal = {}
        while live:
            following = {}
            for (fast, slow), mass in live.items():
                age = deadline - short * fast - long * slow
                if age < short:
                    terminal[fast, slow, False] = mass
                    continue
                key = fast + 1, slow
                following[key] = following.get(key, 0.0) + mass * p
                if age < long:
                    terminal[fast, slow, True] = mass * (1 - p)
                else:
                    key = fast, slow + 1
                    following[key] = following.get(key, 0.0) + mass * (1 - p)
            live = following
        return terminal

    def payload_tails(p, max_reads):
        tails = []
        for n in range(max_reads + 1):
            mode = floor((n + 1) * p)
            mass = [0.] * (n + 1)
            mass[mode] = exp(log(comb(n, mode)) + mode * log(p) + (n - mode) * log(1 - p))
            for x in range(mode, 0, -1):
                mass[x - 1] = mass[x] * x * (1 - p) / ((n - x + 1) * p)
            for x in range(mode, n):
                mass[x + 1] = mass[x] * (n - x) * p / ((x + 1) * (1 - p))
            tails.append([0.] * (n + 2))
            for x in range(n, -1, -1):
                tails[-1][x] = tails[-1][x + 1] + mass[x]
        return tails

    def read_tail(table, score, cutoff, count):
        hits = ceil((cutoff - count * score[0]) / (score[1] - score[0]))
        return table[count][min(count + 1, max(0, hits))]

    checked = 0
    for name, plant in report["plants"].items():
        bank = frozen["plants"][name]
        if "calibration_failure" in plant:
            check(plant["calibration_failure"], bank["failure"], "retained random clock calibration failure")
            continue
        if "failure" in plant:
            check(bool(plant["failure"]), True, "retained random clock holdout failure")
            continue
        long, short = bank["durations_long_then_short"]
        null_clock, restored_clock = plant["laws"]["clock"]["mean"]
        null_payload, restored_payload = plant["laws"]["payload"]["mean"]
        true_payload = [log((1 - restored_payload) / (1 - null_payload)), log(restored_payload / null_payload)]
        horizon_max = max(meta["clock_deadline"] for meta in bank["forecasts"].values())
        tails0, tails1 = (payload_tails(p, k * (horizon_max // short)) for p in (null_payload, restored_payload))
        for label, row in plant["horizons"].items():
            meta = bank["forecasts"][label]
            count_by_clock = terminal_clocks(meta["clock_deadline"], short, long, restored_clock)
            clock_under_null = terminal_clocks(meta["clock_deadline"], short, long, null_clock)
            check(len(count_by_clock), row["terminal_clock_groups"], "independent random clock groups")
            cutoff = meta["score_cutoff"]
            dual = cutoff / plan["score_units_per_nat"] + row["dual_log_multiplier_shift"]
            total = best_power = best_excess = pending_probability = 0.
            for (fast, slow, pending), likelihood in count_by_clock.items():
                null = clock_under_null[fast, slow, pending]
                corrected_dual = dual - log(likelihood / null)
                corrected_cutoff = cutoff - fast * bank["scores"]["clock"][1] - (slow + pending) * bank["scores"]["clock"][0]
                n = fast + slow
                power, excess = [], []
                for count in range(k * n + 1):
                    power.append(read_tail(tails1, bank["scores"]["payload"], corrected_cutoff, count))
                    high = read_tail(tails1, true_payload, corrected_dual, count)
                    low = read_tail(tails0, true_payload, corrected_dual, count)
                    excess.append(max(0., high - exp(corrected_dual) * low))
                power_options, excess_options = [], []
                for bursts in range(n + 1):
                    power_sum = excess_sum = 0.
                    for released in range(bursts + 1):
                        weight = comb(bursts, released) * (1 / k)**released * (1 - 1 / k)**(bursts - released)
                        count = n - bursts + k * released
                        power_sum += weight * power[count]
                        excess_sum += weight * excess[count]
                    power_options.append(power_sum)
                    excess_options.append(excess_sum)
                best_power += likelihood * max(power_options)
                best_excess += likelihood * max(excess_options)
                pending_probability += likelihood * pending
                total += likelihood
            bound = min(1., exp(dual + row["feedback_log_false_risk"]) + best_excess
                        + plan["acceptance"]["numerical_bound_margin"])
            for calculated, expected in ((total, 1.), (best_power, row["shared_cutoff_oracle_bound"]),
                                         (bound, row["equal_risk_oracle_bound"]),
                                         (pending_probability, row["informative_pending_probability"])):
                check(isclose(calculated, expected, rel_tol=0, abs_tol=1e-10), True,
                      "independent terminal-clock and conditional payload sums")
            checked += len(count_by_clock)
    return checked


def audit_shared_disturbance_certification():
    stem = "external-shared-disturbance-certification"
    plan_raw = (ROOT / f"experiments/{stem}.json").read_bytes()
    frozen_raw = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(plan_raw), json.loads(frozen_raw)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(plan_raw).hexdigest(), "shared disturbance protocol")
    check(report["calibration_sha256"], sha256(frozen_raw).hexdigest(), "shared disturbance freeze")
    k = plan["native_runs_per_block"]
    check(isclose(report["perfect_copy_payload_rate_ratio"], 1 / k, abs_tol=1e-12), True, "perfect copy control")

    def verify_probabilities(laws):
        signs = laws["by_sign"]
        bank = []
        for length in (1, k):
            joint = []
            for state in range(2):
                conditional = []
                for timing in range(2):
                    clock_weights = [(p[state] if timing else 1 - p[state]) / 2 for p in signs["clock"]]
                    payload = [p[state] for p in signs["payload"]]
                    mix = [sum(w * comb(length, x) * p**x * (1 - p)**(length - x)
                               for w, p in zip(clock_weights, payload, strict=True)) for x in range(length + 1)]
                    for x, mass in enumerate(mix):
                        check(isclose(mass, laws["joint"][str(length)][state][timing][x], rel_tol=0, abs_tol=2e-12),
                              True, "shared-sign mixture probability")
                    conditional.append(mix)
                joint.append(conditional)
            bank.append(joint)
        return bank

    def log_interval(x):
        def small_interval(value):
            z = (value - 1) / (value + 1)
            total = 2 * sum(z**(2*j + 1) / (2*j + 1) for j in range(16))
            return total, total + 2 * z**33 / (33 * (1 - z*z))

        if x < 1:
            low, high = log_interval(1 / x)
            return -high, -low
        e = 0
        while x >= 2:
            x /= 2
            e += 1
        low, high = small_interval(x)
        ln2_low, ln2_high = small_interval(Fraction(2))
        return low + e * ln2_low, high + e * ln2_high

    def ratio_bounds(null, live):
        mean_low = mean_high = lower_square = upper_square = Fraction(0)
        for p, q in zip(null, live, strict=True):
            low, high = log_interval(q / p)
            mean_low += q * low
            mean_high += q * high
            lower_square += q * (min(low*low, high*high) if low * high > 0 else 0)
            upper_square += q * max(low*low, high*high)
        return lower_square / mean_high, upper_square / mean_low

    null = [Fraction(1, 10000), Fraction(9999, 20000), Fraction(9999, 20000)]
    live = [Fraction(1, 5), Fraction(18, 25), Fraction(2, 25)]
    full = ratio_bounds(null, live)
    coarse = ratio_bounds([null[0], sum(null[1:])], [live[0], sum(live[1:])])
    check(full[1] < coarse[0], True, "refinement need not raise KL-matched burst variance")

    checked = 0
    for name, observed in report["plants"].items():
        locked = frozen["plants"][name]
        if "calibration_failure" in observed or "failure" in observed:
            continue
        for laws in (locked["laws"], observed["laws"]):
            small, large = verify_probabilities(laws)
            clock = [[sum(bank) for bank in state] for state in small]
            conditional_kl = [
                [sum(q / clock[1][c] * log((q / clock[1][c]) / (p / clock[0][c]))
                     for p, q in zip(bank[0][c], bank[1][c], strict=True)) for c in range(2)]
                for bank in (small, large)
            ]
            if laws is locked["laws"]:
                for c in range(2):
                    check(isclose(conditional_kl[0][c] / conditional_kl[1][c], locked["release"][c],
                                  rel_tol=0, abs_tol=1e-11), True, "frozen conditional KL match")
                continue
            clock_kl = sum(q * log(q/p) for p, q in zip(*clock, strict=True))
            d_low = clock_kl + sum(p*d for p, d in zip(clock[1], conditional_kl[0], strict=True))
            durations = [k * plan["plants"][name]["cap"] + t for t in reversed(plan["plants"][name]["sample_clocks"])]
            mean_time = sum(p*t for p, t in zip(clock[1], durations, strict=True))
            for label, release in (("naive", [1/k, 1/k]), ("repaired", locked["release"])):
                d_high = clock_kl + sum(p*r*d for p, r, d in zip(clock[1], release, conditional_kl[1], strict=True))
                for calc, expected in zip((d_low / mean_time, d_high / mean_time), observed["models"][label]["rates"], strict=True):
                    check(isclose(calc, expected, rel_tol=0, abs_tol=1e-11), True, "holdout conditional information rate")
        for values in observed["horizons"].values():
            strongest = max(row["power_upper"] for row in values["passive_bounds"].values())
            check(isclose(values["feedback_power"] - strongest, values["matched_risk_gain_lower_bound"], abs_tol=1e-12),
                  True, "reported gain over registered baselines")
            checked += len(values["passive_bounds"])
    return checked


def audit_shared_disturbance_preassigned():
    stem = "external-shared-disturbance-preassigned"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(registration), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "preassigned protocol digest")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "preassigned calibration digest")
    total = 0
    for data in (frozen, report):
        for plant in data["plants"].values():
            if "failure" in plant:
                continue
            for row in plant["horizons"].values():
                for dual in row["dual_grid"]:
                    rewards = {int(b): levels for b, levels in dual["weighted_prefix_rewards"].items()}
                    first, last = min(rewards), max(rewards)
                    paths = []
                    for initial_high in range(first + 1):
                        for decisions in product((0, 1), repeat=last - first):
                            count, value = initial_high, rewards[first][initial_high]
                            for n, bit in enumerate(decisions, first + 1):
                                count += bit
                                if n in rewards:
                                    value += rewards[n][count]
                            paths.append(value)
                    penalty = exp(row["feedback_log_false_risk"] + dual["log_multiplier"])
                    reproduced = min(1., max(paths) + penalty + plan["numerical_margin"])
                    check(isclose(reproduced, dual["preassigned_upper"], rel_tol=0, abs_tol=1e-11), True,
                          "independent enumeration of the previous prefix and all suffixes")
                    check(dual["clock_foreknowledge_upper"] >= dual["preassigned_upper"] - 1e-11, True,
                          "auxiliary bound dominates")
                    total += 1
                for prefix in ("preassigned", "clock_foreknowledge"):
                    best = min(dual[f"{prefix}_upper"] for dual in row["dual_grid"])
                    check(best, row[f"{prefix}_upper"], "selected grid upper bound")
                    gain = row["feedback_power"] - best
                    check(isclose(gain, row[f"{prefix}_gain_lower"], rel_tol=0, abs_tol=1e-12), True,
                          "replayed all-schedule gap")
    return total


def audit_action_clock_certification():
    stem = "external-action-clock-certification"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(registration), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "action-clock protocol digest")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "action-clock calibration digest")

    # With no completed block, a pending long action can already identify the state.
    p0, p1 = Fraction(1, 5), Fraction(4, 5)
    check(max(p1 - p0, 0) + max((1 - p1) - (1 - p0), 0), Fraction(3, 5), "pending-action likelihood witness")
    check(max(Fraction(1, 2) - Fraction(1, 2), 0), 0, "nondiscriminating pending action")

    checked = 0
    for packet in (frozen, report):
        for plant in packet["plants"].values():
            if "failure" in plant:
                continue
            for row in plant["horizons"].values():
                for dual in row["dual_grid"]:
                    rewards = {int(n): v for n, v in dual["prefix_rewards"].items()}
                    first, last = min(rewards), max(rewards)
                    support = 0.
                    for initial_high in range(first + 1):
                        for suffix in product((0, 1), repeat=last - first + 1):
                            score, high = 0., initial_high
                            for completed, selected in enumerate(suffix, first):
                                if completed in rewards:
                                    score += rewards[completed][selected][high]
                                high += selected
                            support = max(support, score)
                    bound = min(1., support + exp(dual["lambda_log"] + row["feedback_log_false_risk"])
                                + plan["numerical_margin"])
                    check(isclose(bound, dual["bound"], rel_tol=0, abs_tol=1e-11), True,
                          "enumerated action-clock reward paths")
                    checked += 1
                best = min(dual["bound"] for dual in row["dual_grid"])
                check(best, row["preassigned_upper"], "selected action-clock bound")
                check(isclose(row["feedback_power"] - best, row["preassigned_gain_lower"], rel_tol=0, abs_tol=1e-12),
                      True, "action-clock matched-risk gain")
    return checked


def audit_persistent_bias_certification():
    stem = "external-persistent-bias-certification"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(registration), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "persistent bias protocol digest")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "persistent bias calibration digest")

    def binomial(n, p):
        return [comb(n, j) * p**j * (1 - p)**(n - j) for j in range(n + 1)]

    def conditional_pair_test(n, probability, accept):
        total = 0.
        for zeros in range(n + 1):
            for twos in range(n - zeros + 1):
                ones = n - zeros - twos
                mass = comb(n, zeros) * comb(n - zeros, twos)
                mass *= probability[0]**zeros * probability[1]**ones * probability[2]**twos
                total += mass * accept[zeros][twos]
        return total

    def ordinary_test(n, p, initial, hazard, accept):
        # Condition on occupation counts of the hidden signs before drawing any receipts.
        occupations = {(0, 1): 1 - initial, (1, 0): initial}
        for _ in range(n - 1):
            following = Counter()
            for (last, negative), mass in occupations.items():
                following[last, negative + (last == 0)] += (1 - hazard) * mass
                following[1 - last, negative + (last == 1)] += hazard * mass
            occupations = following
        total = 0.
        for (_, negative), mass in occupations.items():
            for x, px in enumerate(binomial(2 * negative, p[0])):
                for y, py in enumerate(binomial(2 * (n - negative), p[1])):
                    total += mass * px * py * accept[x + y]
        return total

    retained = 0
    # The rational fixture has different one-step mixtures and identical conditional alias histories.
    ordinary = [[Fraction(1, 2), Fraction(1, 10)], [Fraction(9, 10), Fraction(1, 2)]]
    check([sum(row) / 2 for row in ordinary], [Fraction(3, 10), Fraction(7, 10)], "positive marginal separation")
    check(ordinary[0][0], ordinary[1][1], "exact persistent alias")
    check(Fraction(1, 20) + 1 - Fraction(1, 2), Fraction(11, 20), "exact ordinary power ceiling")

    for data in (frozen, report):
        for name, row in data["plants"].items():
            if "failure" in row:
                continue
            probabilities = row["positive_read_by_sign"]
            for key, outcome in row["horizons"].items():
                n = int(key)
                tests = frozen["plants"][name]["horizons"][key]["tests"]
                for p, label in zip(probabilities, ("paired_false", "paired_power"), strict=True):
                    pair = [(1 - p[0]) * (1 - p[1]), p[0] + p[1] - 2 * p[0] * p[1], p[0] * p[1]]
                    value = conditional_pair_test(n, pair, tests["differential"])
                    check(isclose(value, outcome[label], rel_tol=0, abs_tol=1e-12), True, "direct multinomial pair result")
                broken = binomial(2, probabilities[0][0])
                value = conditional_pair_test(n, broken, tests["differential"])
                check(isclose(value, outcome["broken_pair_false"], rel_tol=0, abs_tol=1e-12), True, "broken paired control")
                for label, measured in outcome["ordinary_controls"].items():
                    hazard, initial = float(label), plan["initial_positive_bias_probability"]
                    for p, key in zip(probabilities, ("ordinary_iid_false", "ordinary_iid_power"), strict=True):
                        value = ordinary_test(n, p, initial, hazard, tests["ordinary_iid"])
                        check(isclose(value, measured[key], rel_tol=0, abs_tol=1e-12), True, "occupation-count ordinary test")
                    near0 = binomial(2 * n, probabilities[0][0])
                    near1 = binomial(2 * n, probabilities[1][1])
                    overlap = sum(map(min, near0, near1))
                    w = min(initial, 1-initial) * (1 - hazard)**(n - 1)
                    ceiling = min(1., 1 + plan["heldout_false_budget"] - w * overlap)
                    check(isclose(ceiling, measured["power_upper_at_false_budget"], rel_tol=0, abs_tol=1e-12), True,
                          "overlap of the persistent alias laws")
                    retained += 1
    return retained


def audit_bias_amplitude_range():
    from math import erfc

    stem = "external-bias-amplitude-range"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(registration), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    polarity = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "bias amplitude protocol digest")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "bias amplitude calibration digest")

    def decimal_kl(p, q):
        return q * (q / p).ln() + (1 - q) * ((1 - q) / (1 - p)).ln()

    def tail(value):
        return Decimal(str(erfc(value / sqrt(2)))) / 2

    def multinomial_errors(pairs, n):
        false = miss = 0.
        for zeros in range(n + 1):
            for twos in range(n - zeros + 1):
                ones = n - zeros - twos
                weight = comb(n, zeros) * comb(n - zeros, twos)
                if zeros <= twos:
                    probabilities = pairs[0]
                    false += weight * probabilities[0]**zeros * probabilities[1]**ones * probabilities[2]**twos
                else:
                    probabilities = pairs[1]
                    miss += weight * probabilities[0]**zeros * probabilities[1]**ones * probabilities[2]**twos
        return false, miss

    checked = 0
    with localcontext() as context:
        context.prec = 72
        mix = Decimal(str(source["receipt_randomization"]))
        alpha, beta = [Decimal(str(plan[key])) for key in ("false_budget", "miss_budget")]
        target = decimal_kl(alpha, 1 - beta)
        for packet in (frozen, report):
            for name, plant in packet["plants"].items():
                if "failure" in plant or "calibration_failure" in plant:
                    continue
                sensor = polarity["plants"][name]["sensor"]
                points = [[(p - sensor["centroid"]) / sensor["sigma"] for p in response]
                          for response in plant["progress"]]
                margin = plant["normalized_support"]["inner"]
                for label, row in plant["budgets"].items():
                    cap = int(label)
                    plus = [mix / 2 + (1 - mix) * sum(tail(cap - p) for p in values) / len(values)
                            for values in points]
                    minus = [1 - mix / 2 - (1 - mix) * sum(tail(cap + p) for p in values) / len(values)
                             for values in points]
                    divergence = decimal_kl(*plus) + decimal_kl(*minus)
                    mean_gap = (1 - mix) * (tail(cap - margin) - tail(cap + margin))
                    lower = max(0., float((target / divergence).ln()))
                    upper = float((2 * (1 / min(alpha, beta)).ln() / mean_gap**2).ln())
                    pairs = []
                    for p, q in zip(plus, minus, strict=True):
                        pairs.append(list(map(float, ((1 - p) * (1 - q), p + q - 2*p*q, p*q))))
                    false, miss = multinomial_errors(pairs, plan["finite_check_blocks"])
                    for value, expected in ((lower, row["log_necessary_blocks"]), (upper, row["log_sufficient_blocks"]),
                                            (false, row["endpoint_false"]), (miss, row["endpoint_miss"])):
                        check(isclose(value, expected, rel_tol=0, abs_tol=1e-10), True, "independent amplitude forecast")
                    checked += 1
    return checked


def audit_adaptive_reference_range():
    from math import erf

    stem = "external-adaptive-reference-range"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    amplitude = json.loads((ROOT / "results/external-bias-amplitude-range-calibration.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "adaptive reference registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "adaptive reference freeze")

    def binomial_interval(lo, hi, n, p):
        return sum(exp(log(comb(n, k)) + k * log(p) + (n-k) * log(1-p))
                   for k in range(max(0, lo), min(hi, n) + 1))

    checked = 0
    trials = plan["replicates_per_case"]
    votes = plan["localization_vote_size"]
    mix = source["receipt_randomization"]
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                continue
            for key, study in plant["ranges"].items():
                design = plant["designs"][key]
                cap = int(key)
                bound = amplitude["plants"][name]["normalized_support"]
                radius = bound["outer"] + plan["comparison_margin_sigmas"]
                width = design["width"]
                expected = 0.5 + (1-mix) * erf(plan["comparison_margin_sigmas"] / sqrt(2)) / 2
                vote_error = binomial_interval(0, votes // 2, votes, expected)
                check(isclose(vote_error, design["vote_error_bound"], rel_tol=0, abs_tol=1e-12), True,
                      "independent majority error")
                for tree in design["trees"]:
                    steps, depth = tree["steps"], tree["depth"]
                    lower, upper = tree["origin"], tree["origin"] + width * (1 << depth)
                    check(lower <= -cap + 1e-10 and upper >= cap - 1e-10, True, "coarse tree covers known bias cap")
                    latest_wrong = (steps + depth + 1) // 2 - 1
                    error = binomial_interval(0, latest_wrong, steps, 1 - 3*vote_error)
                    check(error <= plan["localization_failure_budget"] / 3 + 1e-12, True, "coarse walk probability")
                for bias in design["biases"]:
                    distances = [abs((bias - t["origin"]) - width * round((bias - t["origin"]) / width))
                                 for t in design["trees"]]
                    check(sum(d >= radius - 1e-10 for d in distances) >= 2, True, "two staggered grids are separated")
                r, cutoff, groups = (design[k] for k in ("confirmation_repetitions", "confirmation_cutoff", "scan_points"))
                gamma = (1 - mix) * erf(bound["inner"] / (2 * sqrt(2))) / 2
                mistake = (2 * groups * binomial_interval(cutoff, r, r, 0.5)
                           + 2 * binomial_interval(0, cutoff - 1, r, 0.5 + gamma))
                check(isclose(mistake, design["confirmation_error_bound"], rel_tol=0, abs_tol=1e-11), True,
                      "independent final confirmation error")
                budget = 3 * votes * sum(t["steps"] for t in design["trees"]) + 2 * groups * r
                check(budget, design["native_reads"], "all native comparison reads")
                received = [row for cases in study["cases"].values() for row in cases]
                for cell in received:
                    check(sum(cell[key] for key in ("correct", "incorrect", "abstained")), trials, "retained trial count")
                check(isclose(min(row["correct"] for row in received) / trials, study["worst_correct_fraction"], rel_tol=0, abs_tol=1e-12), True, "worst case summary")
                checked += len(received)
    return checked


def audit_drift_tracking_certification():
    from math import erf

    stem = "external-drift-tracking-certification"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(registration), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    amplitude = json.loads((ROOT / "results/external-bias-amplitude-range-calibration.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "drift tracking protocol digest")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "drift tracking calibration digest")
    step = plan["reference_step_sigmas"]
    mix = source["receipt_randomization"]
    v = plan["schedule_profiles"]["up_slow"]["speed"]
    c = plan["proof_comparator_margin_sigmas"]
    trials = plan["replicates_per_case"]
    kappa = step * (1-mix) * erf(c / sqrt(2)) - v
    audited = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                continue
            bound = amplitude["plants"][name]["normalized_support"]
            radius = max(step+v, bound["outer"] + c)
            a = bound["inner"]
            contrast = (1-mix) * (erf((radius+a)/sqrt(2))-erf((radius-a)/sqrt(2))) / 2
            expected = {"servo_limit": step*(1-mix), "actuator_limit": step, "proof_radius": radius,
                        "radial_slack": kappa, "finite_radius_contrast_gap": contrast,
                        "tracking_error_exponent": kappa / (step+v)**2,
                        "moment_contraction": exp(-kappa**2 / (2*(step+v)**2))}
            for key, value in expected.items():
                check(isclose(value, plant["rules"][key], rel_tol=0, abs_tol=1e-12), True, "tracking proof constant")
            for label, profile in plant["profiles"].items():
                case = plan["schedule_profiles"][label]
                for method, branch in profile.items():
                    for rows in branch.values():
                        for key, cell in rows.items():
                            horizon = int(key)
                            t = sqrt(2*horizon*log(1/plan["false_budget"]))
                            check(isclose(t, plant["rules"]["thresholds"][key], rel_tol=0, abs_tol=1e-12),
                                  True, "fixed-horizon false-risk threshold")
                            check(cell["trials"], trials, "drift trial count")
                            check(0 <= cell["certified"] <= trials, True, "bounded certificate count")
                            check(0 <= cell["near_count"] <= trials*horizon, True, "bounded occupation count")
                            check(abs(cell["mean_final_reference"]) <= step*horizon + 1e-10, True, "slew limit")
                            if case["kind"] == "up":
                                bias = plan["initial_bias_sigmas"] + case["speed"]*horizon
                                if method == "fixed":
                                    check(isclose(cell["mean_abs_final_error"], bias, rel_tol=0, abs_tol=1e-9),
                                          True, "deterministic fixed-reference error")
                                if case["speed"] > step:
                                    check(cell["mean_abs_final_error"] >= bias-step*horizon-1e-9, True,
                                          "deterministic outrun witness")
                            if method == "fixed":
                                check(cell["mean_final_reference"], 0., "fixed reference")
                            audited += 1
    return audited


def audit_private_order_action_clock():
    from math import erfc

    stem = "external-private-order-action-clock"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    amplitude = json.loads((ROOT / "results/external-bias-amplitude-range-calibration.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "private order registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "private order freeze")

    bet = Fraction(1, 2)
    check(((1 + bet) + (1 - bet))/2, 1, "mean-one full paired observation")
    check(((1 + bet) + 1)/2, Fraction(5, 4), "failure of wall-clock incomplete-capital mean")
    fixed_first, early_second, late_second = Fraction(1, 2), Fraction(1, 2), Fraction(3, 4)
    mean_signed = ((fixed_first - early_second) + (late_second - fixed_first)) / 2
    check(mean_signed, Fraction(1, 8), "order-dependent capture creates a false contrast")

    mix = source["receipt_randomization"]
    trials = plan["replicates_per_case"]
    checked = 0

    def cdf(x):
        return erfc(-x/sqrt(2)) / 2

    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                continue
            sensor = frozen["plants"][name]["clock_sensor"]
            shift = (sensor["sigma"] / source["relative_sensor_sigma"]
                     * plan["timing_threshold_shift_relative_gap"])
            for physical, probability in zip(plant["progress"]["clock"], plant["timing_probabilities"], strict=True):
                for direction, expected in zip((1, -1), probability, strict=True):
                    threshold = sensor["centroid"] + direction * shift
                    mean_probability = mix/2 + (1-mix) * mean(cdf((y-threshold)/sensor["sigma"]) for y in physical)
                    check(isclose(mean_probability, expected, rel_tol=0, abs_tol=1e-12), True, "native conditional clock probability")
            proof = plant["proof"]
            v = 18 * plan["linear_bias_speed_per_tick"]
            d = 6 * plan["linear_bias_speed_per_tick"]
            h = plan["reference_step_sigmas"]
            c = plan["proof_comparator_margin_sigmas"]
            support = amplitude["plants"][name]["normalized_support"]
            radius = max(v+h, support["outer"]+c+d)
            slack = h*(1-mix)*(2*cdf(c)-1)-v
            gap = (1-mix)*(cdf(radius+d+support["inner"])-cdf(radius+d-support["inner"]))
            rate = gap*slack/(v+h+slack)
            for key, computed in (("tracking_radius", radius), ("radial_slack", slack),
                                  ("signed_gap_inside_radius", gap), ("limiting_evidence_rate_lower", rate)):
                check(isclose(computed, proof[key], rel_tol=0, abs_tol=1e-12), True, "physical tracking proof")
            for rows in plant["profiles"].values():
                for row in rows.values():
                    check(row["trials"], trials, "private order trial count")
                    counts = []
                    for time in plan["deadlines_in_native_ticks"]:
                        check(proof["guaranteed_completed_pairs"][str(time)], time // 18, "physical deadline deterministic count bound")
                        count = row["certified"][str(time)]
                        check(0 <= count <= trials, True, "physical certification event count")
                        counts.append(count)
                        checked += 1
                    check(counts, sorted(counts), "first-crossing physical event is monotone")
                    timing = row["early_count_by_evidence"]
                    check(sum(n for _, n in timing), row["simulated_pairs"] * trials, "all sampled duration records")
                    check(all(0 <= x <= n for x, n in timing), True, "valid early duration counts")
    return checked


def audit_matched_capture_clocks():
    from math import erfc

    stem = "external-matched-capture-clocks"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "matched capture protocol")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "matched capture freeze")

    k_plus, k_minus = Fraction(3, 4), Fraction(1, 4)
    check((k_plus-k_minus)/2, Fraction(1, 4), "schedule confounding despite private assignment")
    check((k_plus*k_minus-k_minus*k_plus)/2, 0, "matched null contrast")
    check(k_plus*k_minus + (1-k_plus)*(1-k_minus), Fraction(3, 8), "independent collision")
    check(min(k_plus, k_minus)+min(1-k_plus, 1-k_minus), Fraction(1, 2), "exact common sublaw")
    check(min(Fraction(1), Fraction(0))+min(Fraction(0), Fraction(1)), 0, "disjoint clock support")

    total = 0
    trials = plan["replicates_per_case"]
    mix = source["receipt_randomization"]
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                continue
            sensor = frozen["plants"][name]["clock_sensor"]
            shift = sensor["sigma"] / source["relative_sensor_sigma"] * plan["clock_threshold_gap_fraction"]
            for readings, state in zip(plant["progress"]["clock"], ("failed", "restored"), strict=True):
                index = int(state == "restored")
                estimated = []
                for sign in (1, -1):
                    threshold = sensor["centroid"] + sign*shift
                    p = mix/2 + (1-mix)*mean(erfc((threshold-y)/(sqrt(2)*sensor["sigma"]))/2 for y in readings)
                    estimated.append(p)
                for value, saved in zip(estimated, plant["clock_probabilities"][index], strict=True):
                    check(isclose(value, saved, rel_tol=0, abs_tol=1e-12), True, "native clock proposal probability")
                clocks = [(1-p, p) for p in estimated]
                matched = [a*b for a, b in zip(*clocks, strict=True)]
                overlap = sum(map(min, *clocks))
                law = plant["clock_laws"][index]
                for actual, archived in ((sum(matched), law["matched_probability"]), (overlap, law["overlap_limit"])):
                    check(isclose(actual, archived, rel_tol=0, abs_tol=1e-12), True, "cross-product and support overlap")
                for profiles in plant["profiles"].values():
                    row = profiles[state]
                    check(row["trials"], trials, "matched capture trials")
                    check(sum(sum(x) for x in row["capture_counts_by_order"]), trials*row["simulated_rounds"],
                          "all capture-clock draws")
                    for a, actual in enumerate(row["capture_counts_by_order"]):
                        for j, count in enumerate(actual):
                            retained = row["retained_counts_by_order"][a][j]
                            check(0 <= retained <= count, True, "retained capture subset")
                            check(isclose(retained/sum(actual), matched[j], rel_tol=0, abs_tol=0.005), True,
                                  "observed cross-product balance")
                    for result in row["first_crossing"].values():
                        trajectory = [result[str(t)] for t in plan["deadlines_in_native_ticks"]]
                        check(trajectory, sorted(trajectory), "physical first crossing counts")
                        check(all(0 <= n <= trials for n in trajectory), True, "first crossing count range")
                        total += len(trajectory)
    return total


def audit_continuous_capture_correction():
    from math import erf, erfc

    stem = "external-continuous-capture-correction"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "continuous timing protocol")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "continuous timing freeze")
    mix = source["receipt_randomization"]
    speed = plan["maximum_bias_speed_per_tick"]
    delta, width = plan["negative_first_extra_ticks"], plan["jitter_width_ticks"]

    def charge(distance):
        return (1 - mix) * erf(speed*distance/(2*sqrt(2))) / 2

    half_shift = speed*delta/2
    raw_positive = mix/2 + (1-mix)*erfc(-half_shift/sqrt(2))/2
    raw_negative = mix/2 + (1-mix)*erfc(half_shift/sqrt(2))/2
    check(isclose((raw_positive-raw_negative)/2, charge(delta), rel_tol=0, abs_tol=1e-12),
          True, "sharp single-slot Gaussian null witness")
    tolerance = plan["match_tolerance_ticks"]
    check(delta > width and delta+width <= tolerance, True, "disjoint actual-time support and positive near-matching")
    expected_charge = 0.
    midpoint_count = 2000
    dx = 2*width/midpoint_count
    for step in range(midpoint_count):
        x = -width + (step+.5)*dx
        expected_charge += charge(delta+x) * (width-abs(x))*dx / width**2
    last = plan["late_second_base_native_ticks"] + delta + width
    trials = plan["replicates_per_case"]
    audited = 0
    for packet in (frozen, report):
        for plant in packet["plants"].values():
            if "failure" in plant:
                continue
            check(plant["radii"]["maximum_actual_duration_ticks"], last, "maximum continuous completion time")
            check(plant["radii"]["minimum_opposite_order_distance_ticks"], delta-width, "support separation")
            check(isclose(plant["radii"]["worst_charged_drift"], charge(tolerance), rel_tol=0, abs_tol=1e-12),
                  True, "maximum time correction")
            check(plant["radii"]["slow_per_match_mean_lower"] > 0, True, "positive slow power margin")
            for states in plant["profiles"].values():
                for row in states.values():
                    check(row["trials"], trials, "continuous capture trial count")
                    check(row["exact_matches"], 0, "exact match impossible")
                    check(0 < row["kept"] <= row["simulated_rounds"]*trials, True, "eligible pair count")
                    check(isclose(row["mean_penalty_on_admission"], expected_charge, rel_tol=0, abs_tol=0.001),
                          True, "independent triangular-jitter expectation")
                    for outcome in row["first_crossing"].values():
                        counts = [outcome[str(t)] for t in plan["deadlines_in_native_ticks"]]
                        check(counts, sorted(counts), "continuous wall-clock crossing counts")
                        check(all(0 <= n <= trials for n in counts), True, "admissible certification counts")
                        audited += len(counts)
    return audited


def audit_unlabeled_orientation():
    stem = "external-unlabeled-orientation"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    inherited = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (registration, calibration))
    check(plan["inherited_protocol_sha256"], sha256(inherited).hexdigest(), "unlabeled physical ancestry")
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "unlabeled calibration preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "unlabeled forecast freeze")

    lower, upper, g = map(Fraction, ("1/5", "4/5", "13/20"))
    eta = (upper-lower)*g/2
    for p, sign in product((Fraction(k, 20) for k in range(4, 17)), (-1, 1)):
        q0, q1 = (Fraction(1, 2)-sign*g/2, Fraction(1, 2)+sign*g/2)
        m = (1-p)*q0+p*q1
        check(abs(Fraction(1, 2)-m) <= eta, True, "every intermediate mixture aliases at the exact boundary")
        check(m+(Fraction(1, 2)-m), Fraction(1, 2), "identical full binary and receipt-clock law")
    for budget in (Fraction(0), Fraction(13, 100), eta):
        gaps = [(upper-lower)*g+b-a for a, b in product((-budget, budget), repeat=2)]
        check(min(gaps), (upper-lower)*g-2*budget, "sharp endpoint contrast deduction")

    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "native mixture failure")
                continue
            lo, hi = plant["references"]
            sigma, cost = plant["native_sigma"], plant["cost"]
            mix = plan["receipt_randomization"]
            q = [[mix/2+(1-mix)/(1+exp(-plan["monitor_gain"]*(x-(lo+hi)/2)/sigma))
                  for x in states] for states in plant["native"]]
            for actual, expected in zip(sum(plant["physical_probabilities"], []), sum(q, []), strict=True):
                check(isclose(actual, expected, abs_tol=1e-10), True, "unlabeled mode readout from native physics")
            scenarios = plant["scenarios"]
            check(scenarios["alias"]["positive"]["marginals"], scenarios["alias"]["negative"]["marginals"],
                  "opposite meanings have exactly the same recorded marginal kernel")
            for case, spec in plan["scenarios"].items():
                rates = plan["mixture_rates"]
                if spec["reverse_preparation"]:
                    rates = rates[::-1]
                e = spec["bias"]
                for sign, profile in scenarios[case].items():
                    oriented = q if sign == "positive" else q[::-1]
                    centers = [mean(row) for row in zip(*oriented, strict=True)]
                    means = [[(1-p)*a+p*b for a, b in zip(*oriented, strict=True)] for p in rates]
                    shifts = [[max(-e, min(e, c-m)) for c, m in zip(centers, row, strict=True)] for row in means]
                    expected = [[m+d for m, d in zip(row, changes, strict=True)]
                                for row, changes in zip(means, shifts, strict=True)]
                    for actual, target in zip(sum(profile["marginals"], []), sum(expected, []), strict=True):
                        check(isclose(actual, target, abs_tol=1e-10), True, "prescribed marginal leakage")
                    expected_score = mean(b-a for a, b in zip(*expected, strict=True))
                    check(isclose(expected_score, profile["mean_score"], rel_tol=0, abs_tol=0.008),
                          True, "signed result matches connected physical mixture")
                    clock = 0
                    for row in profile["trace"]:
                        arm, index = row["arm"], row["offset"]
                        hidden, sensor, reroute = row["draws"]
                        mode = int(hidden < rates[arm])
                        raw = int(sensor < oriented[mode][index])
                        check(row["mode"], mode, "realized but unobserved physical label")
                        check(row["raw"], raw, "original sensor bit")
                        b, p = shifts[arm][index], means[arm][index]
                        receipt = raw
                        if not raw and b > 0:
                            receipt = int(reroute < b/(1-p))
                        if raw and b < 0:
                            receipt = int(reroute >= -b/p)
                        check(row["bit"], receipt, "label-blind, directly distorted receipt")
                        clock += receipt+cost
                        check(row["clock"], clock, "receipt-dependent delivery is charged")
                        traces += 1
                    called = list(profile["calls"].values())
                    check(all(sum(at_t) <= plan["replicates_per_case"] for at_t in zip(*called, strict=True)),
                          True, "each trajectory can make only one call")
                    for sequence in called:
                        check(sequence, sorted(sequence), "orientation deadline counts")
                        counts += len(sequence)
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), f"{name} summary acceptance")
    return traces, counts


def audit_unknown_mixture_orientation():
    stem = "external-unknown-mixture-orientation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "shared reset ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "unknown mixtures preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "unknown mixtures forecast freeze")

    def possible(intervals, gaps, sign):
        # The overlap tests can switch only at endpoint crossings. Enumerate those
        # breakpoints and interval midpoints on signed t, leaving t signed throughout.
        slopes = [gaps[0], [sign*g for g in gaps[1]]]
        candidates = sorted({-1, 0, 1} | {edge/slope for edges, sides in zip(intervals, slopes, strict=True)
                                          for edge, slope in product(edges, sides)
                                          if -1 <= edge/slope <= 1})
        for t in candidates + [(low+high)/2 for low, high in zip(candidates, candidates[1:])]:
            bands = [sorted(t*slope for slope in pair) for pair in slopes]
            if all(max(a, c) <= min(b, d) for (a, b), (c, d) in zip(intervals, bands, strict=True)):
                return True
        return False

    gaps = [[Fraction(str(x)) for x in pair] for pair in plan["gap_limits"]]
    bounds = [2*Fraction(str(x)) for x in plan["marginal_bias_bounds"]]
    independent_zero = [[Fraction("0.60"), Fraction("0.66")], [Fraction("-0.10"), Fraction("0.38")]]
    check([possible(independent_zero, gaps, s) for s in (1, -1)], [True, False],
          "shared mixture can orient a channel whose own interval spans zero")
    centered_alias = [[Fraction("0.165"), Fraction("0.225")], [-bounds[1], bounds[1]]]
    check([possible(centered_alias, gaps, s) for s in (1, -1)], [True, True],
          "both interpretations feasible in the exact alias")
    check([possible([[-1, 1], [Fraction("0.52"), Fraction("0.52")]], gaps, s) for s in (1, -1)],
          [True, True], "t endpoints are closed")
    check([possible([[0, 0], [0, 0]], gaps, s) for s in (1, -1)],
          [True, True], "t can vanish")
    # Shifts for two independently reset channels. Reversing one channel's
    # latent mixture ordering can replace a target orientation reversal exactly.
    for arm in (-1, 1):
        t, a, d = map(Fraction, ("0.74", "0.90", "0.50"))
        true_arm = [Fraction(1, 2)+arm*t*a/2, Fraction(1, 2)+arm*t*d/2]
        broken_arm = [Fraction(1, 2)+arm*t*a/2, Fraction(1, 2)+arm*(-t)*(-d)/2]
        for bits in product((0, 1), repeat=2):
            check(prod(p if b else 1-p for p, b in zip(true_arm, bits, strict=True)),
                  prod(p if b else 1-p for p, b in zip(broken_arm, bits, strict=True)),
                  "broken shared mixtures preserve full record and bit-dependent clock")

    traces = looks = counts = 0
    n, settings = plan["replicates_per_case"], plan["acceptance"]
    orientations = ("positive", "negative")
    inverse = dict(zip(orientations, reversed(orientations), strict=True))
    good = ("shared", "reversed")
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            scenarios = plant["scenarios"]
            sigma, cost = plant["native_sigma"], plant["native_cost"]
            center = mean(plant["references"])
            base = [[[mix/2+(1-mix)/(1+exp(-plan["monitor_gain"]*(x-center)/sigma))
                      for x in values] for values in plant["native"]] for mix in plan["receipt_randomization"]]
            domains = [all(low <= b-a <= high for a, b in zip(*pair, strict=True))
                       for (low, high), pair in zip(gaps, base, strict=True)]
            errors = []
            for case, spec in plan["scenarios"].items():
                for sign, row in scenarios[case].items():
                    q = [base[0][::-1] if spec["reverse_witness"] else base[0],
                         base[1][::-1] if sign == "negative" else base[1]]
                    expected, shifts, means = [], [], []
                    for rate in spec["rates"]:
                        arm_means, arm_shifts = [], []
                        for (q0, q1), eta in zip(q, plan["marginal_bias_bounds"], strict=True):
                            p = [(1-rate)*a+rate*b for a, b in zip(q0, q1, strict=True)]
                            delta = [max(-eta, min(eta, (a+b)/2-m)) for a, b, m in zip(q0, q1, p, strict=True)]
                            arm_means.append(p)
                            arm_shifts.append(delta)
                        means.append(arm_means)
                        shifts.append(arm_shifts)
                        expected.append([[a+b for a, b in zip(p, d, strict=True)]
                                         for p, d in zip(arm_means, arm_shifts, strict=True)])
                    for actual_arm, expected_arm in zip(row["receipt_probabilities"], expected, strict=True):
                        for actual, expected_values in zip(actual_arm, expected_arm, strict=True):
                            check(all(isclose(a, b, abs_tol=1e-10) for a, b in zip(actual, expected_values, strict=True)),
                                  True, "unknown mixture conditional receipt kernel")
                    clock = 0
                    for receipt in row["trace"]:
                        arm = receipt["arm"]
                        bits, indices, labels, raw_bits = [], [], [], []
                        for ch, (offset, hidden, sensor, reroute) in enumerate(receipt["draws"]):
                            j = floor(offset*len(q[ch][0]))
                            state = int(hidden < spec["rates"][arm])
                            raw = int(sensor < q[ch][state][j])
                            d, p = shifts[arm][ch][j], means[arm][ch][j]
                            bit = raw
                            if d < 0 and raw:
                                bit = int(reroute >= -d/p)
                            if d > 0 and not raw:
                                bit = int(reroute < d/(1-p))
                            indices.append(j)
                            labels.append(state)
                            raw_bits.append(raw)
                            bits.append(bit)
                        check([receipt[key] for key in ("offsets", "states", "raw", "bits")],
                              [indices, labels, raw_bits, bits], "separate reset and label-blind distortion")
                        clock += 2*cost+sum(bits)
                        check(receipt["clock"], clock, "charged time for both receipts")
                        traces += 1
                    for j, look in enumerate(row["look_trace"]):
                        size = plan["looks"][j]
                        check(look["look"], size, "prespecified look")
                        check(2*cost*size <= look["clock"] <= (2*cost+2)*size, True, "physical look time")
                        radius = sqrt(2*log(4*len(plan["looks"])/plan["alpha"])/size)
                        intervals = [(score/size-radius-b, score/size+radius+b)
                                     for score, b in zip(look["scores"], bounds, strict=True)]
                        p, m = (possible(intervals, gaps, s) for s in (1, -1))
                        separate = prod(int(low > 0)-int(high < 0) for low, high in intervals)
                        check((look["joint"], look["separate"], look["inconsistent"]),
                              (int(p)-int(m), separate, not (p or m)), "independent bounded-mixture inference")
                        looks += 1
                    for rule, series in row["calls"].items():
                        check(all(a+b <= n for a, b in zip(*(series[s] for s in orientations), strict=True)),
                              True, "exclusive first verdicts")
                        for tag, values in series.items():
                            check(len(values), len(plan["deadlines"]), "all three deadlines")
                            check(all(0 <= x <= n for x in values) and values == sorted(values), True,
                                  "monotone orientation counts on all seeds")
                            counts += len(values)
                            if packet is report:
                                baseline = frozen["plants"][name]["scenarios"][case][sign]["calls"][rule][tag]
                                errors.extend(abs(a-b)/n for a, b in zip(values, baseline, strict=True))
            alias = scenarios["alias"]
            check(alias["positive"]["receipt_probabilities"], alias["negative"]["receipt_probabilities"],
                  "same pair of independent conditional Bernoulli laws")

            def final(case, sign, rule, outcome):
                return scenarios[case][sign]["calls"][rule][outcome][-1]/n

            if packet is report:
                effects = [(case, sign) for case in good for sign in orientations]
                expected_gates = {
                    "gap_ranges": all(domains),
                    "shared_and_reversed": all(final(case, sign, "joint", sign) >= settings["minimum_joint_correct"]
                                               and final(case, sign, "joint", inverse[sign]) <= settings["maximum_joint_wrong"]
                                               for case, sign in effects),
                    "separate_abstains": all(sum(final(case, sign, "separate", s) for s in orientations)
                                             <= settings["maximum_separate_any"] for case, sign in effects),
                    "alias_equal": True,
                    "alias_abstains": all(sum(final("alias", sign, rule, s) for s in orientations)
                                          <= settings["maximum_alias_any"]
                                          for rule, sign in product(("joint", "separate"), orientations)),
                    "invalid_witness": all(final("invalid_witness", sign, "joint", inverse[sign])
                                           >= settings["minimum_invalid_wrong"] for sign in orientations),
                    "forecast": max(errors) <= settings["maximum_forecast_error"],
                }
                check(plant["gates"], expected_gates, "independently reconstructed acceptance gates")
                check(plant["accepted"], all(expected_gates.values()), "independently reconstructed acceptance")
    return traces, looks, counts


def audit_covariance_routing_orientation():
    stem = "external-covariance-routing-orientation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "covariance routing physical ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "covariance routing registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "covariance routing frozen forecast")

    def cells(w, y, cov):
        joint = w*y+cov
        return (1-w-y+joint, y-joint, w-joint, joint)

    def combine(conditionals):
        return [sum(weight*table[i] for weight, table in conditionals) for i in range(4)]

    half, quarter, gap = map(Fraction, ("0.5", "0.25", "0.4"))
    margin = quarter*gap**2
    for sign in (-1, 1):
        for route in (0, 1):
            effect = -sign*margin*route
            joint = []
            missignal = []
            for u, v in product((0, 1), repeat=2):
                weight = half*int(u == v) if route else quarter
                wrong_weight = quarter if route else half*int(u == v)
                w = half+(u-half)*gap
                table = cells(w, half+sign*(v-half)*gap, effect)
                check(min(table) >= 0, True, "exact cancellation has feasible conditional probabilities")
                joint.append((weight, table))
                missignal.append((wrong_weight, cells(w, half-sign*(v-half)*gap, sign*margin)))
            check(combine(joint), [quarter]*4, "both signs have both full kernels equal at the boundary")
            check(combine(missignal), list(cells(half, half, sign*margin*route)),
                  "swapping route plus sign with a changed shared covariance preserves the full kernel")

    # Different source populations can change the target's marginal. The
    # independently estimated witness center still recovers the covariance contrast.
    p, q, baseline = map(Fraction, ("0.4", "0.7", "0.01"))
    ref = Fraction("0.25")+gap*p
    expectation = 0
    marginals = []
    for r in (0, 1):
        conditional = []
        for u, v in product((0, 1), repeat=2):
            mass = (p if u else 1-p) * (int(u == v) if r else (q if v else 1-q))
            conditional.append((mass, cells(Fraction("0.25")+gap*u, Fraction("0.32")+gap*v, baseline)))
        table = combine(conditional)
        marginals.append(table[1]+table[3])
        for index, weight in enumerate(table):
            w, y = divmod(index, 2)
            for center in (0, 1):
                expectation += half*weight*(ref if center else 1-ref)*2*(2*r-1)*(w-center)*(y-half)
    check(marginals[0] != marginals[1], True, "detached population changes the target marginal")
    check(expectation, p*(1-p)*gap**2, "independent witness centering preserves the orientation contrast")

    traced = looks = counts = 0
    signs = ("positive", "negative")
    rules = ("routed", "pooled")
    inverse = dict(zip(signs, reversed(signs), strict=True))
    n = plan["replicates_per_case"]
    limits = plan["acceptance"]
    good = ("common_dependence", "opposite_dependence")
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "native routing domain failure")
                continue
            sigma, cost = plant["native_sigma"], plant["native_cost"]
            center = mean(plant["references"])
            predicted = []
            for mix in plan["receipt_randomization"]:
                raw = [[mix/2+(1-mix)/(1+exp(-plan["monitor_gain"]*(x-center)/sigma))
                        for x in values] for values in plant["native"]]
                offset = .5-mean(raw[0]+raw[1])
                predicted.append([[x+offset for x in row] for row in raw])
            gaps = [mean(channel[1])-mean(channel[0]) for channel in predicted]
            scenarios = plant["scenarios"]
            discrepancies = []
            for case, spec in plan["scenarios"].items():
                p = spec["prevalence"]
                k = len(plant["native"][0])
                for sign, profile in scenarios[case].items():
                    w, y = predicted
                    if sign == "negative":
                        y = y[::-1]
                    change = spec["route_change"]
                    if change == "cancel_state_covariance":
                        change = -(1 if sign == "positive" else -1)*prod(gaps)*p*(1-p)
                    joint_shifts = []
                    for route in (0, 1):
                        same = bool(route) != spec["swap_routes"]
                        weighted = []
                        shift = {}
                        for u, v in product((0, 1), repeat=2):
                            offset_cov = mean(x*z for x, z in zip(w[u], y[v], strict=True))-mean(w[u])*mean(y[v])
                            shift[u, v] = spec["shared_residual"]+route*change-same*offset_cov
                            if same and u != v:
                                continue
                            mass = (p if u else 1-p)*(1 if same else (p if v else 1-p))
                            choices = [(j, j) for j in range(k)] if same else list(product(range(k), repeat=2))
                            for a, b in choices:
                                table = cells(w[u][a], y[v][b], shift[u, v])
                                check(min(table) >= 0, True, "valid joint receipt cells")
                                weighted.append((mass/len(choices), table))
                        expected = combine(weighted)
                        actual = profile["observable_kernel"][route]
                        check(all(isclose(a, b, abs_tol=1e-10) for a, b in zip(actual, expected, strict=True)),
                              True, "enumerated physical route kernel")
                        joint_shifts.append(shift)
                    clock = 0
                    for row in profile["trace"]:
                        coin, u0, u1, off0, off1, draw = row["draws"]
                        route = int(coin >= .5)
                        states = [int(u0 < p), int(u1 < p)]
                        offsets = [floor(off0*k), floor(off1*k)]
                        j = int(bool(route) == spec["swap_routes"])
                        u, v = states[0], states[j]
                        p11, p10, p01, _ = reversed(cells(w[u][offsets[0]], y[v][offsets[j]],
                                                           joint_shifts[route][u, v]))
                        sampled = next(code for code, ceiling in ((3, p11), (2, p11+p10),
                                                                    (1, p11+p10+p01), (0, 1))
                                       if draw < ceiling)
                        bits = list(divmod(sampled, 2))
                        clock += 2*cost+1+sum(bits)
                        check([row[key] for key in ("route", "candidate_states", "offsets", "target_candidate",
                                                   "bits", "clock")], [route, states, offsets, j, bits, clock],
                              "switch selects the physical source before adding joint noise")
                        traced += 1
                    for idx, row in enumerate(profile["look_trace"]):
                        blocks = plan["looks"][idx]
                        route_score, pooled_score = row["score_numerators"]
                        width = sqrt(log(4*len(plan["looks"])/plan["alpha"])/(2*blocks))
                        comparisons = ((route_score/(2*blocks), width+plan["assumed_covariance_change"]),
                                       (pooled_score/blocks, sqrt(2)*width))
                        check(row["signs"], [int(x > y)-int(x < -y) for x, y in comparisons],
                              "independent routing and pooled direction decisions")
                        check(row["blocks"], blocks, "prespecified look index")
                        check((2*cost+1)*blocks <= row["clock"] <= (2*cost+3)*blocks, True, "physical look deadline")
                        looks += 1
                    for rule in rules:
                        calls = profile["calls"][rule]
                        check(all(a+b <= n for a, b in zip(calls["positive"], calls["negative"], strict=True)),
                              True, "exclusive verdicts")
                        for tag, values in calls.items():
                            check(values, sorted(values), "physical deadline counts")
                            check(len(values), len(plan["deadlines"]), "all physical deadlines")
                            counts += len(values)
                            if packet is report:
                                old = frozen["plants"][name]["scenarios"][case][sign]["calls"][rule][tag]
                                discrepancies.extend(abs(a-b)/n for a, b in zip(old, values, strict=True))
            if packet is report:
                def rate(case, sign, rule, verdict):
                    return scenarios[case][sign]["calls"][rule][verdict][-1]/n

                alias = scenarios["exact_alias"]
                gates = {
                    "gap_and_variance": all(a >= b for a, b in zip(gaps, plan["minimum_physical_gaps"], strict=True))
                                        and all(plan["scenarios"][case]["prevalence"]
                                                *(1-plan["scenarios"][case]["prevalence"])
                                                >= plan["minimum_hidden_variance"] for case in good),
                    "routed_orientation": all(rate(case, s, "routed", s) >= limits["minimum_routed_correct"]
                                              and rate(case, s, "routed", inverse[s]) <= limits["maximum_routed_wrong"]
                                              for case, s in product(good, signs)),
                    "pooled_wrong": all(rate(case, s, "pooled", inverse[s]) >= limits["minimum_pooled_wrong_at_adverse_sign"]
                                        for case, s in zip(good, signs, strict=True)),
                    "alias_equal_kernel": alias["positive"]["observable_kernel"] == alias["negative"]["observable_kernel"],
                    "alias_abstains": all(sum(rate("exact_alias", s, rule, v) for v in signs)
                                          <= limits["maximum_alias_any"] for s, rule in product(signs, rules)),
                    "swapped_route_wrong": all(rate("swapped_route", s, "routed", inverse[s])
                                               >= limits["minimum_swapped_wrong"] for s in signs),
                    "forecast": max(discrepancies) <= limits["maximum_forecast_error"],
                }
                check(plant["gates"], gates, "independently reconstructed routing gates")
                check(plant["accepted"], all(gates.values()), "independently reconstructed routing acceptance")
    return traced, looks, counts


def audit_source_pilot_orientation():
    stem = "external-source-pilot-orientation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "source probe physical ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "source probe preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "source probe forecasts")

    fractions = points = 0
    zero, one = Fraction(0), Fraction(1)
    for p, m in product(map(Fraction, ("0.15", "0.4", "0.5", "0.6", "0.85")),
                        (Fraction(j, 40) for j in range(41))):
        c, b = p*(1-p), min(p, 1-p)
        mass = ((1-p)**2, c, c, p**2)
        weight = (0, p, 1-p, 0)
        vertices = []
        for free in range(4):
            fixed = [j for j in range(4) if j != free]
            for assignment in product((zero, one), repeat=3):
                resid = (m-sum(mass[j]*x for j, x in zip(fixed, assignment, strict=True)))/mass[free]
                if 0 <= resid <= 1:
                    vertices.append(weight[free]*resid+sum(weight[j]*x for j, x in zip(fixed, assignment, strict=True)))
        high = lambda x: (1-b)*min(one, x/c)+b*min(one, max(zero, x-c)/c)
        check((min(vertices), max(vertices)), (1-high(1-m), high(m)), "exact source contrast from slice vertices")
        fractions += len(vertices)
        points += 1
    half, gap = Fraction(1, 2), Fraction(2, 5)
    for sign, q in product((-1, 1), (zero, Fraction(1, 5), half, Fraction(4, 5), one)):
        c = -sign*gap**2*q/4
        for u, h, j in product((0, 1), repeat=3):
            w = half+gap*(u-half)
            v = u if j else h
            y = half+sign*gap*(v-half)
            check(max(zero, w+y-1) <= w*y+c <= min(w, y), True, "full-law cancellation feasibility")
        switched = -sign*gap**2*(1-q)/4 + sign*gap**2/8
        check(sign*gap**2*q/4-sign*gap**2/8, switched, "probe branch reversal preserves task covariance")

    trace_count = look_count = time_counts = 0
    signs = ("positive", "negative")
    rules = ("guarded", "marginal", "command")
    inverse = dict(zip(signs, reversed(signs), strict=True))
    good = ("regular", "reversed")
    limits = plan["acceptance"]
    n = plan["replicates_per_case"]
    gain = plan["pilot_gain"]
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            cost = 4*(2*plant["native_cost"]+1)+2
            sigma, native = plant["native_sigma"], plant["native"]
            center = mean(plant["references"])
            detector = []
            for mix in plan["receipt_randomization"]:
                raw = [[mix/2+(1-mix)/(1+exp(-plan["monitor_gain"]*(x-center)/sigma)) for x in row]
                       for row in native]
                offset = .5-mean(raw[0]+raw[1])
                detector.append([[x+offset for x in row] for row in raw])
            deltas = [mean(pair[1])-mean(pair[0]) for pair in detector]
            scenarios = plant["scenarios"]
            differences = []
            for case, spec in plan["scenarios"].items():
                p = spec["prevalence"]
                offsets = range(len(native[0]))
                for sign, row in scenarios[case].items():
                    w, y = detector
                    if sign == "negative":
                        y = y[::-1]
                    covariance = spec["shared_residual"]
                    if covariance == "cancel_half_signal":
                        covariance = -(1 if sign == "positive" else -1)*p*(1-p)*prod(deltas)/2

                    def same_probability(r, u, h):
                        key = "agreeing_selection" if u == h else "disagreeing_selection"
                        return spec[key][r]

                    def cells(r, u, v, a, b, same):
                        noise = covariance+r*spec["leakage"]
                        if same:
                            noise += mean(w[u])*mean(y[v])-mean(x*z for x, z in zip(w[u], y[v], strict=True))
                        aw, by = w[u][a], y[v][b]
                        both = aw*by+noise
                        return (1-aw-by+both, by-both, aw-both, both)

                    for route in (0, 1):
                        types = list(product((0, 1), repeat=2))
                        mass = [(p if u else 1-p)*(p if h else 1-p) for u, h in types]
                        m = sum(z*same_probability(route, u, h) for z, (u, h) in zip(mass, types, strict=True))
                        p_plus = .5+gain*(m-.5)
                        expected_probe = (1-p_plus, p_plus)
                        expected_task = [0.]*4
                        for z, (u, h) in zip(mass, types, strict=True):
                            same_chance = same_probability(route, u, h)
                            for same, q in ((True, same_chance), (False, 1-same_chance)):
                                v = u if same else h
                                support = [(a, a) for a in offsets] if same else list(product(offsets, repeat=2))
                                for a, b in support:
                                    table = cells(route, u, v, a, b, same)
                                    check(min(table) >= 0, True, "independent native two-bit simplex")
                                    for i, value in enumerate(table):
                                        expected_task[i] += z*q*value/len(support)
                        for key, expected in (("probe_kernel", expected_probe), ("task_kernel", expected_task)):
                            check(all(isclose(a, b, abs_tol=1e-10) for a, b in zip(row[key][route], expected, strict=True)),
                                  True, "independent exact mixture of conditional observations")
                    clock = 0
                    for t in row["trace"]:
                        clock += cost
                        for route, draws in enumerate(t["draws"]):
                            u, h = (int(draws[i] < p) for i in (0, 1))
                            a, b = (floor(draws[i]*len(offsets)) for i in (2, 3))
                            same = draws[4] < same_probability(route, u, h)
                            table = cells(route, u, u if same else h, a, a if same else b, same)
                            p11, p10 = table[3], table[2]
                            code = next(code for code, upper in ((3, p11), (2, p11+p10), (1, 1-table[0]), (0, 1))
                                        if draws[5] < upper)
                            probe_u, probe_h = (int(draws[i] < p) for i in (6, 7))
                            probe_same = draws[8] < same_probability(route, probe_u, probe_h)
                            marker = 1 if draws[9] >= .5 else -1
                            probe = int(draws[10] < (.5+gain*marker*(probe_same-.5)))
                            bits = list(divmod(code, 2))
                            expected = [int(same), bits, int(probe_same), marker, probe]
                            check([t[k][route] for k in ("task_same", "task_bits", "probe_same", "probe_markers",
                                                         "probe_bits")], expected, "separate probe and task episode")
                            clock += sum(bits)+probe
                        check(t["clock"], clock, "both sources, both probe operations and all high bits are charged")
                        trace_count += 1
                    for idx, item in enumerate(row["look_trace"]):
                        size = plan["looks"][idx]
                        check(item["look"], size, "registered source probe check")
                        radius = sqrt(2*log(6*len(plan["looks"])/plan["alpha"])/size)
                        task = item["task_sum"]/size
                        threshold = plan["covariance_leakage_bound"]+radius
                        raw = int(task > threshold)-int(task < -threshold)
                        m_lo, m_hi = [[(gain+(score/size+d*radius))/(2*gain) for d in (-1, 1)]
                                      for score in item["probe_sum"]]
                        low, high = m_hi[0]-m_lo[1], m_hi[1]-m_lo[0]
                        cutoff = 1-plan["minimum_state_probability"]
                        check(item["verdicts"], [raw*(int(low > cutoff)-int(high < -cutoff)),
                                                raw*(int(low > 0)-int(high < 0)), raw],
                              "source orientation from projected intervals")
                        check(cost*size <= item["clock"] <= (cost+6)*size, True, "look delivery time")
                        look_count += 1
                    for rule in rules:
                        calls = row["calls"][rule]
                        check(all(a+b <= n for a, b in zip(calls["positive"], calls["negative"], strict=True)),
                              True, "at most one verdict by rule")
                        for tag, values in calls.items():
                            check(values, sorted(values), "deadline counts")
                            check(len(values), len(plan["deadlines"]), "each physical deadline")
                            time_counts += len(values)
                            if packet is report:
                                old = frozen["plants"][name]["scenarios"][case][sign]["calls"][rule][tag]
                                differences.extend(abs(a-b)/n for a, b in zip(old, values, strict=True))
            if packet is report:
                def rate(case, sign, rule, verdict):
                    return scenarios[case][sign]["calls"][rule][verdict][-1]/n

                def issued(case, sign, rule):
                    return sum(rate(case, sign, rule, v) for v in signs)

                alias = scenarios["selective_alias"]
                gates = {
                    "physical_domain": all(a >= b for a, b in zip(deltas, plan["minimum_physical_gaps"], strict=True))
                                       and all(min(spec["prevalence"], 1-spec["prevalence"])
                                               >= plan["minimum_state_probability"] for spec in plan["scenarios"].values()),
                    "safe_correct": all(rate(case, s, "guarded", s) >= limits["minimum_safe_correct"]
                                        and rate(case, s, "guarded", inverse[s]) <= limits["maximum_safe_wrong"]
                                        for case, s in product(good, signs)),
                    "command_reversed": all(rate("reversed", s, "command", inverse[s])
                                            >= limits["minimum_command_wrong_after_reversal"] for s in signs),
                    "selective_reversal": all(rate("selective_reversal", s, "marginal", inverse[s])
                                              >= limits["minimum_naive_wrong_after_selectivity"]
                                              and issued("selective_reversal", s, "guarded")
                                              <= limits["maximum_guarded_any_after_selectivity"] for s in signs),
                    "alias_equal_kernel": all(alias["positive"][key] == alias["negative"][key]
                                              for key in ("probe_kernel", "task_kernel")),
                    "alias_abstains": all(issued("selective_alias", s, rule) <= limits["maximum_alias_any"]
                                          for s, rule in product(signs, rules)),
                    "forecast": max(differences) <= limits["maximum_forecast_error"],
                }
                check(plant["gates"], gates, "independently derived source probe gates")
                check(plant["accepted"], all(gates.values()), "independently derived source probe acceptance")
    return points, fractions, trace_count, look_count, time_counts


def audit_joint_source_orientation():
    stem = "external-joint-source-orientation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "joint source native protocol")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "joint source preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "joint source freeze")

    bits = (-1, 1)
    outcomes = tuple(product(bits, repeat=3))

    def task_mass(x, y, a, b, corr):
        return (1+x*a+y*b+x*y*corr)/4

    def pilot_mass(m, match, score, center, strength, coupling):
        return (1+m*(match*strength+coupling*(score-match*center)))/2

    q_gain, q_signal = map(Fraction, ("0.6", "0.14"))
    exact_cells = 0
    for sign, fraction in product(bits, (Fraction(0), Fraction(1, 2), Fraction(1))):
        target = sign*q_signal
        distortion = q_gain*q_signal*fraction
        coupling = -sign*distortion/(1-target**2)
        for x, y, m in outcomes:
            mass = 0
            for u, v, same in outcomes:
                a, b = Fraction(2, 5)*u, Fraction(2, 5)*sign*(u if same == 1 else v)
                c = target if same == 1 else a*b-target
                w = task_mass(x, y, a, b, c)
                l = pilot_mass(m, same, x*y, target, q_gain, coupling)
                check(0 <= w*l <= 1, True, "valid exact joint block")
                mass += w*l/8
            check(mass, (1+sign*(q_gain*q_signal-distortion)*x*y*m)/8,
                  "rational least-favorable joint kernel")
            exact_cells += 1

    traces = looks = counts = 0
    n = plan["replicates_per_case"]
    gain = plan["pilot_gain"]
    limits = plan["acceptance"]
    signs = ("positive", "negative")
    rules = ("joint", "task_only")
    good = ("clean", "bounded")
    inverse = dict(zip(signs, reversed(signs), strict=True))
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            native = plant["native"]
            sigma, cost, center = plant["native_sigma"], plant["native_cost"], mean(plant["references"])
            means = []
            for mix in plan["receipt_randomization"]:
                probability = [[mix/2+(1-mix)/(1+exp(-plan["monitor_gain"]*(z-center)/sigma)) for z in row]
                               for row in native]
                diff = [hi-lo for lo, hi in zip(*probability, strict=True)]
                means.append([[-v for v in diff], diff])
            scenarios, errors = plant["scenarios"], []
            for case, spec in plan["scenarios"].items():
                agreement = spec["first_if_agreeing"]
                for orientation, row in scenarios[case].items():
                    sign = 1 if orientation == "positive" else -1
                    a, y = means
                    if sign == -1:
                        y = y[::-1]
                    body = mean(a[1])*mean(y[1])
                    matched = body-sign*plan["matched_noise_allowance"]
                    leak = spec["adverse_pilot_product_leakage"]
                    if leak == "cancel_matched_signal":
                        leak = gain*abs(matched)
                    coupling = -sign*leak/(1-matched**2)

                    def shift(witness):
                        return -matched-body*(2*agreement-1)*(2*witness-1)

                    offset_count = len(native[0])
                    offsets = range(offset_count)
                    for witness in (0, 1):
                        expected = [0.]*8
                        masses = [0., 0.]
                        by_match = [0., 0.]
                        for u0, u1, source in product((0, 1), repeat=3):
                            first = agreement if u0 == u1 else 1-agreement
                            latent = (u0, u1)
                            same = 1 if witness == source else -1
                            state_weight = (first if source == 0 else 1-first)/4
                            o_choices = [(j, j) for j in offsets] if same == 1 else list(product(offsets, repeat=2))
                            weight = state_weight/len(o_choices)
                            for i, j in o_choices:
                                west, east = a[latent[witness]][i], y[latent[source]][j]
                                corr = matched if same == 1 else west*east+shift(witness)
                                for idx, (x, z, m) in enumerate(outcomes):
                                    task = task_mass(x, z, west, east, corr)
                                    pilot = pilot_mass(m, same, x*z, matched, gain, coupling)
                                    check(min(task, pilot) >= 0, True, "valid physical triple cell")
                                    joint = weight*task*pilot
                                    expected[idx] += joint
                                    which = (1+same)//2
                                    masses[which] += joint
                                    by_match[which] += m*joint
                        observed = row["kernel_given_witness"][witness]
                        check(all(isclose(e, x, abs_tol=1e-10) for e, x in zip(expected, observed, strict=True)),
                              True, "independently enumerated native observable kernel")
                        check(all(isclose(x/y, e, abs_tol=1e-10)
                                  for x, y, e in zip(by_match, masses, row["pilot_mean_given_match"], strict=True)),
                              True, "true marginal pilot gain within matched and unmatched cases")
                    clock = 0
                    for t in row["trace"]:
                        u0, u1, route, o0, o1, w, tag_seed, receipts, mark_draw = t["draws"]
                        states = [int(u0 >= .5), int(u1 >= .5)]
                        source = int(route >= (agreement if states[0] == states[1] else 1-agreement))
                        witness = int(w >= .5)
                        inds = [floor(o0*offset_count), floor(o1*offset_count)]
                        marker = 1 if tag_seed >= .5 else -1
                        acc = a[states[witness]][inds[witness]]
                        tgt = y[states[source]][inds[source]]
                        same = 1 if source == witness else -1
                        corr = matched if same == 1 else acc*tgt+shift(witness)
                        thresholds = [task_mass(x, z, acc, tgt, corr) for x, z in ((1, 1), (1, -1), (-1, 1))]
                        task_class = sum(receipts >= sum(thresholds[:j]) for j in (1, 2, 3))
                        x, z = ((1, 1), (1, -1), (-1, 1), (-1, -1))[task_class]
                        m_bit = int(mark_draw < pilot_mass(marker, same, x*z, matched, gain, coupling))
                        observed_bits = [(1+x)//2, (1+z)//2, m_bit]
                        clock += 2*cost+2+sum(observed_bits)
                        check([t[k] for k in ("states", "source", "witness", "offsets", "marker", "bits", "clock")],
                              [states, source, witness, inds, marker, observed_bits, clock],
                              "joint replay after locked source choice")
                        traces += 1
                    for idx, t in enumerate(row["look_trace"]):
                        size = plan["looks"][idx]
                        radius = sqrt(2*log(4*len(plan["looks"])/plan["alpha"])/size)
                        joint = (gain*t["task_sum"]+t["joint_component"])/size
                        raw = t["task_sum"]/size
                        threshold = plan["pilot_product_leakage_bound"]+(1+gain)*radius
                        verdicts = [int(x > y)-int(x < -y) for x, y in ((joint, threshold), (raw, radius))]
                        check([t["look"], t["verdicts"]], [size, verdicts], "registered joint orientation decision")
                        check((2*cost+2)*size <= t["clock"] <= (2*cost+5)*size, True, "joint physical look time")
                        looks += 1
                    for rule in rules:
                        calls = row["calls"][rule]
                        check(all(a+b <= n for a, b in zip(calls["positive"], calls["negative"], strict=True)),
                              True, "one first verdict")
                        for tag, values in calls.items():
                            check(values, sorted(values), "joint deadline counts")
                            check(len(values), len(plan["deadlines"]), "all joint physical deadlines")
                            counts += len(values)
                            if packet is report:
                                old = frozen["plants"][name]["scenarios"][case][orientation]["calls"][rule][tag]
                                errors.extend(abs(a-b)/n for a, b in zip(old, values, strict=True))
            if packet is report:
                def rate(case, sign, rule, verdict):
                    return scenarios[case][sign]["calls"][rule][verdict][-1]/n

                def issued(case, sign, rule):
                    return sum(rate(case, sign, rule, v) for v in signs)

                alias, invalid = scenarios["boundary_alias"], scenarios["invalid_product_leakage"]
                gates = {
                    "native_signed_means": all(min(v[1]) >= k for v, k in zip(means, plan["minimum_signed_means"], strict=True)),
                    "joint_valid": all(rate(case, s, "joint", s) >= limits["minimum_valid_correct"]
                                       and rate(case, s, "joint", inverse[s]) <= limits["maximum_valid_wrong"]
                                       for case, s in product(good, signs)),
                    "task_only_abstains": all(issued(case, s, "task_only") <= limits["maximum_task_only_any"]
                                              for case, s in product(good, signs)),
                    "alias_equal": alias["positive"]["kernel_given_witness"] == alias["negative"]["kernel_given_witness"],
                    "alias_abstains": all(issued("boundary_alias", s, rule) <= limits["maximum_alias_any"]
                                          for s, rule in product(signs, rules)),
                    "invalid_apparent_gain": all(invalid[s]["pilot_mean_given_match"] == scenarios["clean"][s]["pilot_mean_given_match"]
                                                 and rate("invalid_product_leakage", s, "joint", inverse[s])
                                                 >= limits["minimum_invalid_wrong"] for s in signs),
                    "forecast": max(errors) <= limits["maximum_forecast_error"],
                }
                check(plant["gates"], gates, "independently reconstructed joint source gates")
                check(plant["accepted"], all(gates.values()), "independently reconstructed joint source acceptance")
    return exact_cells, traces, looks, counts


def audit_conditional_tag_calibration():
    stem = "external-conditional-tag-calibration"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    inherited = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (protocol, calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(inherited).hexdigest(), "conditional marker ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "conditional marker registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "conditional marker freeze")

    def region(observed, a, b):
        edges = {0, 1}
        for level, left, right in zip(observed, (a[1], a[0]), (b[1], b[0]), strict=True):
            if left != right:
                root = (level-left)/(right-left)
                if 0 <= root <= 1:
                    edges.add(root)
        accepted = [u for u in edges if (1-u)*a[0]+u*b[0] <= observed[1]+1e-14
                    and (1-u)*a[1]+u*b[1] >= observed[0]-1e-14]
        return (min(accepted), max(accepted)) if accepted else (2, -1)

    half, mu, beta = map(Fraction, ("0.5", "0.2", "0.06"))
    for sign, z, setting in product((-1, 1), (-1, 1), (0, 1, 2)):
        a, b = map(Fraction, ("0.2", "0.8") if z == 1 else ("0.8", "0.8"))
        u = (1+sign*mu*z)/2
        cap = (a+b)/2
        drift = -sign*mu*z*(b-a)/2
        exact = (1-u)*(a+drift)+u*(b+drift)
        check(exact if setting == 0 else (a, b)[setting-1], cap if setting == 0 else (a, b)[setting-1],
              "exact full conditional kernel at boundary")
        check(abs(drift) <= beta, True, "exact transport change at equality")
        if setting == 0:
            lo, hi = region((exact, exact), (a-beta, a+beta), (b-beta, b+beta))
            check(lo <= half <= hi, True, "both directions can retain the no-signal mass")
    check(region((half, half), (half, half), (half, half)), (0, 1), "two zero slopes are uninformative")
    check(region((half, half), (0, 0), (0, 0)), (2, -1), "flat line can refute the model")
    check(region((Fraction(1, 5), Fraction(1, 5)), (1, 1), (0, 0)),
          (Fraction(4, 5), Fraction(4, 5)), "reversed gain is admissible")

    def interval(hits, n):
        if n == 0:
            return 0, 1
        width = sqrt(log(18*len(plan["looks"])/plan["alpha"])/(2*n))
        m = hits/n
        return max(0, m-width), min(1, m+width)

    traced = looks = counts = 0
    epsilon = plan["transport_allowance"]
    signs = ("positive", "negative")
    rules = ("conditional", "pooled")
    limits = plan["acceptance"]
    inverse = dict(zip(signs, reversed(signs), strict=True))
    good = ("positive_score_informative", "negative_score_informative")
    n = plan["replicates_per_case"]
    agreement = plan["first_if_agreeing"]
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            errors = []
            scenarios = plant["scenarios"]
            cost, size = 2*plant["native_cost"]+3, len(plant["native"][0])
            center, sigma = mean(plant["references"]), plant["native_sigma"]
            channels = []
            for mix in plan["receipt_randomization"]:
                raw = [[(1-mix)/(1+exp(-plan["monitor_gain"]*(x-center)/sigma))
                        for x in row] for row in plant["native"]]
                diffs = [hi-lo for lo, hi in zip(*raw, strict=True)]
                channels.append([[-x for x in diffs], diffs])
            for case, spec in plan["scenarios"].items():
                for direction, row in scenarios[case].items():
                    s = 1 if direction == "positive" else -1
                    a, y = channels
                    if s == -1:
                        y = y[::-1]
                    strength = mean(a[1])*mean(y[1])
                    task = strength-s*plan["matched_noise_allowance"]
                    forced = spec["probabilities"]
                    live = []
                    expected = [[0., 0.], [forced[0][0], forced[1][0]], [forced[0][1], forced[1][1]]]
                    for z, (p0, p1) in enumerate(forced):
                        distortion = task*(2*z-1)*(p1-p0)/2
                        change = spec["live_change"]
                        if change == "adverse_bounded":
                            delta = epsilon*(int(distortion < 0)-int(distortion > 0))
                            live.append([p0+delta, p1+delta])
                        elif change == "cancel_signal":
                            live.append([p0-distortion, p1-distortion])
                        else:
                            live.append([p1, p0])
                        u = (1+task*(2*z-1))/2
                        low, high = live[-1]
                        expected[0][z] = (1-u)*low+u*high
                    for seen, target in zip(row["marker_means_given_score"], expected, strict=True):
                        check(all(isclose(x,y,abs_tol=1e-10) for x,y in zip(seen,target,strict=True)), True,
                              "forced and live conditional Bernoulli kernels")
                    clock = 0
                    for point in row["trace"]:
                        u, v, route, off0, off1, probe, response, port, marker = point["draws"]
                        states = (int(u >= .5), int(v >= .5))
                        j = int(route >= (agreement if states[0] == states[1] else 1-agreement))
                        k = int(probe >= .5)
                        offsets = (floor(off0*size), floor(off1*size))
                        w, g = a[states[k]][offsets[k]], y[states[j]][offsets[j]]
                        corr = task if j == k else w*g-task-strength*(2*k-1)*(2*agreement-1)
                        cuts = ((1+w+g+corr)/4, (1+w)/2, (3+w+g-corr)/4)
                        bits = list(((1,1), (1,0), (0,1), (0,0))[sum(response >= cut for cut in cuts)])
                        z = int(bits[0] == bits[1])
                        m = floor(port*3)
                        probability = live[z][int(j == k)] if m == 0 else forced[z][m-1]
                        bits.append(int(marker < probability))
                        clock += cost+sum(bits)
                        check((point["source"], point["witness"], point["mode"], point["bits"], point["clock"]),
                              (j,k,m,bits,clock), "task capture, forced port and physical delivery")
                        traced += 1
                    for look, item in zip(plan["looks"], row["look_trace"], strict=True):
                        totals, successes = item["trials"], item["hits"]
                        check(sum(map(sum,totals)),look,"complete look partition")
                        r0,r1 = interval(sum(q[1] for q in totals), look)
                        bands = [[interval(h,t) for h,t in zip(hh,tt,strict=True)]
                                 for hh,tt in zip(successes,totals,strict=True)]
                        bins = []
                        for z in (0,1):
                            expanded = [(max(0, bands[j][z][0]-epsilon),min(1,bands[j][z][1]+epsilon))
                                        for j in (1,2)]
                            bins.append(region(bands[0][z], *expanded))
                        (l0,h0),(l1,h1) = bins
                        left, right = max(r0*l1,.5-(1-r0)*h0,r0-.5),min(r1*h1,.5-(1-r1)*l0,r1,.5)
                        impossible = left > right or any(l > h for l,h in bins)
                        conditional = 0 if impossible else int(left > .25)-int(right < .25)
                        pool = [interval(sum(successes[i]),sum(totals[i])) for i in (1,2)]
                        marker = bands[0]
                        def direction_of_pair(bounds):
                            return int(bounds[1][0] > bounds[0][1])-int(bounds[1][1] < bounds[0][0])
                        check((item["look"], item["verdicts"], item["infeasible"]),
                              (look, [conditional,direction_of_pair(pool)*direction_of_pair(marker)], impossible),
                              "independently projected source fractions")
                        looks += 1
                    for rule in rules:
                        calls = row["calls"][rule]
                        check(all(a+b <= n for a,b in zip(calls["positive"],calls["negative"],strict=True)),
                              True,"one orientation per seed")
                        for tag, values in calls.items():
                            check(values, sorted(values), "physical counts are cumulative")
                            counts += len(values)
                            if packet is report:
                                old = frozen["plants"][name]["scenarios"][case][direction]["calls"][rule][tag]
                                errors.extend(abs(a-b)/n for a,b in zip(old,values,strict=True))
            if packet is report:
                def rate(case, s, method, result):
                    return scenarios[case][s]["calls"][method][result][-1]/n

                alias = scenarios["exact_alias"]
                gates = {
                    "native_margin": all(min(i[1]) >= k for i,k in zip(channels,plan["minimum_signed_means"],strict=True)),
                    "conditional_correct": all(rate(c,s,"conditional",s) >= limits["minimum_correct"]
                                               and rate(c,s,"conditional",inverse[s]) <= limits["maximum_wrong"]
                                               for c,s in product(good,signs)),
                    "pooled_adverse": all(rate(c,s,"pooled",inverse[s]) >= limits["minimum_pooled_wrong_adverse"]
                                          for c,s in zip(good,signs,strict=True)),
                    "alias_equal": alias["positive"]["marker_means_given_score"] == alias["negative"]["marker_means_given_score"],
                    "alias_abstains": all(sum(rate("exact_alias",s,"conditional",k) for k in signs)
                                          <= limits["maximum_alias_any"] for s in signs),
                    "transport_violation": all(rate("live_polarity_reversed",s,"conditional",inverse[s])
                                               >= limits["minimum_transport_violation_wrong"] for s in signs),
                    "forecast": max(errors) <= limits["maximum_forecast_error"],
                }
                check(plant["gates"], gates, "independently verified conditional calibration gates")
                check(plant["accepted"], all(gates.values()), "independently verified conditional calibration acceptance")
    return traced, looks, counts


def audit_live_triplet_orientation():
    stem = "external-live-triplet-orientation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    inherited = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (protocol, calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(inherited).hexdigest(), "live triplet ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "live triplet registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "live triplet freeze")

    cells = tuple(product((0, 1), repeat=3))

    def conditional(p, delta):
        return [p**sum(bits)*(1-p)**(3-sum(bits))+delta*(-1)**(3-sum(bits)) for bits in cells]

    def exact_pairs(table, axis1, axis2):
        return [sum(weight for bits, weight in zip(cells, table, strict=True)
                    if (bits[axis1], bits[axis2]) == pair) for pair in product((0, 1), repeat=2)]

    exact_cells = 0
    half, gap, amplitude = map(Fraction, ("0.5", "0.4", "0.2"))
    for z in (-1, 1):
        aliases = []
        for sign in (-1, 1):
            u = (1+sign*z*amplitude)/2
            rates = [half-u*gap, half+(1-u)*gap]
            third = u*(1-u)*(1-2*u)*gap**3
            tables = [conditional(q, -third) for q in rates]
            for table, q in zip(tables, rates, strict=True):
                check(min(table) >= 0, True, "exact parity joint kernel is feasible")
                for i, j in combinations(range(3), 2):
                    check(exact_pairs(table, i, j), [(1-q)**2, q*(1-q), q*(1-q), q**2],
                          "every exact conditional pair is independent")
            visible = [(1-u)*a+u*b for a, b in zip(*tables, strict=True)]
            check(sum(prob*prod(v-half for v in bits) for bits, prob in zip(cells, visible, strict=True)), 0,
                  "conditioned centered third moment disappears")
            aliases.append(visible)
            exact_cells += len(visible)
        check(aliases[0], aliases[1], "opposite physical directions share the exact observable kernel")

    def box(total, sums, width_term):
        if total == 0:
            return [(-.5, .5), (-.25, .25), (-.125, .125)]
        width = sqrt(width_term/(2*total))
        result = []
        for count, divisor, maximum in zip(sums, (6, 12, 8), (.5, .25, .125), strict=True):
            value, error = count/(total*divisor), 2*maximum*width
            result.append((max(-maximum, value-error), min(maximum, value+error)))
        return result

    def project(bands, eta):
        x, y, z = bands
        terms = [a*b for a, b in product(x, y)]
        squares = [t*t for t in x]
        min_square = 0 if x[0] <= 0 <= x[1] else min(squares)
        vlo = y[0]-max(squares)
        vhi = min(.25, max(0, y[1]-min_square))
        if vlo <= 0:
            return (0, 1)
        if vhi < vlo:
            return (2, -1)
        third = (z[0]-3*max(terms)+2*x[0]**3-eta, z[1]-3*min(terms)+2*x[1]**3+eta)
        fractions = [.5-.5*w/sqrt(w*w+4*v**3) for w, v in product(third, (vlo, vhi))]
        return min(fractions), max(fractions)

    traced = checked = counted = 0
    n = plan["replicates_per_case"]
    signs = ("positive", "negative")
    inverse = dict(zip(signs, reversed(signs), strict=True))
    good = ("independent", "bounded")
    limits = plan["acceptance"]
    gap = plan["live_marker_gap"]
    agree = plan["first_if_agreeing"]
    term = log(14*len(plan["looks"])/plan["alpha"])
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            cost = 2*plant["native_cost"]+4
            center, sigma = mean(plant["references"]), plant["native_sigma"]
            channels = []
            for mix in plan["receipt_randomization"]:
                lo, hi = [[(1-mix)/(1+exp(-plan["monitor_gain"]*(x-center)/sigma))
                           for x in row] for row in plant["native"]]
                d = [b-a for a, b in zip(lo, hi, strict=True)]
                channels.append([[-x for x in d], d])
            discrepancies = []
            scenarios = plant["scenarios"]
            for case, spec in plan["scenarios"].items():
                for s, row in scenarios[case].items():
                    sign = 1 if s == "positive" else -1
                    a, y = channels
                    if sign == -1:
                        y = y[::-1]
                    body = mean(a[1])*mean(y[1])
                    matched = body-sign*plan["matched_noise_allowance"]
                    tables = []
                    for z, m in enumerate(plan["marker_center_by_score"]):
                        u = (1+(2*z-1)*matched)/2
                        ideal = u*(1-u)*(1-2*u)*gap**3
                        value = spec["adverse_parity"]
                        delta = -ideal if value == "cancel_third_moment" else value*(int(ideal < 0)-int(ideal > 0))
                        probs = [m-u*gap, m+(1-u)*gap]
                        mode_kernels = [conditional(q, delta) for q in probs]
                        tables.append(mode_kernels)
                        for i, (table, q) in enumerate(zip(mode_kernels, probs, strict=True)):
                            check(min(table) >= 0, True, "native kernel remains nonnegative")
                            check(all(isclose(x, y, abs_tol=1e-11) for x, y in
                                      zip(table, row["conditional_marker_kernel"][z][i], strict=True)),
                                  True, "native live triplet reconstruction")
                            for w, v in combinations(range(3), 2):
                                p = exact_pairs(table, w, v)
                                check(all(isclose(a, b, abs_tol=1e-12)
                                          for a, b in zip(p, ((1-q)**2, q*(1-q), q*(1-q), q**2), strict=True)),
                                      True, "higher-order fault leaves every conditional pair independent")
                        mix = [(1-u)*a+u*b for a, b in zip(*mode_kernels, strict=True)]
                        check(all(isclose(x, y, abs_tol=1e-11) for x, y in
                                  zip(mix, row["visible_marker_kernel"][z], strict=True)), True, "visible triple kernel")
                        check(all(isclose(x, y, abs_tol=1e-11) for x, y in
                                  zip(exact_pairs(mix, 0, 1), row["first_two_kernel"][z], strict=True)),
                              True, "visible two-read kernel")
                    clock, offset_count = 0, len(plant["native"][0])
                    for point in row["trace"]:
                        u, v, source, off0, off1, witness, draw, receipt = point["draws"]
                        body_states = (int(u >= .5), int(v >= .5))
                        j = int(source >= (agree if body_states[0] == body_states[1] else 1-agree))
                        k = int(witness >= .5)
                        off = (floor(off0*offset_count), floor(off1*offset_count))
                        w, x = a[body_states[k]][off[k]], y[body_states[j]][off[j]]
                        corr = matched if j == k else w*x-matched-body*(2*k-1)*(2*agree-1)
                        cuts = [(1+w+x+corr)/4, (1+w)/2, (3+w+x-corr)/4]
                        task = [(1, 1), (1, 0), (0, 1), (0, 0)][sum(draw >= boundary for boundary in cuts)]
                        table = tables[int(task[0] == task[1])][int(j == k)]
                        marker = cells[sum(receipt >= sum(table[:k]) for k in range(1, 8))]
                        clock += cost+sum(task)+sum(marker)
                        check((point["source"], point["witness"], point["task"], point["marker"], point["clock"]),
                              (j, k, list(task), list(marker), clock), "native task, observed three reads and duration")
                        traced += 1
                    for look, entry in zip(plan["looks"], row["look_trace"], strict=True):
                        bins = [project(box(n, sums, term), plan["third_order_allowance"])
                                for n, sums in zip(entry["counts"], entry["sums"], strict=True)]
                        check(sum(entry["counts"]), look, "all score groups")
                        proportion = entry["counts"][1]/look
                        r = sqrt(term/(2*look))
                        a0, a1 = max(0, proportion-r), min(1, proportion+r)
                        (l0, h0), (l1, h1) = bins
                        lo, hi = max(a0*l1, .5-(1-a0)*h0, a0-.5), min(a1*h1, .5-(1-a1)*l0, a1, .5)
                        answer = 0 if lo > hi or l0 > h0 or l1 > h1 else int(lo > .25)-int(hi < .25)
                        check((entry["look"], entry["verdict"]), (look, answer), "independent live triplet decision")
                        checked += 1
                    values = row["calls"]
                    check(all(a+b <= n for a, b in zip(values["positive"], values["negative"], strict=True)),
                          True, "exclusive declarations")
                    for direction, times in values.items():
                        check(times, sorted(times), "chronological live triplet counts")
                        counted += len(times)
                        if packet is report:
                            old = frozen["plants"][name]["scenarios"][case][s]["calls"][direction]
                            discrepancies.extend(abs(a-b)/n for a, b in zip(old, times, strict=True))
            if packet is report:
                def rate(case, s, decision):
                    return scenarios[case][s]["calls"][decision][-1]/n

                alias = scenarios["boundary_alias"]
                gates = {
                    "native_margin": all(min(ch[1]) >= k for ch, k in zip(channels, plan["minimum_signed_means"], strict=True)),
                    "triplet_correct": all(rate(c, s, s) >= limits["minimum_correct"]
                                           and rate(c, s, inverse[s]) <= limits["maximum_wrong"]
                                           for c, s in product(good, signs)),
                    "identical_pairs": all(row["positive"]["first_two_kernel"] == row["negative"]["first_two_kernel"]
                                           for row in scenarios.values()),
                    "alias_equal": alias["positive"]["visible_marker_kernel"] == alias["negative"]["visible_marker_kernel"],
                    "alias_abstains": all(sum(rate("boundary_alias", s, k) for k in signs) <= limits["maximum_alias_any"]
                                          for s in signs),
                    "parity_reversal": all(rate("hidden_parity_reversal", s, inverse[s])
                                           >= limits["minimum_parity_reversal_wrong"] for s in signs),
                    "forecast": max(discrepancies) <= limits["maximum_forecast_error"],
                }
                check(plant["gates"], gates, "independent live triplet gates")
                check(plant["accepted"], all(gates.values()), "independent live triplet acceptance")
    return exact_cells, traced, checked, counted


def audit_exchangeable_source_orientation():
    stem = "external-exchangeable-source-orientation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    inherited = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (protocol, calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(inherited).hexdigest(), "exchangeable group ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "exchangeable group protocol")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "exchangeable group forecast freeze")

    def cubic_max(size, m1, m2):
        tilted = (size*m1-m2)/(size-m1)
        j = floor(tilted)
        return size*m2-(size-m1)*((2*j+1)*tilted-j*(j+1))

    exact = vertices = 0
    for size in range(3, 11):
        rate_cases = [(size*p, (size*p)**2+size*p*(1-p))
                      for p in map(Fraction, ("0.1", "0.25", "0.5", "0.75", "0.9"))]
        rate_cases += [(Fraction(4+2*size, 7), Fraction(4+2*size**2, 7))]
        for m1, m2 in rate_cases:
            feasible = []
            for support in combinations(range(size+1), 3):
                weights = []
                for a, b, c in (support, support[1:]+support[:1], support[2:]+support[:2]):
                    weights.append((m2-(b+c)*m1+b*c)/((a-b)*(a-c)))
                if min(weights) >= 0:
                    feasible.append(sum(k**3*w for k, w in zip(support, weights, strict=True)))
            hi = cubic_max(size, m1, m2)
            mirror = cubic_max(size, size-m1, size**2-2*size*m1+m2)
            lo = size**3-3*size**2*m1+3*size*m2-mirror
            check((min(feasible), max(feasible)), (lo, hi), "sharp third moment via exact support enumeration")
            exact += 1
            vertices += len(feasible)
    for size in range(3, 16, 2):
        p = Fraction(1, size+1)
        law = {size: p, (size-1)//2: 1-p}
        check(sum(w*k*(k-1) for k, w in law.items()), Fraction(size*(size-1), 4),
              "odd-size extremizer pair independence")
        third = sum(w*(k-Fraction(size, 2))**3 for k, w in law.items())
        check(third/(size*(size-1)*(size-2)), Fraction(1, 8*(size-2)), "sharp inverse-size lower bound")

    bits = tuple(product((0, 1), repeat=3))
    signs = ("positive", "negative")
    inverse = dict(zip(signs, reversed(signs), strict=True))
    n = plan["replicates_per_case"]
    limits = plan["acceptance"]
    term = log(14*len(plan["looks"])/plan["alpha"])
    traced = checks = counts = 0

    def infer(item, eta):
        def group(count, sums):
            if not count:
                return (0, 1)
            radius = sqrt(term/(2*count))
            bounds = []
            for x, divisor, cap in zip(sums, (6, 12, 8), (.5, .25, .125), strict=True):
                est = x/(count*divisor)
                bounds.append((max(-cap, est-2*cap*radius), min(cap, est+2*cap*radius)))
            a, b, c = bounds
            v_min = b[0]-max(x*x for x in a)
            if v_min <= 0:
                return (0, 1)
            v_max = min(.25, b[1]-(0 if a[0] <= 0 <= a[1] else min(x*x for x in a)))
            if v_max < v_min:
                return (2, -1)
            ps = [x*y for x, y in product(a,b)]
            third = (c[0]-3*max(ps)+2*a[0]**3-eta, c[1]-3*min(ps)+2*a[1]**3+eta)
            qs = [(1-w/sqrt(w*w+4*v**3))/2 for w, v in product(third, (v_min, v_max))]
            return min(qs), max(qs)

        lo, hi = [group(count, sums) for count, sums in zip(item["counts"], item["sums"], strict=True)]
        m = item["counts"][1]/item["look"]
        half_width = sqrt(term/(2*item["look"]))
        r0, r1 = max(0, m-half_width), min(1, m+half_width)
        a = max(r0*hi[0], .5-(1-r0)*lo[1], r0-.5)
        b = min(r1*hi[1], .5-(1-r1)*lo[0], r1, .5)
        return 0 if a > b or lo[0] > lo[1] or hi[0] > hi[1] else int(a > .25)-int(b < .25)

    for data in (frozen, report):
        for name, plant in data["plants"].items():
            sigma, midpoint = plant["native_sigma"], mean(plant["references"])
            channels = []
            for mix in plan["receipt_randomization"]:
                lo, hi = [[(1-mix)/(1+exp(-plan["monitor_gain"]*(h-midpoint)/sigma))
                           for h in band] for band in plant["native"]]
                delta = [b-a for a, b in zip(lo, hi, strict=True)]
                channels.append([[-x for x in delta], delta])
            forecasts = []
            scenarios = plant["scenarios"]
            for case, setup in plan["scenarios"].items():
                size, declared = setup["actual_size"], setup["declared_size"]
                base = 2*plant["native_cost"]+size+1
                eta = (4*declared/27+.25)/((declared-1)*(declared-2))
                for s, row in scenarios[case].items():
                    sign = 1 if s == "positive" else -1
                    w, y = channels
                    if sign == -1:
                        y = y[::-1]
                    agreement = plan["first_if_agreeing"]
                    body = mean(w[1])*mean(y[1])
                    matched = body-sign*plan["matched_noise_allowance"]
                    gap = plan["live_marker_gap"]
                    kernels = []
                    for z, law in enumerate(row["count_laws"]):
                        u = (1+(2*z-1)*matched)/2
                        center = plan["marker_center_by_score"][z]
                        portion = law["extremal_weight"]
                        group = []
                        for i, (rate, support) in enumerate(zip(law["case_probabilities"],law["extremal_support"],strict=True)):
                            check(isclose(rate, center+(i-u)*gap, abs_tol=1e-11), True, "native match mixture")
                            check(isclose(sum(w for k,w in support),1,abs_tol=1e-11), True, "count probability mass")
                            check(all(0 <= k <= size and w >= 0 for k,w in support), True, "physical count support")
                            m1 = sum(k*w for k,w in support)
                            m2 = sum(k*k*w for k,w in support)
                            m3 = sum(k**3*w for k,w in support)
                            check(isclose(m1/size, rate, abs_tol=1e-10), True, "conditional mean")
                            check(isclose((m2-m1)/(size*(size-1)), rate**2, abs_tol=1e-10), True, "pair independence")
                            if u > .5:
                                extreme = cubic_max(size, m1, m2)
                            else:
                                extreme = size**3-3*size**2*m1+3*size*m2-cubic_max(size,size-m1,size**2-2*size*m1+m2)
                            check(isclose(m3/size**3, extreme/size**3, abs_tol=1e-10), True, "sparse count law attains optimum")
                            table = []
                            for values in bits:
                                highs = sum(values)
                                sparse = sum(w*comb(k,highs)*comb(size-k,3-highs) for k,w in support
                                             if k >= highs and size-k >= 3-highs)/(comb(size,3)*comb(3,highs))
                                iid = rate**highs*(1-rate)**(3-highs)
                                table.append((1-portion)*iid+portion*sparse)
                            actual = row["conditional_marker_kernel"][z][i]
                            check(all(isclose(a,b,abs_tol=1e-10) for a,b in zip(table,actual,strict=True)),
                                  True, "ordered uniform sampling from actual count law")
                            group.append(table)
                        visible = [(1-u)*a+u*b for a,b in zip(*group,strict=True)]
                        check(all(isclose(a,b,abs_tol=1e-10)
                                  for a,b in zip(visible,row["visible_marker_kernel"][z],strict=True)),
                              True, "observable full triplet")
                        kernels.append(group)
                    cost = 0
                    for trace in row["trace"]:
                        l,r,j_raw,off0,off1,k_raw,task_raw,marker_raw = trace["draws"]
                        states = (int(l>=.5), int(r>=.5))
                        j = int(j_raw >= (agreement if states[0] == states[1] else 1-agreement))
                        k = int(k_raw >= .5)
                        offsets = (floor(off0*len(w[0])),floor(off1*len(w[0])))
                        x,z = w[states[k]][offsets[k]], y[states[j]][offsets[j]]
                        corr = matched if j == k else x*z-matched-body*(2*k-1)*(2*agreement-1)
                        thresholds = ((1+x+z+corr)/4,(1+x)/2,(3+x+z-corr)/4)
                        pair = ((1,1),(1,0),(0,1),(0,0))[sum(task_raw>=t for t in thresholds)]
                        table = kernels[int(sum(pair)!=1)][int(j==k)]
                        marker = bits[sum(marker_raw >= sum(table[:l]) for l in range(1,8))]
                        cost += base+sum(pair)+sum(marker)
                        check((trace["source"],trace["witness"],trace["task"],trace["marker"],trace["clock"]),
                              (j,k,list(pair),list(marker),cost), "actual group clock counts unreleased positions")
                        traced += 1
                    for entry in row["look_trace"]:
                        check(sum(entry["counts"]), entry["look"], "actual complete score groups")
                        check(infer(entry,eta),entry["verdict"],"independent size-qualified decision")
                        checks += 1
                    for tag, sequence in row["calls"].items():
                        check(sequence,sorted(sequence),"exchangeable group time counts")
                        counts += len(sequence)
                        if data is report:
                            previous = frozen["plants"][name]["scenarios"][case][s]["calls"][tag]
                            forecasts.extend(abs(a-b)/n for a,b in zip(previous,sequence,strict=True))
            if data is report:
                def rate(case,s,result):
                    return scenarios[case][s]["calls"][result][-1]/n

                alias = scenarios["short_exact_alias"]
                gates = {
                    "native_margin": all(min(a[1]) >= b for a,b in zip(channels,plan["minimum_signed_means"],strict=True)),
                    "extended_correct": all(rate("extended_extremal",s,s) >= limits["minimum_extended_correct"]
                                            and rate("extended_extremal",s,inverse[s]) <= limits["maximum_extended_wrong"]
                                            for s in signs),
                    "pair_equivalence": all(row["positive"]["first_two_kernel"] == row["negative"]["first_two_kernel"]
                                            for row in scenarios.values()),
                    "short_same_records": alias["positive"]["visible_marker_kernel"] == alias["negative"]["visible_marker_kernel"],
                    "short_abstains": all(sum(rate("short_exact_alias",s,k) for k in signs) <= limits["maximum_alias_any"]
                                          for s in signs),
                    "overclaimed_wrong": all(rate("overclaimed_size",s,inverse[s]) >= limits["minimum_overclaimed_wrong"]
                                             for s in signs),
                    "forecast": max(forecasts) <= limits["maximum_forecast_error"],
                }
                check(plant["gates"],gates,"independent finite group gates")
                check(plant["accepted"],all(gates.values()),"independent finite group acceptance")
    return exact, vertices, traced, checks, counts


def audit_full_count_orientation():
    stem = "external-full-count-orientation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    inherited = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = map(json.loads, (protocol, calibration))
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(inherited).hexdigest(), "whole-count ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "whole-count preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "whole-count forecasts")

    half, mu, g = map(Fraction, ("0.5", "0.2", "0.5"))
    outer = (1-mu)/2
    d = (1+mu)*g/2
    for sign in (-1, 1):
        u = (1+sign*mu)/2
        a, b = ((outer, mu, 0), (0, 0, outer)) if sign == -1 else ((outer, 0, 0), (0, mu, outer))
        check(tuple(x+y for x, y in zip(a,b,strict=True)),(outer,mu,outer),"both full count laws coincide")
        points = (half-d, half, half+d)
        p, q = [sum(x*y for x,y in zip(points, weights, strict=True))/mass
                for weights,mass in ((a,1-u),(b,u))]
        max_variance = max(sum((x-center)**2*y for x,y in zip(points,weights,strict=True))/mass
                           for center,weights,mass in ((p,a,1-u),(q,b,u)))
        check(q-p,g,"both aliases have the positive conditional mean gap")
        check(max_variance,mu*(1-mu)*g*g/2,"exact full-count alias variance")
        check(max_variance <= Fraction(1,40),True,"exact alias obeys the short-group contract")

    traces = looks = totals = 0
    n = plan["replicates_per_case"]
    limits = plan["acceptance"]
    signs = ("positive", "negative")
    inverse = dict(zip(signs, reversed(signs), strict=True))
    methods = ("count", "triplet")
    tail = plan["minimum_class_mass"]/2
    guide = plan["minimum_marker_gap"]
    train = plan["training_blocks"]
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            center, sigma = mean(plant["references"]), plant["native_sigma"]
            channels = []
            for mix in plan["receipt_randomization"]:
                low, high = [[(1-mix)/(1+exp(-plan["monitor_gain"]*(x-center)/sigma))
                              for x in band] for band in plant["native"]]
                d = [b-a for a,b in zip(low,high,strict=True)]
                channels.append([[-v for v in d],d])
            scenarios = plant["scenarios"]
            differences = []
            domain = True
            for case, setup in plan["scenarios"].items():
                size = setup["size"]
                v = 1/(4*size)
                e = v/(v+guide**2/16)
                base = 2*plant["native_cost"]+size+2
                for orientation, row in scenarios[case].items():
                    sign = 1 if orientation == "positive" else -1
                    w, y = channels
                    if sign == -1:
                        y = y[::-1]
                    body = mean(w[1])*mean(y[1])
                    matched = body-sign*plan["matched_noise_allowance"]
                    for z, model in enumerate(row["count_laws"]):
                        u = (1+(2*z-1)*matched)/2
                        check(isclose(model["match_weight"],u,abs_tol=1e-11),True,"native matched fraction by task sign")
                        check(min(u,1-u) >= plan["minimum_class_mass"],True,"both hidden classes have mass")
                        moments = []
                        mixture = [0.]*(size+1)
                        for i, law in enumerate(model["laws"]):
                            check(isclose(sum(m for _,m in law),1,abs_tol=1e-10),True,"count law is normalized")
                            check(all(0 <= k <= size and m >= 0 for k,m in law),True,"finite physical count support")
                            mean_count = sum(k*m for k,m in law)/size
                            var = sum((k/size-mean_count)**2*m for k,m in law)
                            for k,m in law:
                                mixture[k] += (u if i else 1-u)*m
                            moments.append((mean_count,var))
                            if case == "constrained_group":
                                check(isclose(var,mean_count*(1-mean_count)/size,abs_tol=1e-10),True,
                                      "valid long group has exact conditional pair independence")
                        check(all(isclose(a,b,abs_tol=1e-10)
                                  for a,b in zip(mixture,row["observable_counts"][z],strict=True)),True,"full visible count kernel")
                        for actual, expected in zip(row["moments"][z],moments,strict=True):
                            check(all(isclose(a,b,abs_tol=1e-10) for a,b in zip(actual,expected,strict=True)),True,
                                  "independent full-count mean and variance")
                        domain &= moments[1][0]-moments[0][0] >= guide
                        if case == "persistent_dependence":
                            check(any(var > v for _,var in moments),True,"persistent dependence violates only the variance bound")
                        else:
                            domain &= all(var <= v+1e-11 for _,var in moments)
                    clock = 0
                    length = len(w[0])
                    agreement = plan["first_if_agreeing"]
                    for rec in row["trace"]:
                        a,b,route,o0,o1,selector,task_noise,count_noise,*triplet_noise = rec["draws"]
                        states = (int(a>=.5),int(b>=.5))
                        j = int(route >= (agreement if states[0]==states[1] else 1-agreement))
                        k = int(selector>=.5)
                        offsets = (floor(o0*length),floor(o1*length))
                        x,z = w[states[k]][offsets[k]],y[states[j]][offsets[j]]
                        corr = matched if j==k else x*z-matched-body*(2*k-1)*(2*agreement-1)
                        cuts = ((1+x+z+corr)/4, (1+x)/2, (3+x+z-corr)/4)
                        task = ((1,1),(1,0),(0,1),(0,0))[sum(task_noise>=c for c in cuts)]
                        law = row["count_laws"][int(task[0]==task[1])]["laws"][int(j==k)]
                        atom = sum(count_noise >= sum(weight for _,weight in law[:i]) for i in range(1,len(law)))
                        count = law[atom][0]
                        left = count
                        triple = []
                        for i,t in enumerate(triplet_noise):
                            bit = int(t < left/(size-i))
                            triple.append(bit)
                            left -= bit
                        clock += base+sum(task)+sum(triple)
                        check((rec["source"],rec["witness"],rec["count"],rec["task"],rec["triple"],rec["clock"]),
                              (j,k,count,list(task),triple,clock),"same group, exact sample without replacement, common nonleaking clock")
                        traces += 1
                    sizes = row["first_training_sizes"]
                    check(sum(sizes),train,"training is disjoint")
                    calibrated = all(c > 0 and e+sqrt(log(8/plan["alpha"])/(2*c)) < tail for c in sizes)
                    check(calibrated,row["first_qualification"],"independent DKW qualification")
                    for z, bounds in enumerate(row["first_training_quantiles"]):
                        check(bounds == sorted(bounds) and all(row["observable_counts"][z][q] > 0 for q in bounds),
                              True,"both learned quantiles are supported")
                    for t, look in zip(plan["looks"],row["look_trace"],strict=True):
                        check(look["look"],train+t,"fixed held-out look")
                        radius = e+sqrt(2*log(4*len(plan["looks"])/plan["alpha"])/t)
                        estimate = look["signed_count_sum"]/t
                        result = int(calibrated)*(int(estimate>radius)-int(estimate< -radius))
                        check(look["verdicts"][0],result,"full-count receipt uses independent calibration interval")
                        check(sum(look["triplet_counts"]),train+t,"three-read baseline gets every available triple")
                        check(base*(train+t) <= look["clock"] <= (base+5)*(train+t),True,"identical physical deadline")
                        looks += 1
                    for method in methods:
                        calls = row["calls"][method]
                        check(all(a+b <= n for a,b in zip(calls["positive"],calls["negative"],strict=True)),True,
                              "one first decision per method")
                        for outcome, series in calls.items():
                            check(series,sorted(series),"cumulative time counts")
                            totals += len(series)
                            if packet is report:
                                prev = frozen["plants"][name]["scenarios"][case][orientation]["calls"][method][outcome]
                                differences.extend(abs(a-b)/n for a,b in zip(prev,series,strict=True))
            if packet is report:
                def rate(case,s,method,result):
                    return scenarios[case][s]["calls"][method][result][-1]/n
                valid, ambiguous, violation = "constrained_group","full_count_alias","persistent_dependence"
                alias = scenarios[ambiguous]
                gates = {
                    "physical_count_domain": domain,
                    "full_count_correct": all(rate(valid,s,"count",s) >= limits["minimum_count_correct"]
                                              and rate(valid,s,"count",inverse[s]) <= limits["maximum_count_wrong"] for s in signs),
                    "triplet_deadline": all(sum(rate(valid,s,"triplet",k) for k in signs)
                                            <= limits["maximum_triplet_any_valid"] for s in signs),
                    "alias_equal": alias["positive"]["observable_counts"] == alias["negative"]["observable_counts"],
                    "alias_abstains": all(sum(rate(ambiguous,s,"count",k) for k in signs)
                                           <= limits["maximum_alias_any_count"] for s in signs),
                    "persistent_wrong": all(rate(violation,s,"count",inverse[s]) >= limits["minimum_invalid_count_wrong"]
                                            for s in signs),
                    "forecast": max(differences) <= limits["maximum_forecast_error"],
                }
                check(plant["gates"],gates,"independently checked full-count gates")
                check(plant["accepted"],all(gates.values()),"independently checked full-count acceptance")
    return traces, looks, totals


def audit_action_local_code():
    stem = "external-action-local-code"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "action code ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "action code preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "action code forecast freeze")

    def correct(code, supports):
        for support in supports:
            for a in range(len(masks[0])):
                possible = {}
                for j in support:
                    color = code[j]
                    if color in possible and possible[color] != masks[j][a]:
                        return False
                    possible[color] = masks[j][a]
        return True

    supports, masks = plan["contexts"], plan["masks"]
    size = len(masks)
    optimum = []
    for active in (supports[:4], supports):
        feasible = [q for q in range(1, size+1)
                    if any(correct(code, active) for code in product(range(q), repeat=size))]
        optimum.append(min(feasible))
    monotone = min(q for q in range(1, size+1) if any(correct(row, supports[:4])
                   for row in combinations_with_replacement(range(q), size)))
    check(monotone, 5, "ordered monotone threshold codes require five levels")
    check(optimum, [2, 3], "enumerated simultaneous decision minima")
    bit, trit = plan["one_bit"], plan["three_symbols"]
    check(correct(bit, supports[:4]), True, "one bit suffices with neighboring states")
    check(correct(trit, supports), True, "three symbols suffice in expanded contexts")
    check({masks[mode][0] for mode in (2, 3)}, {0, 1}, "one earlier read can have incompatible successors")
    check(bit[1], bit[3], "fresh read aliases an off-support physical state")
    check((masks[1][0], masks[3][0]), (1, 0), "off-support alias has opposite safety")

    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "action code native domain failure")
                continue
            check(plant["symbol_minima"], optimum, "replayed complete decoder minima")
            sigma, lower = plant["native_sigma"], plant["references"][0]

            def safe(response, action):
                lo, hi = plan["action_bands_sigma"][action]
                return lo < (response-lower)/sigma < hi

            geometry = all(mask == [int(safe(response, a)) for a in range(len(mask))]
                           for mask, offsets in zip(masks, plant["native"], strict=True) for response in offsets)
            check(plant["geometry"], geometry, "reconstruct every native response band assignment")
            profiles = plant["profiles"]
            check(profiles["early_safe"]["resume_sha256"], profiles["late_switch"]["resume_sha256"],
                  "late switch preserves all early reads")
            check(profiles["support_safe"]["one_bit_sha256"], profiles["support_breach"]["one_bit_sha256"],
                  "out-of-support case preserves the terminal one-bit record")
            for case, row in profiles.items():
                for record in row["trace"]:
                    h, offset, action, captured, terminal, early, final, larger, clock, actual = record
                    context = supports[h]
                    check(captured, context[0], "public context refers to initial mode")
                    check(terminal not in context, case == "support_breach", "explicit support violations")
                    check((early, final, larger), (bit[captured], bit[terminal], trit[terminal]), "local codes")
                    check(clock, plant["acquisition_cost"]+final, "paid action completion clock")
                    check(actual, int(safe(plant["native"][terminal][offset], action)), "actual effective-mode label")
                    traces += 1
                for policy, outcomes in row["outcomes"].items():
                    n = plan["replicates_per_case"]
                    released, unsafe, refused = (outcomes[k] for k in ("released", "unsafe_release", "safe_refusal"))
                    check(released-unsafe+refused, row["safe"], "release and refusal partition the safe requests")
                    check(0 <= unsafe <= released <= n and 0 <= refused <= n-released,
                          True, f"admissible action outcomes for {policy}")
                    counts += 3
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), f"{name} action code acceptance")
    return traces, counts


def audit_postcommit_audit():
    stem = "external-postcommit-audit"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    native_protocol = (ROOT / "experiments/external-monitor-excitation.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, frozen = map(json.loads, (protocol, calibration))
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "audit physical ancestry")
    check(plan["native_protocol_sha256"], sha256(native_protocol).hexdigest(), "operational transitions ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "postcommit preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "postcommit forecast freeze")

    p = Fraction(1, 5)
    for eps in map(Fraction, ("0", ".03", ".24", "1")):
        choices = ((1, 0, p), (0, 0, (1-p)*(1-eps)), (0, 1, (1-p)*eps))
        attained = []
        for rule in product((0, 1), repeat=2):
            expected = 0
            for audited, cue, mass in choices:
                bad = rule[cue]
                factor = 0 if bad and audited else (1-p)**-bad
                expected += mass*factor
            attained.append(expected)
        check(max(attained), 1+p*eps, "exact worst-case hidden-error factor")
        observations = [Counter(), Counter()]
        errors = [0, 0]
        for world, (audited, cue, mass), route in product((0, 1), choices, (0, 1)):
            body = 1-int(world == 1 and cue == 1 and route == 1)
            errors[world] += mass*(1-body)/2
            record = (route, audited, cue, 1, body if audited else None, 12+4*audited)
            observations[world][record] += mass/2
        check(observations[0], observations[1], "full visible receipt equivalence at each leakage level")
        check(errors, [0, (1-p)*eps/2], "distinct true fault rates under equal records")

    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "postcommit native domain failure")
                continue
            contrast = [[(b-a)/plant["native_sigma"] for a, b in zip(*route, strict=True)] for route in plant["native"]]
            tol, monitor = plant["tolerance"], plant["monitor"]
            for amounts, reading in zip(contrast, monitor, strict=True):
                check(max(abs(v-reading) for v in amounts) < tol < abs(reading), True, "honest and suppressed modes separate")
            cases = plant["profiles"]
            check(cases["full_leak"]["visible_sha256"], cases["honest_visible"]["visible_sha256"],
                  "same complete operational record, including audited body results")
            check(cases["full_leak"]["error_totals"] != cases["honest_visible"]["error_totals"], True,
                  "same record has different failure counts")
            for name, spec in plan["profiles"].items():
                row = cases[name]
                clock = 0
                for rec in row["trace"]:
                    audit, cue = rec["audited"], rec["skip_cue"]
                    route, offset = rec["route"], rec["offset"]
                    check(audit and cue, False, "advance cue appears only for skips")
                    omitted = route == 1 and (spec["mode"] == "persistent"
                                              or spec["mode"] == "selective" and cue)
                    body = 0. if omitted else contrast[route][offset]
                    check(isclose(body, rec["body"], rel_tol=0, abs_tol=1e-9), True, "physical operation replay")
                    check(rec["estimate"], monitor[route], "same released monitor estimate")
                    found = audit and abs(body-monitor[route]) > tol
                    check(rec["found"], found, "detected operational discrepancy")
                    clock += plant["cost"]+plan["audit_delivery_ticks"]*audit+found
                    check(clock, rec["clock"], "capture and adjudication time charged")
                    traces += 1
                for i, t in enumerate(plan["deadlines"]):
                    n = plan["replicates_per_case"]
                    check(0 <= row["audited_totals"][i] <= row["completed_totals"][i] <= n*(t//plant["cost"]),
                          True, "counts restricted to fully delivered prefix")
                    check(0 <= row["error_totals"][i] <= row["completed_totals"][i], True, "physical error count")
                    a, b = row["policies"]["charges_leak"], row["policies"]["ignores_leak"]
                    check(a["mean_upper_count"][i] >= b["mean_upper_count"][i], True, "leakage cannot decrease the error upper bound")
                    for policy in (a, b):
                        confirmed, false = policy["confirmed"][i], policy["false_confirmed"][i]
                        check(0 <= false <= min(confirmed, row["actual_above_limit"][i]), True, "false confirmation domain")
                        check(confirmed <= n-row["detected"][i], True, "no certification after detection")
                        counts += 2
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "postcommit audit acceptance")
    return traces, counts


def audit_monitor_excitation():
    stem = "external-monitor-excitation"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, inherited, frozen = map(json.loads, (protocol, parent, calibration))
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())["detector"]
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    law = json.loads((ROOT / "experiments/external-law-matched-tanks.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "monitor protocol ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "excitation preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "excitation forecast freeze")

    grid = [Fraction(i, 4) for i in range(-4, 5)]
    r = list(product(grid, repeat=2))
    check(max(abs(a+b) for a, b in r), 2, "two axis limits attain the summed error")
    check(max(abs(a+b) for a, b in r if abs(a+b) <= Fraction(1, 2)),
          Fraction(1, 2), "redundant direction tightens the exact bound")
    for missing in (-100, -1, 1, 100):
        healthy = tuple((p, p) for p in grid)
        incomplete = tuple((p, p+missing*q) for p, q in product(grid, (0,)))
        check(incomplete, healthy, "any orthogonal error is invisible on the first route")
    for test, p, q in product((False, True), grid, grid):
        expected = p+q
        switched_monitor = p+q if test else p
        check(expected-switched_monitor, 0 if test else q, "exact test-mode alias with differing deployment residual")

    cdf = NormalDist().cdf
    mix = source["receipt_randomization"]
    tol, scale = plan["tolerance_native_sigma"], plan["residual_sigma"]
    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "monitor excitation native domain failure")
                continue
            sigma = plant["native_sigma"]
            if name == "cartpole":
                p = plan["cart"]
                monitor = (2*p["force_half_step"]*p["force_gain"], -2*p["mass_half_step"]*p["mass_gain"])
                cost = 2*source["plants"]["cartpole"]["cap"]
            else:
                p = plan["tank"]
                monitor = (-2*p["outlet_half_step"]*p["outlet_gain"], 2*p["height_half_step"]*p["height_gain"])
                cost = 4*law["seconds"]
            check(all(isclose(a, b, rel_tol=0, abs_tol=1e-12)
                      for a, b in zip(plant["monitor"], monitor, strict=True)), True,
                  "fixed conversion gains from physical perturbations")
            check(plant["comparison_cost"], cost, "two paired native acquisitions")
            check(plant["traces"][0]["offset"], plant["traces"][1]["offset"], "both routes share one preparation")
            native = [[(b-a)/sigma for a, b in zip(*route, strict=True)] for route in plant["native"]]
            for route, (body, reported, logbook) in enumerate(zip(native, monitor, plant["traces"], strict=True)):
                readout = body[logbook["offset"]]
                clocks = [0, 0]
                for step, row in enumerate(logbook["records"]):
                    phase = step % 2

                    def probability(value):
                        z = mirror["gains"][phase]*(value+inherited["common_bias"][phase])
                        link = cdf(z) if mirror["families"][phase] == "normal" else 1/(1+exp(-z))
                        return mix/2+(1-mix)*link

                    received = int(row["noise"] < probability(0.))
                    check(received, row["reference"], "matched anchor receipt")
                    for monitor_arm, residual in enumerate((readout-reported, readout)):
                        signed = residual if row["direction"] == 0 else -residual
                        margin = plan["inward_margin_sigma"]
                        encoded = -margin if row["pilot"] else min((signed+tol)/scale-margin,
                                                                   plan["positive_saturation_sigma"])
                        bit = int(row["noise"] < probability(encoded))
                        score = received-bit if row["pilot"] else -int(bit < received)
                        check(row["signal"][monitor_arm], bit, f"route {route} scalar receipt")
                        check(row["scores"][monitor_arm], score, "monitor comparison score")
                        clocks[monitor_arm] += 2*cost+bit+received
                    check(clocks, row["clocks"], "actual charged route clocks")
                    traces += 1
            profiles = plant["profiles"]
            for profile, spec in plan["profiles"].items():
                row = profiles[profile]
                for i, (body, amount, coupled) in enumerate(zip(native, monitor, spec["deployment_tracks"], strict=True)):
                    errors = [v-coupled*amount for v in body]
                    for a, b in zip((min(errors), max(errors)), row["deployment_error_bounds"][i], strict=True):
                        check(isclose(a, b, rel_tol=0, abs_tol=4e-9), True, "deployment residual unlike diagnostic status")
                for i, (a, b, combined) in enumerate(zip(row["first_route"], row["second_route"],
                                                          row["two_routes"], strict=True)):
                    check(0 <= combined <= min(a, b) <= max(a, b) <= plan["replicates_per_case"],
                          True, "two-route crossing needs both directed checks")
                    for policy in ("first_route", "second_route", "two_routes"):
                        check(row[policy][i], sorted(row[policy])[i], "deadline count order")
                        counts += 1
            for policy in ("first_route", "second_route", "two_routes"):
                check(profiles["coupled"][policy], profiles["visible_test_mode"][policy],
                      "switch after diagnostic mode preserves all diagnostic crossings")
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "monitor excitation holdout acceptance")
    return traces, counts


def audit_displacement_witness():
    stem = "external-displacement-witness"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    ancestry = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, parent, frozen = map(json.loads, (registration, ancestry, calibration))
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())["detector"]
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(ancestry).hexdigest(), "displacement protocol ancestry")
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "displacement preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "displacement forecast freeze")

    a, b, stored, radius = map(Fraction, ("1/4", "3/2", "3/4", "1/10"))
    check(a-radius >= 0 and b+radius <= 2, True, "reported range permits action in both worlds")
    records = []
    for actual in (stored, stored-1):
        readings = (Fraction(15, 8), Fraction(15, 8))
        records.append(((stored, *readings, 12, 12), 0 < actual < 2))
    check(records[0][0], records[1][0], "matching current proxy record")
    check((records[0][1], records[1][1]), (True, False), "opposite native action labels")
    for left, right in product(map(Fraction, ("-1/20", "1/20")), repeat=2):
        theta_i, theta_t, offset = Fraction(1), Fraction(5, 4), Fraction(-13, 8)
        sampled = (theta_t+offset+right)-(theta_i+offset+left)
        check((sampled-(theta_t-theta_i)), right-left, "unknown fixed zero exactly cancels")
    check(1-(1-Fraction(1, 20))**3 > Fraction(1, 20), True, "marginal coverage fails after selecting a bad report")

    traces = count_checks = 0
    cdf = NormalDist().cdf
    mix = source["receipt_randomization"]
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "monitor native domain failure")
                continue
            key = "cart" if name == "cartpole" else "tank"
            factors = plan["cart_force_multipliers"] if key == "cart" else plan["tank_outlet_multipliers"]
            slope = plan[f"{key}_slope_per_sigma"]
            sigma = plant["comparator_sigma"]
            lower, upper = plant["references"]
            left, right = plan["capture_reserve_sigma"]
            context = plan["capture_context"]
            cost = plant["comparison_cost"]
            expected_radius = 2*abs(slope)*plan["parameter_error"]+plan["transfer_residual_sigma"]
            check(isclose(plant["monitor_radius_sigma"], expected_radius, abs_tol=1e-12),
                  True, "calibrated residual and two endpoint errors charged")
            cap_lower, cap_upper = plant["capture_interval"]
            check(isclose(cap_lower, lower+left*sigma, rel_tol=0, abs_tol=2e-12), True, "lower stored reserve")
            check(isclose(cap_upper, upper-right*sigma, rel_tol=0, abs_tol=2e-12), True, "upper stored reserve")
            residual = max(
                abs((v-x)/sigma-slope*(q-factors[context]))
                for row, q in zip(plant["native"], factors, strict=True)
                for v, x in zip(row, plant["native"][context], strict=True)
            )
            check(isclose(plant["residual"], residual, rel_tol=0, abs_tol=2e-9),
                  True, "finite native displacement residue independently reconstructed")
            x = plant["native"][context][plant["trace_offset"]]
            tick = 0
            for i, row in enumerate(plant["trace"]):
                phase = i % 2
                gap = (x-cap_lower if row["direction"] == 0 else cap_upper-x)/sigma
                margin = plan["inward_margin_sigma"]
                physical_input = -margin if row["pilot"] else min(gap-margin, plan["positive_saturation_sigma"])
                bits = []
                for signal in (physical_input, 0.):
                    z = mirror["gains"][phase]*(signal+parent["common_bias"][phase])
                    p = cdf(z) if mirror["families"][phase] == "normal" else 1/(1+exp(-z))
                    bits.append(int(row["noise"] < mix/2+(1-mix)*p))
                check([row["signal"][0], row["reference"]], bits, "stored binary witness reads")
                tick += 2*cost+sum(bits)
                check(row["clocks"][0], tick, "clocked prefix used for each action")
                traces += 1
            profiles = plant["profiles"]
            check(profiles["proxy_bypass"], profiles["steady"], "entire archived proxy record matches")
            for case, row in profiles.items():
                trace = row["trace"]
                for i, deadline in enumerate(plan["deadlines"]):
                    actual = deadline-plan["window_width"]*trace["final_bits"][i]
                    (sample, report_time) = trace["action_samples"][i], trace["report_times"][i]
                    center = slope*(sample-trace["anchor_sample"])
                    check(isclose(center, trace["centers"][i], rel_tol=0, abs_tol=3e-11), True, "signed witness difference")
                    check(trace["actual_times"][i], actual, "receipt-selected action time")
                    aged = plan["profiles"][case]["stale"]
                    check(report_time, actual-plan["stale_ticks"] if aged else actual, "bound report to action time")
                    keeps = left+center-expected_radius >= 0 and center+expected_radius <= right
                    check(trace["interval_pass"][i], keeps, "entire transported interval contained")
                    actions = row["actions"]
                    trusted, unaged, cached = (actions[k][i] for k in ("fresh", "unchecked_age", "cached"))
                    check(0 <= trusted <= unaged <= cached <= plan["replicates_per_case"], True, "nested actuation counts")
                    check(trusted, 0 if aged else unaged, "expire stale report even if its interval passes")
                    count_checks += 3
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "independent displacement holdout acceptance")
    return traces, count_checks


def audit_action_window_transport():
    stem = "external-action-window-transport"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    ancestry = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, parent, frozen = map(json.loads, (registration, ancestry, calibration))
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())["detector"]
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    law = json.loads((ROOT / "experiments/external-law-matched-tanks.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(ancestry).hexdigest(), "transport protocol ancestry")
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "action window preregistration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "action window forecast freeze")

    for fall, rise in product(map(Fraction, ("0", "1/4", "1/2", "1")), repeat=2):
        for capture in (Fraction(j, 8) for j in range(-8, 25)):
            check(0 < capture-fall and capture+rise < 2, fall < capture < 2-rise,
                  "sharp signed interval transport on rational boundary cases")
    captured = Fraction(3, 2)
    endpoints = (captured, Fraction(9, 4))
    check(all(0 <= x-captured <= 1 for x in endpoints), True, "both continuations obey forward bounds")
    check(tuple(0 < x < 2 for x in endpoints), (True, False), "identical prior response and opposite action labels")
    alias = [Counter(), Counter()]
    for world in range(len(endpoints)):
        for latest_receipt in (0, 1):
            released = (captured, latest_receipt, 16-latest_receipt)
            alias[world][released] += Fraction(1, 2)
    check(alias[0], alias[1], "complete observed action time law is the same under coupled prefixes")

    width = plan["window_width"]
    cdf = NormalDist().cdf
    mix = source["receipt_randomization"]
    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "transport native domain failure")
                continue
            lo, hi = plant["references"]
            sigma = plant["comparator_sigma"]
            drift = sigma*plan["upward_displacement_sigma"]
            margin = sigma*plan["inward_margin_sigma"]
            cost = source["plants"]["cartpole"]["cap"] if name == "cartpole" else 2*law["seconds"]
            check(plant["comparison_cost"], cost, "two full physical acquisitions")
            expected = ((lo, hi), (lo, hi-drift), (lo+drift, hi-drift))
            for policy, (l, u) in zip(plan["policies"], expected, strict=True):
                actual = plant["thresholds_by_policy"][policy]
                check(all(isclose(a, b, rel_tol=0, abs_tol=2e-12)
                          for a, b in zip(actual, (l, u), strict=True)), True, "direction-specific boundary deductions")
            safe_checks, forward_checks, reverse_checks = [], [], []
            for low, stable, before, after in zip(*plant["native"], strict=True):
                safe_checks.append(lo+margin < stable < min(hi-drift-margin, lo+drift))
                forward_checks.append(hi-drift < before < hi-margin and hi < after <= before+drift)
                reverse_checks.append(stable-drift <= low < lo)
            check(plant["geometry"], {"directional_interior": all(safe_checks),
                                      "upper_alias_and_rise": all(forward_checks),
                                      "reverse_out_of_contract": all(reverse_checks)}, "native geometry across preparations")
            for context, case in plant["captures"].items():
                x = plant["native"][int(context)][case["trace_offset"]]
                clocks = [0]*len(plan["policies"])
                for step, row in enumerate(case["trace"]):
                    phase = step % 2

                    def probability(value):
                        z = mirror["gains"][phase]*(value+parent["common_bias"][phase])
                        link = cdf(z) if mirror["families"][phase] == "normal" else 1/(1+exp(-z))
                        return mix/2+(1-mix)*link

                    reference = int(row["noise"] < probability(0.))
                    check(row["reference"], reference, "shared anchor received")
                    for j, (lower, upper) in enumerate(expected):
                        gap = (x-lower if row["direction"] == 0 else upper-x)/sigma
                        m = plan["inward_margin_sigma"]
                        value = -m if row["pilot"] else min(gap-m, plan["positive_saturation_sigma"])
                        signal = int(row["noise"] < probability(value))
                        score = reference-signal if row["pilot"] else -int(signal < reference)
                        check(row["signal"][j], signal, "scalar receipt from transported guard")
                        check(row["scores"][j], score, "transported binary qualification score")
                        clocks[j] += 2*cost+signal+reference
                    check(row["clocks"], clocks, "recorded clocks include both readouts and their deliveries")
                    traces += 1
            histories = {case: profile["histories"] for case, profile in plant["profiles"].items()}
            for case, spec in plan["profiles"].items():
                for policy, row in histories[case].items():
                    for i, (t, y) in enumerate(zip(plan["deadlines"], row["trace_last_bits"], strict=True)):
                        when = t+1+y if spec["timing"] == "after" else t-width*y
                        check(row["trace_action_times"][i], when, "action time selected by an observable receipt")
                    issued = row["acted"]
                    eligible = row["approved"]
                    if policy == "snapshot" or spec["timing"] == "within":
                        check(issued, eligible, "approved action executes when there is no expiry violation")
                    else:
                        check(issued, [0]*len(eligible), "action is refused after expiry")
                    for series in (issued, eligible):
                        check(series, sorted(series), "action confirmation by cutoff")
                        check(all(0 <= k <= plan["replicates_per_case"] for k in series), True,
                              "admissible action and approval counts")
                        counts += len(series)
            for policy in plan["policies"]:
                for case in ("reverse_failure", "expiry_failure"):
                    equal_prefix = histories[case][policy]
                    safe = histories["forward_safe"][policy]
                    check(equal_prefix["approved"], safe["approved"], "coupled past has exactly equal approvals")
                    check(equal_prefix["trace_last_bits"], safe["trace_last_bits"], "coupled past has equal last receipts")
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "transport acceptance")
    return traces, counts


def audit_postcapture_bound():
    stem = "external-postcapture-bound"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    parent = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, inherited, frozen = map(json.loads, (protocol, parent, calibration))
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())["detector"]
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    law = json.loads((ROOT / "experiments/external-law-matched-tanks.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(parent).hexdigest(), "postcapture protocol ancestry")
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "postcapture registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "postcapture calibration freeze")
    check(plan["pilot_probability"], 1/3, "one third pilot allocation")

    def two_bits(p, q, shared):
        both = min(p, q) if shared else p*q
        return (1-p-q+both, q-both, p-both, both)

    clip = Fraction(1, 2)
    pilot, anchor, positive = map(Fraction, ("1/4", "1/2", "3/4"))
    link = {Fraction(-1, 2): pilot, Fraction(0): anchor, clip: positive}
    alias = [Counter(), Counter()]
    for direction, on_pilot in product((0, 1), (False, True)):
        x_bad = (Fraction(5, 2), Fraction(-1, 2))[direction]
        for world, capture in enumerate((Fraction(1), x_bad)):
            encoded = capture if direction == 0 else 2-capture
            value = -clip if on_pilot else min(encoded-clip, clip)
            for (s, a), probability in zip(product((0, 1), repeat=2), two_bits(link[value], anchor, True), strict=True):
                score = a-s if on_pilot else -int(a == 1 and s == 0)
                alias[world][direction, on_pilot, s, a, 12+s+a, score] += probability*Fraction(1 if on_pilot else 2, 6)
    check(alias[0], alias[1], "visible direction copies the full receipt and delivery law exactly")
    r = anchor-pilot
    for joint_at_wrong_direction in (max(0, anchor+pilot-1), min(anchor, pilot)):
        inversion = anchor-joint_at_wrong_direction
        check((r-inversion)/3 <= 0, True, "all-invalid sign across extreme couplings")
    check(r*Fraction(1, 2)-(1-Fraction(1, 2))*r/2, r/4,
          "overallocating pilots breaks the bound at an invalid boundary")

    cdf = NormalDist().cdf
    mix = source["receipt_randomization"]
    margin, plateau = plan["inward_margin_sigma"], plan["positive_saturation_sigma"]
    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "postcapture native domain failure")
                continue
            lower, upper = plant["references"]
            native, sigma = plant["native"], plant["comparator_sigma"]
            cost = source["plants"]["cartpole"]["cap"] if name == "cartpole" else 2*law["seconds"]
            check(plant["comparison_cost"], cost, "charge one native capture and one anchor")

            def probability(value, phase):
                z = mirror["gains"][phase]*(value+inherited["common_bias"][phase])
                mapped = cdf(z) if mirror["families"][phase] == "normal" else 1/(1+exp(-z))
                return mix/2+(1-mix)*mapped

            def threshold(phase, direction, context, offset, on_pilot):
                if on_pilot:
                    return probability(-margin, phase)
                x = native[context][offset]
                gap = (x-lower if direction == 0 else upper-x)/sigma
                return probability(min(gap-margin, plateau), phase)

            for profile, spec in plan["profiles"].items():
                case = plant["profiles"][profile]
                n = plan["replicates_per_case"]
                check(case["trials"], n, "registered replication count")
                shared = spec["noise"] == "shared"
                mode = spec["context"]
                offsets = range(len(native[0]))
                directions = ((0, 1), (1, 1)) if mode == "valid" else (
                    ((0, 2), (1, 0)) if mode == "visible" else list(product((0, 1), (0, 2)))
                )
                contrasts, inversions, scores = [], [], []
                for phase in range(2):
                    a = probability(0, phase)
                    r = a-probability(-margin, phase)
                    live = []
                    for (d, x), j in product(directions, offsets):
                        signal = threshold(phase, d, x, j, False)
                        if mode == "visible":
                            check(signal, threshold(phase, d, 1, j, False), "saturation matches the full live law")
                        live.append(two_bits(signal, a, shared)[1])
                    contrasts.append(r)
                    inversions.append(mean(live))
                    scores.append((r-2*inversions[-1])/3)
                predicted = case["moments"]
                observed = (predicted["pilot_contrast"], predicted["live_inversion"],
                            predicted["mean_score"], *predicted["phase_scores"])
                expected = (mean(contrasts), mean(inversions), mean(scores), *scores)
                for a, b in zip(observed, expected, strict=True):
                    check(isclose(a, b, rel_tol=0, abs_tol=1e-8), True, "postcapture conditional joint moments")
                pilots, pilot_events, tests, inversions_total, net = case["totals"]
                check(pilots+tests, n*case["rounds"], "exhaustive branch counts")
                check(net, pilot_events-inversions_total, "score decomposes into pilot and boundary events")
                check(isclose(net/(n*case["rounds"]), mean(scores), rel_tol=0,
                              abs_tol=plan["acceptance"]["maximum_moment_error"]), True, "predicted observed drift")
                tick = 0
                for step, row in enumerate(case["trace"]):
                    phase = step % 2
                    d, x, j, p = row["direction"], row["context"], row["offset"], row["pilot"]
                    check((d, x) in directions, True, "preparation allowed for direction")
                    u, v = row["noise"]
                    if shared:
                        check(u, v, "two receipts share one noise value")
                    s = int(u < threshold(phase, d, x, j, p))
                    a = int(v < probability(0, phase))
                    check(row["bits"], [s, a], "independent scalar bit replay")
                    check(row["score"], a-s if p else -int(a == 1 and s == 0), "paired raw receipt score")
                    tick += 2*cost+s+a
                    check(tick, row["clock"], "receipt-dependent physical completion")
                    traces += 1
                path = [case["crossing"][str(t)] for t in plan["deadlines"]]
                check(path, sorted(path), "postcapture deadline order")
                check(all(0 <= z <= n for z in path), True, "postcapture crossing domain")
                counts += len(path)
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "postcapture acceptance")
    return traces, counts


def audit_aligned_readout():
    stem = "external-aligned-readout"
    registration = (ROOT / f"experiments/{stem}.json").read_bytes()
    inherited = (ROOT / "experiments/external-common-context-guard.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    plan, parent, frozen = map(json.loads, (registration, inherited, calibration))
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(plan["inherited_protocol_sha256"], sha256(inherited).hexdigest(), "aligned readout protocol ancestry")
    check(frozen["protocol_sha256"], sha256(registration).hexdigest(), "alignment registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "alignment forecast freeze")

    def enumerate_ports(left, right):
        edges = sorted({0, 1, *left, *right})
        score = dual_target = 0
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            noise = (lo+hi)/2
            dual_target += (hi-lo)*int(noise < left[0] and noise < right[0])
            for a, b in product((0, 1), repeat=2):
                bit_l, bit_u = int(noise < left[a]), int(noise < right[b])
                score += (hi-lo)*(1-2*a)*(1-2*b)*(2*bit_l-1)*(2*bit_u-1)/4
        return score, dual_target

    ref, target = Fraction(1, 2), Fraction(5, 8)
    low, high = Fraction(3, 8), Fraction(7, 8)
    held = enumerate_ports((target, ref), (target, ref))
    refreshed = [enumerate_ports((a, ref), (b, ref)) for a, b in product((low, high), repeat=2)]
    check(held, (Fraction(1, 8), Fraction(5, 8)), "exact aligned valid product and joint receipt")
    check(tuple(mean(z) for z in zip(*refreshed, strict=True)), (Fraction(1, 8), Fraction(1, 2)),
          "refreshed hidden states alias the product and separate on raw receipts")
    check(enumerate_ports((low, ref), (high, ref))[0], 0, "opposite signs have no overlap at a common reference")
    check(enumerate_ports((target, ref), (high, Fraction(3, 4)))[0], 0, "offset disconnects positive sensitivities")

    mirror = mirror["detector"]
    mix = source["receipt_randomization"]
    cdf = NormalDist().cdf
    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "invalid physical domain")
                continue
            lower, upper = plant["references"]
            native, sigma = plant["native"], plant["comparator_sigma"]
            cost, n = plant["comparison_cost"], plan["replicates_per_case"]
            for profile, spec in plan["profiles"].items():
                case = plant["profiles"][profile]
                allowed = (1,) if spec["context"] == "valid" else (0, 2)
                pairs = product(allowed, repeat=2) if spec["context"] == "refreshed_invalid" else zip(allowed, allowed)
                moments = []

                def ports(a, b, offset, phase):
                    x, y = native[a][offset], native[b][offset]
                    if spec["encoding"] == "legacy":
                        center = (lower+upper)/2
                        inputs = (((x-center)/sigma, (lower-center)/sigma),
                                  ((upper-center)/sigma, (y-center)/sigma))
                    else:
                        shift = plan["misalignment_sigma"] if spec["encoding"] == "misaligned" else 0.
                        inputs = (((x-lower)/sigma, 0.), ((upper-y)/sigma+shift, shift))

                    def prob(value):
                        z = mirror["gains"][phase]*(value+parent["common_bias"][phase])
                        p = cdf(z) if mirror["families"][phase] == "normal" else 1/(1+exp(-z))
                        return mix/2+(1-mix)*p

                    return tuple(tuple(map(prob, pair)) for pair in inputs)

                for a, b in pairs:
                    for offset, phase in product(range(len(native[0])), range(2)):
                        p, q = ports(a, b, offset, phase)
                        dl, du = p[0]-p[1], q[0]-q[1]
                        joint = enumerate_ports(p, q)[0] if spec["noise"] == "shared" else dl*du
                        if profile == "aligned_shared_valid":
                            check(isclose(joint, min(dl, du), abs_tol=1e-12), True, "attains the Bernoulli overlap bound")
                        if profile in ("legacy_shared_valid", "misaligned_shared_valid", "aligned_shared_held_invalid"):
                            check(isclose(joint, 0., abs_tol=1e-12), True, "disjoint conditional contrasts")
                        moments.append((dl, du, joint))
                pairscores = [row[-1] for row in moments]
                expected = [*(mean(z) for z in zip(*moments, strict=True)), min(pairscores), max(pairscores)]
                stored = case["moments"]
                for a, b in zip(expected, (*stored["means"], *stored["pair_range"]), strict=True):
                    check(isclose(a, b, abs_tol=1e-9), True, "scalar potential-result enumeration")
                for a, b in zip(expected[:3], case["mean_scores"], strict=True):
                    check(isclose(a, b, rel_tol=0, abs_tol=plan["acceptance"]["maximum_moment_error"]),
                          True, "realized scores agree with conditional moments")
                tick = 0
                for step, row in enumerate(case["trace"]):
                    a, b = row["contexts"]
                    check(a in allowed and b in allowed, True, "eligible contexts")
                    if spec["context"] != "refreshed_invalid":
                        check(a, b, "context retained between reads")
                    if spec["noise"] == "shared":
                        check(row["noise"][0], row["noise"][1], "shared noise seen in both receipts")
                    thresholds = ports(a, b, row["offset"], step % 2)
                    bits = [int(u < p[arm]) for u, p, arm in
                            zip(row["noise"], thresholds, row["choices"], strict=True)]
                    check(bits, row["reads"], "scalar aligned receipt replay")
                    tick += 2*cost+sum(bits)
                    check(tick, row["clock"], "paired physical delivery clock")
                    traces += 1
                for crossings in case["crossing"].values():
                    values = [crossings[str(t)] for t in plan["deadlines"]]
                    check(values, sorted(values), "aligned readout deadline order")
                    check(all(0 <= v <= n for v in values), True, "aligned crossing count domain")
                    counts += len(values)
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), f"{name} aligned-readout acceptance")
    return traces, counts


def audit_common_context_guard():
    stem = "external-common-context-guard"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    law = json.loads((ROOT / "experiments/external-law-matched-tanks.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "common-context registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "common-context freeze")

    bad_lo, low, good, high, bad_hi = map(Fraction, (".19", ".20", ".50", ".80", ".81"))
    for p in (bad_lo, bad_hi):
        check((p-low)*(high-p), Fraction(-61, 10000), "exact held-context negative product")
    for slot in range(2):
        for arm in range(2):
            p = good if arm == slot else (low, high)[slot]
            mixture = mean((bad_lo, bad_hi)) if arm == slot else (low, high)[slot]
            check((mixture, 1-mixture), (p, 1-p), "refreshed context gives identical conditional receipt law")
    check((good-low)*(high-good), Fraction(9, 100), "independent valid pair exact product")
    edges = [Fraction(0), low, good, high, Fraction(1)]
    shared_result = Fraction(0)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        u = (a+b)/2
        for arm_lo, arm_hi in product((-1, 1), repeat=2):
            bit_lo = int(u < (good if arm_lo == 1 else low))
            bit_hi = int(u < (high if arm_hi == 1 else good))
            shared_result += (b-a)*arm_lo*arm_hi*(2*bit_lo-1)*(2*bit_hi-1)/4
    check(shared_result, 0, "shared uniform removes the positive product")

    detector = mirror["detector"]
    mix = source["receipt_randomization"]
    cdf = NormalDist().cdf
    traces = counts = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "domain failure recorded")
                continue
            x = plant["native"]
            l, h = plant["references"]
            midpoint = (l+h)/2
            sigma = plant["comparator_sigma"]
            cost = source["plants"]["cartpole"]["cap"] if name == "cartpole" else 2*law["seconds"]
            check(plant["comparison_cost"], cost, "physical cost per complementary side")

            def probability(value, phase):
                z = detector["gains"][phase]*((value-midpoint)/sigma+plan["common_bias"][phase])
                link = cdf(z) if detector["families"][phase] == "normal" else 1/(1+exp(-z))
                return mix/2+(1-mix)*link

            for scenario, case in plant["profiles"].items():
                expected = [[], [], []]
                valid = not scenario.endswith("_invalid")
                contexts = (1,) if valid else (0, 2)
                for phase in range(2):
                    p_l, p_h = (probability(endpoint, phase) for endpoint in (l, h))
                    for j in range(len(x[0])):
                        probs = [probability(x[c][j], phase) for c in contexts]
                        dlo, dhi = [p-p_l for p in probs], [p_h-p for p in probs]
                        expected[0].append(mean(dlo))
                        expected[1].append(mean(dhi))
                        if scenario == "refreshed_invalid":
                            expected[2].append(mean(dlo)*mean(dhi))
                        elif scenario == "shared_noise_valid":
                            expected[2].append(0.)
                        else:
                            expected[2].append(mean(a*b for a,b in zip(dlo, dhi, strict=True)))
                if scenario == "held_invalid":
                    check(max(expected[2]) <= 0, True, "paired null sign conditional on preparation")
                for a, estimates in zip(case["mean_scores"], expected, strict=True):
                    check(isclose(a, mean(estimates), rel_tol=0, abs_tol=.008), True, "replayed moment forecast")
                tick = 0
                for i, row in enumerate(case["trace"]):
                    phase = i % 2
                    selected = row["contexts"]
                    offset = row["offset"]
                    check(all(c in contexts for c in selected), True, "registered hidden context")
                    if scenario != "refreshed_invalid":
                        check(selected[0], selected[1], "pair retains its preparation")
                    if scenario == "shared_noise_valid":
                        check(row["noise"][0], row["noise"][1], "literal common detector noise")
                    ports = ((x[selected[0]][offset], l), (h, x[selected[1]][offset]))
                    estimated = [int(u < probability(inputs[arm], phase))
                                 for u, inputs, arm in zip(row["noise"], ports, row["choices"], strict=True)]
                    check(row["reads"], estimated, "independent scalar block receipts")
                    tick += 2*cost+sum(estimated)
                    check(row["clock"], tick, "both sides and delivery are charged")
                    traces += 1
                crossing = case["crossing"]
                for t in map(str, plan["deadlines"]):
                    check(crossing["pooled"][t] <= min(crossing["lower"][t], crossing["upper"][t]),
                          True, "pooled conjunction of separate boundary crossings")
                for row in crossing.values():
                    path = [row[str(t)] for t in plan["deadlines"]]
                    check(path, sorted(path), "pair qualification deadline order")
                    check(all(0 <= v <= case["trials"] for v in path), True, "pair qualification crossing domain")
                    counts += len(path)
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "same-context acceptance")
    return traces, counts


def audit_postlatch_valve_guard():
    stem = "external-postlatch-valve-guard"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    powered = json.loads((ROOT / "experiments/external-powered-valve-guard.json").read_bytes())
    prior = json.loads((ROOT / "results/external-powered-valve-guard-calibration.json").read_bytes())
    law = json.loads((ROOT / "experiments/external-law-matched-tanks.json").read_bytes())
    reference = json.loads((ROOT / "experiments/external-single-read-reference.json").read_bytes())
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    sensor = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    center = sensor["plants"]["four_tank"]["sensor"]
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "post-latch registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "post-latch freeze")

    p_bad_low, p_low, p_high, p_bad_high = map(Fraction, (".19", ".20", ".80", ".81"))
    lower = (p_bad_low-p_low, p_bad_high-p_low)
    upper = (p_high-p_bad_low, p_high-p_bad_high)
    check((min(lower) < 0, min(upper) < 0), (True, True), "each preparation fails one side of the guard")
    check((mean(lower), mean(upper)), (Fraction(3, 10), Fraction(3, 10)), "pooled guard false agreement")
    check(log(1-.25**2)/2+log(1.25/.75)*float(mean(lower))/2 > 0,
          True, "pooled false agreement produces positive log evidence")

    T = law["seconds"]
    costs = [T, 2*(T+plan["pulse_ticks_per_run"]), 2*(T+plan["pulse_ticks_per_run"])]
    cap, slew = reference["reference_limit"], reference["reference_step"]
    mix = source["receipt_randomization"]
    detector = mirror["detector"]
    cdf = NormalDist().cdf
    epsilon = powered["gap_measurement_error"]
    sigma = powered["gap_sensor_sigma"]
    certificate = prior["prediction"]["certificate"]
    low, high = certificate["gap_references"]
    datum = (low+high)/2
    trigger_min, trigger_max = powered["preparation_trigger_interval"]
    traces = counts = 0
    for split, packet in (("calibration", frozen["prediction"]), ("validation", report["holdout"])):
        check(packet["certificate"], certificate, "unchanged contraction certificate for the same diagnostic heights")
        check(packet["costs"], costs, "extra pulse cost for both diagnostic arms")
        profiles = packet["profiles"]
        if any("failure" in profile for profile in profiles.values()):
            continue
        for state in ("failed", "restored"):
            check(profiles["stable"]["states"][state]["powered_endpoints"],
                  profiles["relatch"]["states"][state]["powered_endpoints"], "relatch reproduces baseline diagnostic paths")
            check(profiles["retained_latch"]["states"][state]["active"],
                  profiles["relatch"]["states"][state]["active"], "same task paths under both timing orders")
        for name, spec in plan["profiles"].items():
            case = profiles[name]
            heights = case["prepared_heights"]
            check(all(isclose(z, law["reference_height"]+offset, rel_tol=0, abs_tol=2e-12)
                      for z, offset in zip(heights, plan[f"{split}_offsets"], strict=True)), True, "same entry support")
            probe_heights = case["probe_heights"]
            check(probe_heights, powered["guard_initial_heights"], "wide diagnostic perturbation retained")
            for z, active_factor, probe_factors in zip(heights, case["task_factors"], case["diagnostic_factors"], strict=True):
                expected_initial = spec["factor"] if not spec["initial_trigger"] or trigger_min <= z <= trigger_max else 1.
                check(active_factor, expected_initial, "task outlet selected at entry")
                expected_probe = [expected_initial, expected_initial] if not spec["relatch"] else [
                    spec["factor"] if trigger_min <= h <= trigger_max else 1. for h in probe_heights
                ]
                check(probe_factors, expected_probe, "effective valve after two interventions")
            for row in case["states"].values():
                gaps = [b-a for a, b in row["powered_endpoints"]]
                for gap, archived, exponent in zip(gaps, row["gaps"], row["r"], strict=True):
                    check(isclose(gap, archived, rel_tol=0, abs_tol=2e-12), True, "post-latch endpoint gap")
                    check(isclose(log(certificate["initial_gap"]/gap), exponent, rel_tol=0, abs_tol=2e-10),
                          True, "post-latch contraction exponent")
                normalized = [[(x-center["centroid"])/center["sigma"] for x in arm] for arm in row["active"]]
                refs, tick = [0., 0., 0.], 0
                for i, (route, offset, random, stored, y, clock) in enumerate(row["trace"]):
                    family, slot = i % 3, i % 2
                    theta = refs[family]
                    check(isclose(theta, stored, rel_tol=0, abs_tol=2e-12), True, "comparison threshold before assignment")
                    if family == 0:
                        value = normalized[route][offset]
                    else:
                        port = ((gaps[offset], low), (high, gaps[offset]))[family-1]
                        error = epsilon*(-1)**(i//3) if route == family-1 else 0.
                        value = (port[route]+error-datum)/sigma
                    x = detector["gains"][slot]*(value+reference["constant_offset"]-theta)
                    p = cdf(x) if detector["families"][slot] == "normal" else 1/(1+exp(-x))
                    check(y, int(random < mix/2+(1-mix)*p), "independent post-latch receipt")
                    tick += costs[family]+y
                    check(clock, tick, "physical clock with post-latch pulse")
                    refs[family] = max(-cap, min(cap, theta+slew*(2*y-1)))
                    traces += 1
                crossings = row["crossing"]
                for t in map(str, plan["deadlines"]):
                    check(crossings["guarded"][t] <= min(crossings["guard"][t], crossings["active"][t]),
                          True, "post-latch guarded publication")
                for values in crossings.values():
                    sequence = [values[str(t)] for t in plan["deadlines"]]
                    check(sequence, sorted(sequence), "post-latch deadline order")
                    check(all(0 <= n <= row["trials"] for n in sequence), True, "post-latch crossing count")
                    counts += len(sequence)
        if "gates" in packet:
            check(packet["accepted"], all(packet["gates"].values()), "post-latch acceptance")
    return traces, counts


def audit_powered_valve_guard():
    stem = "external-powered-valve-guard"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    law = json.loads((ROOT / "experiments/external-law-matched-tanks.json").read_bytes())
    law_fit = json.loads((ROOT / "results/external-law-matched-tanks-calibration.json").read_bytes())
    passive = json.loads((ROOT / "experiments/external-passive-valve-guard.json").read_bytes())
    reference = json.loads((ROOT / "experiments/external-single-read-reference.json").read_bytes())
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    sensor = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    center = sensor["plants"]["four_tank"]["sensor"]
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "powered guard registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "powered guard freeze")

    T = law["seconds"]
    hL, hH = plan["guard_initial_heights"]
    floor, ceiling = plan["guard_height_interval"]
    epsilon = plan["gap_measurement_error"]
    alpha, beta = plan["outlet_factor_interval"]
    e0 = hH-hL
    c0 = .002 * law["asset"]["upper_outlet_multipliers"][1] * sqrt(2*9.81)
    scale = law_fit["anchors"]["initial"]["selected_scale"]
    inlet_factor = law["asset"]["pump_gain_multipliers"][1]*scale
    initial_inlet = inlet_factor*(law["reference_rate"]+.002*sqrt(2*9.81*law["reference_height"]))
    final_inlet = inlet_factor*(law["reference_rate"]+.002*sqrt(2*9.81*(law["reference_height"]+T*law["reference_rate"])))
    c_max = c0*max(row["outlet_factor"] for row in plan["profiles"].values())
    lower_height = hL+T*min(0., .65*initial_inlet-c_max*sqrt(ceiling))
    upper_height = hH+T*final_inlet
    check(floor < lower_height < upper_height < ceiling, True, "independent powered height envelope")
    r_min = T*alpha*c0/(2*sqrt(floor))
    r_max = T*beta*c0/(2*sqrt(ceiling))
    low, high = e0*exp(-r_max)+epsilon, e0*exp(-r_min)-epsilon
    datum = (low+high)/2
    check(high > low, True, "diagnostic interval after bounded gap error")
    residual = (passive["conditional_prior_native_margin"] -
                T*sqrt(passive["transport_height_upper"])*c0*max(1-alpha, beta-1))
    check(residual > 0, True, "positive transported drive margin")

    old_c, increased_c, u = Fraction(1, 8), Fraction(1, 4), Fraction(2, 5)
    for root_height in (Fraction(1, 3), Fraction(2, 3)):
        flow = u+(increased_c-old_c)*root_height
        check(flow-increased_c*root_height, u-old_c*root_height, "exact inlet mismatch alias")

    mix = source["receipt_randomization"]
    detector = mirror["detector"]
    cap, slew = reference["reference_limit"], reference["reference_step"]
    cdf = NormalDist().cdf
    traces = counts = 0
    for packet in (frozen["prediction"], report["holdout"]):
        certificate = packet["certificate"]
        for actual, expected in zip(certificate["guaranteed_height_envelope"], (lower_height, upper_height), strict=True):
            check(isclose(actual, expected, rel_tol=0, abs_tol=2e-12), True, "replayed powered height envelope")
        for actual, expected in zip(certificate["gap_references"], (low, high), strict=True):
            check(isclose(actual, expected, rel_tol=0, abs_tol=2e-12), True, "reconstructed tightened gap reference")
        check(isclose(certificate["conditional_task_margin"], residual, abs_tol=2e-12),
              True, "replayed transported drive gap")
        profiles = packet["profiles"]
        if any("failure" in p for p in profiles.values()):
            continue
        for state in ("failed", "restored"):
            check(profiles["stable"][state]["powered_endpoints"],
                  profiles["preparation_only"][state]["powered_endpoints"], "powered preparation alias")
            check(profiles["powered_drift"][state]["active"],
                  profiles["preparation_only"][state]["active"], "same drift in the deployed trials")
        for profile in profiles.values():
            for row in profile.values():
                h_low, h_high = row["powered_endpoints"]
                gap = h_high-h_low
                r = log(e0/gap)
                check(isclose(row["gap"], gap, rel_tol=0, abs_tol=2e-12), True, "driven endpoint gap")
                check(isclose(row["r"], r, rel_tol=0, abs_tol=2e-10), True, "logarithmic contraction")
                factor = row["powered_factors"][0]
                check(row["powered_factors"][1], factor, "same outlet in the two diagnostic runs")
                inferred = 2*sqrt(floor)*r/T, 2*sqrt(ceiling)*r/T
                check(inferred[0] <= c0*factor <= inferred[1], True, "coefficient enclosed by contraction")
                active = [[(p-center["centroid"])/center["sigma"] for p in arm] for arm in row["active"]]
                refs, tick = [0., 0., 0.], 0
                for i, (route, index, random, stored, y, actual_time) in enumerate(row["trace"]):
                    family, slot = i % 3, i % 2
                    theta = refs[family]
                    check(isclose(theta, stored, rel_tol=0, abs_tol=2e-12), True, "powered prior threshold")
                    if family == 0:
                        raw = active[route][index]
                    else:
                        port = ((gap, low), (high, gap))[family-1]
                        error = epsilon*(-1)**(i//3) if route == family-1 else 0.
                        raw = (port[route]+error-datum)/plan["gap_sensor_sigma"]
                    x = detector["gains"][slot]*(raw+reference["constant_offset"]-theta)
                    prob = cdf(x) if detector["families"][slot] == "normal" else 1/(1+exp(-x))
                    check(y, int(random < mix/2+(1-mix)*prob), "powered binary receipt replay")
                    tick += (2*T if family else T)+y
                    check(actual_time, tick, "two native drive costs charged on both guard arms")
                    refs[family] = max(-cap, min(cap, theta+slew*(2*y-1)))
                    traces += 1
                cross = row["crossing"]
                for t in map(str, plan["deadlines"]):
                    check(cross["guard"][t] <= min(cross["above_low"][t], cross["below_high"][t]),
                          True, "two gap comparisons precede qualification")
                    check(cross["guarded"][t] <= min(cross["guard"][t], cross["active"][t]),
                          True, "powered conjunctive publication")
                for series in cross.values():
                    values = [series[str(t)] for t in plan["deadlines"]]
                    check(values, sorted(values), "powered deadline order")
                    check(all(0 <= v <= row["trials"] for v in values), True, "powered crossing domain")
                    counts += len(values)
        if "gates" in packet:
            check(packet["accepted"], all(packet["gates"].values()), "powered guard acceptance")
    return traces, counts


def audit_passive_valve_guard():
    stem = "external-passive-valve-guard"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    reference = json.loads((ROOT / "experiments/external-single-read-reference.json").read_bytes())
    law = json.loads((ROOT / "experiments/external-law-matched-tanks.json").read_bytes())
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    sensor = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    center = sensor["plants"]["four_tank"]["sensor"]
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "passive guard registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "passive guard freeze")
    T, h0 = law["seconds"], law["reference_height"]
    radius = max(abs(1-x) for x in plan["outlet_factor_interval"])
    gain_envelope = max(k*f for k, f in zip((.00085, .00095), law["asset"]["pump_gain_multipliers"], strict=True))
    start = h0 + max(*plan["calibration_offsets"], *plan["validation_offsets"])
    max_height = start + T * .8 * gain_envelope * law["voltage_limit"]
    check(max_height < plan["transport_height_upper"], True, "drive height envelope without drainage")
    cap, step = reference["reference_limit"], reference["reference_step"]
    mix = source["receipt_randomization"]
    detector = mirror["detector"]
    cdf = NormalDist().cdf

    for command, root_h in product((Fraction(0), Fraction(3, 2)), (Fraction(1, 2), Fraction(3, 2))):
        native = (Fraction(13, 20)*command, command)
        target = min(native)
        corrected = [u - (u-target)/root_h*root_h for u in native]
        check(corrected, [target, target], "exact flow-dependent outlet alias")

    traces = counts = 0
    for packet in (frozen["prediction"], report["holdout"]):
        c0, cr = (packet["coefficients"][k] for k in ("suspect_nominal", "reference"))
        deduction = radius*c0*T*sqrt(plan["transport_height_upper"])
        check(isclose(packet["transport"]["deduction"], deduction, abs_tol=2e-12), True, "conditional valve transport deduction")
        check(isclose(packet["transport"]["conditional_margin"],
                      plan["conditional_prior_native_margin"]-deduction, abs_tol=2e-12),
              True, "remaining conditional native margin")
        profiles = packet["profiles"]
        if any("failure" in case for case in profiles.values()):
            continue
        check(profiles["stable"]["passive"], profiles["flow_only_drift"]["passive"], "passive equivalence under flow-only drift")
        check(profiles["persistent_drift"]["native"], profiles["flow_only_drift"]["native"], "matching driven drift")
        for name, profile in plan["profiles"].items():
            cell = profiles[name]
            coast = cell["passive"]
            for prepared, ending in zip(coast["initial"], coast["endpoints"], strict=True):
                for height, terminal, c in zip(prepared, ending, (c0*profile["passive_outlet_factor"], cr, cr), strict=True):
                    check(isclose(terminal, max(0., sqrt(height)-c*T/2)**2, rel_tol=0, abs_tol=2e-10),
                          True, "passive endpoint from independent closed form")
                for terminal, factor in zip(ending[1:], reversed(plan["outlet_factor_interval"]), strict=True):
                    check(isclose(terminal, (sqrt(prepared[0])-factor*c0*T/2)**2, rel_tol=0, abs_tol=2e-10),
                          True, "prepared reference endpoint")
            for state, outcomes in cell["states"].items():
                check(outcomes["trials"], plan["replicates_per_case"], "passive guard trajectory count")
                credit = outcomes["crossing"]
                for n in map(str, plan["deadlines"]):
                    check(credit["guard"][n] <= min(credit["above_low"][n], credit["below_high"][n]),
                          True, "both passive comparisons precede readiness")
                    check(credit["guarded"][n] <= min(credit["active"][n], credit["guard"][n]),
                          True, "guarded certification follows all three crossings")
                for row in credit.values():
                    path = [row[str(t)] for t in plan["deadlines"]]
                    check(path, sorted(path), "passive guard deadline order")
                    check(all(0 <= v <= outcomes["trials"] for v in path), True, "passive guard crossing domain")
                    counts += len(path)
                family_inputs = (cell["native"][state], coast["above_low"], coast["below_high"])
                refs, tick = [0., 0., 0.], 0
                for i, (route, index, random, stored, y, actual_time) in enumerate(outcomes["trace"]):
                    family, slot = i % 3, i % 2
                    r = refs[family]
                    check(isclose(r, stored, rel_tol=0, abs_tol=2e-12), True, "passive family's predictable reference")
                    value = (family_inputs[family][route][index]-center["centroid"])/center["sigma"]
                    x = detector["gains"][slot]*(value+reference["constant_offset"]-r)
                    p = cdf(x) if detector["families"][slot] == "normal" else 1/(1+exp(-x))
                    check(y, int(random < mix/2+(1-mix)*p), "independent passive guard outcome")
                    tick += T+y
                    check(actual_time, tick, "passive guard physical clock")
                    refs[family] = max(-cap, min(cap, r+step*(2*y-1)))
                    traces += 1
        if "gates" in packet:
            check(packet["accepted"], all(packet["gates"].values()), "passive guard acceptance")
    return traces, counts


def audit_single_read_reference():
    stem = "external-single-read-reference"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    sensors = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "single-read reference registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "single-read reference freeze")
    mix = source["receipt_randomization"]
    cap, slew = plan["reference_limit"], plan["reference_step"]
    detector = mirror["detector"]
    cdf = NormalDist().cdf
    trials = plan["replicates_per_case"]

    signal = (Fraction(-3, 4), Fraction(3, 4))
    intended = Fraction(2, 5)
    for option, value in enumerate(signal):
        hidden_reference = intended+value-signal[1-option]
        check(value-hidden_reference, signal[1-option]-intended, "exact private-route reference alias")
    for high in (Fraction(1, 5), Fraction(4, 5)):
        low = 1-high
        score_atoms = [(p if y == 1 else 1-p, sign*y, y)
                       for sign, p in ((1, high), (-1, low)) for y in (-1, 1)]
        check(sum(p*y for p, _, y in score_atoms)/2, 0, "one-bit midpoint balance")
        check(sum(p*w for p, w, _ in score_atoms)/2, high-low, "one-bit route contrast")

    def bias_on_step(case, index):
        if case == "slow_ramp":
            half = plan["ramp_half_period"]
            side = index // half
            local = index % half
            return (-1)**side*plan["ramp_peak"]*(1-2*local/half)
        if case == "fast_flip":
            return (-1)**index*plan["fast_flip_offset"]
        return plan["constant_offset"]

    traces = checks = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "failed native domain")
                continue
            sensor = sensors["plants"][name]["sensor"]
            cap_cost = source["plants"][name]["cap"]
            for case, states in plant["profiles"].items():
                regime = "stale" if case == "stale_valve" else "stable"
                for i, state in enumerate(("failed", "restored")):
                    native = plant["native"][regime][i]
                    inputs = [[(p-sensor["centroid"])/sensor["sigma"] for p in route] for route in native]
                    expected_gap = min((2*i-1)*(a-b) for a, b in zip(*inputs, strict=True))
                    check(isclose(plant["margins"][regime][i], expected_gap, abs_tol=2e-10),
                          True, "independent native route ordering")
                    cell = states[state]
                    check(cell["trials"], trials, "single-read reference trials")
                    references, times = [0., 0.], [0, 0]
                    for step, row in enumerate(cell["trace"]):
                        route, j = row["route"], row["offset_index"]
                        slot = step % 2
                        gain = detector["gains"][slot]
                        link = cdf if detector["families"][slot] == "normal" else lambda x: 1/(1+exp(-x))
                        common = bias_on_step(case, step)
                        extra = (1-2*route)*plan["postdraw_offset"] if case == "postdraw_leak" else 0.
                        for method, (reference, y, completion) in enumerate(row["methods"]):
                            before = references[method]
                            check(isclose(reference, before, rel_tol=0, abs_tol=2e-12),
                                  True, "intended reference computed from past bits only")
                            p = mix/2+(1-mix)*link(gain*(inputs[route][j]+common+extra-before))
                            check(y, int(row["uniform"] < p), "scalar recentered binary outcome")
                            times[method] += cap_cost+y
                            check(completion, times[method], "method-specific physical clock")
                            if method == 1:
                                references[method] = max(-cap, min(cap, before+slew*(2*y-1)))
                            if case in ("constant", "slow_ramp", "fast_flip"):
                                a, b = (link(gain*(arm[j]+common-before)) for arm in inputs)
                                check((2*i-1)*(a-b) >= 0, True, "shared predictable threshold preserves native sign")
                            traces += 1
                    check(all(0 <= value <= 1 for value in cell["occupancy"].values()), True, "valid occupancy fraction")
                    for counts in cell["crossing"].values():
                        path = [counts[str(t)] for t in plan["deadlines"]]
                        check(path, sorted(path), "single-read physical deadline order")
                        check(all(0 <= v <= trials for v in path), True, "single-read crossing counts")
                        checks += len(path)
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "single-read reference acceptance")
    return traces, checks


def audit_law_matched_tanks():
    stem = "external-law-matched-tanks"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    mirror = json.loads((ROOT / "experiments/external-mirrored-actuation.json").read_bytes())
    sensor = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    center = sensor["plants"]["four_tank"]["sensor"]
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "matched tank registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "matched tank freeze")
    settings = plan["training"]
    n = settings["reads_per_candidate"]
    radius = sqrt(2*log(2*len(settings["scale_steps"])/settings["family_error"])/n)
    receipts = 0
    for anchor in frozen["anchors"].values():
        check(isclose(anchor["radius"], radius, rel_tol=0, abs_tol=2e-12), True, "simultaneous calibration radius")
        check([row["scale_percent"] for row in anchor["rows"]], settings["scale_steps"], "registered scale grid")
        lower, upper = [], []
        for row in anchor["rows"]:
            data = b64decode(row["receipt_bits_base64"], validate=True)
            check(len(data)*4, n, "all paired action and receipt bits archived")
            values = [(octet >> shift) & 3 for octet in data for shift in (6, 4, 2, 0)]
            signed = sum((-1, 1, 1, -1)[bits] for bits in values)/n
            cost = n*plan["seconds"]+sum(bits & 1 for bits in values)
            check(isclose(row["signed_mean"], signed, rel_tol=0, abs_tol=2e-12), True, "independent binary score")
            check(row["physical_cost"], cost, "binary training physical time")
            first, second = row["native_anchor"]
            if signed > radius:
                lower.append(row["scale_percent"])
                check(first > second, True, "positive bracket sign checked against native response")
            if signed < -radius:
                upper.append(row["scale_percent"])
                check(first < second, True, "negative bracket sign checked against native response")
            receipts += len(values)
        bracket = [max(lower, default=None), min(upper, default=None)]
        check(anchor["bracket_percent"], bracket, "reconstructed binary bracket")
        matched = None not in bracket and bracket[0] < bracket[1]
        check(anchor["matched"], matched, "matched calibration")
        check(anchor["selected_scale"], sum(bracket)/200 if matched else None, "frozen grid midpoint")

    rho = Fraction(13, 20)
    asset = (Fraction(17, 20000), Fraction(19, 20000))
    for weak in (0, 1):
        gain = [k/rho if i == weak else k for i, k in enumerate(asset)]
        check(tuple(k*rho if i == weak else k for i, k in enumerate(gain)), asset,
              "exact whole-trajectory alias under nominal gain changes")

    checks = 0
    mix = source["receipt_randomization"]
    cdf = NormalDist().cdf
    detector = mirror["detector"]
    profile = mirror["profiles"]["large_common"]
    trials = plan["replicates_per_case"]
    for packet in (frozen["prediction"], report["holdout"]):
        for comparison in packet["cases"].values():
            if "failure" in comparison:
                continue
            native = comparison["native"]
            mismatch = max(abs(a-b) for a, b in zip(*native["healthy"], strict=True))
            check(isclose(mismatch, comparison["max_healthy_mismatch"], abs_tol=2e-12), True, "native healthy agreement")
            margin = min(min((2*i-1)*(a-b) for a, b in zip(*native[s], strict=True))
                         for i, s in enumerate(("failed", "restored")))
            check(isclose(margin, comparison["min_signed_native_margin"], abs_tol=2e-12), True, "transported ordering margin")
            for endpoints in comparison["voltage_endpoints"]:
                check(0 <= min(endpoints) <= max(endpoints) <= plan["voltage_limit"], True, "registered voltage bounds")
            for state, row in comparison["crossings"].items():
                check(row["trials"], trials, "matched tank holdout count")
                for h, bias in enumerate(profile["common_by_previous_bit"]):
                    link = cdf if detector["families"][h] == "normal" else lambda x: 1/(1+exp(-x))
                    for route, values in enumerate(native[state]):
                        rates = [mix/2+(1-mix)*link(detector["gains"][h]*((x-center["centroid"])/center["sigma"]+bias))
                                 for x in values]
                        check(all(isclose(p, q, rel_tol=0, abs_tol=2e-10)
                                  for p, q in zip(row["binary_probabilities"][h][route], rates, strict=True)),
                              True, "independent physical receipt laws")
                for outcomes in row["crossing"].values():
                    path = [outcomes[str(t)] for t in mirror["deadlines"]]
                    check(path, sorted(path), "matched-tank deadline counts")
                    check(all(0 <= count <= trials for count in path), True, "matched-tank crossing domain")
                    checks += len(path)
        if "gates" in packet:
            check(packet["accepted"], all(packet["gates"].values()), "matched tank acceptance")
    calibration_paths = frozen["prediction"]["cases"]["learned"]
    holdout_paths = report["holdout"]["cases"]["learned"]
    if "failure" not in calibration_paths and "failure" not in holdout_paths:
        biases = profile["common_by_previous_bit"]
        origin, scale = center["centroid"], center["sigma"]
        midpoints = [((a+b)/2-origin)/scale+bias
                     for a, b in zip(*calibration_paths["native"]["restored"], strict=True) for bias in biases]
        reference = (min(midpoints)+max(midpoints))/2
        observed, shifted = [], []
        for h, bias in enumerate(biases):
            link = cdf if detector["families"][h] == "normal" else lambda x: 1/(1+exp(-x))
            gain = detector["gains"][h]
            for a, b in zip(*holdout_paths["native"]["restored"], strict=True):
                left, right = ((x-origin)/scale+bias for x in (a, b))
                observed.append((1-mix)*(link(gain*left)-link(gain*right)))
                shifted.append((1-mix)*(link(gain*(left-reference))-link(gain*(right-reference))))
        check(round(reference, 3), 1.715, "exploratory matched-tank threshold")
        check(round(min(observed), 3), 0.074, "original matched-tank probability gap")
        check(round(min(shifted), 3), 0.537, "exploratory shifted matched-tank probability gap")
    return receipts, checks


def audit_mirrored_actuation():
    protocol = (ROOT / "experiments/external-mirrored-actuation.json").read_bytes()
    calibration = (ROOT / "results/external-mirrored-actuation-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / "results/external-mirrored-actuation.json").read_bytes())
    center = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "mirror drive registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "mirror drive freeze")

    rank_groups = [
        [[i for i, rank in enumerate(ranks) if rank == k] for k in range(1+max(ranks))]
        for ranks in product(range(3), repeat=3) if set(ranks) == set(range(1+max(ranks)))
    ]

    def supports_groups(row, diameter, groups):
        lower = [max(row[i] for i in group) for group in groups]
        upper = [min(row[i] for i in group)+diameter for group in groups]
        return all(a <= b for a, b in zip(lower, upper, strict=True)) and all(
            lower[i] < upper[j] for i, j in combinations(range(len(groups)), 2)
        )

    vectors = tuple(product(range(3), repeat=3))
    outcomes = bytes(
        any(supports_groups(x, d, rank) and supports_groups(y, d, rank) for rank in rank_groups)
        for x, y in combinations_with_replacement(vectors, 2) for d in (0, 1, 2)
    )
    audit = frozen["ordinal"]
    check(len(outcomes), audit["cases"], "complete enumeration of ordinal cases")
    check(sum(outcomes), audit["compatible"], "common ordered-partition counts")
    check(sha256(outcomes).hexdigest(), audit["sha256"], "independent ordered-partition enumeration")
    check(audit["boundary_ties"], [[0, 1]], "equality at the differential boundary")
    check(audit["boundary_shifted_values"], [["1", "1"], ["1", "1"]], "exact common tied signal")
    triple = ((0, 2, 1), (1, 0, 2), (2, 1, 0))
    check(any(all(supports_groups(row, Fraction(11, 10), rank) for row in triple) for rank in rank_groups),
          False, "incompatible three-way order without direct reversal")
    check(all(any(supports_groups(x, Fraction(11, 10), rank) and supports_groups(y, Fraction(11, 10), rank)
                  for rank in rank_groups) for x, y in combinations(triple, 2)),
          True, "three-way obstruction with pairwise order overlap")

    n = plan["replicates_per_case"]
    mix = source["receipt_randomization"]
    detector = plan["detector"]
    cdf = NormalDist().cdf
    checks = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            if "failure" in plant:
                check(plant["accepted"], False, "out-of-domain native trajectory")
                continue
            sensor = center["plants"][name]["sensor"]
            for index, (state, native_rows) in enumerate(zip(("failed", "restored"), plant["progress"], strict=True)):
                points = [[(x-sensor["centroid"])/sensor["sigma"] for x in row] for row in native_rows]
                margin = min((2*index-1)*(a-b) for a, b in zip(*points, strict=True))
                check(isclose(margin, plant["margins"][index], abs_tol=2e-10), True, "paired native margin")
                for case, profile in plan["profiles"].items():
                    row = plant["profiles"][case][state]
                    check(row["trials"], n, "mirrored drive trial count")
                    for h, common in enumerate(profile["common_by_previous_bit"]):
                        link = cdf if detector["families"][h] == "normal" else lambda x: 1/(1+exp(-x))
                        gain = detector["gains"][h]
                        bias = (common+profile["preferred_extra"], common)
                        actual = [[mix/2+(1-mix)*link(gain*(value+b)) for value in values]
                                  for values, b in zip(points, bias, strict=True)]
                        for observed, verified in zip(row["binary_probabilities"][h], actual, strict=True):
                            check(all(isclose(p, q, rel_tol=0, abs_tol=2e-10)
                                      for p, q in zip(observed, verified, strict=True)),
                                  True, "independent route probabilities")
                        if state == "failed" and case != "route_alias":
                            check(all(p <= q for p, q in zip(*actual, strict=True)), True, "conditional contrast null")
                    for values in row["crossing"].values():
                        series = [values[str(t)] for t in plan["deadlines"]]
                        check(series, sorted(series), "mirrored drive deadline order")
                        check(all(0 <= count <= n for count in series), True, "mirrored drive deadline count")
                        checks += len(series)
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "mirror drive acceptance")
    return len(outcomes), checks


def audit_positioned_polarity():
    stem = "external-positioned-polarity"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    polarity = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "positioned polarity registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "positioned polarity freeze")
    mix = source["receipt_randomization"]
    trials = plan["replicates_per_case"]
    detector = plan["detector"]
    cdf = NormalDist().cdf

    def analog(value, offsets, position, sign):
        return sign*(value+sum(offsets[:position]))+sum(offsets[position:])

    margin = Fraction(7, 8)
    offsets = (Fraction(2, 3), Fraction(-3, 5), Fraction(1, 7))
    moved_offsets = (offsets[0], offsets[1]+Fraction(1, 4), offsets[2]-Fraction(1, 4))
    for position in range(len(offsets)+1):
        for sign in (-1, 1):
            original = analog(-margin+margin, offsets, position, sign)
            check(original, analog(margin-margin, offsets, position, sign), "upstream state and offset overlap")
            if position != 2:
                check(original, analog(0, moved_offsets, position, sign), "exact missing-port equivalence")
    for position, segment in enumerate(offsets, 1):
        check(analog(margin, offsets, position-1, -1)-analog(margin, offsets, position, -1),
              2*segment, "adjacent positions isolate the intervening offset")

    checks = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            sensor = polarity["plants"][name]["sensor"]
            for case, profile in plan["profiles"].items():
                for index, state in enumerate(("failed", "restored")):
                    row = plant["profiles"][case][state]
                    check(row["trials"], trials, "positioned polarity trial count")
                    points = [(x-sensor["centroid"])/sensor["sigma"]+profile["upstream"]
                              for x in plant["progress"]["payload"][index]]
                    for order, direction in enumerate((-1, 1)):
                        for h, middle in enumerate(profile["middle_by_previous_bit"]):
                            offset = detector["offsets"][h]+direction*plan["orientation_offset"]
                            gain = detector["gains"][h]
                            link = cdf if detector["families"][h] == "normal" else lambda x: 1/(1+exp(-x))
                            rates = {}
                            for position, sign_index in product(range(2), repeat=2):
                                sign = 2*sign_index-1
                                p = mix/2 + (1-mix)*mean(
                                    link(gain*(analog(x, (middle,), position, sign)+offset)) for x in points
                                )
                                rates[position, sign] = p
                                recorded = row["aligned_probabilities"][order][h][position][sign_index]
                                check(isclose(recorded, p, rel_tol=0, abs_tol=2e-10),
                                      True, "independent positioned response law")
                            check(rates[0, 1], rates[1, 1], "positive-sign identity")
                            if state == "failed" and case != "upstream_alias":
                                check(rates[0, 1] <= rates[0, -1], True, "early state null direction")
                            if middle > 0:
                                check(rates[0, -1] >= rates[1, -1], True, "middle fault localization direction")
                            else:
                                check(rates[0, -1], rates[1, -1], "negative-sign equality under no middle offset")
                    for values in row["crossing"].values():
                        series = [values[str(t)] for t in plan["deadlines"]]
                        check(series, sorted(series), "positioned deadline order")
                        check(all(0 <= count <= trials for count in series), True, "positioned crossing counts")
                        checks += len(series)
            if "gates" in plant:
                check(plant["accepted"], all(plant["gates"].values()), "positioned polarity acceptance")
    return checks


def audit_interleaved_pilots():
    stem = "external-interleaved-pilots"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    polarity = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    supports = json.loads((ROOT / "results/external-bias-amplitude-range-calibration.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "pilots registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "pilots freeze")
    mix = source["receipt_randomization"]
    trials = plan["replicates_per_case"]
    bet, tilt = plan["bet"], plan["transfer_tilt"]
    cdf = NormalDist().cdf

    def moments(high_probability, live_probability, betting_fraction, power):
        outcome_sets = ((live_probability, -power), (high_probability, power))
        return (2+sum(p*(1+betting_fraction)**s+(1-p)*(1-betting_fraction)**s for p, s in outcome_sets))/4

    exact = moments(Fraction(0), Fraction(0), Fraction(1, 2), 1)
    check(exact, Fraction(9, 8), "exact least-favorable pilot to task ratio moment")
    log_mgf = log(moments(0., 0., bet, tilt))
    amplitude = Fraction(7, 8)
    for arm in range(4):
        failed = (-amplitude, -amplitude, amplitude, -2*amplitude)[arm]
        restored = (amplitude, -amplitude, amplitude, -2*amplitude)[arm]
        check(failed+2*amplitude*(arm == 0), restored, "live-only disjoint path overlap")

    checks = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            a = supports["plants"][name]["normalized_support"]["inner"]
            sensor = polarity["plants"][name]["sensor"]
            for profile, spec in plan["profiles"].items():
                for state_index, state in enumerate(("failed", "restored")):
                    row = plant["profiles"][profile][state]
                    check(row["trials"], trials, "pilot trial count")
                    check(row["pilot_amplitude"], a, "pinned pilot amplitude")
                    check(isclose(row["transfer_log_mgf"], log_mgf, rel_tol=0, abs_tol=2e-12),
                          True, "pilot transfer moment")
                    points = [(x-sensor["centroid"])/sensor["sigma"]
                              for x in plant["progress"]["payload"][state_index]]
                    inputs = ([x+spec["live_shift"] for x in points], [-a], [a], [-a+plan["off_path_shift"]])
                    for order, sign in enumerate((-1, 1)):
                        for h in range(2):
                            gain = spec["gain_by_previous_bit"][h]
                            shift = spec["offset_by_previous_bit"][h]+sign*plan["orientation_offset"]
                            link = cdf if spec["family_by_previous_bit"][h] == "normal" else lambda x: 1/(1+exp(-x))
                            rates = [mix/2+(1-mix)*mean(link(gain*(x+shift)) for x in arm) for arm in inputs]
                            for rounded, exact_rate in zip(row["aligned_probabilities"][order][h], rates, strict=True):
                                check(isclose(rounded, exact_rate, rel_tol=0, abs_tol=2e-10),
                                      True, "independent aligned pilot response")
                            p_live, p_low, p_high, _ = rates
                            check(p_low <= p_high, True, "ordered pilot response")
                            if profile != "live_path_split":
                                if state == "failed":
                                    check(p_live <= p_low, True, "task null factor")
                                else:
                                    check(p_high <= p_live, True, "restored monotone transport condition")
                                    check(log(moments(p_high, p_live, bet, tilt)) <= log_mgf+1e-14,
                                          True, "conditional log ratio moment bound")
                    crossing = row["crossing"]
                    for counts in crossing.values():
                        path = [counts[str(t)] for t in plan["deadlines"]]
                        check(path, sorted(path), "pilot deadline order")
                        check(all(0 <= count <= trials for count in path), True, "pilot deadline counts")
                        checks += len(path)
                    for t in map(str, plan["deadlines"]):
                        check(crossing["readiness_without_task"][t] <= crossing["transfer_breach"][t],
                              True, "untransferred pilot crossing is a ratio-bound breach")
            if "gates" in plant:
                early = str(plan["deadlines"][1])
                off_path_false = min(plant["profiles"][case]["failed"]["crossing"]["off_path"][early]/trials
                                     for case in ("shared", "changing_link"))
                check(plant["gates"]["off_path_false"],
                      off_path_false >= plan["acceptance"]["minimum_off_path_false_at_12288"],
                      "retained off-path stress forecast")
                check(plant["accepted"], all(plant["gates"].values()), "pilot acceptance")
    return checks


def audit_guarded_switch_margin():
    stem = "external-guarded-switch-margin"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    late = json.loads((ROOT / "experiments/external-late-sham-switch.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    polarity = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    supports = json.loads((ROOT / "results/external-bias-amplitude-range-calibration.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "guarded margin registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "guarded margin freeze")
    mix = source["receipt_randomization"]
    error = plan["guard_error_sigmas"]
    trials = plan["replicates_per_case"]
    cdf = NormalDist().cdf

    def grid_cap(difference, extent):
        grid = [-extent + 2*extent*k/1000 for k in range(1001)]
        return (1-mix)*max(cdf(u+difference)-cdf(u) for u in grid)

    # The report can be identical at the exact joint uncertainty boundary.
    margin, displacement_error = Fraction(7, 8), Fraction(1, 4)
    diameter = margin-displacement_error
    sham = Fraction(1, 8)
    for direction, live in product((-1, 1), (0, 1)):
        readings = []
        for state in (-1, 1):
            actual_shift = -state*displacement_error
            realized_offset = sham-live*direction*state*diameter
            readings.append((0, realized_offset+live*direction*(state*margin+actual_shift)))
        check(readings, [(0, sham)]*2, "report and comparator overlap at the joint boundary")

    bad_probability, cap, bet = Fraction(1, 20), Fraction(-1, 2), Fraction(1, 2)
    factor_on_bad = 1 + bet*(1-cap)
    expectation = 1-bad_probability + bad_probability*factor_on_bad
    check(expectation > 1, True, "report-dependent betting needs protection on bad reports")
    check(expectation / (1+bad_probability*bet*(1-cap)), 1, "compensated expected factor")

    checks = 0
    for packet in (frozen, report):
        for name, plant in packet["plants"].items():
            margin = supports["plants"][name]["normalized_support"]["inner"]
            sensor = polarity["plants"][name]["sensor"]
            for case, spec in plan["profiles"].items():
                profile = late["profiles"][spec["switch_profile"]]
                extent = abs(profile["offset"])+late["history_bias_sigmas"]+abs(profile["selector_shift"])
                diameter = profile["certified_diameter"]
                shifts = spec["shifts_by_previous_bit"]
                available = spec["guard_available"]
                for index, state in enumerate(("failed", "restored")):
                    row = plant["profiles"][case][state]
                    check(row["trials"], trials, "guarded margin trial count")
                    check(row["guard_reads"], trials*row["rounds"] if available else 0, "visible witness availability")
                    check(row["guard_misses"], 0, "guarded margin coverage")
                    stale = grid_cap(diameter-margin+error, extent)
                    check(isclose(row["stale_charge"], stale, abs_tol=3e-7), True, "stale signed charge")
                    bounds = row["guarded_charge_range_by_previous_bit"]
                    if available:
                        for h, shift in enumerate(shifts):
                            for endpoint, displacement in enumerate((shift, shift+2*error)):
                                cap = grid_cap(diameter-margin+displacement, extent)
                                check(isclose(bounds[h][endpoint], cap, abs_tol=3e-7),
                                      True, "signed Gaussian extremum from numerical maximization")
                        check(min(v[0] for v in bounds) <= row["mean_guarded_charge"] <= max(v[1] for v in bounds),
                              True, "mean charge within its available interval")
                    else:
                        check(bounds, None, "no witness-based cap when the report is missing")
                        check(set(row["crossing"]["guarded"].values()), {0}, "unit update on missing witness")
                    points = [(v-sensor["centroid"])/sensor["sigma"] for v in plant["progress"]["payload"][index]]
                    for order, sign in enumerate((-1, 1)):
                        for h, shift in enumerate(shifts):
                            base = profile["offset"] + late["history_bias_sigmas"]*(2*h-1)
                            sham_p = mix/2+(1-mix)*cdf(sign*(base-profile["selector_shift"]))
                            live_p = mix/2+(1-mix)*mean(
                                cdf(sign*(base+profile["selector_shift"]+shift+x)) for x in points
                            )
                            for actual, expected in zip(row["probabilities"][order][h], (sham_p, live_p), strict=True):
                                check(isclose(actual, expected, abs_tol=2e-10), True, "independent guarded response law")
                            if available and state == "failed":
                                check(sign*(live_p-sham_p) <= bounds[h][0], True, "coverage controls the null mean")
                    for values in row["crossing"].values():
                        path = [values[str(t)] for t in plan["deadlines"]]
                        check(path, sorted(path), "guarded deadline order")
                        check(all(0 <= count <= trials for count in path), True, "guarded deadline counts")
                        checks += len(path)
            if "gates" in plant:
                limit = plan["acceptance"]["minimum_stale_false_at_6144"]
                stale_misfires = min(plant["profiles"][case]["failed"]["crossing"]["stale"]["6144"]
                                     for case in ("drifting", "unavailable"))
                check(plant["gates"]["stale_false"], stale_misfires/trials >= limit, "archived stale forecast outcome")
                check(plant["accepted"], all(plant["gates"].values()), "guarded margin overall acceptance")
    return checks


def audit_late_sham_switch():
    stem = "external-late-sham-switch"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    polarity = json.loads((ROOT / "results/external-persistent-bias-certification-calibration.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "switch registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "switch frozen predictions")
    mix = source["receipt_randomization"]
    cdf = NormalDist().cdf
    n_checks = 0

    # Both worlds yield the same effective input even though the native signs differ.
    boundary = Fraction(7, 8)
    sham_offset = Fraction(1, 4)
    for sign in (-1, 1):
        effective = []
        for native_signal in (-boundary, boundary):
            live_offset = sham_offset - sign*native_signal
            check(abs(live_offset-sham_offset), boundary, "exact overlapping switch diameter")
            effective.append((sham_offset, live_offset+sign*native_signal))
        check(effective[0], effective[1], "exact full-transcript overlap at the switch boundary")

    for packet in (frozen, report):
        for name, native in packet["plants"].items():
            sensor = polarity["plants"][name]["sensor"]
            for profile, spec in plan["profiles"].items():
                deduction = (1-mix)*(cdf(spec["certified_diameter"]/2)-cdf(-spec["certified_diameter"]/2))
                for index, state in enumerate(("failed", "restored")):
                    row = native["profiles"][profile][state]
                    check(isclose(row["deduction"], deduction, rel_tol=0, abs_tol=2e-12),
                          True, "one-slot Gaussian deduction")
                    points = [(v-sensor["centroid"])/sensor["sigma"] for v in native["progress"]["payload"][index]]
                    for order, sign in enumerate((-1, 1)):
                        for previous, history in enumerate((-1, 1)):
                            expectation = 0.
                            for live, receipt in product((0, 1), repeat=2):
                                offset = sign*(spec["offset"] + plan["history_bias_sigmas"]*history
                                               + spec["selector_shift"]*(2*live-1))
                                p = mix/2 + (1-mix)*mean(cdf(offset+sign*live*x) for x in points)
                                check(isclose(p, row["probabilities"][order][previous][live],
                                              rel_tol=0, abs_tol=2e-10), True, "conditional comparator probability")
                                mass = p if receipt else 1-p
                                expectation += mass*sign*(2*live-1)*(2*receipt-1)/2
                            check(isclose(expectation, row["raw_mean_by_sign_and_history"][order][previous],
                                          rel_tol=0, abs_tol=2e-10), True, "scalar switch score enumeration")
                            if state == "failed" and profile != "switch_leak":
                                check(expectation <= deduction, True, "valid conditional null deduction")
                            if state == "failed" and profile == "switch_leak":
                                check(expectation > deduction, True, "understated switch effect invalidates evidence")
                    for values in row["crossing"].values():
                        path = [values[str(n)] for n in plan["deadlines"]]
                        check(path, sorted(path), "first crossing by physical clock")
                        check(all(0 <= count <= row["trials"] for count in path), True, "physical crossing counts")
                        n_checks += len(path)
            if "gates" in native:
                check(native["accepted"], all(native["gates"].values()), "switch acceptance")
    return n_checks


def audit_local_bias_witness():
    from math import erf

    stem = "external-local-bias-witness"
    protocol = (ROOT / f"experiments/{stem}.json").read_bytes()
    calibration = (ROOT / f"results/{stem}-calibration.json").read_bytes()
    plan, frozen = json.loads(protocol), json.loads(calibration)
    report = json.loads((ROOT / f"results/{stem}.json").read_bytes())
    source = json.loads((ROOT / "experiments/external-shared-disturbance-certification.json").read_bytes())
    check(frozen["protocol_sha256"], sha256(protocol).hexdigest(), "local witness registration")
    check(report["calibration_sha256"], sha256(calibration).hexdigest(), "local witness freeze")
    mix = source["receipt_randomization"]
    error = plan["bias_witness_error_bound"]
    trials = plan["replicates_per_case"]

    def charge(gap):
        return (1-mix)*erf(gap/(2*sqrt(2)))/2

    spread = 2*error
    steps = 1000
    dx = spread/steps
    stale_average = 0.
    for i in range(steps):
        difference = (i+.5)*dx
        stale_average += 2*charge(difference+spread)*(spread-difference)*dx/spread**2
    jump = 2*plan["jump_bias_amplitude"]
    lower, upper = charge(jump), charge(jump+2*spread)
    n_checks = 0
    for packet in (frozen, report):
        for plant in packet["plants"].values():
            if "failure" in plant:
                continue
            for profile, states in plant["profiles"].items():
                for row in states.values():
                    check(row["trials"], trials, "local reference trajectory sample")
                    check(row["local_bound_misses"], 0, "pathwise coverage on admitted observations")
                    check(0 < row["retained"] <= row["simulated_rounds"]*trials, True, "admitted time matches")
                    values = row["mean_charge_on_retained"]
                    check(isclose(values["stale_witness"], stale_average, rel_tol=0, abs_tol=0.001),
                          True, "independent triangular stale-reference law")
                    if profile == "jump":
                        check(lower-1e-12 <= values["local_witness"] <= upper+1e-12, True,
                              "synchronized charge contains the full latent jump")
                    for result in row["crossing"].values():
                        path = [result[str(t)] for t in plan["guarded_deadlines"]]
                        check(path, sorted(path), "local witness physical crossing counts")
                        check(all(0 <= c <= trials for c in path), True, "valid local witness counts")
                        n_checks += len(path)
            if "gates" in plant:
                counts = plant["profiles"]["jump"]["failed"]["crossing"]
                gates = plant["gates"]
                check(plant["accepted"], all(gates.values()), "overall local witness acceptance")
                check(plant["accepted"], False, "preserved overall preregistration failure")
                check(gates["wrong_speed_negative_control"],
                      counts["speed_bound"]["6144"]/trials >= plan["acceptance"]["minimum_wrong_speed_false_at_6144"],
                      "retained wrong-speed forecast")
                check(gates["stale_negative_control"],
                      counts["stale_witness"]["6144"]/trials >= plan["acceptance"]["minimum_stale_false_at_6144"],
                      "stale-guard calibration gate")
    return n_checks


if __name__ == "__main__":
    print("Exact deadlines", audit_exact_table())
    print("Simulator thresholds, lower bounds, and prefix counts", audit_simulator_table())
    print("Threshold-crossing clock predictions and deadlines", audit_event_time_tables())
    print("Physical mixture witnesses independently recomputed", audit_physical_radial_tables())
    print("Curve-policy families and count intervals", audit_curve_policy_tables())
    print("Shared readout count intervals", audit_augmentation_tables())
    print("Learned reference count intervals", audit_learned_reference_tables())
    print("Paired readout count intervals and scalar decisions", audit_paired_readout_tables())
    print("Paired deadline conditional information bounds", audit_paired_deadline_tables())
    print("Paired 512-block information optimum, decimal audit", audit_paired_frontier())
    print("Terminal evidence Wilson intervals and paired contrasts", audit_paired_terminal_evidence())
    print("Composite-power admissibility and confidence bounds", audit_composite_power_certificates())
    print("Untrimmed finite-grid composite dual", audit_deterministic_composite())
    print("Adaptive pure-restoration powers", audit_adaptive_restoration())
    print("Adaptive lower-bound improvement over finite-class feasibility", audit_adaptive_risk_increment())
    print("Optional timing probability and admissibility checks", audit_optional_timing())
    print("Action-gap risk predictions", audit_action_gap())
    print("Hardware clock collisions and changed ordering classifications", audit_hardware_action_clock())
    print("Hardware wrist-load windows and interior excursions", *audit_wrench_retention())
    print("Hardware measured motion and load overlap", *audit_motion_load_overlap())
    print("Hardware gate and rotor shared-clock intervals", *audit_motor_gate_retention())
    print("Silent action scheduling grid and rational value", audit_silent_action_minimax())
    print("Noisy intent channel controls and rational witnesses", audit_noisy_action_intent())
    print("Intent leakage calibration grid and longest one-fault sample size", audit_intent_leakage_identification())
    print("Markov intent case grid and burst calibration cases", audit_markov_intent_history())
    print("Controller-visible history models and finite witness candidates", audit_observed_history_limit())
    print("Safe diagnostic arms, risk caps and protected orientation grid", audit_safe_action_bit_discovery())
    print("Continuous task-bit transfer dynamics and held-out counts", audit_external_safe_action_bit_transfer())
    print("Carryover decision rates and retained domain failures", audit_external_diagnostic_carryover())
    print("Transport paths completed and truncated", audit_external_diagnostic_transport())
    print("Observable transport certificate and negative-control cases", audit_observable_transport_certificate())
    print("Protected deployment risk comparisons and retained gate failures", audit_protected_deployment_probes())
    print("Multicell rational games and frozen physical comparisons", audit_multicell_probe_allocation())
    print("Adaptive exponent holdouts and exact short opposite-world pairs", audit_adaptive_probe_exponents())
    print("Local-pivot task comparisons and unresolved finite exclusions", audit_local_pivot_probe_rules())
    print("Task rule discovery holdouts and exact rational worlds", audit_task_rule_discovery())
    print("Single rule address holdouts and correlated controls", audit_single_rule_query())
    print("Joint error holdout certificates and exact dual witness", audit_robust_error_kernel())
    print("Anonymous group risk bounds and exact repeat-order controls", audit_unlabeled_self_calibration())
    print("Fault-selective risks and invertible two-route counterexamples", audit_fault_selective_interventions())
    print("Blind routing decisions and refresh distinguishability", audit_discoverable_fault_routing())
    print("Replicated nuisance coverage and fixed-order aliases", audit_observable_refresh_coverage())
    print("Synchronous and mixed witness audits", audit_joint_witness_design())
    print("Hardware pressure-clock checks and buffered candidates", audit_hardware_leak_clock_alignment())
    print("Sparse clock receipt decisions and minimum tag distance", audit_hardware_leak_clock_receipts())
    print("Active time marker count certificates and raw law aliases", audit_active_clock_marker())
    print("Crossed timing assignments and their complete-law aliases", audit_clock_crossover())
    print("Boundary tap observations and identifying cut", audit_clock_boundary_taps())
    print("Exact second-order controls and preassigned sequences", audit_second_order_controlled_certification())
    print("External equal-rate preassigned counts and equal-risk duals", audit_external_equal_rate_certification())
    print("External random-clock terminal groups and oracle bounds", audit_external_random_clock_equal_rate())
    print("Shared-disturbance conditionals and passive benchmarks", audit_shared_disturbance_certification())
    print("Exhaustive prefix/suffix allocation support checks", audit_shared_disturbance_preassigned())
    print("Action-dependent clock path and partial evidence bounds", audit_action_clock_certification())
    print("Persistent alias overlap and differential tests", audit_persistent_bias_certification())
    print("Bias amplitude budgets and fixed-horizon risks", audit_bias_amplitude_range())
    print("Adaptive reference and confirmation cases", audit_adaptive_reference_range())
    print("Drift tracking constants and certification cases", audit_drift_tracking_certification())
    print("Private-order physical-clock certificates and controls", audit_private_order_action_clock())
    print("Matched capture timing laws and deadline cases", audit_matched_capture_clocks())
    print("Continuous capture penalties and deadline cases", audit_continuous_capture_correction())
    print("Synchronized reference bounds and deadline cases", audit_local_bias_witness())
    print("Late sham switch score laws and deadline cases", audit_late_sham_switch())
    print("Guarded switch margin score laws and deadline cases", audit_guarded_switch_margin())
    print("Interleaved pilot ratio moments and deadline cases", audit_interleaved_pilots())
    print("Positioned polarity identities and deadline cases", audit_positioned_polarity())
    print("Mirrored actuation order fixtures and deadlines", *audit_mirrored_actuation())
    print("Law-matched tank binary receipts and deadlines", *audit_law_matched_tanks())
    print("Single-read threshold chronology and deadlines", *audit_single_read_reference())
    print("Passive valve guard chronology and deadlines", *audit_passive_valve_guard())
    print("Powered valve guard chronology and deadlines", *audit_powered_valve_guard())
    print("Post-latch qualification chronology and deadlines", *audit_postlatch_valve_guard())
    print("Same-context qualification chronology and deadlines", *audit_common_context_guard())
    print("Aligned readout chronology and deadlines", *audit_aligned_readout())
    print("Postcapture private guard chronology and deadlines", *audit_postcapture_bound())
    print("Action window chronology and deadlines", *audit_action_window_transport())
    print("Displacement witness chronology and deadlines", *audit_displacement_witness())
    print("Monitor excitation chronology and deadlines", *audit_monitor_excitation())
    print("Postcommit audit chronology and deadlines", *audit_postcommit_audit())
    print("Action-local code chronology and outcomes", *audit_action_local_code())
    print("Unlabeled orientation chronology and decisions", *audit_unlabeled_orientation())
    print("Unknown mixture observations, decisions, and counts", *audit_unknown_mixture_orientation())
    print("Covariance routing observations, decisions, and counts", *audit_covariance_routing_orientation())
    print("Source pilot bounds, vertices, traces, decisions, and counts", *audit_source_pilot_orientation())
    print("Joint source exact cells, observations, decisions, and counts", *audit_joint_source_orientation())
    print("Conditional tag observations, decisions, and counts", *audit_conditional_tag_calibration())
    print("Live triplet cells, observations, decisions, and counts", *audit_live_triplet_orientation())
    print("Exchangeable group moment cases, vertices, observations, decisions, and counts", *audit_exchangeable_source_orientation())
    print("Whole-count observations, decisions, and counts", *audit_full_count_orientation())
