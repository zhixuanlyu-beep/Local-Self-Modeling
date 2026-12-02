"""Replay continuous capture matching with an explicit temporal bias deduction."""

import argparse
from hashlib import sha256
from math import erf, erfc, log, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import (
    CALIBRATION as AMPLITUDE_CALIBRATION, PLAN as AMPLITUDE_PLAN, contrast_gap, fits_support, normalized,
)
from .external_feedback_study import load_plants, round_report
from .external_matched_capture_clocks_study import CALIBRATION as CLOCK_CALIBRATION, PLAN as CLOCK_PLAN
from .external_persistent_bias_certification_study import CALIBRATION as POLARITY_CALIBRATION, SOURCE_PLAN
from .external_private_order_action_clock_study import closure_laws, probability
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-continuous-capture-correction"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
METHODS = ("corrected", "uncorrected")


def assumptions(plan, response_radius, mix):
    early, late = [plan[n] for n in ("early_second_base_native_ticks", "late_second_base_native_ticks")]
    first = plan["first_capture_native_ticks"]
    maximum_offset = plan["jitter_width_ticks"] + plan["negative_first_extra_ticks"]
    minimum_offset = plan["negative_first_extra_ticks"] - plan["jitter_width_ticks"]
    tolerance = plan["match_tolerance_ticks"]
    check_replay(minimum_offset > 0 and maximum_offset <= tolerance < late - early - maximum_offset,
                 True, "disjoint order supports with exactly same-cluster admission")
    low, high = -maximum_offset / 2, maximum_offset / 2
    level = plan["phase_first_bias"]
    speeds = [(level-low)/(early-first), (high-low)/maximum_offset, (high-low)/(late-early-maximum_offset),
              (level-low)/first]
    speed = plan["maximum_bias_speed_per_tick"]
    check_replay(max(speeds) <= speed, True, "entire phase waveform is admissibly Lipschitz")
    slow_speed = 2 * pi * plan["slow_bias_amplitude"] / plan["slow_bias_period_ticks"]
    gap = contrast_gap(response_radius, plan["slow_bias_amplitude"], mix)
    conservative_charge = (1 - mix) * erf(speed*tolerance/(2*sqrt(2))) / 2
    actual_slow_charge = (1 - mix) * erf(slow_speed*tolerance/(2*sqrt(2))) / 2
    return round_report({"minimum_opposite_order_distance_ticks": minimum_offset,
                         "maximum_actual_duration_ticks": late + maximum_offset,
                         "worst_phase_speed": max(speeds), "worst_charged_drift": conservative_charge,
                         "slow_per_match_mean_lower": gap - conservative_charge - actual_slow_charge})


def scalar_timeline(points, timing, mix, profile, plan, uniforms):
    clock = 0.
    early_time, late_time = [plan[n] for n in ("early_second_base_native_ticks", "late_second_base_native_ticks")]
    first = plan["first_capture_native_ticks"]
    jitter, shift = plan["jitter_width_ticks"], plan["negative_first_extra_ticks"]
    path = []
    for private, actual, opposite, j, k, one, two in uniforms:
        order = 1 if private < .5 else -1
        base = early_time if actual < timing[order == 1] else late_time
        shadow_base = early_time if opposite < timing[order == -1] else late_time
        t = base + (shift if order == -1 else 0) + jitter*j
        q = shadow_base + (shift if order == 1 else 0) + jitter*k
        if profile == "phase":
            b1 = plan["phase_first_bias"]
            b2 = t - base - (jitter + shift) / 2
        else:
            w = 2*pi/plan["slow_bias_period_ticks"]
            scale = plan["slow_bias_amplitude"]
            b1, b2 = scale*sin(w*(clock+first)), scale*sin(w*(clock+t))
        rates = [
            mix/2+(1-mix)*sum(erfc(-(b+s*x)/sqrt(2)) for x in points)/(2*len(points))
            for b, s in ((b1, order), (b2, -order))
        ]
        score = order*(int(one < rates[0]) - int(two < rates[1]))
        clock += t
        distance = abs(t-q)
        keep = distance <= plan["match_tolerance_ticks"]
        penalty = (1-mix)*erf(plan["maximum_bias_speed_per_tick"]*distance/(2*sqrt(2)))/2 if keep else 0.
        path.append((clock, score, keep, penalty))
    return path


def simulate(points, timing, mix, profile, plan, clock_plan, uniforms):
    rounds, trials, _ = uniforms.shape
    clock = np.zeros(trials)
    rates = np.array(clock_plan["bet_sizes"])
    threshold = log(1 / clock_plan["false_budget"])
    capital = np.zeros((2, trials, len(rates)))
    deadlines = plan["deadlines_in_native_ticks"]
    crossed = np.full((2, trials), np.inf)
    early, late = [plan[n] for n in ("early_second_base_native_ticks", "late_second_base_native_ticks")]
    first = plan["first_capture_native_ticks"]
    shift, jitter = plan["negative_first_extra_ticks"], plan["jitter_width_ticks"]
    kept = exact = 0
    charge_sum = 0.
    retained_score = 0.
    short_path = scalar_timeline(points, timing, mix, profile, plan, uniforms[:31, 0])
    for index, sample in enumerate(uniforms):
        order = np.where(sample[:, 0] < .5, 1, -1)
        t1 = np.where(sample[:, 1] < np.where(order == 1, timing[1], timing[0]), early, late)
        t2 = np.where(sample[:, 2] < np.where(order == -1, timing[1], timing[0]), early, late)
        actual = t1 + shift*(order == -1) + jitter*sample[:, 3]
        opposite = t2 + shift*(order == 1) + jitter*sample[:, 4]
        distance = abs(actual - opposite)
        accept = distance <= plan["match_tolerance_ticks"]
        check_replay(bool(np.array_equal(accept, t1 == t2)), True, "distance gate and clock cluster agree")
        if profile == "phase":
            b1 = np.full(trials, plan["phase_first_bias"])
            b2 = actual - t1 - (shift+jitter)/2
        else:
            w = 2*pi/plan["slow_bias_period_ticks"]
            amplitude = plan["slow_bias_amplitude"]
            b1, b2 = amplitude*np.sin(w*(clock+first)), amplitude*np.sin(w*(clock+actual))
        p, q = probability(points, b1, 0, order, mix), probability(points, b2, 0, -order, mix)
        one, two = (sample[:, 5] < p).astype(int), (sample[:, 6] < q).astype(int)
        score = order*(one-two)
        charge = accept * ((1-mix)*(ndtr(plan["maximum_bias_speed_per_tick"]*distance/2)-.5))
        raw = accept * score
        scores = np.stack((raw - charge, raw))
        kept += int(np.count_nonzero(accept))
        exact += int(np.count_nonzero(distance == 0))
        charge_sum += float(charge.sum())
        retained_score += float(raw.sum())
        clock += actual
        capital += np.log1p(scores[..., None] * rates)
        log_mean = np.logaddexp.reduce(capital, axis=-1) - log(len(rates))
        np.copyto(crossed, clock[None, :], where=np.isposinf(crossed) & (log_mean >= threshold))
        if index < len(short_path):
            seen_time, seen_score, seen_match, seen_penalty = short_path[index]
            check_replay(abs(float(clock[0])-seen_time)<1e-10 and int(score[0])==seen_score
                         and bool(accept[0])==seen_match and abs(float(charge[0])-seen_penalty)<1e-12,
                         True, "scalar continuous capture timeline")
    return {"trials": trials, "simulated_rounds": rounds, "kept": kept, "exact_matches": exact,
            "mean_penalty_on_admission": charge_sum/kept if kept else 0.,
            "mean_raw_score_on_admission": retained_score/kept if kept else 0.,
            "first_crossing": {label: {str(n): int(np.count_nonzero(values <= n)) for n in deadlines}
                               for label, values in zip(METHODS, crossed, strict=True)}}


def run(plan, clock_plan, source, clock_frozen, amplitude, polarity, contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    mix = source["receipt_randomization"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    trials = plan["replicates_per_case"]
    rounds = max(plan["deadlines_in_native_ticks"]) // plan["early_second_base_native_ticks"]
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        clock_data, prior, parent = clock_frozen["plants"][name], polarity["plants"][name], amplitude["plants"][name]
        failure = next((x["failure"] for x in (clock_data, prior, parent) if "failure" in x), None)
        if failure is not None:
            result[name] = {"failure": failure}
            continue
        support = parent["normalized_support"]
        try:
            progress = clock_data["progress"] if training else physical_progress(name, plant, contract[name], physical, "validation")
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        timing = closure_laws(progress["clock"], clock_data["clock_sensor"], source,
                              {"timing_threshold_shift_relative_gap": clock_plan["clock_threshold_gap_fraction"]})
        points = normalized(progress["payload"], prior["sensor"])
        rng = np.random.default_rng(seed+index)
        cases = {
            waveform: {state: simulate(np.asarray(row), timings, mix, waveform, plan, clock_plan,
                                       rng.random((rounds, trials, 7)))
                       for state, row, timings in zip(("failed", "restored"), points, timing, strict=True)}
            for waveform in ("slow", "phase")
        }
        result[name] = {"progress": progress, "clock_probabilities": timing,
                        "radii": assumptions(plan, support["inner"], mix), "profiles": cases}
        if training:
            continue
        frozen_cases = frozen["plants"][name]["profiles"]
        errors = [abs(value - frozen_cases[w][s]["first_crossing"][m][n])/trials
                  for w, states in cases.items() for s, row in states.items()
                  for m, scores in row["first_crossing"].items() for n, value in scores.items()]
        cutoffs = plan["acceptance"]
        longest = str(max(plan["deadlines_in_native_ticks"]))
        checks = {
            "frozen_response_support": fits_support(points, support),
            "corrected_null": max(case["failed"]["first_crossing"]["corrected"][longest]/trials
                                  for case in cases.values()) <= cutoffs["maximum_corrected_false"],
            "uncorrected_failure": cases["phase"]["failed"]["first_crossing"]["uncorrected"][longest]/trials
                                   >= cutoffs["minimum_uncorrected_stress_false"],
            "corrected_slow_power": cases["slow"]["restored"]["first_crossing"]["corrected"][longest]/trials
                                    >= cutoffs["minimum_corrected_slow_power"],
            "no_exact_matches": all(row["exact_matches"] == 0 for case in cases.values() for row in case.values()),
            "adequate_admission": min(row["kept"]/(rounds*trials) for case in cases.values() for row in case.values())
                                  >= cutoffs["minimum_accepted_fraction"],
            "forecast": max(errors) <= cutoffs["maximum_forecast_error"],
        }
        result[name].update({"gates": checks, "accepted": all(checks.values()), "max_forecast_error": max(errors)})
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    clock_protocol, clock_calibration = CLOCK_PLAN.read_bytes(), CLOCK_CALIBRATION.read_bytes()
    check_replay(sha256(clock_protocol).hexdigest(), plan["source_protocol_sha256"], "discrete capture protocol")
    check_replay(sha256(clock_calibration).hexdigest(), plan["source_calibration_sha256"], "discrete capture calibration")
    prior, clock_frozen = read_json(clock_protocol), read_json(clock_calibration)
    amp_raw, polarity_raw = AMPLITUDE_CALIBRATION.read_bytes(), POLARITY_CALIBRATION.read_bytes()
    check_replay(sha256(amp_raw).hexdigest(), prior["amplitude_calibration_sha256"], "amplitude freeze")
    check_replay(sha256(polarity_raw).hexdigest(), read_json(AMPLITUDE_PLAN.read_bytes())["source_calibration_sha256"],
                 "polarity freeze")
    amplitude, polarity = read_json(amp_raw), read_json(polarity_raw)
    source = read_json(SOURCE_PLAN.read_bytes())
    contract_raw = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), source["plant_contract_sha256"], "plant contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(plan, prior, source, clock_frozen, amplitude, polarity, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("radii", row) for name, row in rebuilt["plants"].items()})
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "continuous-time freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "continuous calibration replay")
    report = {"calibration_sha256": sha256(frozen_raw).hexdigest(),
              "plants": run(plan, prior, source, clock_frozen, amplitude, polarity, contract, plants, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "continuous holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
