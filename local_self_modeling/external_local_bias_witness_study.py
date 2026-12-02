"""Replay synchronized local-bias bounds on an asynchronous paired sensor."""

import argparse
from hashlib import sha256
from math import erf, erfc, log, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import CALIBRATION as AMPLITUDE_CALIBRATION, fits_support, normalized
from .external_continuous_capture_correction_study import CALIBRATION as CONTINUOUS_CALIBRATION, PLAN as CONTINUOUS_PLAN
from .external_feedback_study import load_plants, round_report
from .external_matched_capture_clocks_study import CALIBRATION as CLOCK_CALIBRATION, PLAN as CLOCK_PLAN
from .external_persistent_bias_certification_study import CALIBRATION as POLARITY_CALIBRATION, SOURCE_PLAN
from .external_private_order_action_clock_study import closure_laws, probability
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-local-bias-witness"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
METHODS = ("local_witness", "stale_witness", "speed_bound")


def charge_from_upper_bias_gap(gap, mix):
    return (1-mix)*(ndtr(gap/2)-.5)


def scalar_trace(points, timing, mix, profile, plan, previous, uniforms):
    jitter = previous["jitter_width_ticks"]
    shift = plan["negative_first_extra_ticks"]
    error = plan["bias_witness_error_bound"]
    early, late = previous["early_second_base_native_ticks"], previous["late_second_base_native_ticks"]
    clock = 0.
    steps = []
    for private, actual, shadow, first_jitter, second_jitter, first, second, z, v in uniforms:
        order = 1 if private < .5 else -1
        base = early if actual < timing[order == 1] else late
        shadow_base = early if shadow < timing[order == -1] else late
        t = base + shift*(order == -1) + jitter*first_jitter
        u = shadow_base + shift*(order == 1) + jitter*second_jitter
        if profile == "slow":
            k = 2*pi/previous["slow_bias_period_ticks"]
            a = previous["slow_bias_amplitude"]
            b0 = a*sin(k*(clock+previous["first_capture_native_ticks"]))
            bt, bu = a*sin(k*(clock+t)), a*sin(k*(clock+u))
        else:
            a = plan["jump_bias_amplitude"]
            cut = plan["jump_location_within_timing_band"]
            b0 = a
            bt, bu = (a if q >= cut else -a for q in (t-base, u-shadow_base))
        p, q = [mix/2+(1-mix)*sum(erfc(-(b+s*x)/sqrt(2)) for x in points)/(2*len(points))
                for b, s in ((b0, order), (bt, -order))]
        signed = order*(int(first < p)-int(second < q))
        random_difference = error * (2*z-2*v)
        observed_difference = abs(bt-bu+random_difference)
        upper_gap = observed_difference + 2*error
        clock += max(t, u)
        keep = abs(t-u) <= plan["match_tolerance_ticks"]
        proof_charge = ((1-mix)*erf(upper_gap/(2*sqrt(2)))/2) if keep else 0.
        steps.append((clock, signed, proof_charge))
    return steps


def simulate(points, timing, mix, profile, plan, previous, clock_protocol, uniforms):
    rounds, trials, _ = uniforms.shape
    jitter, shift = previous["jitter_width_ticks"], plan["negative_first_extra_ticks"]
    error = plan["bias_witness_error_bound"]
    early, late = previous["early_second_base_native_ticks"], previous["late_second_base_native_ticks"]
    first_clock = previous["first_capture_native_ticks"]
    deadline = plan["guarded_deadlines"]
    grid = np.array(clock_protocol["bet_sizes"])
    threshold = log(1/clock_protocol["false_budget"])
    capital = np.zeros((len(METHODS), trials, len(grid)))
    clock = np.zeros(trials)
    crossing = np.full((len(METHODS), trials), np.inf)
    retained = uncovered = 0
    sums = np.zeros(len(METHODS))
    slow_scale = 2*pi/previous["slow_bias_period_ticks"]
    audit = scalar_trace(points, timing, mix, profile, plan, previous, uniforms[:31, 0])
    for step, sample in enumerate(uniforms):
        order = np.where(sample[:, 0] < .5, 1, -1)
        base = np.where(sample[:, 1] < np.where(order == 1, timing[1], timing[0]), early, late)
        other_base = np.where(sample[:, 2] < np.where(order == -1, timing[1], timing[0]), early, late)
        t = base + shift*(order == -1) + jitter*sample[:, 3]
        u = other_base + shift*(order == 1) + jitter*sample[:, 4]
        keep = abs(t-u) <= plan["match_tolerance_ticks"]
        if profile == "slow":
            amplitude = previous["slow_bias_amplitude"]
            b0, bt, bu = [amplitude*np.sin(slow_scale*(clock+t0)) for t0 in (first_clock, t, u)]
        else:
            amplitude, cut = plan["jump_bias_amplitude"], plan["jump_location_within_timing_band"]
            b0 = np.full(trials, amplitude)
            bt = np.where(t-base >= cut, amplitude, -amplitude)
            bu = np.where(u-other_base >= cut, amplitude, -amplitude)
        left, right = probability(points, b0, 0, order, mix), probability(points, bt, 0, -order, mix)
        raw = order*((sample[:, 5] < left).astype(int) - (sample[:, 6] < right).astype(int))
        errors = error*(2*sample[:, 7:9]-1)
        guard_actual, guard_opposite = bt + errors[:, 0], bu + errors[:, 1]
        actual_gap = abs(bt-bu)
        local_bound = abs(guard_actual-guard_opposite) + 2*error
        stale_bound = abs(errors[:, 0]-errors[:, 1]) + 2*error
        nominal_bound = previous["maximum_bias_speed_per_tick"]*abs(t-u)
        bounds = np.stack((local_bound, stale_bound, nominal_bound))
        charges = charge_from_upper_bias_gap(bounds, mix) * keep
        uncovered += int(np.count_nonzero(keep & (local_bound < actual_gap)))
        retained += int(np.count_nonzero(keep))
        sums += charges.sum(axis=1)
        score = keep*raw - charges
        clock += np.maximum(t, u)
        capital += np.log1p(score[..., None]*grid)
        log_mean = np.logaddexp.reduce(capital, axis=-1) - log(len(grid))
        np.copyto(crossing, clock[None, :], where=np.isposinf(crossing) & (log_mean >= threshold))
        if step < len(audit):
            observed_t, observed_s, observed_charge = audit[step]
            check_replay(abs(float(clock[0])-observed_t) < 1e-10 and int(raw[0]) == observed_s
                         and abs(float(charges[0,0])-observed_charge) < 1e-12, True,
                         "scalar synchronized witness chronology")
    return {"trials": trials, "simulated_rounds": rounds, "retained": retained, "local_bound_misses": uncovered,
            "mean_charge_on_retained": {method: float(total)/retained if retained else 0.
                                        for method, total in zip(METHODS, sums, strict=True)},
            "crossing": {label: {str(n): int(np.count_nonzero(v <= n)) for n in deadline}
                         for label, v in zip(METHODS, crossing, strict=True)}}


def run(plan, previous, clock_protocol, clock_frozen, continuous_frozen, source, amplitude, polarity,
        contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    trials = plan["replicates_per_case"]
    rounds = max(plan["guarded_deadlines"]) // previous["early_second_base_native_ticks"]
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        old = continuous_frozen["plants"][name]
        if "failure" in old:
            result[name] = {"failure": old["failure"]}
            continue
        try:
            progress = old["progress"] if training else physical_progress(name, plant, contract[name], physical, "validation")
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        clock_sensor = clock_frozen["plants"][name]["clock_sensor"]
        mix = source["receipt_randomization"]
        timing = closure_laws(progress["clock"], clock_sensor, source,
                              {"timing_threshold_shift_relative_gap": clock_protocol["clock_threshold_gap_fraction"]})
        points = normalized(progress["payload"], polarity["plants"][name]["sensor"])
        rng = np.random.default_rng(seed + index)
        profiles = {
            waveform: {state: simulate(np.asarray(row), timings, mix, waveform, plan, previous, clock_protocol,
                                       rng.random((rounds, trials, 9)))
                       for state, row, timings in zip(("failed", "restored"), points, timing, strict=True)}
            for waveform in ("slow", "jump")
        }
        result[name] = {"progress": progress, "timing": timing, "profiles": profiles}
        if training:
            continue
        forecast = frozen["plants"][name]["profiles"]
        error = max(abs(v - forecast[w][s]["crossing"][m][n])/trials
                    for w, states in profiles.items() for s, row in states.items()
                    for m, scores in row["crossing"].items() for n, v in scores.items())
        limits = plan["acceptance"]
        broken = profiles["jump"]["failed"]["crossing"]
        rows = [row for profile in profiles.values() for row in profile.values()]
        gates = {
            "frozen_response_support": fits_support(points, amplitude["plants"][name]["normalized_support"]),
            "local_bound_coverage": all(row["local_bound_misses"] == 0 for row in rows),
            "local_false_risk": max(p["failed"]["crossing"]["local_witness"]["12288"] for p in profiles.values())/trials
                                <= limits["maximum_guarded_false_at_12288"],
            "local_slow_power": profiles["slow"]["restored"]["crossing"]["local_witness"]["6144"]/trials
                                >= limits["minimum_guarded_slow_power_at_6144"],
            "stale_negative_control": broken["stale_witness"]["6144"]/trials >= limits["minimum_stale_false_at_6144"],
            "wrong_speed_negative_control": broken["speed_bound"]["6144"]/trials >= limits["minimum_wrong_speed_false_at_6144"],
            "enough_admission": min(row["retained"]/(rounds*trials) for row in rows) >= limits["minimum_admission_fraction"],
            "forecast": error <= limits["maximum_forecast_error"],
        }
        result[name].update(gates=gates, accepted=all(gates.values()), max_forecast_error=error)
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    prev_raw, prev_fit = CONTINUOUS_PLAN.read_bytes(), CONTINUOUS_CALIBRATION.read_bytes()
    check_replay(sha256(prev_raw).hexdigest(), plan["source_protocol_sha256"], "continuous protocol")
    check_replay(sha256(prev_fit).hexdigest(), plan["source_calibration_sha256"], "continuous calibration")
    previous, continuous = read_json(prev_raw), read_json(prev_fit)
    raw_clock, raw_clock_fit = CLOCK_PLAN.read_bytes(), CLOCK_CALIBRATION.read_bytes()
    check_replay(sha256(raw_clock).hexdigest(), previous["source_protocol_sha256"], "clock protocol")
    check_replay(sha256(raw_clock_fit).hexdigest(), previous["source_calibration_sha256"], "clock freeze")
    clock_protocol, clock_frozen = read_json(raw_clock), read_json(raw_clock_fit)
    amp_raw = AMPLITUDE_CALIBRATION.read_bytes()
    check_replay(sha256(amp_raw).hexdigest(), clock_protocol["amplitude_calibration_sha256"], "amplitude support")
    amplitude, polarity = read_json(amp_raw), read_json(POLARITY_CALIBRATION.read_bytes())
    source = read_json(SOURCE_PLAN.read_bytes())
    contract_raw = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), source["plant_contract_sha256"], "native dynamics")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    configuration = (plan, previous, clock_protocol, clock_frozen, continuous, source, amplitude, polarity, contract, plants)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*configuration)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("profiles", row)["jump"]["failed"]["crossing"]
                   for name, row in rebuilt["plants"].items()})
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "local witness freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "witness calibration replay")
    result = {"calibration_sha256": sha256(raw_calibration).hexdigest(), "plants": run(*configuration, frozen=frozen)}
    if args.stage == "verify":
        check_replay(result, read_json(REPORT.read_bytes()), "witness holdout replay")
    else:
        write_frozen(REPORT, result)
    print({name: row.get("gates", row.get("failure")) for name, row in result["plants"].items()})


if __name__ == "__main__":
    main()
