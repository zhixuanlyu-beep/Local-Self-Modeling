"""Test equal-rate feedback with a physical deadline and an informative random clock."""

import argparse
from collections import defaultdict
from hashlib import sha256
from math import ceil, comb, exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_equal_rate_certification_study import bit_probabilities, fit_sensor, preassigned_weights
from .external_event_time_study import cart_progress, tank_progress
from .external_feedback_study import load_plants, round_report
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-random-clock-equal-rate"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def physical_progress(name, plant, settings, plan, split):
    clock = plan["plants"][name]
    read = cart_progress if name == "cartpole" else tank_progress
    integrator = () if name == "cartpole" else (split,)
    progress = [
        [read(plant, settings, clock, clock["mode"], offset, nominal, *integrator)
         for offset in plan[f"{split}_offsets"]]
        for nominal in (False, True)
    ]
    return {
        field: [[round(row[index], 13) for row in world] for world in progress]
        for index, field in enumerate(("clock", "payload"))
    }


def likelihood_scores(probabilities):
    p0, p1 = probabilities
    if not 0 < p0 < p1 < 1:
        raise ValueError("The physical readout has no positive restored progress advantage")
    return [log((1 - p1) / (1 - p0)), log(p1 / p0)]


def score_moments(laws, scores, durations, k):
    clock_p, payload_p = (laws[field]["mean"][1] for field in ("clock", "payload"))
    long, short = durations
    clock_miss, clock_hit = scores["clock"]
    payload_miss, payload_hit = scores["payload"]
    mean_time = (1 - clock_p) * long + clock_p * short
    payload_mean = (1 - payload_p) * payload_miss + payload_p * payload_hit
    mean = ((1 - clock_p) * clock_miss + clock_p * clock_hit + payload_mean) / mean_time
    clock_var = clock_p * (1 - clock_p)
    clock_delta = clock_hit - clock_miss
    payload_variance = payload_p * (1 - payload_p) * (payload_hit - payload_miss)**2
    burst_extra = (k - 1) * payload_mean**2
    low_centered = clock_var * (clock_delta - mean * (short - long))**2 + payload_variance
    if low_centered <= 0:
        raise ValueError("The registered score has zero variance")
    return {
        "mean_duration": mean_time,
        "equal_mean_per_tick": mean,
        "variance_per_tick": [low_centered / mean_time, (low_centered + burst_extra) / mean_time],
        "sd_ratio": sqrt(1 + burst_extra / low_centered),
        "likelihood_duration_correlation": [
            -sqrt(clock_var) * clock_delta / sqrt(clock_var * clock_delta**2 + payload_variance + extra)
            for extra in (0, burst_extra)
        ],
    }


def arms(k, p, scores):
    bad, good = scores["payload"]
    low = [(bad, 1 - p), (good, p)]
    high = [(0, 1 - 1 / k)] + [
        ((k - hits) * bad + hits * good, float(binom.pmf(hits, k, p)) / k)
        for hits in range(k + 1)
    ]
    return low, high


def adaptive_tail(horizon, durations, laws, k, scores, cutoff, rate):
    long, short = durations
    timing = list(zip(durations, scores["clock"], (1 - laws["clock"], laws["clock"]), strict=True))
    low, high = arms(k, laws["payload"], scores)
    increments = [timing_score + receipt for _, timing_score, _ in timing for receipt, _ in low + high]
    min_score = min(0, min(increments))
    max_score = max(0, max(increments))
    max_blocks = horizon // short
    zero = -min_score * max_blocks
    width = zero + max_score * max_blocks + 1
    first = np.zeros(width)
    first[zero] = 1.0
    layers = {0: first}
    total = power = informative_pending = 0.0
    for tick in range(horizon + 1):
        mass = layers.pop(tick, None)
        if mass is None:
            continue
        left = zero + min_score * (tick // short)
        right = zero + max_score * (tick // short) + 1
        age = horizon - tick
        if age < short:
            total += float(mass[left:right].sum())
            power += float(mass[max(left, zero + cutoff):right].sum())
            continue
        if age < long:
            _, timing_score, probability = timing[0]
            pending_mass = probability * float(mass[left:right].sum())
            total += pending_mass
            informative_pending += pending_mass
            power += probability * float(mass[max(left, zero + cutoff - timing_score):right].sum())
        middle = min(right, max(left, zero + ceil(cutoff - age * rate)))
        for duration, timing_score, timing_probability in timing:
            destination = tick + duration
            if destination > horizon:
                continue
            if destination not in layers:
                layers[destination] = np.zeros(width)
            following = layers[destination]
            for start, stop, receipt_law in ((left, middle, high), (middle, right, low)):
                if start >= stop:
                    continue
                source = mass[start:stop]
                for receipt, probability in receipt_law:
                    step = timing_score + receipt
                    following[start + step:stop + step] += (timing_probability * probability) * source
    check_replay(abs(total - 1) < 1e-10, True, "complete physical clock mass")
    return power, informative_pending


def scalar_tail(horizon, durations, laws, k, scores, cutoff, rate):
    long, short = durations
    layers = defaultdict(lambda: defaultdict(float))
    layers[0][0] = 1.0
    power = pending = 0.0
    for tick in range(horizon + 1):
        for score, weight in layers[tick].items():
            age = horizon - tick
            if age < short:
                power += weight * (score >= cutoff)
                continue
            if score < ceil(cutoff - age * rate):
                options = ((0, 1 - 1 / k), (k, 1 / k))
            else:
                options = ((1, 1.0),)
            for clock, duration in enumerate(durations):
                chance = laws["clock"] if clock else 1 - laws["clock"]
                next_score = score + scores["clock"][clock]
                if age < duration:
                    power += weight * chance * (next_score >= cutoff)
                    pending += weight * chance
                    continue
                p = laws["payload"]
                for count, release in options:
                    for hits in range(count + 1):
                        bit_score = (count - hits) * scores["payload"][0] + hits * scores["payload"][1]
                        emission = comb(count, hits) * p**hits * (1 - p)**(count - hits)
                        layers[tick + duration][next_score + bit_score] += weight * chance * release * emission
    return power, pending


def clock_groups(horizon, durations, timing_probabilities):
    long, short = durations
    groups = []
    for count in range(horizon // short + 1):
        for fast in range(count + 1):
            slow = count - fast
            age = horizon - (fast * short + slow * long)
            if not 0 <= age < long:
                continue
            pending = short <= age
            masses = [
                comb(count, fast) * p**fast * (1 - p)**(slow + int(pending))
                for p in timing_probabilities
            ]
            groups.append((count, fast, slow, pending, masses))
    for world in range(2):
        check_replay(abs(sum(group[-1][world] for group in groups) - 1) < 1e-11, True, "terminal clock law")
    return groups


def count_tails(cutoffs, bit_scores, p, total):
    first_hit = np.ceil((cutoffs - total * bit_scores[0]) / (bit_scores[1] - bit_scores[0]))
    return binom.sf(first_hit - 1, total, p)


def oracle_bounds(horizon, durations, probabilities, k, scores, true_scores, cutoff, log_center, risk, plan):
    radius = plan["dual_log_multiplier_radius"]
    step = plan["dual_log_multiplier_step"]
    shifts = np.arange(-radius, radius + step / 2, step)
    dual_cutoffs = log_center + shifts
    clock = clock_groups(horizon, durations, probabilities["clock"])
    k_weights = {n: preassigned_weights(n, k) for n in {entry[0] for entry in clock}}
    p0, p1 = probabilities["payload"]
    common = pending = 0.0
    excess = np.zeros(len(shifts))
    for n, fast, slow, partial, masses in clock:
        count = np.arange(n * k + 1)
        clock_score = fast * scores["clock"][1] + (slow + partial) * scores["clock"][0]
        true_clock = fast * true_scores["clock"][1] + (slow + partial) * true_scores["clock"][0]
        released = k_weights[n]
        common += masses[1] * float(np.max(released @ count_tails(cutoff - clock_score, scores["payload"], p1, count)))
        pending += masses[1] * partial
        multipliers = dual_cutoffs - true_clock
        hit = count_tails(multipliers, true_scores["payload"], p1, count[:, None])
        miss = count_tails(multipliers, true_scores["payload"], p0, count[:, None])
        positive_part = np.maximum(0, hit - np.exp(multipliers) * miss)
        excess += masses[1] * np.max(released @ positive_part, axis=0)
    bounds = np.exp(dual_cutoffs) * risk + excess
    best = int(np.argmin(bounds))
    return {
        "shared_cutoff_oracle_bound": common,
        "equal_risk_oracle_bound": min(1.0, float(bounds[best]) + plan["acceptance"]["numerical_bound_margin"]),
        "dual_log_multiplier_shift": float(shifts[best]),
        "informative_pending_probability": pending,
        "terminal_clock_groups": len(clock),
    }


def evaluate(setting, durations, laws, quantized, model, plan):
    probabilities = {field: law["mean"] for field, law in laws.items()}
    actual_scores = {field: likelihood_scores(p) for field, p in probabilities.items()}
    deadline, cutoff = setting["clock_deadline"], setting["score_cutoff"]
    rate, k = model["equal_mean_per_tick"], plan["native_runs_per_block"]
    adaptive = [
        adaptive_tail(deadline, durations, {field: p[world] for field, p in probabilities.items()},
                      k, quantized, cutoff, rate)
        for world in range(2)
    ]
    q, power = (row[0] for row in adaptive)
    row = oracle_bounds(deadline, durations, probabilities, k, quantized, actual_scores, cutoff,
                        cutoff / plan["score_units_per_nat"], q, plan)
    check_replay(abs(adaptive[1][1] - row["informative_pending_probability"]) < 1e-11,
                 True, "active pending status matches the independent clock law")
    return {**row, "feedback_power": power, "feedback_log_false_risk": log(q),
            "shared_cutoff_gain_lower_bound": power - row["shared_cutoff_oracle_bound"],
            "equal_risk_gain_lower_bound": power - row["equal_risk_oracle_bound"]}


def sensors_and_laws(progress, plan, sensors=None):
    if sensors is None:
        sensors = {field: fit_sensor(series, plan) for field, series in progress.items()}
    laws = {
        "clock": bit_probabilities(progress["clock"], sensors["clock"],
                                   {**plan, "receipt_randomization": plan["timing_randomization"]}),
        "payload": bit_probabilities(progress["payload"], sensors["payload"], plan),
    }
    return sensors, laws


def short_check(durations, laws, scores, rate, k):
    long, short = durations
    for horizon in (2 * short, 2 * long - 1, 3 * short):
        cutoff = ceil(rate * horizon)
        for world in range(2):
            one_law = {field: law["mean"][world] for field, law in laws.items()}
            dense = adaptive_tail(horizon, durations, one_law, k, scores, cutoff, rate)
            scalar = scalar_tail(horizon, durations, one_law, k, scores, cutoff, rate)
            check_replay(all(abs(a - b) < 1e-12 for a, b in zip(dense, scalar, strict=True)),
                         True, "short-clock scalar replay")


def calibrate(plan, contract, plants, digest):
    records = {}
    k = plan["native_runs_per_block"]
    for name, plant in plants.items():
        clock = plan["plants"][name]
        durations = [k * clock["cap"] + native for native in reversed(clock["sample_clocks"])]
        try:
            progress = physical_progress(name, plant, contract[name], plan, "calibration")
            sensors, laws = sensors_and_laws(progress, plan)
            quantized = {field: [round(plan["score_units_per_nat"] * x) for x in likelihood_scores(law["mean"])]
                         for field, law in laws.items()}
            model = round_report(score_moments(laws, quantized, durations, k))
        except ValueError as error:
            records[name] = {"failure": str(error)}
            continue
        short_check(durations, laws, quantized, model["equal_mean_per_tick"], k)
        forecasts = {}
        for nominal in plan["nominal_block_horizons"]:
            horizon = round(nominal * model["mean_duration"])
            cutoff = ceil(horizon * model["equal_mean_per_tick"] -
                          plan["cutoff_sd_below_mean"] * sqrt(horizon * model["variance_per_tick"][0]))
            setting = {"clock_deadline": horizon, "score_cutoff": cutoff}
            forecasts[str(nominal)] = {**setting, **evaluate(setting, durations, laws, quantized, model, plan)}
        records[name] = {"progress": progress, "sensors": sensors, "laws": laws, "scores": quantized,
                         "durations_long_then_short": durations, "quantized_model": model, "forecasts": forecasts}
    return round_report({"protocol_sha256": digest, "plants": records})


def validate(plan, contract, plants, frozen, calibration_digest):
    results = {}
    k = plan["native_runs_per_block"]
    gates = plan["acceptance"]
    primary = str(max(plan["nominal_block_horizons"]))
    for name, bank in frozen["plants"].items():
        if "failure" in bank:
            results[name] = {"calibration_failure": bank["failure"]}
            continue
        durations, scores, trained_model = (bank[field] for field in
                                             ("durations_long_then_short", "scores", "quantized_model"))
        try:
            progress = physical_progress(name, plants[name], contract[name], plan, "validation")
            _, laws = sensors_and_laws(progress, plan, bank["sensors"])
            actual_scores = {field: likelihood_scores(law["mean"]) for field, law in laws.items()}
            model = score_moments(laws, actual_scores, durations, k)
        except ValueError as error:
            results[name] = {"failure": str(error)}
            continue
        short_check(durations, laws, scores, trained_model["equal_mean_per_tick"], k)
        observed = {label: evaluate(setting, durations, laws, scores, trained_model, plan)
                    for label, setting in bank["forecasts"].items()}
        power_error = abs(observed[primary]["feedback_power"] - bank["forecasts"][primary]["feedback_power"])
        gain_error = abs(observed[primary]["equal_risk_gain_lower_bound"] -
                         bank["forecasts"][primary]["equal_risk_gain_lower_bound"])
        main = observed[primary]
        acceptance = {
            "both_duration_masses": min(min(p, 1 - p) for p in laws["clock"]["mean"]) >= gates["minimum_clock_bin_mass"],
            "likelihood_duration_dependence": min(map(abs, model["likelihood_duration_correlation"])) >= gates["minimum_absolute_likelihood_duration_correlation"],
            "informative_pending": main["informative_pending_probability"] >= gates["minimum_informative_pending_probability"],
            "variance_separation": model["sd_ratio"] >= gates["minimum_sd_ratio"],
            "calibration_forecast": bank["forecasts"][primary]["equal_risk_gain_lower_bound"] >= gates["minimum_predicted_equal_risk_gain"],
            "shared_cutoff_gain": main["shared_cutoff_gain_lower_bound"] >= gates["minimum_held_out_shared_cutoff_gain"],
            "matched_risk_gain": main["equal_risk_gain_lower_bound"] >= gates["minimum_held_out_equal_risk_gain"],
            "power_prediction": power_error <= gates["maximum_held_out_power_prediction_error"],
            "gain_prediction": gain_error <= gates["maximum_held_out_gain_prediction_error"],
        }
        results[name] = {
            "progress": progress, "laws": laws, "true_model": model, "horizons": observed,
            "prediction_errors": {"power": power_error, "equal_risk_gain": gain_error},
            "short_scalar_replay": True, "gates": acceptance, "accepted": all(acceptance.values()),
        }
    return round_report({"calibration_sha256": calibration_digest, "plants": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    contract_raw = PLAN.with_name(plan["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), plan["plant_contract_sha256"], "plant contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = calibrate(plan, contract, plants, digest)
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("forecasts", row) for name, row in rebuilt["plants"].items()})
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "frozen protocol")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "calibration")
    report = validate(plan, contract, plants, frozen, sha256(raw_frozen).hexdigest())
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
