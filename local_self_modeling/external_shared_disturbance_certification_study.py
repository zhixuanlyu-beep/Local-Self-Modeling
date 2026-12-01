"""Replay physical-clock certification after matching KL under shared sensor bias."""

import argparse
from collections import defaultdict
from hashlib import sha256
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_equal_rate_certification_study import bit_probabilities, fit_sensor
from .external_feedback_study import load_plants, round_report
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-shared-disturbance-certification"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def joint_laws(progress, sensors, plan):
    by_sign = {}
    for field, sensor in sensors.items():
        shift = sensor["sigma"] * plan["relative_hidden_bias"] / plan["relative_sensor_sigma"]
        mix = plan["timing_randomization"] if field == "clock" else plan["receipt_randomization"]
        by_sign[field] = [bit_probabilities(progress[field], {**sensor, "centroid": sensor["centroid"] + sign * shift},
                                          {**plan, "receipt_randomization": mix})["mean"] for sign in (-1, 1)]
    clock = np.array(by_sign["clock"])
    clock_weights = np.stack((1 - clock, clock), axis=-1) / 2
    bit = np.array(by_sign["payload"])
    k = plan["native_runs_per_block"]
    joint = {}
    for length in (1, k):
        emission = binom.pmf(np.arange(length + 1), length, bit[:, :, None])
        joint[str(length)] = np.einsum("swt,swr->wtr", clock_weights, emission)
    conditional_bias_weights = clock_weights / clock_weights.sum(axis=0)
    conditional_means = np.sum(conditional_bias_weights * bit[:, :, None], axis=0)
    covariance = np.sum(conditional_bias_weights * (bit[:, :, None] - conditional_means)**2, axis=0)
    return round_report({"by_sign": by_sign, "covariance_given_clock": covariance.tolist(),
                         "joint": {name: row.tolist() for name, row in joint.items()}})


def conditional_information(laws, k):
    small, large = (np.array(laws["joint"][str(length)]) for length in (1, k))
    clock = small.sum(axis=-1)
    check_replay(bool(np.allclose(large.sum(axis=-1), clock, rtol=0, atol=2e-12)), True, "shared clock marginal")
    results = []
    for bank in (small, large):
        conditionals = bank / bank.sum(axis=-1, keepdims=True)
        scores = np.log(conditionals[1] / conditionals[0])
        results.append((conditionals, scores, (conditionals[1] * scores).sum(axis=-1)))
    return clock, results


def kernels(laws, k, release):
    clock, ((small, small_scores, _), (large, large_scores, _)) = conditional_information(laws, k)
    prefix = np.log(clock[1] / clock[0])
    scores = [prefix[:, None] + small_scores, prefix[:, None] + np.column_stack((np.zeros(2), large_scores))]
    restored_and_failed = np.concatenate((np.broadcast_to(1 - np.asarray(release), (2, 2))[:, :, None],
                                           np.asarray(release)[None, :, None] * large), axis=-1)
    masses = [clock[:, :, None] * small, clock[:, :, None] * restored_and_failed]
    return clock, prefix, scores, masses


def characteristics(durations, clock, scores, masses):
    physical_time = float(clock[1] @ durations)
    rates, dispersions = [], []
    for score, weights in zip(scores, masses, strict=True):
        rate = float((score * weights[1]).sum()) / physical_time
        rates.append(rate)
        dispersions.append(float(((score - rate * np.asarray(durations)[:, None])**2 * weights[1]).sum()) / physical_time)
    return {"mean_duration": physical_time, "rates": rates, "variances": dispersions,
            "relative_rate_gap": rates[1] / rates[0] - 1, "sd_ratio": sqrt(dispersions[1] / dispersions[0])}


def action_steps(scores, masses, durations, world):
    return [[(duration, int(step), float(p))
             for duration, row, weights in zip(durations, arm, by_world[world], strict=True)
             for step, p in zip(row, weights, strict=True) if p > 0]
            for arm, by_world in zip(scores, masses, strict=True)]


def terminal_distribution(horizon, durations, clock, prefix, steps, policy, cutoff=0, rate=0):
    long, short = durations
    jumps = [step for bank in steps for _, step, _ in bank] + list(prefix)
    negative, positive = min(0, *jumps), max(0, *jumps)
    capacity = horizon // short + 1
    zero = -negative * capacity
    width = zero + positive * capacity + 1
    alternating = policy == "alternate"
    shape = (2 if alternating else 1, width)
    first = np.zeros(shape)
    first[0, zero] = 1.
    active = {0: first}
    terminal = np.zeros(width)
    fixed = []
    if not isinstance(policy, str):
        branches = defaultdict(float)
        for bank, choice_probability in zip(steps, (1 - policy, policy), strict=True):
            for duration, jump, probability in bank:
                branches[duration, jump] += choice_probability * probability
        fixed = [(duration, jump, mass) for (duration, jump), mass in branches.items() if mass > 0]
    for tick in range(horizon + 1):
        current = active.pop(tick, None)
        if current is None:
            continue
        elapsed_blocks = tick // short
        left, right = zero + negative * elapsed_blocks, zero + positive * elapsed_blocks + 1
        age = horizon - tick
        if age < short:
            terminal[left:right] += current[:, left:right].sum(axis=0)
            continue
        if age < long:
            jump = prefix[0]
            terminal[left + jump:right + jump] += clock[0] * current[:, left:right].sum(axis=0)
        if alternating:
            banks = [(left, right, phase, 1 - phase, steps[phase]) for phase in range(2)]
        elif policy == "feedback":
            split = min(right, max(left, zero + ceil(cutoff - age * rate)))
            banks = [(left, split, 0, 0, steps[1]), (split, right, 0, 0, steps[0])]
        else:
            banks = [(left, right, 0, 0, fixed)]
        for start, stop, phase, next_phase, bank in banks:
            if start >= stop:
                continue
            source = current[phase, start:stop]
            for duration, step, weight in bank:
                destination = tick + duration
                if destination > horizon:
                    continue
                if destination not in active:
                    active[destination] = np.zeros(shape)
                active[destination][next_phase, start + step:stop + step] += weight * source
    check_replay(abs(float(terminal.sum()) - 1) < 1e-10, True, "complete joint clock and payload mass")
    return zero, terminal


def scalar_tail(horizon, durations, clock, prefix, steps, cutoff, rate):
    long, short = durations
    mass = {(0, 0): 1.}
    tail = 0.
    while mass:
        following = defaultdict(float)
        for (tick, score), weight in mass.items():
            age = horizon - tick
            if age < short:
                tail += weight * (score >= cutoff)
                continue
            if age < long:
                tail += weight * clock[0] * (score + prefix[0] >= cutoff)
            choose = int(score < ceil(cutoff - age * rate))
            for duration, jump, chance in steps[choose]:
                if duration <= age:
                    following[tick + duration, score + jump] += weight * chance
        mass = following
    return float(tail)


def matched_risk_upper(terminal, origin, units, log_multipliers, risk, margin):
    evidence = (np.arange(len(terminal)) - origin) / units
    excess = []
    for multiplier in log_multipliers:
        mask = evidence > multiplier
        excess.append(float(terminal[mask] @ (-np.expm1(multiplier - evidence[mask]))))
    bounds = np.exp(log_multipliers) * risk + np.array(excess)
    index = int(np.argmin(bounds))
    return min(1.0, float(bounds[index]) + margin), float(log_multipliers[index])


def evaluate(plan, durations, laws, fixed, setting):
    k = plan["native_runs_per_block"]
    release = fixed["release"]
    horizon, cutoff = setting["deadline"], setting["cutoff"]
    rate = fixed["score_model"]["rates"][0]
    calibrated = [np.asarray(row) for row in fixed["scores"]]
    clock, prefix, scores, masses = kernels(laws, k, release)
    estimates = []
    for world in range(2):
        steps = action_steps(calibrated, masses, durations, world)
        origin, terminal = terminal_distribution(horizon, durations, clock[world], fixed["prefix"], steps,
                                                 "feedback", cutoff, rate)
        estimates.append(float(terminal[origin + cutoff:].sum()))
        short = 2 * durations[0] - 1
        limit = ceil(short * rate)
        zero, test = terminal_distribution(short, durations, clock[world], fixed["prefix"], steps,
                                           "feedback", limit, rate)
        expected = scalar_tail(short, durations, clock[world], fixed["prefix"], steps, limit, rate)
        check_replay(abs(float(test[zero + limit:].sum()) - expected) < 1e-12, True, "scalar short clock")
    risk, power = estimates
    proof_units = plan["proof_units_per_nat"]
    upper_scores = [np.ceil(row * proof_units).astype(int) for row in scores]
    upper_prefix = [ceil(value * proof_units) for value in prefix]
    upper_steps = action_steps(upper_scores, masses, durations, 1)
    multipliers = cutoff / plan["score_units_per_nat"] + np.array(plan["dual_log_multiplier_candidates"])
    upper = {}
    for policy in [*plan["passive_high_probabilities"], "alternate"]:
        origin, terminal = terminal_distribution(horizon, durations, clock[1], upper_prefix, upper_steps, policy)
        bound, multiplier = matched_risk_upper(terminal, origin, proof_units, multipliers, risk,
                                               plan["acceptance"]["numerical_bound_margin"])
        upper[str(policy)] = {"power_upper": bound, "log_multiplier": multiplier}
    strongest = max(row["power_upper"] for row in upper.values())
    return {"feedback_power": power, "log_false_risk": log(risk), "passive_bounds": upper,
            "matched_risk_gain_lower_bound": power - strongest}


def duration_values(plan, name):
    clock = plan["plants"][name]
    return [plan["native_runs_per_block"] * clock["cap"] + t for t in reversed(clock["sample_clocks"])]


def calibrate(plan, contract, plants, digest):
    result = {}
    k = plan["native_runs_per_block"]
    for name, plant in plants.items():
        durations = duration_values(plan, name)
        try:
            progress = physical_progress(name, plant, contract[name], plan, "calibration")
            sensors = {field: fit_sensor(samples, plan) for field, samples in progress.items()}
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        laws = joint_laws(progress, sensors, plan)
        _, information = conditional_information(laws, k)
        single_kl, whole_kl = (entry[2] for entry in information)
        release = round_report((single_kl / whole_kl).tolist())
        check_replay(all(0 < chance < 1 for chance in release), True, "qualified conditional release probability")
        clock, prefix, scores, masses = kernels(laws, k, release)
        units = plan["score_units_per_nat"]
        quantized = [np.rint(row * units).astype(int) for row in scores]
        model = round_report(characteristics(durations, clock, quantized, masses))
        frozen = {"progress": progress, "sensors": sensors, "laws": laws, "release": release,
                  "conditional_kl": [single_kl.tolist(), whole_kl.tolist()],
                  "prefix": [round(value * units) for value in prefix],
                  "scores": [row.tolist() for row in quantized], "score_model": model}
        forecasts = {}
        for n in plan["nominal_block_horizons"]:
            horizon = round(n * model["mean_duration"])
            cutoff = ceil(horizon * model["rates"][0] -
                          plan["cutoff_sd_below_mean"] * sqrt(horizon * model["variances"][0]))
            setting = {"deadline": horizon, "cutoff": cutoff}
            forecasts[str(n)] = {**setting, **evaluate(plan, durations, laws, frozen, setting)}
        frozen["forecasts"] = forecasts
        result[name] = frozen
    return round_report({"protocol_sha256": digest, "plants": result})


def validate(plan, contract, plants, frozen, digest):
    output = {}
    k, gates = plan["native_runs_per_block"], plan["acceptance"]
    primary = str(max(plan["nominal_block_horizons"]))
    for name, bank in frozen["plants"].items():
        if "failure" in bank:
            output[name] = {"calibration_failure": bank["failure"]}
            continue
        durations = duration_values(plan, name)
        try:
            progress = physical_progress(name, plants[name], contract[name], plan, "validation")
        except ValueError as error:
            output[name] = {"failure": str(error)}
            continue
        laws = joint_laws(progress, bank["sensors"], plan)
        models = {}
        for label, release in (("naive", [1 / k, 1 / k]), ("repaired", bank["release"])):
            clock, _, scores, mass = kernels(laws, k, release)
            models[label] = characteristics(durations, clock, scores, mass)
        horizon = {n: evaluate(plan, durations, laws, bank, setting) for n, setting in bank["forecasts"].items()}
        forecast, observed = bank["forecasts"][primary], horizon[primary]
        power_error = abs(forecast["feedback_power"] - observed["feedback_power"])
        gain_error = abs(forecast["matched_risk_gain_lower_bound"] - observed["matched_risk_gain_lower_bound"])
        repaired = models["repaired"]
        qualifies = {
            "hidden_dependence_given_clock": min(min(world) for world in laws["covariance_given_clock"]) >= gates["minimum_conditional_payload_bit_covariance"],
            "naive_rate_gap": abs(models["naive"]["relative_rate_gap"]) >= gates["minimum_absolute_naive_relative_rate_gap"],
            "repaired_rate_gap_small": abs(repaired["relative_rate_gap"]) <= gates["maximum_absolute_repaired_relative_rate_gap"],
            "variance_separation": repaired["sd_ratio"] >= gates["minimum_repaired_sd_ratio"],
            "matched_risk_gain": observed["matched_risk_gain_lower_bound"] >= gates["minimum_matched_risk_power_gain"],
            "power_forecast": power_error <= gates["maximum_feedback_power_prediction_error"],
            "gain_forecast": gain_error <= gates["maximum_matched_risk_gain_prediction_error"],
        }
        output[name] = {"laws": laws, "progress": progress, "models": models, "horizons": horizon,
                        "power_error": power_error, "gain_error": gain_error, "gates": qualifies,
                        "accepted": all(qualifies.values())}
    return round_report({"calibration_sha256": digest, "plants": output, "perfect_copy_payload_rate_ratio": 1 / k})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    contract_raw = PLAN.with_name(plan["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), plan["plant_contract_sha256"], "plant contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    digest = sha256(raw).hexdigest()
    if args.stage in ("calibrate", "verify"):
        rebuilt = calibrate(plan, contract, plants, digest)
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("forecasts", row) for name, row in rebuilt["plants"].items()})
            return
    raw = CALIBRATION.read_bytes()
    frozen = read_json(raw)
    check_replay(frozen["protocol_sha256"], digest, "frozen joint law protocol")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "joint law calibration replay")
    report = validate(plan, contract, plants, frozen, sha256(raw).hexdigest())
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "shared-disturbance holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
