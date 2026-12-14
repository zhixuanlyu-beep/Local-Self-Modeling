"""Test adaptive certification against all preassigned schedules with distinct action clocks."""

import argparse
from hashlib import sha256
from itertools import product
from math import ceil, exp, log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_equal_rate_certification_study import fit_sensor
from .external_feedback_study import load_plants, round_report
from .external_random_clock_equal_rate_study import physical_progress
from .external_replay import check_profile_replay
from .external_shared_disturbance_certification_study import (
    PLAN as SOURCE_PLAN,
    action_steps, conditional_information, duration_values, joint_laws, kernels,
)
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-action-clock-certification"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def joint_actions(progress, sensors, source):
    return [joint_laws(progress, bank, source) for bank in sensors]


def state_kernels(laws, k, release):
    low_clock, low_pending, low_scores, low_mass = kernels(laws[0], k, [1 / k] * 2)
    high_clock, high_pending, high_scores, high_mass = kernels(laws[1], k, release)
    return [low_clock, high_clock], [low_pending, high_pending], [low_scores[0], high_scores[1]], [low_mass[0], high_mass[1]]


def characteristics(duration, clocks, scores, masses):
    times, rates, variances = [], [], []
    ticks = np.asarray(duration)[:, None]
    for clock, score, weights in zip(clocks, scores, masses, strict=True):
        mean_time = float(clock[1] @ duration)
        rate = float((score * weights[1]).sum()) / mean_time
        times.append(mean_time)
        rates.append(rate)
        variances.append(float(((score - rate * ticks)**2 * weights[1]).sum()) / mean_time)
    return {"duration_tv_by_state": np.abs(clocks[1][:, 1] - clocks[0][:, 1]).tolist(),
            "mean_durations": times, "rates": rates, "variances": variances,
            "relative_rate_gap": rates[1] / rates[0] - 1, "sd_ratio": sqrt(variances[1] / variances[0])}


def calibrate_release(laws, duration, k):
    low, high = [conditional_information(bank, k) for bank in laws]
    low_clock, low_kl = low[0], low[1][0][2]
    high_clock = high[0]
    high_single_kl, high_bundle_kl = [row[2] for row in high[1]]
    timing_low = float(low_clock[1] @ np.log(low_clock[1] / low_clock[0]))
    timing_high = float(high_clock[1] @ np.log(high_clock[1] / high_clock[0]))
    rate = (timing_low + low_clock[1] @ low_kl) / (low_clock[1] @ duration)
    scale = (rate * (high_clock[1] @ duration) - timing_high) / (high_clock[1] @ high_single_kl)
    release = (scale * high_single_kl / high_bundle_kl).tolist()
    if any(not 0 < p < 1 for p in release):
        raise ValueError("Calibration requires an infeasible burst release probability")
    return round_report(release)


def pending_law(age, duration, clocks, scores, action):
    long, short = duration
    if age < short:
        return 1., 0
    if age < long:
        return float(clocks[action][0]), scores[action][0]
    return 0., 0


def adaptive_tail(horizon, duration, clocks, pending_scores, steps, cutoff, rate):
    short = min(duration)
    jumps = [score for bank in steps for _, score, _ in bank]
    low, high = min(0, *jumps), max(0, *jumps)
    limit = horizon // short
    origin = -limit * low
    width = origin + limit * high + 1
    active = {0: np.zeros(width)}
    active[0][origin] = 1.
    total = power = 0.
    for at in range(horizon + 1):
        mass = active.pop(at, None)
        if mass is None:
            continue
        age, max_blocks = horizon - at, at // short
        left, right = origin + low * max_blocks, origin + high * max_blocks + 1
        split = min(right, max(left, origin + ceil(cutoff - age * rate)))
        for action, start, stop in ((1, left, split), (0, split, right)):
            if start >= stop:
                continue
            pending, score = pending_law(age, duration, clocks, pending_scores, action)
            if pending:
                total += pending * float(mass[start:stop].sum())
                power += pending * float(mass[max(start, origin + cutoff - score):stop].sum())
            source = mass[start:stop]
            for time, increment, probability in steps[action]:
                then = at + time
                if then <= horizon:
                    if then not in active:
                        active[then] = np.zeros(width)
                    active[then][start + increment:stop + increment] += probability * source
    check_replay(abs(total - 1) < 1e-10, True, "complete action-clock adaptive mass")
    return power


def prefix_step(previous, n, duration, origin, span, steps):
    short = min(duration)
    score_width = previous.shape[2]
    current = np.zeros((n + 1, n + 1, n * span + 1))
    for time, score, probability in steps[0]:
        row = int(time != short)
        idx = score - origin
        current[:-1, row:row + n, idx:idx + score_width] += probability * previous
    for time, score, probability in steps[1]:
        row = int(time != short)
        idx = score - origin
        current[-1, row:row + n, idx:idx + score_width] += probability * previous[-1]
    return current


def prefix_rewards(horizon, duration, clocks, pending_scores, steps, log_multipliers, units):
    long, short = duration
    jumps = [jump for arm in steps for _, jump, _ in arm]
    origin, top = min(0, *jumps), max(0, *jumps)
    span = top - origin
    table = np.ones((1, 1, 1))
    partial = [{} for _ in log_multipliers]
    for n in range(horizon // short + 1):
        if n:
            table = prefix_step(table, n, duration, origin, span, steps)
        evidence = (n * origin + np.arange(table.shape[2])) / units
        for slow in range(n + 1):
            age = horizon - n * short - slow * (long - short)
            if not 0 <= age < long:
                continue
            for action in range(2):
                pending, score = pending_law(age, duration, clocks, pending_scores, action)
                adjusted = evidence + score / units
                positive_part = -np.expm1(np.minimum(0, np.asarray(log_multipliers)[:, None] - adjusted))
                expectations = table[:, slow, :] @ positive_part.T
                for slot, row in enumerate(partial):
                    if n not in row:
                        row[n] = np.zeros((2, n + 1))
                    row[n][action] += pending * expectations[:, slot]
    return partial


def maximize_paths(rewards, maximum):
    prior = np.zeros(1)
    for n in range(maximum + 1):
        left, right = rewards.get(n, (0., 0.))
        prior = np.maximum(np.r_[prior + left, -np.inf], np.r_[-np.inf, prior + right])
    return float(prior.max())


def short_check(duration, clocks, scores, steps, units, world_clock, frozen_scores, frozen_steps, rate):
    horizon = 3 * max(duration) - 1
    maximum = horizon // min(duration)
    log_multiplier = 0.7

    def direct(clock, pending_scores, branches, choose, reward):
        def follow(t, s, n):
            action = choose(t, s, n)
            age = horizon - t
            p, increment = pending_law(age, duration, clock, pending_scores, action)
            total = p * reward(s + increment)
            for time, step, weight in branches[action]:
                if time <= age:
                    total += weight * follow(t + time, s + step, n + 1)
            return total
        return follow(0, 0, 0)

    def excess(score):
        return max(0., 1 - exp(log_multiplier - score / units))

    brute = max(direct(clocks, scores, steps, lambda t, s, n: path[n], excess)
                for path in product((0, 1), repeat=maximum + 1))
    reward = prefix_rewards(horizon, duration, clocks, scores, steps, [log_multiplier], units)[0]
    check_replay(abs(maximize_paths(reward, maximum) - brute) < 1e-12, True, "all short action-clock sequences")
    cutoff = ceil(rate * horizon)
    scalar = direct(world_clock, frozen_scores, frozen_steps,
                    lambda t, s, n: int(s < cutoff - (horizon - t) * rate), lambda s: int(s >= cutoff))
    dense = adaptive_tail(horizon, duration, world_clock, frozen_scores, frozen_steps, cutoff, rate)
    check_replay(abs(scalar - dense) < 1e-12, True, "short action-clock adaptive recursion")


def evaluate(plan, source, duration, law, fixed, setting):
    clock, exact_pending, exact_scores, masses = state_kernels(law, source["native_runs_per_block"], fixed["release"])
    horizon, cutoff = setting["deadline"], setting["cutoff"]
    rate = fixed["score_model"]["rates"][0]
    power = []
    for world in range(2):
        world_clock = [row[world] for row in clock]
        steps = action_steps(fixed["scores"], masses, duration, world)
        power.append(adaptive_tail(horizon, duration, world_clock, fixed["prefix"], steps, cutoff, rate))
    risk, restored = power
    units = plan["proof_units_per_nat"]
    proof_pending = np.ceil(np.asarray(exact_pending) * units).astype(int)
    proof_scores = [np.ceil(row * units).astype(int) for row in exact_scores]
    proof_steps = action_steps(proof_scores, masses, duration, 1)
    multipliers = [cutoff / source["score_units_per_nat"] + shift for shift in plan["dual_multiplier_shifts"]]
    world_clock = [row[1] for row in clock]
    short_check(duration, world_clock, proof_pending, proof_steps, units, world_clock,
                fixed["prefix"], steps, rate)
    rewards = prefix_rewards(horizon, duration, world_clock, proof_pending, proof_steps, multipliers, units)
    grid = []
    for multiplier, reward in zip(multipliers, rewards, strict=True):
        support = maximize_paths(reward, horizon // min(duration))
        upper = exp(multiplier) * risk + support + plan["numerical_margin"]
        grid.append({"lambda_log": multiplier, "bound": min(1., upper),
                     "prefix_rewards": {str(n): row.tolist() for n, row in reward.items()}})
    upper = min(row["bound"] for row in grid)
    return {"feedback_power": restored, "feedback_log_false_risk": log(risk), "preassigned_upper": upper,
            "preassigned_gain_lower": restored - upper, "dual_grid": grid}


def run(plan, source, contract, plants, *, frozen=None):
    results = {}
    calibration = frozen is None
    protocol = {**source, "calibration_offsets": plan["calibration_offsets"], "validation_offsets": plan["validation_offsets"]}
    k = source["native_runs_per_block"]
    primary = str(max(plan["nominal_block_horizons"]))
    for name, plant in plants.items():
        duration = duration_values(source, name)
        bank = {} if calibration else frozen["plants"][name]
        if "failure" in bank:
            results[name] = {"failure": bank["failure"]}
            continue
        try:
            progress = physical_progress(name, plant, contract[name], protocol, "calibration" if calibration else "validation")
            if calibration:
                sensors = {field: fit_sensor(series, source) for field, series in progress.items()}
                sensor_clock = sensors["clock"]
                gap = sensor_clock["sigma"] / source["relative_sensor_sigma"]
                raised = round_report({**sensor_clock, "centroid": sensor_clock["centroid"] + gap * plan["high_action_clock_threshold_gap_fraction"]})
                bank["sensors"] = [sensors, {**sensors, "clock": raised}]
            laws = joint_actions(progress, bank["sensors"], source)
            if calibration:
                bank["release"] = calibrate_release(laws, duration, k)
        except ValueError as error:
            results[name] = {"failure": str(error)}
            continue
        clocks, prefix, scores, masses = state_kernels(laws, k, bank["release"])
        model = characteristics(duration, clocks, scores, masses)
        if calibration:
            units = source["score_units_per_nat"]
            quantized = [np.rint(row * units).astype(int) for row in scores]
            bank["prefix"] = np.rint(np.asarray(prefix) * units).astype(int).tolist()
            bank["scores"] = [row.tolist() for row in quantized]
            bank["score_model"] = round_report(characteristics(duration, clocks, quantized, masses))
            bank["settings"] = {}
            for n in plan["nominal_block_horizons"]:
                model_for_cutoff = bank["score_model"]
                horizon = round(n * model_for_cutoff["mean_durations"][0])
                cutoff = ceil(horizon * model_for_cutoff["rates"][0]
                              - source["cutoff_sd_below_mean"] * sqrt(horizon * model_for_cutoff["variances"][0]))
                bank["settings"][str(n)] = {"deadline": horizon, "cutoff": cutoff}
        horizons = {key: evaluate(plan, source, duration, laws, bank, setting) for key, setting in bank["settings"].items()}
        results[name] = {"laws": laws, "model": model, "horizons": horizons}
        if calibration:
            results[name].update(bank)
            continue
        locked, current = bank["horizons"][primary], horizons[primary]
        gates = plan["acceptance"]
        checked = {
            "action_clock_separation": min(model["duration_tv_by_state"]) >= gates["minimum_duration_tv_each_state"],
            "rate_match": abs(model["relative_rate_gap"]) <= gates["maximum_heldout_relative_rate_gap"],
            "variance_separation": model["sd_ratio"] >= gates["minimum_heldout_sd_ratio"],
            "predicted_gain": locked["preassigned_gain_lower"] >= gates["minimum_predicted_gain"],
            "heldout_gain": current["preassigned_gain_lower"] >= gates["minimum_heldout_gain"],
            "gain_accuracy": abs(locked["preassigned_gain_lower"] - current["preassigned_gain_lower"]) <= gates["maximum_gain_prediction_error"],
            "power_accuracy": abs(locked["feedback_power"] - current["feedback_power"]) <= gates["maximum_power_prediction_error"],
        }
        results[name].update({"gates": checked, "accepted": all(checked.values())})
    return round_report(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    source_raw = SOURCE_PLAN.read_bytes()
    check_replay(sha256(source_raw).hexdigest(), plan["source_protocol_sha256"], "source protocol")
    source = read_json(source_raw)
    contract_raw = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), source["plant_contract_sha256"], "plant contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        calibration = {"protocol_sha256": digest, "plants": run(plan, source, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, calibration)
            print({name: {n: row["preassigned_gain_lower"] for n, row in result.get("horizons", {}).items()}
                   for name, result in calibration["plants"].items()})
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "action-clock freeze")
    if args.stage == "verify":
        # GEMM accumulation changes one prefix reward by a single 13-decimal unit.
        check_profile_replay(
            calibration, frozen_raw, "action-clock calibration",
            "e66da26f39d93b685425d76c513b34aa631b9f94da6fa0fb1c05c0d5fb31ac0a",
            "ff0121e70ebeaa650ebffd9cb6f4f8876590ea4902c9d0036aa73bba4fa5e515",
            {"plants.four_tank.horizons.48.dual_grid[].prefix_rewards.48[][]": 1.01e-13},
        )
    result = {"calibration_sha256": sha256(frozen_raw).hexdigest(), "plants": run(plan, source, contract, plants, frozen=frozen)}
    if args.stage == "verify":
        # Five rounded rewards differ, but all bounds, gates and counts are exact.
        check_profile_replay(
            result, REPORT.read_bytes(), "action-clock holdout",
            "47a0807b689a8002d32fab713b280160995e5127a1cc870a36d8c1aeb94624d3",
            "a42a275294d4b20cd20e0d7d8264bcf3be5654259cc15237d03a17838a537adc",
            {
                "plants.cartpole.horizons.24.dual_grid[].prefix_rewards.23[][]": 1.01e-13,
                "plants.cartpole.horizons.48.dual_grid[].prefix_rewards.48[][]": 1.01e-13,
                "plants.four_tank.horizons.48.dual_grid[].prefix_rewards.47[][]": 1.01e-13,
                "plants.four_tank.horizons.48.dual_grid[].prefix_rewards.48[][]": 1.01e-13,
            },
        )
    else:
        write_frozen(REPORT, result)
    print({name: row.get("gates", row.get("failure")) for name, row in result["plants"].items()})


if __name__ == "__main__":
    main()
