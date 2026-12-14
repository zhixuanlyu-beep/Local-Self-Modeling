"""Calibrate and verify timing-only feedback in two external simulators."""

import argparse
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
from math import ceil, erfc, exp, floor, log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import bounded_levels, load_plants, round_report
from .external_revisable_certification_study import (
    POLICIES, ROOT, WORLDS, deadline, lower_power, tally,
)
from .hardware_bearing_study import write_frozen
from .validation import read_json

PLAN = ROOT / "experiments/external-event-time-certification.json"
CALIBRATION = ROOT / "results/external-event-time-calibration.json"
REPORT = ROOT / "results/external-event-time-certification.json"


def cart_initial(settings, mode, offset):
    sign = 1 - 2 * mode
    base = (0, -sign * settings["initial_velocity_magnitude"], 0, 0)
    return tuple(value + offset * scale for value, scale in zip(base, settings["offset_scales"], strict=True))


def cart_trajectory(plant, settings, clock, mode, initial, nominal, *, offset=None):
    env = plant()
    sign = 1 - 2 * mode
    env.state = tuple(initial)
    check_replay(env.tau, clock["clock_seconds"], "native CartPole step time")
    origin = env.state[1]
    if not nominal:
        env.force_mag *= settings["force_multiplier_weak"]
    readings = []
    for step in range(1, clock["cap"] + 1):
        _, _, terminated, _, _ = env.step(1 - mode)
        if terminated:
            start = f"initial {tuple(initial)}" if offset is None else f"offset {offset}"
            raise ValueError(f"CartPole terminated at tick {step}, mode {mode}, {start}, nominal {nominal}")
        if step in clock["sample_clocks"]:
            readings.append(float(sign * (env.state[1] - origin)))
    return readings, env.state


def cart_progress(plant, settings, clock, mode, offset, nominal):
    initial = cart_initial(settings, mode, offset)
    return cart_trajectory(plant, settings, clock, mode, initial, nominal, offset=offset)[0]


def tank_initial(settings, mode, offset):
    upper = settings["starting_upper_heights"][::1 - 2 * mode]
    return bounded_levels(np.array(settings["starting_lower_heights"] + upper)
                          + offset * np.array(settings["offset_scales"]))


def tank_trajectory(plant, settings, clock, mode, initial, nominal, split, *, calibration_method="DOP853"):
    from scipy.integrate import solve_ivp

    tank = plant(int_method="numpy")
    if not nominal:
        tank.k1 *= settings["pump_gain_multiplier_weak"]
        tank.k2 *= settings["pump_gain_multiplier_weak"]
    initial = bounded_levels(initial)
    command = settings["commands"][mode]
    channel = 3 - mode
    dt = 0.05
    seconds = clock["cap"] * clock["clock_seconds"]
    sample_indices = [round(t * clock["clock_seconds"] / dt) for t in clock["sample_clocks"]]
    final_index = round(seconds / dt)

    def flow(levels):
        return np.asarray(tank(bounded_levels(levels), command))

    if split == "calibration":
        grid = np.linspace(0, seconds, final_index + 1)
        run = solve_ivp(lambda _, h: flow(h), (0, seconds), initial, method=calibration_method,
                        t_eval=grid, rtol=1e-10, atol=1e-12)
        if not run.success:
            raise ValueError(f"four-tank DOP853 trajectory failed: {run.message}")
        bounded_levels(run.y)
        observed = run.y[channel, sample_indices]
        terminal = run.y[:, -1]
    else:
        levels = initial.copy()
        observed = []
        for step in range(1, final_index + 1):
            a = flow(levels)
            b = flow(levels + dt / 2 * a)
            c = flow(levels + dt / 2 * b)
            d = flow(levels + dt * c)
            levels = bounded_levels(levels + dt / 6 * (a + 2 * b + 2 * c + d))
            if step in sample_indices:
                observed.append(levels[channel])
        terminal = levels
    return [float(value - initial[channel]) for value in observed], terminal


def tank_progress(plant, settings, clock, mode, offset, nominal, split, *, calibration_method="DOP853"):
    return tank_trajectory(plant, settings, clock, mode, tank_initial(settings, mode, offset), nominal, split,
                           calibration_method=calibration_method)[0]


def trace_reads(name, plant, settings, plan, split):
    clock = plan["plants"][name]
    offsets = plan[f"{split}_offsets"]
    if name == "cartpole":
        read = cart_progress
        integrator = ()
    else:
        read = tank_progress
        integrator = (split,)
    return [
        [[read(plant, settings, clock, mode, offset, nominal, *integrator) for offset in offsets]
         for nominal in (False, True)]
        for mode in range(2)
    ]


def calibrate_sensors(reads, plan):
    anchor = plan["sensor_anchor_index"]
    sensors = []
    for weak, nominal in reads:
        weak_mean, nominal_mean = (float(np.mean(np.asarray(rows)[:, anchor])) for rows in (weak, nominal))
        gap = nominal_mean - weak_mean
        if gap <= 0:
            raise ValueError("nominal gain did not increase measured progress at the calibration anchor")
        sensors.append({
            "threshold": round((nominal_mean + weak_mean) / 2, 12),
            "sigma": round(gap * plan["relative_sensor_sigma"], 12),
        })
    return sensors


def first_event_distribution(readings, sensor):
    survival = 1.0
    bins = []
    for progress in readings:
        z = (sensor["threshold"] - progress) / (sqrt(2) * sensor["sigma"])
        p_end = erfc(z) / 2
        bins.append(survival * p_end)
        survival *= erfc(-z) / 2
    bins.append(survival)
    if abs(sum(bins) - 1) > 1e-12:
        raise ValueError("completion-bin probabilities do not sum to one")
    return bins


def event_distributions(reads, sensors):
    return [
        [[first_event_distribution(row, sensor) for row in state] for state in states]
        for states, sensor in zip(reads, sensors, strict=True)
    ]


def build_scores(probabilities, plan):
    models = []
    for failed, nominal in np.asarray(probabilities):
        envelope = np.minimum(1, failed.max(axis=0) + plan["null_margin"])
        numerator = np.maximum(nominal.mean(axis=0), plan["numerator_floor"])
        numerator /= numerator.sum()
        # Freeze the upper envelope on the safe side of the rounding grid.
        envelope = np.ceil(envelope * 10**12) / 10**12
        scores = [floor(plan["score_units"] * (log(live / null) - 1e-12))
                  for live, null in zip(numerator, envelope, strict=True)]
        models.append({"null_upper": envelope.tolist(), "restored_mixture": numerator.tolist(), "scores": scores})
    return models


def scalar_path(uniforms, boundaries, clocks, scores, warmup, threshold, policy, maximum):
    total, first, leader = 0, maximum + 1, -1
    score = [0, 0]
    for step, draw in enumerate(uniforms):
        if policy == "alternate" or step < warmup:
            mode = step % 2
        elif policy == "lock":
            mode = leader
        else:
            mode = int(score[1] > score[0])
        event = bisect_right(boundaries[mode], draw)
        total += clocks[event]
        if total > maximum:
            break
        score[mode] += scores[mode][event]
        if step == warmup - 1:
            leader = int(score[1] > score[0])
        if first > maximum and max(score) >= threshold:
            first = total
    return first, leader


def simulate(laws, clocks, scores, warmup, threshold, policy, maximum, seed, repetitions):
    boundaries = np.cumsum(laws, axis=1)[:, :-1]
    clocks, scores = np.asarray(clocks), np.asarray(scores)
    rng = np.random.default_rng(seed)
    rows = np.arange(repetitions)
    modes = np.zeros(repetitions, dtype=np.int8)
    score = np.zeros((repetitions, 2), dtype=np.int32)
    physical = np.zeros(repetitions, dtype=np.int32)
    first = np.full(repetitions, maximum + 1, dtype=np.int32)
    leader = np.full(repetitions, -1, dtype=np.int8)
    samples = []
    for step in range(maximum // min(clocks) + 1):
        draws = rng.random(repetitions)
        samples.append(draws[:8].tolist())
        if policy == "alternate" or step < warmup:
            modes[:] = step % 2
        elif policy == "lock":
            modes[:] = leader
        else:
            modes[:] = score[:, 1] > score[:, 0]
        events = np.count_nonzero(draws[:, None] >= boundaries[modes], axis=1)
        physical += clocks[events]
        active = physical <= maximum
        if not np.any(active):
            break
        score[rows, modes] += scores[modes, events] * active
        if step == warmup - 1:
            leader[:] = score[:, 1] > score[:, 0]
        fresh = active & (first > maximum) & (score.max(axis=1) >= threshold)
        first[fresh] = physical[fresh]
    for index, tape in enumerate(zip(*samples)):
        expected = scalar_path(tape, boundaries, clocks, scores, warmup, threshold, policy, maximum)
        check_replay((int(first[index]), int(leader[index])), expected, "scalar event-clock audit")
    return first, leader


def evaluate(name, probabilities, models, plan, split):
    clock = plan["plants"][name]
    clocks = clock["sample_clocks"] + [clock["cap"]]
    failed, nominal = np.asarray(probabilities).mean(axis=2).transpose(1, 0, 2)
    laws = [failed, [nominal[0], failed[1]], [failed[0], nominal[1]]]
    threshold = ceil(plan["score_units"] * log(2 / Fraction(*plan["round_false_budget"])))
    scores = [model["scores"] for model in models]
    repetitions = plan[f"{split}_repetitions"]
    seed = plan[f"{split}_seed"]
    maximum, z = plan["horizon"], plan["interval_z"]
    results = {}
    for index, (world, law) in enumerate(zip(WORLDS, laws, strict=True)):
        reference_leader = None
        results[world] = {}
        for policy in POLICIES:
            first, leader = simulate(law, clocks, scores, 2 * plan["warmup_per_mode"], threshold,
                                     policy, maximum, seed + index, repetitions)
            if reference_leader is None:
                reference_leader = leader
            else:
                check_replay(np.array_equal(leader, reference_leader), True, "common prefix missed its coupling")
            results[world][policy] = tally(first, leader, index, maximum, z)
    return {"threshold": threshold, "repetitions": repetitions, "worlds": results}


def fit(plan, contract, plants, digest):
    output = {}
    for name, plant in plants.items():
        try:
            reads = trace_reads(name, plant, contract[name], plan, "calibration")
            sensors = calibrate_sensors(reads, plan)
            probabilities = event_distributions(reads, sensors)
            models = build_scores(probabilities, plan)
            runs = evaluate(name, probabilities, models, plan, "calibration")
            target = plan["target_power"]
            output[name] = {
                "reads": reads, "sensors": sensors, "probabilities": probabilities, "models": models, "runs": runs,
                "forecast_deadline": deadline(runs, "revise", target, plan),
                "frozen_deadline": deadline(runs, "revise", target + plan["freeze_power_margin"], plan),
            }
        except ValueError as error:
            output[name] = {"failure": str(error)}
    return round_report({"protocol_sha256": digest, "plants": output})


def assess(plan, probabilities, locked, runs):
    safe = True
    maximum_factors = []
    for (failed, _), model in zip(probabilities, locked["models"], strict=True):
        factors = [exp(score / plan["score_units"]) for score in model["scores"]]
        worst = max(sum(p * f for p, f in zip(row, factors, strict=True)) for row in failed)
        safe &= worst <= 1 and bool(np.all(np.asarray(failed) <= model["null_upper"]))
        maximum_factors.append(worst)
    target = plan["target_power"]
    times = {p: deadline(runs, p, target, plan) for p in POLICIES}
    revised, alternate = times["revise"], times["alternate"]
    frozen, forecast = locked["frozen_deadline"], locked["forecast_deadline"]
    power = lower_power(runs, "revise", frozen, plan) if frozen is not None else None
    prefix = []
    for world in WORLDS[1:]:
        policies = runs["worlds"][world]
        revise, lock = (policies[p]["wrong_prefix"] for p in ("revise", "lock"))
        check_replay(revise["prefix_count"], lock["prefix_count"], "misleading-prefix population mismatch")
        prefix.append({
            "world": world, "cases": revise["prefix_count"],
            "revised_hits": revise["crossed_by_horizon"], "locked_hits": lock["crossed_by_horizon"],
            "gain_between_bounds": revise["wilson"][0] - lock["wilson"][1],
        })
    mixture = np.asarray(probabilities).mean(axis=2)
    gates = {
        "held_out_null_envelope": safe,
        "stochastic_completion": bool(np.all(np.sum(mixture >= plan["minimum_mixture_bin_mass"], axis=-1) >= 2)),
        "meets_frozen_power": power is not None and power >= target,
        "forecast_accuracy": revised is not None and forecast is not None
        and abs(revised - forecast) <= max(3, ceil(plan["maximum_relative_forecast_error"] * forecast)),
        "gain_over_alternation": revised is not None and alternate is not None
        and alternate - revised >= plan["minimum_clock_gain"],
        "recovers_from_misleading_prefix": all(p["cases"] >= plan["minimum_wrong_prefix_size"]
                                             and p["gain_between_bounds"] >= plan["minimum_recovery_gain"]
                                             for p in prefix),
    }
    return {"runs": runs, "deadlines": times, "power_at_frozen_deadline": power, "misleading_prefix": prefix,
            "maximum_null_factors": maximum_factors, "gates": gates, "accepted": all(gates.values())}


def validate(plan, contract, plants, calibration, digest):
    output = {}
    for name, plant in plants.items():
        locked = calibration["plants"][name]
        if "failure" in locked:
            output[name] = locked
            continue
        try:
            reads = trace_reads(name, plant, contract[name], plan, "validation")
            probabilities = event_distributions(reads, locked["sensors"])
            runs = evaluate(name, probabilities, locked["models"], plan, "validation")
            output[name] = {"reads": reads, "probabilities": probabilities, **assess(plan, probabilities, locked, runs)}
        except ValueError as error:
            output[name] = {"failure": str(error)}
    return round_report({"calibration_sha256": digest, "plants": output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    plan = read_json(raw)
    contract_raw = args.protocol.with_name(plan["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), plan["plant_contract_sha256"], "registered plant contract")
    contract = read_json(contract_raw)
    available = load_plants(contract, args.pc_gym_source)
    plants = {name: available[name] for name in plan["plants"]}
    digest = sha256(raw).hexdigest()
    if args.stage == "calibrate":
        write_frozen(args.calibration, fit(plan, contract, plants, digest))
        return
    frozen = args.calibration.read_bytes()
    calibration = read_json(frozen)
    check_replay(calibration["protocol_sha256"], digest, "registered protocol in calibration")
    if args.stage == "verify":
        check_replay(calibration, fit(plan, contract, plants, digest), "event-time calibration replay")
    report = validate(plan, contract, plants, calibration, sha256(frozen).hexdigest())
    if args.stage == "verify":
        check_replay(read_json(args.report.read_bytes()), report, "event-time holdout replay")
    else:
        write_frozen(args.report, report)
    print({name: {key: row[key] for key in ("gates", "deadlines", "failure") if key in row}
           for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
