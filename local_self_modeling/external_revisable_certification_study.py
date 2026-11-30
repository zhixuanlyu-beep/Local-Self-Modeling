"""Test revisable certification on independently authored physical dynamics."""

import argparse
from fractions import Fraction
from hashlib import sha256
from math import ceil, erfc, exp, floor, log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import cartpole_receipt, load_plants, round_report, tank_receipt
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments" / "external-revisable-certification.json"
POLICIES = ("alternate", "lock", "revise")
WORLDS = ("failed", "restored_0", "restored_1")


def physical_values(name, plant, contract, plan, split):
    settings = contract[name]
    values = []
    for probe in plan["probes"][name]:
        mode = probe["mode"]
        command = settings["commands"][probe["command"]]
        bit_laws = []
        for nominal in (False, True):
            reading = []
            for offset in plan[f"{split}_offsets"]:
                if name == "cartpole":
                    response = cartpole_receipt(plant, settings, mode, offset, command, nominal)
                else:
                    response = tank_receipt(plant, settings, mode, offset, command, nominal, split)
                reading.append(round(float(response), 12))
            bit_laws.append(reading)
        values.append(bit_laws)
    return values


def calibrate_sensors(reads, plan):
    sensors = []
    for failed, restored in reads:
        weak, live = np.mean(failed), np.mean(restored)
        gap = float(live - weak)
        if gap == 0:
            raise ValueError("registered physical receipts cannot distinguish either gain law")
        sensors.append({"threshold": round(float((weak + live) / 2), 12),
                        "orientation": 1 if gap > 0 else -1,
                        "sigma": round(abs(gap) * plan["relative_sensor_sigma"], 12)})
    return sensors


def bit_laws(reads, sensors, mix):
    return [
        [[round((1 - mix) * erfc(sensor["orientation"] * (sensor["threshold"] - value)
                                 / (sqrt(2) * sensor["sigma"])) / 2 + mix / 2, 12)
          for value in series] for series in conditions]
        for conditions, sensor in zip(reads, sensors, strict=True)
    ]


def conditional_scores(bit_samples, plan):
    result = []
    unit = plan["score_units"]
    for weak, live in bit_samples:
        null_top = round(max(weak) + plan["null_margin"], 12)
        signal = round(float(np.mean(live)), 12)
        if not 0 < null_top < signal < 1:
            raise ValueError("compiled sensor does not yield positively oriented evidence")
        scores = [
            floor(unit * (log((1 - signal) / (1 - null_top)) - 1e-12)),
            floor(unit * (log(signal / null_top) - 1e-12)),
        ]
        result.append({"upper_null_probability": null_top, "nominal_restored_probability": signal,
                       "scores": scores})
    return result


def worlds(samples):
    p0, p1 = np.mean(samples, axis=-1).T
    return [[p0[0], p0[1]], [p1[0], p0[1]], [p0[0], p1[1]]]


def scalar_audit(draws, probabilities, ticks, score_table, prefix, threshold, policy, horizon):
    physical_time = 0
    scores = [0, 0]
    first = horizon + 1
    leader = -1
    for index, row in enumerate(draws):
        if policy == "alternate" or index < prefix:
            probe = index % 2
        elif policy == "lock":
            probe = leader
        else:
            probe = int(scores[1] > scores[0])
        physical_time += ticks[probe]
        if physical_time > horizon:
            break
        scores[probe] += score_table[probe][int(row < probabilities[probe])]
        if index == prefix - 1:
            leader = int(scores[1] > scores[0])
        if max(scores) >= threshold:
            first = min(first, physical_time)
    return first, leader


def simulate(probabilities, ticks, score_table, prefix, threshold, policy, horizon, seed, repetitions):
    generator = np.random.default_rng(seed)
    rows = np.arange(repetitions)
    actions = np.zeros(repetitions, dtype=np.int8)
    scores = np.zeros((repetitions, 2), dtype=np.int32)
    clocks = np.zeros(repetitions, dtype=np.int16)
    first = np.full(repetitions, horizon + 1, dtype=np.int16)
    leaders = np.full(repetitions, -1, dtype=np.int8)
    ticks, probabilities, score_table = np.asarray(ticks), np.asarray(probabilities), np.asarray(score_table)
    sample_draws = []
    for i in range(horizon):
        uniforms = generator.random(repetitions)
        sample_draws.append(uniforms[:4].tolist())
        if policy == "alternate" or i < prefix:
            actions[:] = i % 2
        elif policy == "lock":
            actions[:] = leaders
        else:
            actions[:] = scores[:, 1] > scores[:, 0]
        clocks += ticks[actions]
        active = clocks <= horizon
        if not np.any(active):
            break
        receipts = uniforms < probabilities[actions]
        scores[rows, actions] += score_table[actions, receipts.astype(np.int8)] * active
        if i == prefix - 1:
            leaders[:] = scores[:, 1] > scores[:, 0]
        new = active & (first > horizon) & (scores.max(axis=1) >= threshold)
        first[new] = clocks[new]
    for index, tape in enumerate(zip(*sample_draws)):
        actual = int(first[index]), int(leaders[index])
        expected = scalar_audit(tape, probabilities, ticks, score_table, prefix, threshold, policy, horizon)
        check_replay(actual, expected, "scalar clock and first-crossing audit")
    return first, leaders


def wilson(success, count, z):
    if not count:
        return [0.0, 1.0]
    freq = success / count
    variance = freq * (1 - freq) / count + z**2 / (4 * count**2)
    middle = freq + z**2 / (2 * count)
    radius = z * sqrt(variance)
    denom = 1 + z**2 / count
    return [max(0, (middle - radius) / denom), min(1, (middle + radius) / denom)]


def tally(first, leader, world, horizon, z):
    counts = np.bincount(first, minlength=horizon + 2).cumsum()[:horizon + 1].tolist()
    wrong = None
    if world:
        wrong_prefix = leader != world - 1
        misses = int(wrong_prefix.sum())
        hit = int(np.sum(first[wrong_prefix] <= horizon))
        wrong = {"prefix_count": misses, "crossed_by_horizon": hit, "wilson": wilson(hit, misses, z)}
    return {"by_clock": counts, "wrong_prefix": wrong}


def simulation_report(name, samples, coefficients, plan, split):
    repetitions = plan[f"{split}_repetitions"]
    base_seed = plan[f"{split}_seed"]
    scores = [row["scores"] for row in coefficients]
    ticks = [probe["ticks"] for probe in plan["probes"][name]]
    budget = Fraction(*plan["round_false_budget"])
    threshold = ceil(plan["score_units"] * log(2 / budget))
    iterations = plan["horizon"]
    z = plan["interval_z"]
    outcomes = {}
    for world, probabilities in enumerate(worlds(samples)):
        leaders = None
        outcome = {}
        for policy in POLICIES:
            first, current_leaders = simulate(probabilities, ticks, scores, 2 * plan["warmup_per_mode"], threshold,
                                              policy, iterations, base_seed + world, repetitions)
            if leaders is None:
                leaders = current_leaders
            elif not np.array_equal(current_leaders, leaders):
                raise ValueError("policies unexpectedly use different evidence during their shared prefix")
            outcome[policy] = tally(first, current_leaders, world, iterations, z)
        outcomes[WORLDS[world]] = outcome
    return {"threshold": threshold, "worlds": outcomes, "repetitions": repetitions}


def lower_power(data, name, time, plan):
    count = data["repetitions"]
    return min(wilson(data["worlds"][world][name]["by_clock"][time], count, plan["interval_z"])[0]
               for world in WORLDS[1:])


def deadline(data, method, power, plan):
    return next((time for time in range(1, plan["horizon"] + 1)
                 if lower_power(data, method, time, plan) >= power), None)


def learn(plan, contract, plants, protocol_sha):
    result = {}
    for name, plant in plants.items():
        try:
            reads = physical_values(name, plant, contract, plan, "calibration")
            sensors = calibrate_sensors(reads, plan)
            probabilities = bit_laws(reads, sensors, contract["receipt_randomization"])
            scores = conditional_scores(probabilities, plan)
            runs = simulation_report(name, probabilities, scores, plan, "calibration")
            expected = deadline(runs, "revise", plan["target_power"], plan)
            frozen = deadline(runs, "revise", plan["target_power"] + plan["freeze_power_margin"], plan)
            result[name] = {"physical_values": reads, "sensors": sensors, "probabilities": probabilities,
                            "coefficients": scores, "runs": runs, "calibration_deadline": expected,
                            "frozen_deadline": frozen}
        except ValueError as error:
            result[name] = {"failure": str(error)}
    return round_report({"protocol_sha256": protocol_sha, "plants": result})


def validate(plan, contract, plants, trained, calibration_sha):
    result = {}
    for name, plant in plants.items():
        frozen = trained["plants"][name]
        if "failure" in frozen:
            result[name] = frozen
            continue
        try:
            reads = physical_values(name, plant, contract, plan, "validation")
            samples = bit_laws(reads, frozen["sensors"], contract["receipt_randomization"])
            coefficients = frozen["coefficients"]
            runs = simulation_report(name, samples, coefficients, plan, "validation")
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        safe = True
        expected_factors = []
        for (failed, _), model in zip(samples, coefficients, strict=True):
            low, high = [exp(s / plan["score_units"]) for s in model["scores"]]
            factors = [(1 - p) * low + p * high for p in failed]
            expected_factors.append(max(factors))
            safe &= max(failed) <= model["upper_null_probability"] and max(factors) <= 1
        times = {policy: deadline(runs, policy, plan["target_power"], plan) for policy in POLICIES}
        fitted, committed = frozen["calibration_deadline"], frozen["frozen_deadline"]
        late = lower_power(runs, "revise", committed, plan) if committed is not None else None
        prefix = []
        for world in WORLDS[1:]:
            trio = runs["worlds"][world]
            recovery = trio["revise"]["wrong_prefix"]
            locked = trio["lock"]["wrong_prefix"]
            prefix.append({"world": world, "counts": recovery["prefix_count"],
                           "difference_between_bounds": recovery["wilson"][0] - locked["wilson"][1]})
        gates = {
            "held_out_null_envelope": safe,
            "meets_frozen_90_percent": late is not None and late >= plan["target_power"],
            "forecast_accuracy": times["revise"] is not None and fitted is not None and
            abs(times["revise"] - fitted) <= max(3, ceil(plan["maximum_relative_forecast_error"] * fitted)),
            "gain_over_alternation": times["alternate"] is not None and times["revise"] is not None and
            times["alternate"] - times["revise"] >= plan["minimum_clock_gain"],
            "recovers_from_misleading_prefix": all(row["counts"] >= plan["minimum_wrong_prefix_size"] and
                                                 row["difference_between_bounds"] >= plan["minimum_recovery_gain"]
                                                 for row in prefix),
        }
        result[name] = {"physical_values": reads, "bit_probabilities": samples, "runs": runs, "deadlines": times,
                        "lower_power_at_frozen_deadline": late, "maximum_expected_factors_under_actual_null": expected_factors,
                        "wrong_prefix": prefix, "gates": gates, "accepted": all(gates.values())}
    return round_report({"calibration_sha256": calibration_sha, "plants": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    contract_raw = PLAN.with_name(plan["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), plan["plant_contract_sha256"], "inherited physical settings")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    calibration_path = ROOT / "results" / "external-revisable-certification-calibration.json"
    report_path = ROOT / "results" / "external-revisable-certification.json"
    protocol_sha = sha256(raw).hexdigest()
    if args.stage in ("calibrate", "verify"):
        calibration = learn(plan, contract, plants, protocol_sha)
        if args.stage == "calibrate":
            write_frozen(calibration_path, calibration)
            return
    frozen_raw = calibration_path.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], protocol_sha, "frozen calibration protocol")
    if args.stage == "verify":
        check_replay(frozen, calibration, "simulator calibration replay")
    report = validate(plan, contract, plants, frozen, sha256(frozen_raw).hexdigest())
    if args.stage == "verify":
        check_replay(read_json(report_path.read_bytes()), report, "simulator holdout replay")
    else:
        write_frozen(report_path, report)
    print({name: {"gates": row.get("gates"), "deadlines": row.get("deadlines"), "failure": row.get("failure")}
           for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
