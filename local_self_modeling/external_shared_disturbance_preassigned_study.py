"""Compare adaptive certification with every preassigned schedule under shared bias."""

import argparse
from hashlib import sha256
from itertools import product
from math import comb, exp
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_random_clock_equal_rate_study import clock_groups, physical_progress
from .external_replay import check_profile_replay
from .external_shared_disturbance_certification_study import (
    CALIBRATION as SOURCE_CALIBRATION,
    PLAN as SOURCE_PLAN,
    action_steps, characteristics, duration_values, joint_laws, kernels, terminal_distribution,
)
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-shared-disturbance-preassigned"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def cohort_distributions(maximum, scores, probabilities):
    low, high = [list(zip(row, weights, strict=True)) for row, weights in zip(scores, probabilities, strict=True)]
    origin = min(0, *[s for s, _ in low + high])
    span = max(0, *[s for s, _ in low + high]) - origin
    tables = [np.ones((1, 1))]
    for count in range(1, maximum + 1):
        previous = tables[-1]
        width = previous.shape[1]
        current = np.zeros((count + 1, count * span + 1))
        for score, probability in low:
            start = score - origin
            current[:-1, start:start + width] += probability * previous
        for score, probability in high:
            start = score - origin
            current[-1, start:start + width] += probability * previous[-1]
        check_replay(bool(np.allclose(current.sum(axis=1), 1, rtol=0, atol=1e-10)), True, "complete conditional cohort mass")
        tables.append(current)
    return origin, tables


def damped_tails(mass, units):
    def pad(row):
        return np.pad(row, ((0, 0), (0, 1)))
    reverse = mass[:, ::-1]
    tails = np.cumsum(reverse, axis=1)[:, ::-1]
    weighted = lfilter([1], [1, -exp(-1 / units)], reverse, axis=1)[:, ::-1]
    return pad(tails), pad(weighted)


def cohort_excess(slow_mass, short_tail, slow_origin, short_origin, clock_score, threshold, units):
    tail, weighted = short_tail
    slow_scores = slow_origin + np.arange(slow_mass.shape[1])
    level = (threshold - clock_score) * units - slow_scores - short_origin
    index = np.clip(np.floor(level).astype(int) + 1, 0, tail.shape[1] - 1)
    decay = np.exp(np.minimum(0, (level - index) / units))
    function = np.maximum(tail[:, index] - weighted[:, index] * decay, 0)
    return slow_mass @ function.T


def overlap_weights(slow, fast):
    by_slow = np.arange(slow + 1)[:, None]
    by_fast = np.arange(fast + 1)[None, :]
    total = by_slow + by_fast
    weights = np.array([[comb(slow, h) * comb(fast, j) / comb(slow + fast, h + j)
                         for j in range(fast + 1)] for h in range(slow + 1)])
    return total.ravel(), weights.ravel()


def maximum_prefix_reward(rewards, maximum):
    current = np.zeros(1) + rewards.get(0, 0)
    for n in range(1, maximum + 1):
        current = np.maximum(np.r_[current, -np.inf], np.r_[-np.inf, current])
        current += rewards.get(n, 0)
    return float(current.max())


def short_audit(slow_table, short_table, origin, scores, probabilities, units):
    h = (1, 2)
    n = (2, 3)
    slow = slow_table[n[0]]
    fast = short_table[n[1]]
    evidence = 0.181
    limit = 1.331
    lattice = cohort_excess(slow, damped_tails(fast, units), n[0] * origin[0], n[1] * origin[1], evidence, limit, units)
    expected = direct_positive_part(scores, probabilities, n, h, evidence, limit, units)
    check_replay(abs(float(lattice[h]) - expected) < 1e-12, True, "direct two-cohort short likelihood sum")
    rewards = {1: [0.5, 0.4], 2: [0., 0.8, 1.], 4: [0.9, 0.2, 0.4, 0.6, 0.]}
    brute = []
    for path in product((0, 1), repeat=4):
        brute.append(sum(bank[sum(path[:index])] for index, bank in rewards.items()))
    check_replay(maximum_prefix_reward(rewards, 4), max(brute), "all short preassigned sequences")


def direct_positive_part(scores, probabilities, counts, high, evidence, limit, units):
    atom_banks = []
    for c in range(2):
        for arm, copies in enumerate((counts[c] - high[c], high[c])):
            atom_banks.extend([list(zip(scores[c][arm], probabilities[c][arm], strict=True))] * copies)
    total = 0.
    for path in product(*atom_banks):
        mass = 1.
        score = 0
        for jump, chance in path:
            score += jump
            mass *= chance
        total += mass * max(0., 1 - exp(limit - evidence - score / units))
    return float(total)


def feedback_result(setting, duration, clock, masses, bank):
    cutoff, deadline = setting["cutoff"], setting["deadline"]
    rate = bank["score_model"]["rates"][0]
    estimates = []
    for state in range(2):
        action_law = action_steps(bank["scores"], masses, duration, state)
        origin, terminal = terminal_distribution(deadline, duration, clock[state], bank["prefix"], action_law,
                                                 "feedback", cutoff, rate)
        estimates.append(float(terminal[origin + cutoff:].sum()))
    return estimates


def upper_bounds(setting, duration, bank, laws, source_plan, plan, *, calibration=False):
    k, units = source_plan["native_runs_per_block"], plan["upper_likelihood_units_per_nat"]
    clock, prefix, exact_scores, masses = kernels(laws, k, bank["release"])
    probabilities = [[arm[1, c] / clock[1, c] for arm in masses] for c in range(2)]
    scores = [[np.ceil((row[c] - prefix[c]) * units).astype(int) for row in exact_scores] for c in range(2)]
    groups = clock_groups(setting["deadline"], duration, clock[:, 1].tolist())
    maxima = [max(3, max(group[index] for group in groups)) for index in (2, 1)]
    (long_start, long_bank), (short_start, short_bank) = [
        cohort_distributions(maximum, cohort, weights)
        for maximum, cohort, weights in zip(maxima, scores, probabilities, strict=True)
    ]
    short_audit(long_bank, short_bank, (long_start, short_start), scores, probabilities, units)
    if calibration:
        risk, power = exp(setting["log_false_risk"]), setting["feedback_power"]
    else:
        risk, power = feedback_result(setting, duration, clock, masses, bank)
    multipliers = setting["cutoff"] / source_plan["score_units_per_nat"] + np.array(plan["dual_shifts"])
    rewards = [{} for _ in multipliers]
    clairvoyant = np.zeros(len(multipliers))
    for count, fast, slow, pending, weights in groups:
        clock_score = prefix[0] * (slow + pending) + prefix[1] * fast
        conditional_tail = damped_tails(short_bank[fast], units)
        flat_count, overlap = overlap_weights(slow, fast)
        for idx, log_multiplier in enumerate(multipliers):
            possible = cohort_excess(long_bank[slow], conditional_tail, long_start * slow, short_start * fast,
                                     clock_score, log_multiplier, units)
            by_count = np.bincount(flat_count, weights=overlap * possible.ravel(), minlength=count + 1)
            if count not in rewards[idx]:
                rewards[idx][count] = np.zeros(count + 1)
            rewards[idx][count] += weights[1] * by_count
            clairvoyant[idx] += weights[1] * float(possible.max())
    max_complete = max(group[0] for group in groups)
    check_replay(all(max(row) == max_complete for row in rewards), True, "complete horizon rewards")
    margin = plan["numerical_margin"]
    grid = []
    for log_multiplier, reward, oracle in zip(multipliers, rewards, clairvoyant, strict=True):
        term = exp(log_multiplier) * risk
        optimum = maximum_prefix_reward(reward, max_complete)
        grid.append({"log_multiplier": float(log_multiplier), "weighted_prefix_rewards": {str(n): row.tolist() for n, row in reward.items()},
                     "preassigned_upper": min(1., term + optimum + margin),
                     "clock_foreknowledge_upper": min(1., term + float(oracle) + margin)})
    upper = min(row["preassigned_upper"] for row in grid)
    oracle_upper = min(row["clock_foreknowledge_upper"] for row in grid)
    return {"clock_deadline": setting["deadline"], "tail_groups": len(groups), "max_complete": max_complete,
            "feedback_power": power, "feedback_log_false_risk": float(np.log(risk)), "dual_grid": grid,
            "preassigned_upper": upper, "clock_foreknowledge_upper": oracle_upper,
            "preassigned_gain_lower": power - upper, "clock_foreknowledge_gain_lower": power - oracle_upper,
            "relative_rate_gap": characteristics(duration, clock, exact_scores, masses)["relative_rate_gap"]}


def run(plan, source_plan, source_frozen, contract, plants, *, calibration=None):
    result = {}
    is_calibrating = calibration is None
    prior = {**source_plan, "validation_offsets": plan["new_validation_offsets"]}
    primary = str(max(plan["nominal_block_horizons"]))
    thresholds = plan["acceptance"]
    for name, plant in plants.items():
        bank = source_frozen["plants"][name]
        if "failure" in bank:
            result[name] = {"failure": bank["failure"]}
            continue
        duration = duration_values(source_plan, name)
        if is_calibrating:
            laws = bank["laws"]
        else:
            try:
                responses = physical_progress(name, plant, contract[name], prior, "validation")
            except ValueError as error:
                result[name] = {"failure": str(error)}
                continue
            laws = joint_laws(responses, bank["sensors"], source_plan)
        rows = {str(n): upper_bounds(bank["forecasts"][str(n)], duration, bank, laws, source_plan, plan,
                                     calibration=is_calibrating) for n in plan["nominal_block_horizons"]}
        result[name] = {"laws": laws, "horizons": rows}
        if is_calibrating:
            continue
        predicted = calibration["plants"][name]["horizons"][primary]
        measured = rows[primary]
        gates = {
            "predicted_gain": predicted["preassigned_gain_lower"] >= thresholds["minimum_predicted_gain"],
            "holdout_gain": measured["preassigned_gain_lower"] >= thresholds["minimum_holdout_gain"],
            "gain_accuracy": abs(predicted["preassigned_gain_lower"] - measured["preassigned_gain_lower"]) <= thresholds["maximum_holdout_gain_error"],
            "power_accuracy": abs(predicted["feedback_power"] - measured["feedback_power"]) <= thresholds["maximum_holdout_power_error"],
            "rate_match": abs(measured["relative_rate_gap"]) <= thresholds["maximum_holdout_relative_rate_gap"],
        }
        result[name].update(gates=gates, accepted=all(gates.values()))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    source_protocol = SOURCE_PLAN.read_bytes()
    source_calibration = SOURCE_CALIBRATION.read_bytes()
    check_replay(sha256(source_protocol).hexdigest(), plan["source_protocol_sha256"], "pinned shared-disturbance protocol")
    check_replay(sha256(source_calibration).hexdigest(), plan["source_calibration_sha256"], "pinned calibration")
    prior = read_json(source_protocol)
    bank = read_json(source_calibration)
    contract_bytes = PLAN.with_name(prior["plant_contract"]).read_bytes()
    check_replay(sha256(contract_bytes).hexdigest(), prior["plant_contract_sha256"], "plant contract")
    contract = read_json(contract_bytes)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        forecast = {"protocol_sha256": digest, "plants": run(plan, prior, bank, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, forecast)
            print({name: {n: row["preassigned_gain_lower"] for n, row in result.get("horizons", {}).items()}
                   for name, result in forecast["plants"].items()})
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "frozen forecasts")
    if args.stage == "verify":
        check_replay(forecast, frozen, "calibration replay")
    result = {"calibration_sha256": sha256(frozen_raw).hexdigest(), "plants": run(plan, prior, bank, contract, plants, calibration=frozen)}
    if args.stage == "verify":
        # GEMM accumulation changes one weighted reward by a single 13-decimal unit.
        check_profile_replay(
            result, REPORT.read_bytes(), "preassigned holdout replay",
            "20b1bd09aeb6419687884835a3e4a6e627740e652d09d1258ed5d3fa43d0dd50",
            "eaa1351a4caf8464d7572631abbe4c10a74e0d4ae6b969bb972a16069955f894",
            {"plants.cartpole.horizons.64.dual_grid[].weighted_prefix_rewards.64[]": 1.01e-13},
        )
    else:
        write_frozen(REPORT, result)
    print({name: row.get("gates", row.get("failure")) for name, row in result["plants"].items()})


if __name__ == "__main__":
    main()
