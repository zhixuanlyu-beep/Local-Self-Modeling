"""Replay calibrated equal-rate sensing on two independently authored dynamics."""

import argparse
from hashlib import sha256
from math import comb, erfc, log, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_event_time_study import cart_progress, tank_progress
from .external_feedback_study import load_plants, round_report
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-equal-rate-certification"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def physical_progress(name, plant, settings, plan, split):
    clock = plan["plants"][name]
    read = cart_progress if name == "cartpole" else tank_progress
    integrator = () if name == "cartpole" else (split,)
    return [
        [round(read(plant, settings, clock, clock["mode"], offset, nominal, *integrator)[0], 13)
         for offset in plan[f"{split}_offsets"]]
        for nominal in (False, True)
    ]


def fit_sensor(progress, plan):
    null, live = (float(np.mean(series)) for series in progress)
    if live <= null:
        raise ValueError("Registered physical response has no positive nominal-progress gap")
    return round_report({"centroid": (null + live) / 2, "sigma": (live - null) * plan["relative_sensor_sigma"]})


def bit_probabilities(progress, sensor, plan):
    mix = plan["receipt_randomization"]
    denominator = sqrt(2) * sensor["sigma"]
    by_offset = [[(1 - mix) * erfc((sensor["centroid"] - y) / denominator) / 2 + mix / 2 for y in world]
                 for world in progress]
    return round_report({"by_offset": by_offset, "mean": [float(np.mean(series)) for series in by_offset]})


def moments(probabilities, block_size):
    p0, p1 = probabilities
    if not 0 < p0 < p1 < 1:
        raise ValueError("Registered receipt does not distinguish restored from failed in the predicted direction")
    scores = [log((1 - p1) / (1 - p0)), log(p1 / p0)]
    mean = (1 - p1) * scores[0] + p1 * scores[1]
    low_variance = p1 * (1 - p1) * (scores[1] - scores[0])**2
    high_variance = low_variance + (block_size - 1) * mean**2
    return {"scores": scores, "equal_mean_per_block": mean,
            "variance_per_block": [low_variance, high_variance], "sd_ratio": sqrt(high_variance / low_variance)}


def score_grid(n, k, scores):
    count = np.arange(n * k + 1)
    return count[:, None] * scores[0] + count[None, :] * (scores[1] - scores[0])


def adaptive_distribution(n, k, p, grid, mean, cutoff):
    mass = np.ones((1, 1))
    on_release = binom.pmf(np.arange(k + 1), k, p) / k
    for block in range(n):
        length = len(mass)
        high = grid[:length, :length] < cutoff - (n - block) * mean
        bunch = np.where(high, mass, 0.0)
        single = np.where(high, 0.0, mass)
        advanced = np.zeros((length + k, length + k))
        advanced[:length, :length] += (1 - 1 / k) * bunch
        advanced[1:length + 1, :length] += (1 - p) * single
        advanced[1:length + 1, 1:length + 1] += p * single
        for hits, weight in enumerate(on_release):
            advanced[k:, hits:hits + length] += weight * bunch
        mass = advanced
    check_replay(abs(float(mass.sum()) - 1) < 1e-11, True, "complete adaptive probability mass")
    return mass


def scalar_distribution(n, k, p, scores, mean, cutoff):
    mass = {(0, 0): 1.0}
    for block in range(n):
        advanced = {}
        for (total, hits), weight in mass.items():
            score = total * scores[0] + hits * (scores[1] - scores[0])
            if score < cutoff - (n - block) * mean:
                receipts = ((0, 1 - 1 / k), (k, 1 / k))
            else:
                receipts = ((1, 1.0),)
            for read, chance in receipts:
                for good in range(read + 1):
                    key = (total + read, hits + good)
                    outcome = comb(read, good) * p**good * (1 - p)**(read - good)
                    advanced[key] = advanced.get(key, 0.0) + weight * chance * outcome
        mass = advanced
    square = np.zeros((n * k + 1, n * k + 1))
    for key, p_state in mass.items():
        square[key] = p_state
    return square


def preassigned_weights(n, k):
    weights = np.zeros((n + 1, n * k + 1))
    for high in range(n + 1):
        releases = np.arange(high + 1)
        weights[high, n - high + k * releases] = binom.pmf(releases, high, 1 / k)
    return weights


def tail_by_bit_count(n, k, scores, cutoff, probabilities):
    count = np.arange(n * k + 1)
    delta = scores[1] - scores[0]
    first_hit = np.ceil((cutoff - count * scores[0]) / delta)
    return [binom.sf(first_hit - 1, count, p) for p in probabilities]


def equal_risk_bound(n, k, risk, cutoff, weights, probabilities, true_scores, plan):
    radius = plan["dual_log_multiplier_radius"]
    step = plan["dual_log_multiplier_step"]
    shifts = np.arange(-radius, radius + step / 2, step)
    bounds = []
    for shift in shifts:
        log_multiplier = cutoff + shift
        null, live = tail_by_bit_count(n, k, true_scores, log_multiplier, probabilities)
        multiplier = np.exp(log_multiplier)
        positive_part = np.maximum(live - multiplier * null, 0.0)
        bounds.append(float(multiplier * risk + np.max(weights @ positive_part)))
    index = int(np.argmin(bounds))
    return min(1.0, bounds[index] + plan["acceptance"]["numerical_bound_margin"]), float(shifts[index])


def evaluate(n, plan, frozen, probabilities, true_moments):
    k = plan["native_runs_per_block"]
    scores = frozen["model"]["scores"]
    mean = frozen["model"]["equal_mean_per_block"]
    cutoff = frozen["cutoffs"][str(n)]
    grid = score_grid(n, k, scores)
    event = grid >= cutoff
    q, power = [float(adaptive_distribution(n, k, p, grid, mean, cutoff)[event].sum()) for p in probabilities]
    weights = preassigned_weights(n, k)
    fixed = weights @ tail_by_bit_count(n, k, scores, cutoff, probabilities)[1]
    strongest = int(np.argmax(fixed))
    bound, shift = equal_risk_bound(n, k, q, cutoff, weights, probabilities, true_moments["scores"], plan)
    return {
        "feedback_power": power,
        "feedback_log_false_risk": log(q),
        "best_preassigned_power": float(fixed[strongest]),
        "best_preassigned_high_blocks": strongest,
        "low_only_power": float(fixed[0]),
        "high_only_power": float(fixed[-1]),
        "shared_cutoff_gain": float(power - fixed[strongest]),
        "equal_false_risk_preassigned_power_bound": bound,
        "dual_log_multiplier_shift": shift,
        "equal_false_risk_gain_lower_bound": power - bound,
    }


def short_controls(frozen, probabilities, k):
    n = 3
    scores = frozen["model"]["scores"]
    mean = frozen["model"]["equal_mean_per_block"]
    cutoff = frozen["cutoffs"][str(n)]
    for p in probabilities:
        for block_size in (1, k):
            grid = score_grid(n, block_size, scores)
            vector = adaptive_distribution(n, block_size, p, grid, mean, cutoff)
            scalar = scalar_distribution(n, block_size, p, scores, mean, cutoff)
            check_replay(bool(np.max(np.abs(vector - scalar)) < 1e-12), True, "short scalar adaptive mass")
            if block_size == 1:
                expected = float(tail_by_bit_count(n, 1, scores, cutoff, [p])[0][n])
                check_replay(abs(float(vector[grid >= cutoff].sum()) - expected) < 1e-12,
                             True, "equal-dispersion control")


def calibrate(plan, contract, plants, digest):
    records = {}
    k = plan["native_runs_per_block"]
    for name in plan["plants"]:
        try:
            progress = physical_progress(name, plants[name], contract[name], plan, "calibration")
            sensor = fit_sensor(progress, plan)
            bits = bit_probabilities(progress, sensor, plan)
            model = round_report(moments(bits["mean"], k))
        except ValueError as error:
            records[name] = {"failure": str(error)}
            continue
        frozen = {"sensor": sensor, "model": model, "progress": progress, "bit_probabilities": bits}
        frozen["cutoffs"] = {
            str(n): round(n * model["equal_mean_per_block"] -
                          plan["cutoff_sd_below_mean"] * sqrt(n * model["variance_per_block"][0]), 13)
            for n in [3, *plan["horizons"]]
        }
        short_controls(frozen, bits["mean"], k)
        frozen["short_scalar_and_equal_dispersion_controls"] = True
        frozen["forecasts"] = {
            str(n): evaluate(n, plan, frozen, bits["mean"], model) for n in plan["horizons"]
        }
        last = frozen["forecasts"][str(max(plan["horizons"]))]
        frozen["predicted_shared_cutoff_gate"] = last["shared_cutoff_gain"] >= plan["acceptance"]["minimum_predicted_shared_cutoff_gain"]
        records[name] = frozen
    return round_report({"protocol_sha256": digest, "plants": records})


def validate(plan, contract, plants, calibration, calibration_digest):
    records = {}
    largest = str(max(plan["horizons"]))
    gate = plan["acceptance"]
    k = plan["native_runs_per_block"]
    for name, frozen in calibration["plants"].items():
        if "failure" in frozen:
            records[name] = {"calibration_failure": frozen["failure"]}
            continue
        try:
            progress = physical_progress(name, plants[name], contract[name], plan, "validation")
            bits = bit_probabilities(progress, frozen["sensor"], plan)
            model = moments(bits["mean"], k)
        except ValueError as error:
            records[name] = {"failure": str(error)}
            continue
        short_controls(frozen, bits["mean"], k)
        horizons = {str(n): evaluate(n, plan, frozen, bits["mean"], model) for n in plan["horizons"]}
        prediction = frozen["forecasts"][largest]
        observed = horizons[largest]
        power_error = abs(observed["feedback_power"] - prediction["feedback_power"])
        gain_error = abs(observed["shared_cutoff_gain"] - prediction["shared_cutoff_gain"])
        gates = {
            "separated_variances": model["sd_ratio"] >= gate["minimum_restored_sd_ratio"],
            "predicted_gain": frozen["predicted_shared_cutoff_gate"],
            "held_out_gain": observed["shared_cutoff_gain"] >= gate["minimum_held_out_shared_cutoff_gain"],
            "power_prediction": power_error <= gate["maximum_held_out_power_prediction_error"],
            "gain_prediction": gain_error <= gate["maximum_held_out_gain_prediction_error"],
            "gain_at_equal_false_risk": observed["equal_false_risk_gain_lower_bound"] >= gate["minimum_held_out_equal_false_risk_gain"],
        }
        records[name] = {
            "progress": progress, "bit_probabilities": bits, "model": model, "horizons": horizons,
            "errors_at_primary_horizon": {"feedback_power": power_error, "shared_cutoff_gain": gain_error},
            "short_scalar_and_equal_dispersion_controls": True, "gates": gates, "accepted": all(gates.values()),
        }
    return round_report({"calibration_sha256": calibration_digest, "plants": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    contract_raw = PLAN.with_name(plan["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), plan["plant_contract_sha256"], "pinned plant contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = calibrate(plan, contract, plants, digest)
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("forecasts", row) for name, row in rebuilt["plants"].items()})
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "frozen calibration protocol")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "plant calibration")
    observed = validate(plan, contract, plants, frozen, sha256(raw_calibration).hexdigest())
    if args.stage == "verify":
        check_replay(observed, read_json(REPORT.read_bytes()), "plant holdout")
    else:
        write_frozen(REPORT, observed)
    print({name: row.get("gates", row) for name, row in observed["plants"].items()})


if __name__ == "__main__":
    main()
