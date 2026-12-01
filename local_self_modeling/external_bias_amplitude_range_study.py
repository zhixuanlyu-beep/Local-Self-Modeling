"""Measure robust pair-certification budgets when the hidden bias amplitude is unknown."""

import argparse
from hashlib import sha256
from math import erfc, log, log1p, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_persistent_bias_certification_study import (
    CALIBRATION as POLARITY_CALIBRATION,
    PLAN as POLARITY_PLAN,
    SOURCE_PLAN,
    pair_law,
)
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-bias-amplitude-range"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def normalized(progress, sensor):
    return [[(x - sensor["centroid"]) / sensor["sigma"] for x in row] for row in progress]


def support_witness(points, padding):
    distance = min(-max(points[0]), min(points[1]))
    if distance <= padding:
        raise ValueError("Registered trajectory support does not leave the required midpoint margin")
    return {"inner": distance - padding, "outer": max(abs(x) for row in points for x in row) + padding}


def tail(x):
    return erfc(x / sqrt(2)) / 2


def mean_tail(points, cap, sign):
    return sum(tail(cap + sign * x) for x in points) / len(points)


def contrast_gap(margin, cap, mix):
    return (1 - mix) * (tail(cap - margin) - tail(cap + margin))


def relative_entropy_term(x):
    if abs(x) < 0.01:
        return sum((-1)**k * x**k / (k * (k - 1)) for k in range(2, 15))
    return (1 + x) * log1p(x) - x


def bernoulli_kl_from_increment(reference, gain):
    return (reference * relative_entropy_term(gain / reference)
            + (1 - reference) * relative_entropy_term(-gain / (1 - reference)))


def endpoint_information(points, cap, mix):
    floor = mix / 2
    positive = [mean_tail(world, cap, -1) for world in points]
    negative = [mean_tail(world, cap, 1) for world in points]
    p_pos = [floor + (1 - mix) * value for value in positive]
    p_neg = [1 - floor - (1 - mix) * value for value in negative]
    delta_pos = (1 - mix) * (positive[1] - positive[0])
    delta_neg = (1 - mix) * (negative[0] - negative[1])
    full_kl = (bernoulli_kl_from_increment(p_pos[0], delta_pos)
               + bernoulli_kl_from_increment(p_neg[0], delta_neg))
    paired = [pair_law(p, q) for p, q in zip(p_pos, p_neg, strict=True)]
    return full_kl, paired


def fixed_endpoint_risk(paired, n):
    distributions = []
    for probabilities in paired:
        mass = np.ones(1)
        for _ in range(n):
            mass = np.convolve(mass, probabilities)
        check_replay(abs(float(mass.sum()) - 1) < 1e-12, True, "complete paired endpoint mass")
        distributions.append(mass)
    return float(distributions[0][n:].sum()), float(distributions[1][:n].sum())


def measure(points, support, plan, mix):
    alpha, beta = plan["false_budget"], plan["miss_budget"]
    binary_target = bernoulli_kl_from_increment(alpha, 1 - beta - alpha)
    factor = 2 * log(1 / min(alpha, beta))
    rows = {}
    for cap in plan["caps_in_sensor_sigmas"]:
        full_kl, paired = endpoint_information(points, cap, mix)
        gap = contrast_gap(support["inner"], cap, mix)
        lower = max(0., log(binary_target) - log(full_kl))
        upper = log(factor) - 2 * log(gap)
        observed_false, observed_miss = fixed_endpoint_risk(paired, plan["finite_check_blocks"])
        rows[str(cap)] = {"log_pair_full_kl": log(full_kl),
                          "log_uniform_mean_margin": log(gap),
                          "log_necessary_blocks": lower,
                          "log_sufficient_blocks": upper,
                          "endpoint_false": observed_false, "endpoint_miss": observed_miss}
    return rows


def fits_support(points, witness):
    return (max(points[0]) <= -witness["inner"] and min(points[1]) >= witness["inner"]
            and all(abs(value) <= witness["outer"] for state in points for value in state))


def run(plan, source, polarity_frozen, contract, plants, *, forecast=None):
    training = forecast is None
    result = {}
    for name, plant in plants.items():
        saved = polarity_frozen["plants"][name]
        if "failure" in saved:
            result[name] = {"failure": saved["failure"]}
            continue
        sensor = saved["sensor"]
        if training:
            progress = saved["progress"]
        else:
            try:
                physical = {**source, "validation_offsets": plan["validation_offsets"]}
                progress = physical_progress(name, plant, contract[name], physical, "validation")["payload"]
            except ValueError as error:
                result[name] = {"failure": str(error)}
                continue
        points = normalized(progress, sensor)
        try:
            witness = round_report(support_witness(points, plan["sensor_support_padding_sigmas"]))
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        rows = measure(points, witness, plan, source["receipt_randomization"])
        result[name] = {"progress": progress, "normalized_support": witness, "budgets": rows}
        if training:
            continue
        reference = forecast["plants"][name]
        if "failure" in reference:
            result[name] = {"calibration_failure": reference["failure"]}
            continue
        log_errors, risk_errors = [], []
        for label, observed in rows.items():
            predicted = reference["budgets"][label]
            log_errors.extend(abs(observed[key] - predicted[key])
                              for key in ("log_necessary_blocks", "log_sufficient_blocks"))
            risk_errors.extend(abs(observed[key] - predicted[key]) for key in ("endpoint_false", "endpoint_miss"))
        phase = plan["acceptance"]
        check = {
            "frozen_support_witness": fits_support(points, reference["normalized_support"]),
            "predicted_log_budgets": max(log_errors) <= phase["maximum_absolute_log_bound_forecast_error"],
            "predicted_finite_risks": max(risk_errors) <= phase["maximum_absolute_finite_risk_forecast_error"],
            "growth_from_2_to_6": rows["6"]["log_necessary_blocks"] - rows["2"]["log_necessary_blocks"] >= phase["minimum_log_lower_bound_growth_from_2_to_6"],
            "moderate_amplitude": rows["2"]["log_necessary_blocks"] <= log(phase["maximum_lower_budget_at_2"]),
            "saturated_amplitude": rows["6"]["log_necessary_blocks"] >= log(phase["minimum_lower_budget_at_6"]),
        }
        result[name].update({"gates": check, "accepted": all(check.values()),
                             "max_log_budget_error": max(log_errors), "max_finite_risk_error": max(risk_errors)})
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    data = PLAN.read_bytes()
    plan = read_json(data)
    digest = sha256(data).hexdigest()
    prior_protocol = POLARITY_PLAN.read_bytes()
    prior_freeze = POLARITY_CALIBRATION.read_bytes()
    check_replay(sha256(prior_protocol).hexdigest(), plan["source_protocol_sha256"], "prior polarity protocol")
    check_replay(sha256(prior_freeze).hexdigest(), plan["source_calibration_sha256"], "prior polarity sensors")
    source_bytes = SOURCE_PLAN.read_bytes()
    check_replay(sha256(source_bytes).hexdigest(), read_json(prior_protocol)["source_protocol_sha256"], "source physical protocol")
    source = read_json(source_bytes)
    contract_bytes = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(contract_bytes).hexdigest(), source["plant_contract_sha256"], "plant model contract")
    contract = read_json(contract_bytes)
    plants = load_plants(contract, args.pc_gym_source)
    polarity = read_json(prior_freeze)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(plan, source, polarity, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: {b: row["log_necessary_blocks"] for b, row in results.get("budgets", {}).items()}
                   for name, results in rebuilt["plants"].items()})
            return
    train = CALIBRATION.read_bytes()
    frozen = read_json(train)
    check_replay(frozen["protocol_sha256"], digest, "amplitude protocol freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "amplitude forecast replay")
    report = {"calibration_sha256": sha256(train).hexdigest(),
              "plants": run(plan, source, polarity, contract, plants, forecast=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "amplitude holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
