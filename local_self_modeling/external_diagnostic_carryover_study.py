"""Measure when balancing two diagnostic orders recovers the clean action bit."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from .evidence import check_replay
from .external_event_time_study import (
    cart_initial, cart_trajectory, first_event_distribution, tank_initial, tank_trajectory,
)
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-diagnostic-carryover.json"
CALIBRATION = ROOT / "results/external-diagnostic-carryover-calibration.json"
REPORT = ROOT / "results/external-diagnostic-carryover.json"
ORDERS = {"high_first": ("high", "low"), "low_first": ("low", "high")}
OUTCOMES = ("00", "01", "10", "11")


def joint_receipts(a, b):
    return ((1-a)*(1-b), (1-a)*b, a*(1-b), a*b)


def simulator(name, plant, settings, physical, plan, split):
    contract = physical["plants"][name]
    clock = pinned(contract["clock_protocol"])["plants"][name]
    mode = contract["reference_mode"]
    sensor = pinned(contract["sensor_calibration"])["plants"][name]["sensors"][mode]
    cutoff = plan["event_cutoff_index"] + 1

    def start(offset):
        if name == "cartpole":
            return np.asarray(cart_initial(settings, mode, offset))
        return tank_initial(settings, mode, offset)

    def run(route, state):
        gain = plan["gains"][route]
        if name == "cartpole":
            return cart_trajectory(plant, dict(settings, force_multiplier_weak=gain), clock, mode, state, False)
        return tank_trajectory(plant, dict(settings, pump_gain_multiplier_weak=gain), clock, mode, state, False, split)

    def receipt(progress):
        return sum(first_event_distribution(progress, sensor)[:cutoff])

    return start, run, receipt


def collect_laws(simulate, offsets, plan):
    start, run, receipt = simulate
    conditions = [("physical", w) for w in plan["physical_reset_weights"]]
    conditions += [("sensor", w) for w in plan["sensor_retention_weights"]]
    initial, first, invalid_first = {}, {}, []
    for offset in offsets:
        try:
            initial[offset] = start(offset)
        except ValueError as error:
            invalid_first.append({"offset": offset, "reason": str(error)})
            continue
        for route in plan["gains"]:
            try:
                first[route, offset] = run(route, initial[offset])
            except ValueError as error:
                invalid_first.append({"route": route, "offset": offset, "reason": str(error)})
    if invalid_first:
        return None, {f"{kind}/{weight}": {"invalid_first": invalid_first} for kind, weight in conditions}
    clean = {route: [receipt(first[route, offset][0]) for offset in offsets] for route in plan["gains"]}
    result = {}
    for kind, weight in conditions:
        laws, invalid = {}, []
        for order, (previous, current) in ORDERS.items():
            rows = []
            for left, right in product(offsets, repeat=2):
                first_trace, terminal = first[previous, left]
                try:
                    if kind == "physical" and weight > 0:
                        carried = (1 - weight) * initial[right] + weight * np.asarray(terminal)
                        second_trace, _ = run(current, carried)
                    else:
                        second_trace, _ = first[current, right]
                    if kind == "sensor":
                        second_trace = [(1 - weight)*now + weight*old
                                        for now, old in zip(second_trace, first_trace, strict=True)]
                except ValueError as error:
                    invalid.append({"order": order, "offsets": [left, right], "reason": str(error)})
                    continue
                rows.append(joint_receipts(receipt(first_trace), receipt(second_trace)))
            if not invalid:
                laws[order] = [mean(values) for values in zip(*rows, strict=True)]
        result[f"{kind}/{weight}"] = {"invalid_rows": invalid} if invalid else {"joint": laws}
    return clean, result


def contrast(joint):
    high, low = (joint[name] for name in ORDERS)
    first = (high[2] + high[3]) - (low[2] + low[3])
    second = (low[1] + low[3]) - (high[1] + high[3])
    balanced = ((high[2] - high[1]) + (low[1] - low[2])) / 2
    check_replay(abs(float((first + second)/2 - balanced)) < 1e-12, True, "diagnostic bias decomposition")
    return {"clean": first, "second": second, "balanced": balanced}


def score_models(joint):
    a, b = (joint[name] for name in ORDERS)
    first_clean = joint_receipts(a[2] + a[3], b[2] + b[3])
    plus_first = [a[1], a[0] + a[3], a[2]]
    minus_first = [b[2], b[0] + b[3], b[1]]
    only_first = [first_clean[1], first_clean[0] + first_clean[3], first_clean[2]]
    return {"high_first": [plus_first], "low_first": [minus_first],
            "balanced": [plus_first, minus_first], "first_period": [only_first, [0, 1, 0]]}


def error_from_scores(pairs, score_laws):
    distribution = np.array([1.0])
    for n in range(pairs):
        distribution = np.convolve(distribution, score_laws[n % len(score_laws)])
    return float(distribution[:pairs].sum() + distribution[pairs] / 2)


def evaluate(plan, laws, deployment):
    if deployment is None:
        return laws
    high, low = (mean(deployment[route]) for route in ("high", "low"))
    for cell in laws.values():
        if "joint" not in cell:
            continue
        joint = cell["joint"]
        cell["contrasts"] = contrast(joint)
        distributions = score_models(joint)
        cell["budgets"] = {}
        for n in plan["pair_budgets"]:
            errors = {key: error_from_scores(n, law) for key, law in distributions.items()}
            cell["budgets"][str(n)] = {key: {"orientation_error": error,
                                           "deployment_early": high * (1 - error) + low * error}
                                      for key, error in errors.items()}
    return laws


def exact_controls(controls):
    a, b = map(lambda pair: Fraction(*pair), controls["first"])
    evidence = {}
    for kind in ("clean_second", "common_period_second", "route_carryover_second"):
        ha, lb = (Fraction(*pair) for pair in controls[kind])
        joint = {"high_first": joint_receipts(a, lb), "low_first": joint_receipts(b, ha)}
        rates = contrast(joint)
        first = {}
        for policy, laws in score_models(joint).items():
            active = (laws * 2)[:2]
            error = Fraction()
            for left, right in product(range(3), repeat=2):
                score = left + right - 2
                if score <= 0:
                    error += active[0][left] * active[1][right] * (Fraction(1, 2) if score == 0 else 1)
            check_replay(abs(error_from_scores(2, laws) - float(error)) < 1e-12,
                         True, "independent short receipt-pair enumeration")
            first[policy] = str(error)
        evidence[kind] = {"contrasts": {key: str(entry) for key, entry in rates.items()}, "two_pair_errors": first}
    check_replay(evidence["clean_second"]["contrasts"]["balanced"],
                 evidence["common_period_second"]["contrasts"]["balanced"], "common period effect cancels")
    check_replay(Fraction(evidence["route_carryover_second"]["contrasts"]["balanced"]) < 0,
                 True, "differential carryover reverses the clean sign")
    return evidence


def run_split(plan, physical, contract, plants, split, forecasts=None):
    output = {}
    for name, plant in plants.items():
        simulate = simulator(name, plant, contract[name], physical, plan, split)
        clean, conditions = collect_laws(simulate, plan[f"{split}_offsets"], plan)
        deploy = clean
        if forecasts is not None:
            start, run, receipt = simulate
            deploy = {route: [receipt(run(route, start(offset))[0]) for offset in plan["deployment_offsets"]]
                      for route in plan["gains"]}
        evaluation = evaluate(plan, conditions, deploy)
        row = {"learning_clean": clean, "deployment_clean": deploy, "conditions": evaluation}
        if forecasts is not None:
            prior = forecasts[name]["conditions"]
            maximum = max(
                (abs(value - prior[key]["budgets"][n][method][metric])
                 for key, cell in evaluation.items() if "budgets" in cell and "budgets" in prior[key]
                 for n, methods in cell["budgets"].items() for method, metrics in methods.items()
                 for metric, value in metrics.items()),
                default=None,
            )
            clean_case = evaluation["physical/0"]
            latch = evaluation["sensor/1"]
            target = str(max(plan["pair_budgets"]))
            first_errors = [cell["budgets"][target]["first_period"]["orientation_error"]
                            for cell in evaluation.values() if "budgets" in cell]
            gates = {
                "registered_domains": all("joint" in cell for cell in evaluation.values()),
                "forecast_agreement": maximum is not None and maximum <= plan["maximum_forecast_deviation"],
                "first_period": "budgets" in clean_case and clean_case["budgets"][target]["first_period"]["orientation_error"]
                <= plan["maximum_first_only_error_at_256"]
                and all(abs(value - first_errors[0]) < 1e-12 for value in first_errors),
                "full_sensor_latch": "budgets" in latch and latch["budgets"][target]["balanced"]["orientation_error"]
                >= plan["minimum_sensor_latch_balanced_error_at_256"],
            }
            row.update(gates=gates, accepted=all(gates.values()), maximum_forecast_error=maximum)
        output[name] = row
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    physical = pinned(plan["physical_source"])
    contract = pinned(physical["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage != "validate":
        forecast = round_report({"protocol_sha256": digest, "exact_controls": exact_controls(plan["exact_controls"]),
                                 "plants": run_split(plan, physical, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, forecast)
            for name, row in forecast["plants"].items():
                print(name, {key: cell.get("contrasts", len(cell.get("invalid_rows", [])))
                             for key, cell in row["conditions"].items()})
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "frozen carryover protocol")
    if args.stage == "verify":
        check_replay(forecast, frozen, "frozen carryover prediction")
    result = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_calibration).hexdigest(),
                           "plants": run_split(plan, physical, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(result, read_json(REPORT.read_bytes()), "diagnostic carryover holdout")
    else:
        write_frozen(REPORT, result)
    print({name: row["gates"] for name, row in result["plants"].items()})


if __name__ == "__main__":
    main()
