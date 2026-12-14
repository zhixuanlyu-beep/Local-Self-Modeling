"""Freeze tangent and transverse witnesses on two physical simulators."""

import argparse
from functools import cache
from hashlib import sha256
from math import copysign, floor, log
from pathlib import Path

from scipy.optimize import brentq

from .evidence import check_replay
from .external_event_time_study import cart_progress, first_event_distribution, tank_progress
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_tank_dop853 import TankDOP853
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-radial-geometry.json"
CALIBRATION = ROOT / "results/external-radial-geometry-calibration.json"
REPORT = ROOT / "results/external-radial-geometry.json"


def response_model(name, plant, settings, inherited, plan, split):
    source = inherited["plants"][name]
    clock = pinned(source["clock_protocol"])["plants"][name]
    mode = source["reference_mode"]
    sensor = pinned(source["sensor_calibration"])["plants"][name]["sensors"][mode]
    shifts = plan["sensor_shifts_in_sigma"]
    cutoff = plan["event_cutoff_index"] + 1
    offsets = plan[f"{split}_offsets"]

    @cache
    def read(gain, action):
        model = dict(sensor, threshold=sensor["threshold"] + shifts[action] * sensor["sigma"])
        if name == "cartpole":
            force = dict(settings, force_multiplier_weak=gain)
            reads = [cart_progress(plant, force, clock, action, (1 - 2 * action) * offset, False)
                     for offset in offsets]
        else:
            pump = dict(settings, pump_gain_multiplier_weak=gain)
            reads = [tank_progress(plant, pump, clock, mode, offset, False, split,
                                   calibration_method=TankDOP853) for offset in offsets]
        early = [sum(first_event_distribution(row, model)[:cutoff]) for row in reads]
        return {"gain": gain, "reads": reads, "early": early, "mean": sum(early) / len(early)}

    def probabilities(gains):
        return [read(gain, action) for action, gain in enumerate(gains)]

    return probabilities


def radial_mixture(restored, failed, fraction):
    return [(1 - fraction) * p + fraction * q for p, q in zip(restored, failed, strict=True)]


def information_witness(mixture, comparator, budget):
    delta = [u - v for u, v in zip(mixture, comparator, strict=True)]
    squared = max(z*z / (v * (1 - v)) for z, v in zip(delta, comparator, strict=True))
    if not 0 < squared:
        raise ValueError("exactly matching witness has no finite Pinsker horizon")
    return {"coordinate_offsets": delta, "distance_sup": max(map(abs, delta)),
            "worst_chi_square": squared, "pinsker_horizon": floor(2 * budget**2 / squared)}


def means(readings):
    return [row["mean"] for row in readings]


def fit_design(read, plan):
    anchor, step = plan["anchor_gain"], plan["finite_difference_step"]
    center, left, right = (means(read([g] * 2)) for g in (anchor, anchor - step, anchor + step))
    first = [(r - l) / (2 * step) for l, r in zip(left, right, strict=True)]
    second = [(r - 2 * m + l) / step**2 for l, m, r in zip(left, center, right, strict=True)]
    if not min(first) > 0:
        raise ValueError("anchor does not have the registered monotone response")
    curvature = second[1] - first[1] * second[0] / first[0]
    if curvature == 0:
        raise ValueError("anchor has zero signed curvature")
    tangent_target = [m - plan["tangent_gain_span"] * d for m, d in zip(center, first, strict=True)]
    transverse_target = tangent_target[1] + copysign(plan["transverse_probability_shift"], curvature)

    def solve(mode, goal, bracket):
        return brentq(lambda gain: read([gain] * 2)[mode]["mean"] - goal, *bracket, xtol=1e-12)

    tangent = [solve(a, goal, plan["failed_gain_bracket"]) for a, goal in enumerate(tangent_target)]
    transverse = [tangent[0], solve(1, transverse_target, plan["failed_gain_bracket"])]
    witnesses = []
    for fraction in plan["failure_fractions"]:
        desired = (center[0] - fraction * tangent_target[0]) / (1 - fraction)
        witnesses.append(solve(0, desired, plan["witness_gain_bracket"]))
    return {"tangent_failed_gains": tangent, "transverse_failed_gains": transverse, "witness_gains": witnesses,
            "tangent_target": tangent_target, "transverse_second_mode_target": transverse_target,
            "anchor_first_difference": first, "anchor_second_difference": second, "signed_curvature": curvature}


def evaluate(read, design, plan):
    anchor = read([plan["anchor_gain"]] * 2)
    tangent = read(design["tangent_failed_gains"])
    transverse = read(design["transverse_failed_gains"])
    stable, near, across = map(means, (anchor, tangent, transverse))
    if not all(0 < q < p < 1 and 0 < r < p
               for q, r, p in zip(near, across, stable, strict=True)):
        raise ValueError("failed response leaves the registered support or gain ordering")
    rows = []
    for gain, fraction in zip(design["witness_gains"], plan["failure_fractions"], strict=True):
        witness = read([gain] * 2)
        models = {label: information_witness(radial_mixture(means(witness), law, fraction),
                                              stable, plan["transcript_tv_budget"])
                  for label, law in (("tangent", near), ("transverse", across))}
        rows.append({"fraction": fraction, "restored_witness": witness, **models})

    def exponent(label):
        start, end = rows[0], rows[-1]
        x, y = (row[label]["distance_sup"] * (1 - row["fraction"] if label == "tangent" else 1)
                for row in (start, end))
        return log(y / x) / log(end["fraction"] / start["fraction"])

    return {"anchor": anchor, "tangent_failure": tangent, "transverse_failure": transverse,
            "finite_exponents": {label: exponent(label) for label in ("tangent", "transverse")}, "pairs": rows}


def assess(data, calibration, plan):
    near, across = (data["finite_exponents"][case] for case in ("tangent", "transverse"))
    return {
        "tangent_exponent": plan["tangent_exponent_range"][0] <= near <= plan["tangent_exponent_range"][1],
        "transverse_exponent": plan["transverse_exponent_range"][0] <= across <= plan["transverse_exponent_range"][1],
        "smaller_tangent_residual": all(row["tangent"]["distance_sup"] <= plan["maximum_tangent_to_transverse_residual"]
                                        * row["transverse"]["distance_sup"] for row in data["pairs"]),
        "longer_tangent_horizon": all(row["tangent"]["pinsker_horizon"] >= plan["minimum_witness_horizon_ratio"]
                                      * row["transverse"]["pinsker_horizon"] for row in data["pairs"]),
        "residual_forecasts": all(abs(row[key]["distance_sup"] - predicted[key]["distance_sup"])
                                  <= max(plan["residual_forecast_absolute_tolerance"],
                                         plan["residual_forecast_relative_tolerance"] * predicted[key]["distance_sup"])
                                  for row, predicted in zip(data["pairs"], calibration["pairs"], strict=True)
                                  for key in ("tangent", "transverse")),
    }


def run_split(plan, contract, inherited, plants, split, calibration=None):
    outcome = {}
    for name, plant in plants.items():
        previous = None if calibration is None else calibration["plants"][name]
        if previous and "failure" in previous:
            outcome[name] = previous
            continue
        try:
            read = response_model(name, plant, contract[name], inherited, plan, split)
            design = fit_design(read, plan) if previous is None else previous["design"]
            row = {"design": design, **evaluate(read, design, plan)}
            if previous is not None:
                gates = assess(row, previous, plan)
                row.update({"gates": gates, "accepted": all(gates.values())})
            outcome[name] = row
        except ValueError as error:
            outcome[name] = {"failure": str(error)}
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", required=True, type=Path)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    inherited = pinned(plan["physical_sources"])
    contract = pinned(inherited["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    check_replay(radial_mixture([0.75, 0.5], [0.25, 0.25], 0.5), [0.5, 0.375], "two-coordinate mixture")
    check_replay(information_witness([0.75, 0.5], [0.5, 0.5], 0.25)["worst_chi_square"],
                 0.25, "Bernoulli chi-square")
    if args.stage in ("calibrate", "verify"):
        trained = run_split(plan, contract, inherited, plants, "calibration")
        fresh = round_report({"protocol_sha256": digest, "plants": trained})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, fresh)
            return
    frozen = CALIBRATION.read_bytes()
    calibration = read_json(frozen)
    check_replay(calibration["protocol_sha256"], digest, "physical geometry protocol hash")
    if args.stage == "verify":
        check_replay(calibration, fresh, "physical geometry calibration")
    result = run_split(plan, contract, inherited, plants, "validation", calibration)
    report = round_report({"calibration_sha256": sha256(frozen).hexdigest(), "plants": result})
    if args.stage == "verify":
        check_replay(read_json(REPORT.read_bytes()), report, "physical geometry holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in result.items()})


if __name__ == "__main__":
    main()
