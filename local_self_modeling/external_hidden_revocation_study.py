"""Replay hidden persistent failures on simulator-derived completion laws."""

import argparse
from hashlib import sha256
from itertools import product
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_event_time_study import event_distributions, trace_reads
from .external_feedback_study import load_plants, round_report
from .hardware_bearing_study import write_frozen
from .hidden_revocation_study import qualifies
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-hidden-revocation.json"
CALIBRATION = ROOT / "results/external-hidden-revocation-calibration.json"
REPORT = ROOT / "results/external-hidden-revocation.json"
TOLERANCE = 2e-12


def pinned(entry):
    data = (ROOT / entry["file"]).read_bytes()
    check_replay(sha256(data).hexdigest(), entry["sha256"], entry["file"])
    return read_json(data)


def plant_laws(name, plant, contract, plan, split):
    sources = plan["plants"][name]
    clock = pinned(sources["clock_protocol"])["plants"][name]
    design = {"plants": {name: clock}, f"{split}_offsets": plan[f"{split}_offsets"]}
    source = pinned(sources["sensor_calibration"])["plants"][name]
    reads = trace_reads(name, plant, contract[name], design, split)
    bins = event_distributions(reads, source["sensors"])
    before = plan["event_cutoff_index"] + 1
    early = np.asarray(bins)[..., :before].sum(axis=-1)
    return clock, reads, bins, early


def freeze_envelope(failed, restored, plan):
    q = ceil((max(failed) + plan["offset_margin"]) * 10**12) / 10**12
    p = np.floor((min(restored) - plan["offset_margin"]) * 10**12) / 10**12
    if not 0 < q < 0.5 < p < 1:
        raise ValueError("early-completion probabilities do not separate at one half")
    u = sqrt((1 - q) / q)
    gamma_f = q * u + (1 - q) / u
    gamma_r = p / u + (1 - p) * u
    if not max(gamma_f, gamma_r) < 1:
        raise ValueError("frozen moment bound does not contract")
    log_target = log(plan["miss_budget"] * (1 - gamma_r))
    minimum = max(2, ceil(log_target / log(gamma_r)))
    return {"failed_upper": q, "restored_lower": float(p), "moment_tilt": u, "gamma_failed": gamma_f,
            "gamma_restored": gamma_r, "minimum_suffix": minimum}


def reverse_table(horizon, minimum, fail, live):
    # Row number is the number of failed samples before the restored samples
    # when reading backwards from the private examination.
    mass = np.zeros((horizon + 1, 2 * horizon + 1))
    mass[:, horizon] = 1.0
    probability = np.ones((horizon + 1, horizon + 1))
    lags = np.arange(horizon + 1)
    for size in range(1, horizon + 1):
        positive = np.where(lags >= size, fail, live)[:, None]
        new = np.zeros_like(mass)
        new[:, 1:] = positive * mass[:, :-1]
        new[:, :-1] += (1 - positive) * mass[:, 1:]
        if size >= minimum:
            new[:, :horizon] = 0
        mass = new
        probability[:, size] = mass.sum(axis=1)
    return probability


def check_short_paths(fail, live, control):
    horizon, minimum = control["horizon"], control["minimum_suffix"]
    matrix = reverse_table(horizon, minimum, fail, live)
    cases = 0
    for tick in range(minimum, horizon + 1):
        for lag in range(tick + 1):
            total = 0.0
            for path in product((1, -1), repeat=tick):
                if not qualifies(path, minimum):
                    continue
                mass = 1.0
                for index, bit in enumerate(path):
                    positive = fail if index >= tick - lag else live
                    mass *= positive if bit == 1 else 1 - positive
                total += mass
            check_replay(abs(total - float(matrix[lag, tick])) <= TOLERANCE, True, "direct forward completion paths")
            cases += 1
    return cases


def halfway_full_history(horizon, minimum, fail, live):
    crash = horizon // 2 + 1
    mass = np.ones(1)
    wrong = 0.0
    for tick in range(1, horizon + 1):
        positive = fail if tick >= crash else live
        new = np.zeros(tick + 1)
        new[:-1] = (1 - positive) * mass
        new[1:] += positive * mass
        mass = new
        if tick >= max(crash, minimum):
            wrong += mass[(tick + 1) // 2:].sum()
    return float(wrong / (horizon - minimum + 1))


def finite_risks(fail, live, frozen, clock, plan):
    minimum = frozen["minimum_suffix"]
    if minimum > min(plan["horizons"]):
        raise ValueError("minimum stable suffix exceeds a registered examination horizon")
    table = reverse_table(max(plan["horizons"]), minimum, fail, live)
    result = {}
    for horizon in plan["horizons"]:
        starts = np.arange(1, horizon + 1)[:, None]
        checks = np.arange(minimum, horizon + 1)
        lag = checks[None, :] - starts + 1
        risk = (table[np.maximum(0, lag), checks] * (lag >= 1)).mean(axis=1)
        gamma = frozen["gamma_failed"]
        bound = min(1.0, (minimum - 1 + sum(gamma**j for j in range(minimum, horizon + 1)))
                    / (horizon - minimum + 1))
        result[str(horizon)] = {
            "stable_power": float(table[0, checks].mean()),
            "worst_private_risk": float(risk.max()),
            "private_risk_by_crash": risk.tolist(),
            "maximizing_crash": (np.flatnonzero(np.abs(risk - risk.max()) <= TOLERANCE) + 1).tolist(),
            "revealed_time_risk": float(table[1, checks].mean()),
            "midpoint_full_history_risk": halfway_full_history(horizon, minimum, fail, live),
            "geometric_risk_bound": bound,
            "guaranteed_seconds": horizon * clock["cap"] * clock["clock_seconds"],
        }
    return result


def instance(mode_laws, envelope, clock, plan):
    fail, live = map(float, mode_laws.mean(axis=1))
    return {
        "failed_early": fail, "restored_early": live,
        "short_path_checks": check_short_paths(fail, live, plan["exhaustive_control"]),
        "horizons": finite_risks(fail, live, envelope, clock, plan),
    }


def assess(mode_laws, prediction, outcome, plan):
    env = prediction["envelope"]
    measured, forecast = outcome["horizons"], prediction["horizons"]
    ratio = plan["risk_drop_ratio_64_to_256"]
    return {
        "held_out_offsets_in_frozen_envelope": (float(max(mode_laws[0])) <= env["failed_upper"]
                                              and float(min(mode_laws[1])) >= env["restored_lower"]),
        "stable_power": all(row["stable_power"] >= 1 - plan["miss_budget"] for row in measured.values()),
        "private_risk_forecast": all(
            abs(row["worst_private_risk"] - forecast[key]["worst_private_risk"])
            <= max(plan["absolute_forecast_slack"],
                   plan["maximum_relative_forecast_error"] * forecast[key]["worst_private_risk"])
            for key, row in measured.items()
        ),
        "large_horizon_risk": measured["256"]["worst_private_risk"] <= plan["maximum_256_risk"],
        "risk_decrease": measured["256"]["worst_private_risk"] <= ratio * measured["64"]["worst_private_risk"],
        "midpoint_old_evidence": all(row["midpoint_full_history_risk"] >= plan["minimum_midpoint_history_risk"]
                                    for key, row in measured.items() if int(key) >= 128),
        "time_leak": all(row["revealed_time_risk"] >= plan["minimum_release_leak_risk"] for row in measured.values()),
        "finite_geometric_bound": all(row["worst_private_risk"] <= row["geometric_risk_bound"] + TOLERANCE
                                      for row in measured.values()),
    }


def run_split(plan, contract, plants, split, calibration=None):
    report = {}
    for name, plant in plants.items():
        try:
            clock, reads, bins, early = plant_laws(name, plant, contract, plan, split)
        except ValueError as error:
            report[name] = {"failure": str(error)}
            continue
        results = []
        for mode, pair in enumerate(early):
            try:
                if calibration is None:
                    envelope = freeze_envelope(*pair, plan)
                    result = {"envelope": envelope, **instance(pair, envelope, clock, plan)}
                else:
                    prediction = calibration["plants"][name]["modes"][mode]
                    if "failure" in prediction:
                        results.append(prediction)
                        continue
                    result = instance(pair, prediction["envelope"], clock, plan)
                    gates = assess(pair, prediction, result, plan)
                    result.update({"gates": gates, "accepted": all(gates.values())})
            except ValueError as error:
                result = {"failure": str(error)}
            results.append(result)
        report[name] = {"clock": clock, "reads": reads, "bins": bins, "early_by_offset": early.tolist(), "modes": results}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    contract = pinned(plan["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        trained = run_split(plan, contract, plants, "calibration")
        fresh = round_report({"protocol_sha256": digest, "plants": trained})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, fresh)
            return
    frozen = CALIBRATION.read_bytes()
    calibration = read_json(frozen)
    check_replay(calibration["protocol_sha256"], digest, "external hidden revocation protocol")
    if args.stage == "verify":
        check_replay(fresh, calibration, "external hidden-revocation calibration replay")
    result = run_split(plan, contract, plants, "validation", calibration)
    report = round_report({"calibration_sha256": sha256(frozen).hexdigest(), "plants": result})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "external hidden-revocation holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: [row.get("gates", row.get("failure")) for row in plant["modes"]] if "modes" in plant else plant
           for name, plant in result.items()})


if __name__ == "__main__":
    main()
