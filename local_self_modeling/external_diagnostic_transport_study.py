"""Test whether live randomized diagnostics transfer to a fresh-state deployment."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from .evidence import check_replay
from .external_diagnostic_carryover_study import simulator
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_safe_action_bit_transfer_study import read_laws
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-diagnostic-transport.json"
CALIBRATION = ROOT / "results/external-diagnostic-transport-calibration.json"
REPORT = ROOT / "results/external-diagnostic-transport.json"


def majority_error(votes, n):
    count = 2 * sum(votes)
    return Fraction(1) if count < n else Fraction(1, 2) if count == n else Fraction(0)


def vote_controls(plan):
    results = []
    for ratio, n in product(plan["short_margins"], plan["short_lengths"]):
        margin = Fraction(*ratio)
        floor = (1 + margin) / 2
        independent = dependent = Fraction()
        for word in product((0, 1), repeat=n):
            f0 = f1 = Fraction(1)
            for t, vote in enumerate(word):
                conditional = floor if t == 0 or word[t - 1] else (1 + floor) / 2
                f0 *= floor if vote else 1 - floor
                f1 *= conditional if vote else 1 - conditional
            contribution = majority_error(word, n)
            independent += f0 * contribution
            dependent += f1 * contribution
        catalogue = [comb(n, k) * floor**k * (1 - floor)**(n - k) for k in range(n + 1)]
        check_replay(independent, sum(p * majority_error((1,) * k, n) for k, p in enumerate(catalogue)),
                     "independent binomial coupling is exact")
        check_replay(dependent <= independent, True, "dependent choices respect the binomial majority bound")
        results.append({"margin": str(margin), "n": n, "exact_bound": str(independent),
                        "history_dependent_error": str(dependent)})
    return results


def fresh_laws(simulate, offsets):
    start, run, receipt = simulate
    return {route: [receipt(run(route, start(offset))[0]) for offset in offsets] for route in ("high", "low")}


def deployed_contrast(laws):
    return mean(laws["high"]) - mean(laws["low"])


def path_data(simulate, pool, jobs, offsets, weight, deployment, reference):
    start, run, receipt = simulate
    index, choices, uniforms, tie = jobs
    oracle, routes, receipts = [], [], []
    invalid = []
    terminal = None
    for t, (pick, action, u) in enumerate(zip(index, choices, uniforms, strict=True)):
        fresh = start(offsets[pick])
        current = fresh if terminal is None or weight == 0 else (1 - weight) * fresh + weight * terminal
        potentials = []
        for name in ("high", "low"):
            try:
                data, end = run(name, current)
                potentials.append((receipt(data), np.asarray(end)))
            except ValueError as error:
                invalid.append({"step": t + 1, "route": name, "initial": list(map(float, current)), "reason": str(error)})
        if invalid:
            break
        alternative, control = potentials
        if weight == 0:
            check_replay(max(abs(potentials[z][0] - reference[route][pick]) for z, route in enumerate(pool)) < 1e-12,
                         True, "zero-weight continuous trajectory agrees with independent fresh read")
        y = int(u < potentials[action][0])
        terminal = potentials[action][1]
        oracle.append(float(alternative[0] - control[0]))
        routes.append(int(action))
        receipts.append(y)

    signed = sum((1 - 2 * a) * (2*y - 1) for a, y in zip(routes, receipts, strict=True))
    agreeing = sum(a != y for a, y in zip(routes, receipts, strict=True))
    check_replay(signed, 2 * agreeing - len(routes), "agreement count matches adjusted signed outcomes")
    observed = len(routes)
    return {"completed_steps": observed, "invalid": invalid, "routes": "".join(map(str, routes)),
            "receipts": "".join(map(str, receipts)), "votes_for_high": agreeing,
            "selected_high": None if invalid else signed > 0 or (signed == 0 and bool(tie)),
            "oracle_contrasts": oracle, "first_group_contrast": oracle[0] if oracle else None,
            "average_live_contrast": mean(oracle) if oracle else None,
            "shift_from_fresh": mean(oracle) - deployment if oracle else None}


def random_paths(plan, split, plant_index, offsets):
    rng = np.random.default_rng(np.random.SeedSequence([plan[f"{split}_seed"], plant_index]))
    jobs = []
    for _ in range(plan["path_count"]):
        horizon = plan["path_length"]
        jobs.append((rng.integers(len(offsets), size=horizon), rng.integers(2, size=horizon),
                     rng.random(horizon), rng.integers(2)))
    return jobs


def run_split(plan, source, contract, plants, split, forecasts=None):
    collection = {}
    for plant_index, (name, plant) in enumerate(plants.items()):
        simulated = simulator(name, plant, contract[name], source, plan, split)
        offsets = plan[f"{split}_offsets"]
        independent = read_laws(name, plant, contract[name], source, offsets, split,
                                {**plan, "high_gain": plan["gains"]["high"], "low_healthy_gain": plan["gains"]["low"]})
        learning = {"high": independent["high"], "low": independent["weak"]}
        deployment = learning if forecasts is None else fresh_laws(simulated, plan["deployment_offsets"])
        target = deployed_contrast(deployment)
        jobs = random_paths(plan, split, plant_index, offsets)
        conditions = {}
        for weight in plan["carry_weights"]:
            rows = [path_data(simulated, ("high", "low"), job, offsets, weight, target, learning) for job in jobs]
            complete = [row for row in rows if not row["invalid"]]
            minimum = min((min(row["oracle_contrasts"]) for row in complete), default=None)
            maximum = max((max(row["oracle_contrasts"]) for row in complete), default=None)
            shift = max((abs(row["shift_from_fresh"]) for row in complete), default=None)
            stat = {"paths": rows, "completed_paths": len(complete), "chosen_high": sum(row["selected_high"] for row in complete),
                    "minimum_group_contrast": minimum, "maximum_group_contrast": maximum,
                    "largest_complete_path_shift": shift}
            if forecasts is None:
                stat["frozen_shift_bound"] = shift + plan["forecast_slack"] if len(complete) == len(rows) else None
            else:
                frozen = forecasts[name]["carry_weights"][str(weight)]["frozen_shift_bound"]
                if frozen is not None:
                    stat["gates"] = {"all_rows_complete": len(complete) == len(rows),
                                     "frozen_shift_bound": shift is not None and shift <= frozen}
            conditions[str(weight)] = stat
        collection[name] = {"learning_fresh_laws": learning, "deployment_fresh_laws": deployment, "deployment_contrast": target,
                            "carry_weights": conditions}
    return collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    source = pinned(plan["physical_source"])
    contract = pinned(source["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage != "validate":
        forecast = round_report({"protocol_sha256": digest, "exact_vote_controls": vote_controls(plan),
                                 "plants": run_split(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, forecast)
            print_tables(forecast)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "frozen diagnostic transport")
    if args.stage == "verify":
        check_replay(forecast, frozen, "diagnostic transport calibration")
    result = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_calibration).hexdigest(),
                           "plants": run_split(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(result, read_json(REPORT.read_bytes()), "diagnostic transport holdout")
    else:
        write_frozen(REPORT, result)
    print_tables(result)


def print_tables(report):
    for name, plant in report["plants"].items():
        print(name, "target", plant["deployment_contrast"])
        for weight, row in plant["carry_weights"].items():
            print(weight, row["completed_paths"], row["chosen_high"],
                  row["minimum_group_contrast"], row["maximum_group_contrast"], row["largest_complete_path_shift"],
                  row.get("gates"))


if __name__ == "__main__":
    main()
