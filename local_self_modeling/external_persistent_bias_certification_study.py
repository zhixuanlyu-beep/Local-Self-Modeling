"""Test whether differential sensing removes a persistent hidden comparator bias."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import comb, log, prod
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_equal_rate_certification_study import bit_probabilities, fit_sensor
from .external_feedback_study import load_plants, round_report
from .external_random_clock_equal_rate_study import physical_progress
from .external_shared_disturbance_certification_study import PLAN as SOURCE_PLAN
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-persistent-bias-certification"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def sensor_probabilities(progress, sensor, source, plan):
    bias = sensor["sigma"] * plan["half_bias_gap_fraction"] / source["relative_sensor_sigma"]
    by_sign = [bit_probabilities(progress, {**sensor, "centroid": sensor["centroid"] + direction * bias}, source)["mean"]
               for direction in (-1, 1)]
    return [[by_sign[sign][state] for sign in range(2)] for state in range(2)]


def pair_law(p, q):
    return [(1 - p) * (1 - q), p * (1 - q) + q * (1 - p), p * q]


def kl(null, live):
    return sum(q * log(q / p) for p, q in zip(null, live, strict=True))


def pair_counts(n, probabilities):
    result = np.zeros((n + 1, n + 1))
    result[0, 0] = 1.
    for b in range(n):
        old = result[:b + 1, :b + 1].copy()
        result[:b + 2, :b + 2] = 0.
        result[1:b + 2, :b + 1] += probabilities[0] * old
        result[:b + 1, :b + 1] += probabilities[1] * old
        result[:b + 1, 1:b + 2] += probabilities[2] * old
    return result


def ordinary_counts(n, p_by_sign, initial, flip):
    masses = np.array([[1 - initial], [initial]])
    emissions = [pair_law(p, p) for p in p_by_sign]
    for b in range(n):
        first, second = np.stack([np.convolve(mass, emission)
                                  for mass, emission in zip(masses, emissions, strict=True)])
        if b < n - 1:
            masses = np.stack(((1 - flip) * first + flip * second, (1 - flip) * second + flip * first))
        else:
            return first + second
    raise ValueError("The horizon must contain at least one pair")


def ordered_test(null, live, risk):
    decisions = np.zeros(null.shape)
    by_score = defaultdict(list)
    for cell in np.ndindex(null.shape):
        if null[cell] > 0:
            by_score[round(log(live[cell] / null[cell]), 10)].append(cell)
    available = risk
    for likelihood in sorted(by_score, reverse=True):
        band = by_score[likelihood]
        weight = sum(null[cell] for cell in band)
        chance = min(1., available / weight)
        for cell in band:
            decisions[cell] = chance
        available -= chance * weight
        if available <= 1e-15:
            break
    check_replay(abs(float(np.sum(decisions * null)) - risk) < 1e-12, True, "calibration randomized false risk")
    return decisions.tolist()


def direct_short(p_by_sign, initial, flip):
    n = 3
    direct = np.zeros(2 * n + 1)
    for signs in product(range(2), repeat=n):
        sign_mass = (1 - initial, initial)[signs[0]]
        sign_mass *= prod(flip if before != after else 1 - flip for before, after in zip(signs, signs[1:]))
        for observations in product(range(3), repeat=n):
            likelihood = prod(comb(2, x) * p_by_sign[z]**x * (1 - p_by_sign[z])**(2 - x)
                              for z, x in zip(signs, observations, strict=True))
            direct[sum(observations)] += sign_mass * likelihood
    expected = ordinary_counts(n, p_by_sign, initial, flip)
    check_replay(bool(np.allclose(expected, direct, rtol=0, atol=1e-12)), True, "direct hidden bias path enumeration")
    direct_pair = np.zeros((n + 1, n + 1))
    pair = pair_law(*p_by_sign)
    for observations in product(range(3), repeat=n):
        direct_pair[observations.count(0), observations.count(2)] += prod(pair[x] for x in observations)
    check_replay(bool(np.allclose(pair_counts(n, pair), direct_pair, rtol=0, atol=1e-12)), True, "direct paired path enumeration")


def alias_bounds(n, p_null, p_live, initial, flip, risk):
    # Failed negative bias and restored positive bias are the two ambiguous branches.
    q0, q1 = 1 - initial, initial
    w = min(q0, q1) * (1 - flip)**(n - 1)
    trial_count = 2 * n
    mass = [[comb(trial_count, x) * p**x * (1 - p)**(trial_count - x) for x in range(trial_count + 1)]
            for p in (p_null, p_live)]
    tv = sum(abs(a - b) for a, b in zip(*mass, strict=True)) / 2
    coupling = 1 - (1 - abs(p_null - p_live))**trial_count
    check_replay(tv <= coupling + 1e-12, True, "finite ordinary transcript TV coupling")
    return {"common_branch_weight": w, "conditional_total_variation": tv, "coupling_tv_upper": coupling,
            "power_upper_at_false_budget": min(1., risk + 1 - w * (1 - tv))}


def freeze_tests(n, paired, probabilities, plan):
    pair_distribution = [pair_counts(n, row) for row in paired]
    ordinary_distribution = [ordinary_counts(n, p, plan["initial_positive_bias_probability"], 0.5)
                             for p in probabilities]
    budget = plan["calibration_false_budget"]
    return {"differential": ordered_test(*pair_distribution, budget),
            "ordinary_iid": ordered_test(*ordinary_distribution, budget)}


def evaluate(n, paired, probabilities, tests, plan):
    initial = plan["initial_positive_bias_probability"]
    from_pairs = [float(np.sum(np.asarray(tests["differential"]) * pair_counts(n, p))) for p in paired]
    broken = pair_law(probabilities[0][0], probabilities[0][0])
    bad_pair = float(np.sum(np.asarray(tests["differential"]) * pair_counts(n, broken)))
    observations = {}
    for flip in plan["switch_probabilities"]:
        masses = [ordinary_counts(n, world, initial, flip) for world in probabilities]
        measured = [float(np.sum(np.asarray(tests["ordinary_iid"]) * mass)) for mass in masses]
        upper = alias_bounds(n, probabilities[0][0], probabilities[1][1], initial, flip, plan["heldout_false_budget"])
        observations[str(flip)] = {"ordinary_iid_false": measured[0], "ordinary_iid_power": measured[1], **upper}
    return {"paired_false": from_pairs[0], "paired_power": from_pairs[1], "broken_pair_false": bad_pair,
            "ordinary_controls": observations}


def statistics(probabilities):
    stable = [pair_law(*row) for row in probabilities]
    invariance = [sum(abs(a - b) for a, b in zip(pair_law(*row), pair_law(*reversed(row)), strict=True)) / 2
                  for row in probabilities]
    marginal = [(1 - (p + q) / 2, (p + q) / 2) for p, q in probabilities]
    return stable, {"pair_laws": stable, "paired_sign_tv": invariance, "paired_kl": kl(*stable),
                    "single_receipt_marginal_kl": kl(*marginal)}


def run(plan, source, contract, plants, *, frozen=None):
    protocol = {**source, "calibration_offsets": plan["calibration_offsets"],
                "validation_offsets": plan["validation_offsets"]}
    training = frozen is None
    result = {}
    for name, plant in plants.items():
        bank = {} if training else frozen["plants"][name]
        if "failure" in bank:
            result[name] = {"failure": bank["failure"]}
            continue
        try:
            observations = physical_progress(name, plant, contract[name], protocol, "calibration" if training else "validation")
            progress = observations["payload"]
            sensor = fit_sensor(progress, source) if training else bank["sensor"]
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        probabilities = sensor_probabilities(progress, sensor, source, plan)
        paired, info = statistics(probabilities)
        initial = plan["initial_positive_bias_probability"]
        for p in probabilities:
            direct_short(p, initial, 0.005)
        horizons = {}
        for n in plan["block_horizons"]:
            key = str(n)
            tests = freeze_tests(n, paired, probabilities, plan) if training else bank["horizons"][key]["tests"]
            row = evaluate(n, paired, probabilities, tests, plan)
            horizons[key] = {**row, "tests": tests} if training else row
        result[name] = {"sensor": sensor, "progress": progress, "positive_read_by_sign": probabilities,
                        "information": info, "horizons": horizons}
        if training:
            continue
        largest = str(max(plan["block_horizons"]))
        locked, current = bank["horizons"][largest], horizons[largest]
        cutoffs = plan["acceptance"]
        gates = {
            "one_step_marginal_information": info["single_receipt_marginal_kl"] >= cutoffs["minimum_single_receipt_marginal_kl"],
            "paired_information": info["paired_kl"] >= cutoffs["minimum_paired_kl"],
            "paired_sign_invariance": max(info["paired_sign_tv"]) <= cutoffs["maximum_paired_sign_tv"],
            "paired_false_risk": current["paired_false"] <= plan["heldout_false_budget"],
            "paired_power": current["paired_power"] >= cutoffs["minimum_paired_power"],
            "paired_prediction": max(abs(current[key] - locked[key]) for key in ("paired_power", "paired_false")) <= cutoffs["maximum_paired_forecast_error"],
            "ordinary_slow_switch_limit": current["ordinary_controls"]["0.005"]["power_upper_at_false_budget"] <= cutoffs["maximum_slow_switch_alias_power"],
            "iid_false_risk_failure": current["ordinary_controls"]["0"]["ordinary_iid_false"] >= cutoffs["minimum_wrong_iid_false_risk"],
            "within_pair_change_failure": current["broken_pair_false"] >= cutoffs["minimum_broken_pair_false_risk"],
        }
        result[name].update({"gates": gates, "accepted": all(gates.values())})
    return round_report(result)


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
        trained = {"protocol_sha256": digest, "plants": run(plan, source, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, trained)
            print({name: {n: (r["paired_false"], r["paired_power"]) for n, r in row.get("horizons", {}).items()}
                   for name, row in trained["plants"].items()})
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "persistent bias freeze")
    if args.stage == "verify":
        check_replay(trained, frozen, "persistent bias calibration replay")
    validation = {"calibration_sha256": sha256(frozen_raw).hexdigest(),
                  "plants": run(plan, source, contract, plants, frozen=frozen)}
    if args.stage == "verify":
        check_replay(validation, read_json(REPORT.read_bytes()), "persistent bias validation")
    else:
        write_frozen(REPORT, validation)
    print({name: row.get("gates", row.get("failure")) for name, row in validation["plants"].items()})


if __name__ == "__main__":
    main()
