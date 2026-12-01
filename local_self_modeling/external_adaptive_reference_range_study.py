"""Test a logarithmic reference search on two independently authored plant models."""

import argparse
from hashlib import sha256
from math import ceil, floor, log2
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom

from .evidence import check_replay
from .external_bias_amplitude_range_study import (
    CALIBRATION as AMPLITUDE_CALIBRATION, PLAN as AMPLITUDE_PLAN, fits_support, normalized,
)
from .external_feedback_study import load_plants, round_report
from .external_persistent_bias_certification_study import CALIBRATION as POLARITY_CALIBRATION, SOURCE_PLAN
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-adaptive-reference-range"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def design(cap, support, mix, plan):
    margin = support["outer"] + plan["comparison_margin_sigmas"]
    width = 6 * margin
    votes = plan["localization_vote_size"]
    p_good = mix / 2 + (1 - mix) * ndtr(plan["comparison_margin_sigmas"])
    vote_error = float(binom.cdf(votes // 2, votes, p_good))
    walk_good = 1 - 3 * vote_error
    if walk_good <= 0.5:
        raise ValueError("The frozen majority size does not make progress likely")
    trees, targets = [], [round(cap * factor, 11) for factor in plan["bias_fractions"]]
    for shift in (0., width / 3, 2 * width / 3):
        origin = shift + width * floor((-cap - shift) / width)
        cells = ceil((cap - origin) / width) + 1
        depth = ceil(log2(cells))
        steps = depth
        while binom.cdf((steps + depth + 1) // 2 - 1, steps, walk_good) > plan["localization_failure_budget"] / 3:
            steps += 1
        trees.append({"origin": origin, "depth": depth, "steps": steps})
        boundary = shift + width * round(-shift / width)
        if abs(boundary) <= cap:
            targets.append(round(boundary, 11))
    scan_radius = width / 2 + support["inner"] / 2
    groups = ceil(4 * scan_radius / support["inner"]) + 1
    gamma = (1 - mix) * (ndtr(support["inner"] / 2) - .5)
    repetitions = 1
    while True:
        decision = ceil(repetitions * (.5 + gamma / 2))
        wrong = 2 * groups * binom.sf(decision - 1, repetitions, .5)
        miss = 2 * binom.cdf(decision - 1, repetitions, .5 + gamma)
        if wrong + miss <= plan["confirmation_failure_budget"]:
            break
        repetitions += 1
    return round_report({
        "width": width, "comparison_margin": margin, "vote_error_bound": vote_error,
        "trees": trees, "biases": sorted(set(targets)), "scan_radius": scan_radius,
        "scan_points": groups, "confirmation_repetitions": repetitions,
        "confirmation_cutoff": decision, "confirmation_good_gap": float(gamma),
        "confirmation_error_bound": float(wrong + miss),
        "native_reads": 3 * votes * sum(tree["steps"] for tree in trees) + 2 * groups * repetitions,
    })


def locate(tree, width, votes, batch, trials):
    node = np.ones(trials, dtype=int)
    tail = np.zeros(trials, dtype=int)
    leaves = 1 << tree["depth"]
    for _ in range(tree["steps"]):
        depth = np.floor(np.log2(node)).astype(int)
        cells = np.left_shift(1, tree["depth"] - depth)
        first = (node - np.left_shift(1, depth)) * cells
        left = tree["origin"] + width * first
        right = left + width * cells
        boundaries = np.column_stack((left, right, (left + right) / 2))
        left_vote, right_vote, central = (batch(boundaries, 1, votes) > votes // 2).T
        inside = left_vote & ~right_vote
        at_leaf = node >= leaves
        down = inside & ~at_leaf
        up = ~inside & (tail == 0)
        node = np.where(down, 2 * node + central, np.where(up, np.maximum(1, node // 2), node))
        tail = np.where(at_leaf & inside, tail + 1, np.maximum(0, tail - (~inside)))
    depth = np.floor(np.log2(node)).astype(int)
    cells = np.left_shift(1, tree["depth"] - depth)
    first = (node - np.left_shift(1, depth)) * cells
    return tree["origin"] + width * (first + cells / 2)


def confirm(center, learned, batch):
    scan = center[:, None] + np.linspace(-learned["scan_radius"], learned["scan_radius"], learned["scan_points"])
    r, k = learned["confirmation_repetitions"], learned["confirmation_cutoff"]
    plus, minus = batch(scan, 1, r), batch(scan, -1, r)
    restored = np.any((plus >= k) & (minus <= r - k), axis=1)
    failed = np.any((minus >= k) & (plus <= r - k), axis=1)
    return np.where(restored == failed, -1, restored.astype(int))


def comparator(points, bias, mix, rng):
    observed = np.asarray(points)

    def batch(thresholds, polarity, repetitions):
        probabilities = mix / 2 + (1 - mix) * ndtr(
            bias + polarity * observed - thresholds[..., None]
        ).mean(axis=-1)
        return rng.binomial(repetitions, probabilities)

    return batch


def geometry_check(learned, votes):
    width = learned["width"]
    targets = np.array(learned["biases"])

    def honest_comparison(thresholds, polarity, repetitions):
        return repetitions * (thresholds < targets[:, None])

    estimates = [locate(tree, width, votes, honest_comparison, len(targets)) for tree in learned["trees"]]
    median = np.median(estimates, axis=0)
    check_replay(bool(np.all(abs(median - targets) <= width / 2 + 1e-10)), True,
                 "noiseless geometry and boundary audit")


def experiment(points, learned, mix, plan, rng, *, jump=False):
    trials = plan["replicates_per_case"]
    votes = plan["localization_vote_size"]
    width = learned["width"]
    geometry_check(learned, votes)
    outcomes = {}
    for bias in learned["biases"]:
        outcomes[str(bias)] = []
        for truth, response in enumerate(points):
            current = comparator(response, bias, mix, rng)
            estimates = [locate(tree, width, votes, current, trials) for tree in learned["trees"]]
            center = np.median(estimates, axis=0)
            choice = confirm(center, learned, current)
            outcomes[str(bias)].append({
                "correct": int(np.count_nonzero(choice == truth)),
                "incorrect": int(np.count_nonzero(choice == 1 - truth)),
                "abstained": int(np.count_nonzero(choice == -1)),
                "localized": int(np.count_nonzero(abs(center - bias) <= width / 2 + 1e-10)),
            })
    shifted = []
    if jump:
        for response in points:
            initial = comparator(response, -64, mix, rng)
            estimates = [locate(tree, width, votes, initial, trials) for tree in learned["trees"]]
            after = comparator(response, 64, mix, rng)
            choice = confirm(np.median(estimates, axis=0), learned, after)
            shifted.append(int(np.count_nonzero(choice == -1)))
    return {"cases": outcomes, "post_localization_jump_abstentions": shifted,
            "worst_correct_fraction": min(cell["correct"] / trials for pair in outcomes.values() for cell in pair)}


def run(plan, source, amplitude, polarity, contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    cap_keys = [str(n) for n in plan["bias_caps_in_sensor_sigmas"]]
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        src = amplitude["plants"][name]
        if "failure" in src:
            result[name] = {"failure": src["failure"]}
            continue
        sensor = polarity["plants"][name]["sensor"]
        try:
            progress = src["progress"] if training else physical_progress(name, plant, contract[name], physical, "validation")["payload"]
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        support = src["normalized_support"]
        points = normalized(progress, sensor)
        mix = source["receipt_randomization"]
        rng = np.random.default_rng(seed + index)
        ranges = {}
        learned = {}
        for cap, label in zip(plan["bias_caps_in_sensor_sigmas"], cap_keys, strict=True):
            learned[label] = design(cap, support, mix, plan) if training else frozen["plants"][name]["designs"][label]
            ranges[label] = experiment(points, learned[label], mix, plan, rng, jump=cap == 64)
        result[name] = {"progress": progress, "designs": learned, "ranges": ranges}
        if training:
            continue
        gate = plan["acceptance"]
        predictions = frozen["plants"][name]["ranges"]
        total_reads = [learned[label]["native_reads"] for label in cap_keys]
        discrepancy = max(abs(ranges[label]["worst_correct_fraction"] - predictions[label]["worst_correct_fraction"])
                          for label in cap_keys)
        checks = {
            "frozen_response_support": fits_support(points, support),
            "all_cases_correct": min(row["worst_correct_fraction"] for row in ranges.values()) >= gate["minimum_case_correct_fraction"],
            "worst_case_forecast": discrepancy <= gate["maximum_worst_case_forecast_error"],
            "query_budget": total_reads[-1] <= gate["maximum_reads_at_largest_cap"],
            "query_budget_growth": total_reads[-1] / total_reads[0] <= gate["maximum_reads_ratio_largest_to_smallest_cap"],
            "censor_after_jump": min(ranges["64"]["post_localization_jump_abstentions"]) / plan["replicates_per_case"]
                                 >= gate["minimum_post_localization_jump_abstention"],
        }
        result[name].update(gates=checks, accepted=all(checks.values()))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    parent_raw = AMPLITUDE_PLAN.read_bytes()
    parent = read_json(parent_raw)
    amp_raw, polarity_raw = AMPLITUDE_CALIBRATION.read_bytes(), POLARITY_CALIBRATION.read_bytes()
    check_replay(sha256(amp_raw).hexdigest(), plan["amplitude_calibration_sha256"], "amplitude support freeze")
    check_replay(sha256(polarity_raw).hexdigest(), parent["source_calibration_sha256"], "polarity sensor freeze")
    amplitude, polarity = read_json(amp_raw), read_json(polarity_raw)
    check_replay(amplitude["protocol_sha256"], sha256(parent_raw).hexdigest(), "amplitude protocol")
    source = read_json(SOURCE_PLAN.read_bytes())
    contract_raw = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), source["plant_contract_sha256"], "plant contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(plan, source, amplitude, polarity, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: {cap: row["native_reads"] for cap, row in plant["designs"].items()}
                   for name, plant in rebuilt["plants"].items()})
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "adaptive reference protocol")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "adaptive reference frozen replay")
    report = {"calibration_sha256": sha256(frozen_raw).hexdigest(),
              "plants": run(plan, source, amplitude, polarity, contract, plants, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "adaptive reference holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
