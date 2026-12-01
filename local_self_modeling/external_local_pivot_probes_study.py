"""Verify two-stage adaptive probing for general Boolean action rules."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_adaptive_probe_exponent_study import (
    design, finite_bound, fixed_lower, integer_shares, risks_rate,
)
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-local-pivot-probes.json"
CALIBRATION = ROOT / "results/external-local-pivot-probes-calibration.json"
REPORT = ROOT / "results/external-local-pivot-probes.json"


def task_table(name, size):
    words = range(1 << size)
    if name == "all":
        return [word == len(words) - 1 for word in words]
    if name == "parity":
        return [bool(word.bit_count() % 2) for word in words]
    if name == "majority":
        return [word.bit_count() * 2 > size for word in words]
    check_replay((name, size), ("selector", 3), "registered selector has three inputs")
    return [bool(word & (1 if word & 4 else 2)) for word in words]


def pivot_indices(table, word, size):
    return [i for i in range(size) if table[word] != table[word ^ (1 << i)]]


def structural_check():
    orders = tuple(permutations((1, 2, 3))) + ((1, 1, 1),)
    cases = errors = 0
    for task in range(256):
        table = [bool(task & (1 << word)) for word in range(8)]
        for pilot, truth in product(range(8), repeat=2):
            eligible = pivot_indices(table, pilot, 3)
            for ranks in orders:
                chosen = min(eligible, key=lambda i: (ranks[i], i)) if eligible else None
                decisions = (pilot,) if chosen is None else (pilot, pilot ^ (1 << chosen))
                for updated in decisions:
                    cases += 1
                    if table[updated] == table[truth]:
                        continue
                    errors += 1
                    confirmed_wrong = chosen is not None and bool((truth ^ updated) & (1 << chosen))
                    signed = [-rank if (truth ^ pilot) & (1 << i) else rank for i, rank in enumerate(ranks)]
                    inconsistent_pair = any(a + b <= 0 for a, b in combinations(signed, 2))
                    check_replay(confirmed_wrong or inconsistent_pair, True, "Boolean pivotal error event")
    return {"truth_tables": 256, "checked_branches": cases, "error_branches": errors}


def risk_table(counts, follow, weights, strengths, task):
    n = len(counts)
    pilot = np.indices(tuple(k + 1 for k in counts), sparse=True)
    scores = [2 * array - k for array, k in zip(pilot, counts, strict=True)]
    word = sum((score >= 0) * (1 << i) for i, score in enumerate(scores))
    table = np.array(task, dtype=bool)
    original = table[word]
    # A confidence tie retains the lowest index.
    winner = np.full(original.shape, -1)
    best = np.full(original.shape, np.inf)
    for i, (scale, score) in enumerate(zip(weights, scores, strict=True)):
        eligible = table[word ^ (1 << i)] != original
        improve = eligible & (scale * abs(score) < best)
        winner[improve] = i
        best = np.where(improve, scale * abs(score), best)
    choices = [winner == i for i in range(n)]
    actions = [(table[word | (1 << i)], table[word & ~(1 << i)]) for i in range(n)]
    risks = []
    for truth_word, wanted in enumerate(task):
        rates = [(1 + d * (1 if truth_word & (1 << i) else -1)) / 2 for i, d in enumerate(strengths)]
        error = np.where(winner < 0, original != wanted, 0.0)
        for i, (yes, no) in enumerate(actions):
            under = (counts[i] + follow + 1) // 2 - pilot[i] - 1
            negative = binom.cdf(under, follow, rates[i])
            positive = binom.sf(under, follow, rates[i])
            error += np.where(choices[i], (yes != wanted) * positive + (no != wanted) * negative, 0)
        for k, count, p in zip(pilot, counts, rates, strict=True):
            error *= binom.pmf(k, count, p)
        risks.append(float(np.sum(error)))
    return risks


def inverse_fixed_risks(counts, strengths, task):
    result = []
    for truth, desired in enumerate(task):
        probabilities = [float(binom.sf((n+1)//2 - 1, n, (1 + d * (1 if truth & (1 << i) else -1)) / 2))
                         for i, (n, d) in enumerate(zip(counts, strengths, strict=True))]
        result.append(sum(prod(p if word & (1 << i) else 1-p for i, p in enumerate(probabilities))
                          for word, answer in enumerate(task) if answer != desired))
    return result


def exact_receipt_check(case):
    ds = [Fraction(*p) for p in case["strengths"]]
    d = list(map(float, ds))
    n = len(d)
    task = task_table(case["task"], n)
    rule = design(d)
    *pilot, follow = integer_shares(case["horizon"], rule["pilot_shares"] + [rule["followup_share"]])
    table = risk_table(pilot, follow, rule["weights"], d, task)
    exact = []
    for truth, wanted in enumerate(task):
        law = [(1 + d * (1 if truth & (1 << i) else -1)) / 2 for i, d in enumerate(ds)]

        def words(p, count):
            return [(sum(bits), prod(p if bit == 1 else 1-p for bit in bits))
                    for bits in product((-1, 1), repeat=count)]

        stage1 = [words(p, count) for p, count in zip(law, pilot, strict=True)]
        stage2 = [words(p, follow) for p in law]
        value = Fraction(0)
        for records in product(*stage1):
            scores, mass = zip(*records, strict=True)
            pilot_word = sum((score >= 0) * (1 << i) for i, score in enumerate(scores))
            candidates = pivot_indices(task, pilot_word, n)
            weight = prod(mass)
            if not candidates:
                value += weight * (task[pilot_word] != wanted)
                continue
            choice = min(candidates, key=lambda i: (abs(scores[i]) * rule["weights"][i], i))
            other_bits = pilot_word & ~(1 << choice)
            for result, p in stage2[choice]:
                word = other_bits | ((scores[choice] + result >= 0) << choice)
                value += weight * p * (task[word] != wanted)
        exact.append(value)
    check_replay(max(abs(float(a)-b) for a, b in zip(exact, table, strict=True)) < 1e-12,
                 True, "independent exact receipt sequences")
    return {"task": case["task"], "pilot": pilot, "followup": follow,
            "by_world": list(map(str, exact)), "worst": str(max(exact))}


def run_split(plan, source, contract, plants, split, frozen=None):
    output = {}
    for name, plant in plants.items():
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        strengths = [abs(mean_contrast(cells[cell])) for cell in ("negative", "neutral", "positive")]
        rule = design(strengths) if frozen is None else frozen[name]["design"]
        tasks = {}
        for n in plan["physical_horizons"]:
            *pilot, follow = integer_shares(n, rule["pilot_shares"] + [rule["followup_share"]])
            fixed = integer_shares(n, rule["fixed_shares"])
            lower = fixed_lower(n, strengths)
            bound = finite_bound(pilot, follow, rule["weights"], strengths)
            reports = {}
            for key in plan["physical_tasks"]:
                function = task_table(key, len(strengths))
                check_replay(all(any(i in pivot_indices(function, word, len(strengths)) for word in range(len(function)))
                                 for i in range(len(strengths))), True, "fixed bound requires every coordinate to be pivotal")
                dynamic = risk_table(pilot, follow, rule["weights"], strengths, function)
                ordinary = inverse_fixed_risks(fixed, strengths, function)
                check_replay(max(dynamic) <= bound + 1e-12 and max(ordinary) + 1e-12 >= lower,
                             True, "finite risk envelope")
                reports[key] = {"adaptive_by_world": dynamic, "fixed_by_world": ordinary,
                                "adaptive_worst": max(dynamic), "fixed_worst": max(ordinary),
                                "beats_universal_fixed_lower": max(dynamic) < lower}
            tasks[str(n)] = {"pilot": pilot, "followup": follow, "fixed_counts": fixed,
                             "universal_fixed_lower": lower, "proved_finite_upper": bound, "tasks": reports}
        rates = risks_rate(strengths, rule)
        row = {"design": rule, "cell_laws": cells, "strengths": strengths, "rates": rates, "budgets": tasks}
        if frozen is not None:
            prior = frozen[name]["budgets"]
            deviation = max(abs(value - prior[n]["tasks"][task][key]) for n, budget in tasks.items()
                            for task, result in budget["tasks"].items() for key, value in result.items()
                            if key in ("adaptive_worst", "fixed_worst"))
            row.update(forecast_deviation=deviation, gates={"forecast": deviation <= plan["forecast_tolerance"],
                                                           "proved_rate_advantage": rates["rate_ratio"] > 1})
        output[name] = row
    return output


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
        training = round_report({"protocol_sha256": digest, "structural": structural_check(),
                                 "short": [exact_receipt_check(case) for case in plan["small_cases"]],
                                 "plants": run_split(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print(training["structural"], [(x["task"], x["worst"]) for x in training["short"]])
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "Boolean probe protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen Boolean probe predictions")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_calibration).hexdigest(),
                           "plants": run_split(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "Boolean probe holdout")
    else:
        write_frozen(REPORT, report)
    for name, row in report["plants"].items():
        print(name, row["gates"], row["forecast_deviation"], {
            n: {task: [cell["adaptive_worst"], cell["fixed_worst"], cell["beats_universal_fixed_lower"]]
                for task, cell in budget["tasks"].items()} for n, budget in row["budgets"].items()
        })


if __name__ == "__main__":
    main()
