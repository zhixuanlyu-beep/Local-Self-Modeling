"""Separate learning a body state from learning the applicable action rule."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import log1p, prod
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_adaptive_probe_exponent_study import integer_shares
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .external_protected_deployment_probes_study import majority_error
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-task-rule-discovery.json"
CALIBRATION = ROOT / "results/external-task-rule-discovery-calibration.json"
REPORT = ROOT / "results/external-task-rule-discovery.json"


def information(d):
    return -log1p(-d*d) / 2


def design(state_strengths, task_strength):
    state_units = [1 / information(d) for d in state_strengths]
    label_unit = 1 / information(task_strength)
    fixed = state_units + [label_unit] * (1 << len(state_units))
    selective = state_units + [label_unit]
    return {key: [x / sum(costs) for x in costs]
            for key, costs in (("fixed", fixed), ("selective", selective))}


def fixed_minimum(n, channels):
    """Lower-bound any fixed policy by averaging all single-coordinate witness pairs."""
    information_cost = {}
    for strength in set(channels):
        information_cost[strength] = np.array([majority_error(k, strength) for k in range(n + 1)])
    accumulation = np.zeros(n + 1)
    for strength in channels:
        errors = information_cost[strength]
        accumulation = np.array([min(accumulation[:t+1] + errors[t::-1]) for t in range(n+1)])
    return float(accumulation[n] / len(channels))


def orient_probability(guess, actual, errors):
    return prod(err if (guess ^ actual) & (1 << i) else 1 - err for i, err in enumerate(errors))


def finite_worst(state_errors, label_errors):
    words = 1 << len(state_errors)
    predictions = [[orient_probability(v, x, state_errors) for v in range(words)] for x in range(words)]
    results = []
    for actual, probabilities in enumerate(predictions):
        worst = 0.0
        for table in range(1 << words):
            answer = bool(table & (1 << actual))
            risk = sum(pr * (err if bool(table & (1 << predicted)) == answer else 1 - err)
                       for predicted, (pr, err) in enumerate(zip(probabilities, label_errors, strict=True)))
            worst = max(worst, risk)
        # A task with the opposite answer everywhere except at the true state attains this bound.
        direct = probabilities[actual] * label_errors[actual]
        direct += sum(pr * (1 - er) for v, (pr, er) in enumerate(zip(probabilities, label_errors, strict=True)) if v != actual)
        check_replay(abs(direct - worst) < 1e-12, True, "enumeration matches the worst independent task table")
        results.append(worst)
    return results


def test_indistinguishable(k):
    states = range(1 << k)
    controls = []
    for withheld in states:
        # These two tables differ only at the one withheld state.
        f0 = [False for _ in states]
        f1 = [v == withheld for v in states]
        available = [i for i in states if i != withheld]
        check_replay(all(f0[i] == f1[i] for i in available) and f0[withheld] != f1[withheld],
                     True, "opposite task requirements have identical observable laws")
        controls.append(withheld)
    return {"body_only_lower_bound": "1/2", "withheld_addresses": controls, "withheld_address_lower_bound": "1/2"}


def rational_control(settings):
    counts = settings["state_counts"]
    strengths = [Fraction(*part) for part in settings["state_strengths"]]
    d_label = Fraction(*settings["task_strength"])
    n_label = settings["task_count"]
    k = len(counts)
    words = 1 << k

    def timed_majority(n, p):
        result = [Fraction(0), Fraction(0)]
        for votes in product((False, True), repeat=n):
            weight = prod(p if mark else 1-p for mark in votes)
            hit = sum(votes)
            if 2*hit == n:
                result[0] += weight/2
                result[1] += weight/2
            else:
                result[2*hit > n] += weight
        return result

    incorrect = [timed_majority(n, (1+d)/2)[0] for n, d in zip(counts, strengths, strict=True)]
    err = timed_majority(n_label, (1+d_label)/2)[0]
    analytic = err + (1 - 2*err) * (1 - prod(1 - x for x in incorrect))
    optimum = Fraction(0)
    for actual in range(words):
        marginals = [timed_majority(n, (1+(1 if actual & (1 << i) else -1)*d)/2)
                     for i, (n, d) in enumerate(zip(counts, strengths, strict=True))]
        for table in range(1 << words):
            answer = bool(table & (1 << actual))
            subtotal = Fraction(0)
            for guess in range(words):
                mass = prod(marginals[i][bool(guess & (1 << i))] for i in range(k))
                rule = bool(table & (1 << guess))
                label_outcomes = timed_majority(n_label, (1+(1 if rule else -1)*d_label)/2)
                subtotal += mass * label_outcomes[not answer]
            optimum = max(optimum, subtotal)
    check_replay(optimum, analytic, "exact raw-vote worst task matches the closed form")
    return {"maximum": str(optimum), "table_worlds": words * (1 << words),
            "state_errors": list(map(str, incorrect)), "task_error": str(err)}


def study(plan, source, contract, plants, split, frozen=None):
    output = {}
    for name, plant in plants.items():
        laws = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        strengths = [abs(mean_contrast(laws[cell])) for cell in ("negative", "neutral", "positive")]
        d_label = strengths[1]
        recipe = design(strengths, d_label) if frozen is None else frozen[name]["recipe"]
        k = len(strengths)
        words = 1 << k
        channels = strengths + [d_label] * words
        fixed_rate = 1 / sum(1 / information(d) for d in channels)
        selective_rate = min(share * information(d) for share, d in zip(recipe["selective"], strengths + [d_label], strict=True))
        cases = {}
        for n in plan["horizons"]:
            *orient_queries, task_queries = integer_shares(n, recipe["selective"])
            fixed = integer_shares(n, recipe["fixed"])
            e_state = [majority_error(count, d) for count, d in zip(orient_queries, strengths, strict=True)]
            e_task = majority_error(task_queries, d_label)
            selective = finite_worst(e_state, [e_task] * words)
            e_all = [majority_error(count, d) for count, d in zip(fixed, channels, strict=True)]
            fixed_results = finite_worst(e_all[:k], e_all[k:])
            lower = fixed_minimum(n, channels)
            check_replay(max(fixed_results) + 1e-12 >= lower, True, "fixed instance respects the general lower bound")
            cases[str(n)] = {"state_counts": orient_queries, "task_count": task_queries, "fixed_counts": fixed,
                             "selective_by_state": selective, "fixed_by_state": fixed_results,
                             "selective_worst": max(selective), "fixed_worst": max(fixed_results),
                             "universal_fixed_lower": lower, "strict_exclusion": max(selective) < lower}
        row = {"laws": laws, "state_strengths": strengths, "task_strength": d_label, "recipe": recipe, "cases": cases,
               "selective_rate": selective_rate, "optimal_fixed_rate": fixed_rate, "rate_ratio": selective_rate / fixed_rate}
        if frozen is not None:
            old = frozen[name]["cases"]
            error = max(abs(metrics[key] - old[n][key]) for n, metrics in cases.items()
                        for key in ("selective_worst", "fixed_worst", "universal_fixed_lower"))
            row["forecast_deviation"] = error
            row["gates"] = {"forecast": error <= plan["forecast_tolerance"],
                            "rate_margin": row["rate_ratio"] >= plan["rate_margin"],
                            "largest_excludes_every_fixed_design": cases[str(max(plan["horizons"]))]["strict_exclusion"]}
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
        training = round_report({"protocol_sha256": digest, "rational": rational_control(plan["rational_fixture"]),
                                 "negative_controls": test_indistinguishable(3),
                                 "plants": study(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, training)
            print(training["rational"], {name: row["rate_ratio"] for name, row in training["plants"].items()})
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "task rule discovery protocol")
    if args.stage == "verify":
        check_replay(training, frozen, "frozen rule discovery predictions")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_calibration).hexdigest(),
                           "plants": study(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "held-out rule discovery")
    else:
        write_frozen(REPORT, report)
    for name, row in report["plants"].items():
        print(name, row["rate_ratio"], row["gates"], {n: [r["selective_worst"], r["fixed_worst"], r["universal_fixed_lower"]]
                                                 for n, r in row["cases"].items()})


if __name__ == "__main__":
    main()
