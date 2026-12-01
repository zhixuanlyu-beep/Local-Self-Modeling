"""Certify an adaptive error exponent and evaluate its fixed-budget policy."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from math import exp, log, log1p, prod
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_multicell_probe_allocation_study import WORLDS, measure
from .external_protected_deployment_probes_study import majority_error
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-adaptive-probe-exponent.json"
CALIBRATION = ROOT / "results/external-adaptive-probe-exponent-calibration.json"
REPORT = ROOT / "results/external-adaptive-probe-exponent.json"


def information(strengths):
    return [-log1p(-d*d) / 2 for d in strengths]


def design(strengths):
    info = information(strengths)
    reciprocal = sum(1 / c for c in info)
    rate = 2 / (reciprocal + 1 / min(info))
    return {"pilot_shares": [rate / (2*c) for c in info],
            "followup_share": rate / (2 * min(info)),
            "fixed_shares": [(1/c) / reciprocal for c in info],
            "weights": [log((1+d)/(1-d)) for d in strengths]}


def integer_shares(n, shares):
    desired = [n * share for share in shares]
    counts = list(map(int, desired))
    remainder = n - sum(counts)
    for i in sorted(range(len(shares)), key=lambda i: (-(desired[i] - counts[i]), i))[:remainder]:
        counts[i] += 1
    return counts


def score_information(strengths, weights):
    return [-log(((1+d) * exp(-w/2) + (1-d) * exp(w/2)) / 2)
            for d, w in zip(strengths, weights, strict=True)]


def risks_rate(d, specification):
    c = score_information(d, specification["weights"])
    pilot = [x*y for x, y in zip(c, specification["pilot_shares"], strict=True)]
    followup = [(share + specification["followup_share"])*g
                for share, g in zip(specification["pilot_shares"], c, strict=True)]
    adaptive = min(min(a+b for a, b in combinations(pilot, 2)), min(followup))
    fixed = 1 / sum(1 / x for x in information(d))
    return {"proved_adaptive_rate": adaptive, "optimal_fixed_rate": fixed, "rate_ratio": adaptive / fixed}


def adaptive_risks(pilot, follow, weights, strengths):
    counts = np.indices(tuple(n + 1 for n in pilot), sparse=True)
    scores = [2 * array - n for array, n in zip(counts, pilot, strict=True)]
    signs = [np.where(score >= 0, 1, -1) for score in scores]
    signed_sum = sum(signs)
    unanimous = np.abs(signed_sum) == 3
    candidate = np.stack(np.broadcast_arrays(*(
        np.where(sign == np.sign(signed_sum), w * np.abs(score), np.inf)
        for sign, w, score in zip(signs, weights, scores, strict=True))))
    selected = candidate.argmin(axis=0)
    probabilities = []
    for theta in WORLDS:
        truth = sum(theta) > 0
        p = [(1+sign*d)/2 for sign, d in zip(theta, strengths, strict=True)]
        votes = [binom.pmf(k, n, rate) for k, n, rate in zip(counts, pilot, p, strict=True)]
        error = np.where(unanimous, (signed_sum > 0) != truth, 0.0)
        for j in range(3):
            cutoff = (pilot[j] + follow + 1) // 2 - counts[j]
            conditional = binom.cdf(cutoff-1, follow, p[j]) if truth else binom.sf(cutoff-1, follow, p[j])
            error += np.where((selected == j) & ~unanimous, conditional, 0)
        probabilities.append(float(np.sum(error * votes[0] * votes[1] * votes[2])))
    return [(a + b)/2 for a, b in zip(probabilities[:4], probabilities[4:], strict=True)]


def fixed_risks(counts, strengths):
    probabilities = []
    for theta in WORLDS:
        p = [float(binom.sf((n + 1)//2 - 1, n, (1 + sign*d)/2))
             for n, sign, d in zip(counts, theta, strengths, strict=True)]
        risk = sum(prod(a if vote else 1-a for a, vote in zip(p, bits, strict=True))
                   for bits in product((0, 1), repeat=3) if (sum(bits) >= 2) != (sum(theta) > 0))
        probabilities.append(risk)
    return [(a + b)/2 for a, b in zip(probabilities[:4], probabilities[4:], strict=True)]


def fixed_lower(n, strengths):
    r = [[majority_error(k, d) for k in range(n+1)] for d in strengths]
    return min((r[0][a]+r[1][b]+r[2][n-a-b])/3 for a in range(n+1) for b in range(n-a+1))


def finite_bound(pilot, follow, weights, strengths):
    info = score_information(strengths, weights)
    tilts = [n * c for n, c in zip(pilot, info, strict=True)]
    return min(1.0, sum(exp(-x-y) for x, y in combinations(tilts, 2))
               + sum(exp(-c*(n+follow)) for n, c in zip(pilot, info, strict=True)))


def evaluate(budgets, strengths, specification):
    result = {}
    for n in budgets:
        *pilot, follow = integer_shares(n, specification["pilot_shares"] + [specification["followup_share"]])
        fixed = integer_shares(n, specification["fixed_shares"])
        adaptive = adaptive_risks(pilot, follow, specification["weights"], strengths)
        baseline = fixed_risks(fixed, strengths)
        lower = fixed_lower(n, strengths)
        bound = finite_bound(pilot, follow, specification["weights"], strengths)
        check_replay(max(adaptive) <= bound + 1e-12 and max(baseline) + 1e-12 >= lower,
                     True, "finite risk bounds")
        result[str(n)] = {"pilot": pilot, "followup": follow, "fixed_counts": fixed,
                          "adaptive_pair_risks": adaptive, "adaptive_worst": max(adaptive),
                          "fixed_pair_risks": baseline, "fixed_worst": max(baseline),
                          "universal_fixed_lower": lower, "proved_finite_upper": bound}
    return result


def exact_short(plan):
    n = plan["short_horizon"]
    d = [Fraction(*row) for row in plan["rational_strengths"]]
    spec = design(list(map(float, d)))
    *pilot, follow = integer_shares(n, spec["pilot_shares"] + [spec["followup_share"]])
    masks = [list(product((1, -1), repeat=count)) for count in pilot]
    totals = []
    for theta in WORLDS:
        weights = [(1 + sign * val)/2 for sign, val in zip(theta, d, strict=True)]
        cost = Fraction(0)
        for prefix in product(*masks):
            scores = list(map(sum, prefix))
            stage = [1 if x >= 0 else -1 for x in scores]
            probability = prod(p if vote == 1 else 1-p
                               for p, word in zip(weights, prefix, strict=True) for vote in word)
            truth = sum(theta) > 0
            if abs(sum(stage)) == 3:
                cost += probability * ((stage[0] == 1) != truth)
                continue
            leader = 1 if sum(stage) > 0 else -1
            query = min((j for j, value in enumerate(stage) if value == leader), key=lambda j: (abs(scores[j]), j))
            for word in product((1, -1), repeat=follow):
                chance = prod(weights[query] if vote == 1 else 1-weights[query] for vote in word)
                if (scores[query] + sum(word) >= 0) != truth:
                    cost += probability * chance
        totals.append(cost)
    pairs = [(a+b)/2 for a, b in zip(totals[:4], totals[4:], strict=True)]
    reference = adaptive_risks(pilot, follow, spec["weights"], list(map(float, d)))
    check_replay(max(abs(float(a)-b) for a,b in zip(pairs, reference, strict=True)) < 1e-12,
                 True, "complete rational receipt-tree enumeration")
    return {"pilot": pilot, "followup": follow, "risks": list(map(str, pairs))}


def run_split(plan, source, contract, plants, split, frozen=None):
    measured = measure(plan, source, contract, plants, split)
    for name, row in measured.items():
        specification = design(row["strengths"]) if frozen is None else frozen[name]["design"]
        rates = risks_rate(row["strengths"], specification)
        risks = evaluate(plan["horizons"], row["strengths"], specification)
        row.update(design=specification, rates=rates, risks=risks)
        if frozen is not None:
            discrepancy = max(abs(case[key] - frozen[name]["risks"][n][key]) for n, case in risks.items()
                              for key in ("adaptive_worst", "fixed_worst", "universal_fixed_lower"))
            last = risks[str(max(plan["horizons"]))]
            row["forecast_deviation"] = discrepancy
            row["gates"] = {"forecast": discrepancy <= plan["forecast_tolerance"],
                            "rate_ratio": rates["rate_ratio"] >= plan["minimum_rate_ratio"],
                            "beats_fixed_baseline": last["adaptive_worst"] < last["fixed_worst"],
                            "beats_every_fixed_design": last["adaptive_worst"] < last["universal_fixed_lower"]}
    return measured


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
        predicted = round_report({"protocol_sha256": digest, "exact_short": exact_short(plan),
                                  "plants": run_split(plan, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, predicted)
            print({name: row["rates"] for name, row in predicted["plants"].items()})
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "adaptive probe exponent preregistration")
    if args.stage == "verify":
        check_replay(predicted, frozen, "frozen adaptive exponent predictions")
    validated = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(raw_frozen).hexdigest(),
                              "plants": run_split(plan, source, contract, plants, "validation", frozen["plants"])})
    if args.stage == "verify":
        check_replay(validated, read_json(REPORT.read_bytes()), "adaptive exponent holdout")
    else:
        write_frozen(REPORT, validated)
    print({name: {"gates": row["gates"], "rates": row["rates"], "last": row["risks"][str(max(plan["horizons"]))]}
           for name, row in validated["plants"].items()})


if __name__ == "__main__":
    main()
