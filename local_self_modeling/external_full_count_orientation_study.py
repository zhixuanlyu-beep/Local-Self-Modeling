"""Compare whole-group counts with triplets from the same source and clock."""

import argparse
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_exchangeable_source_orientation_study import allowance, extremal_count
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_joint_source_orientation_study import observation_model
from .external_live_triplet_orientation_study import FEATURES, SIGNS, decide, sample_native_task
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-full-count-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
RULES = ("count", "triplet")


def count_laws(spec, matched):
    size = spec["size"]
    result = []
    for z in (-1, 1):
        u = (1+z*matched)/2
        kind = spec["kind"]
        if kind == "extremal":
            gap = spec["physical_gap"]
            laws = [extremal_count(size, .5+(i-u)*gap, i == 0) for i in (0, 1)]
        elif kind == "ambiguous_midpoint":
            low, middle, high = spec["support"]
            mu = abs(matched)
            middle_mass = (0., mu/u) if u > .5 else (mu/(1-u), 0.)
            laws = [[(low, 1-middle_mass[0]), (middle, middle_mass[0])],
                    [(middle, middle_mass[1]), (high, 1-middle_mass[1])]]
        else:
            low, high = spec["support"]
            gap = spec["high_probability_gap"]
            chances = [1-u+(i-u)*gap for i in (0, 1)]
            laws = [[(low, 1-p), (high, p)] for p in chances]
        result.append({"match_weight": u, "laws": laws})
    return result


def calibration_thresholds(plan, size, score, observed):
    n = len(score)
    train = plan["training_blocks"]
    tail = plan["minimum_class_mass"]/2
    variance = 1/(4*size)
    distance2 = (plan["minimum_marker_gap"]/4)**2
    error = variance/(variance+distance2)
    favorable = np.zeros((n, 2), dtype=bool)
    thresholds = np.zeros((n, 2))
    quantities = np.zeros((n, 2, 2), dtype=int)
    group_counts = np.zeros((n, 2), dtype=int)
    for z in (0, 1):
        mask = score[:, :train] == z
        counts = mask.sum(axis=1)
        group_counts[:, z] = counts
        radius = np.sqrt(np.divide(log(8/plan["alpha"]), 2*counts, out=np.full(n, np.inf), where=counts > 0))
        favorable[:, z] = error+radius < tail
        ordered = np.sort(np.where(mask, observed[:, :train], size+1), axis=1)
        indices = np.maximum(0, np.ceil(counts[:, None]*np.array([tail, 1-tail])).astype(int)-1)
        quantities[:, z] = np.take_along_axis(ordered, indices, axis=1)
        thresholds[:, z] = quantities[:, z].mean(axis=1)
    return thresholds, favorable.all(axis=1), error, quantities, group_counts


def simulate(plan, spec, model, native_cost, rng):
    size = spec["size"]
    laws = count_laws(spec, float(model[3]))
    sparse_counts = np.zeros((2, 2, 3), dtype=int)
    cumulative = np.zeros((2, 2, 3))
    visible = np.zeros((2, size+1))
    moments = []
    for z, packet in enumerate(laws):
        row = []
        for i, law in enumerate(packet["laws"]):
            values, weights = map(np.asarray, zip(*law, strict=True))
            sparse_counts[z, i, :len(law)] = values
            cumulative[z, i, :len(law)] = weights.cumsum()
            cumulative[z, i, len(law)-1:] = 1.
            match = packet["match_weight"]
            visible[z, values] += weights*(match if i else 1-match)
            mean = float(weights@(values/size))
            variance = float(weights@(values/size-mean)**2)
            row.append([mean, variance])
        moments.append(row)
    n, train = plan["replicates_per_case"], plan["training_blocks"]
    total = train+plan["looks"][-1]
    draws = rng.random((n, total, 11))
    wa, yb, source, witness, same = sample_native_task(model, draws)
    score = (wa == yb).astype(int)
    atom = (draws[..., 7, None] >= cumulative[score, same]).sum(axis=-1)
    observed = sparse_counts[score, same, atom]
    positives = observed.copy()
    triple = []
    for i in range(3):
        bit = (draws[..., 8+i] < positives/(size-i)).astype(int)
        triple.append(bit)
        positives -= bit
    codes = 4*triple[0]+2*triple[1]+triple[2]
    base = 2*native_cost+size+2
    times = np.cumsum(base+wa.astype(int)+yb+sum(triple), axis=1)
    thresholds, qualified, error, quantiles, group_counts = calibration_thresholds(plan, size, score, observed)
    visit = score[:, train:]
    high = observed[:, train:] > np.take_along_axis(thresholds, visit, axis=1)
    scores = (2*visit-1)*high
    features = FEATURES[codes]
    first = np.zeros((2, n), dtype=int)
    delivery = np.full((2, n), np.inf)
    look_trace = []
    log_count = log(4*len(plan["looks"])/plan["alpha"])
    log_triplet = log(14*len(plan["looks"])/plan["alpha"])
    for n_eval in plan["looks"]:
        end = train+n_eval
        est = scores[:, :n_eval].mean(axis=1)
        width = error+sqrt(2*log_count/n_eval)
        guarded = qualified*((est > width).astype(int)-(est < -width).astype(int))
        groups = [score[:, :end] == z for z in (0, 1)]
        group_sizes = np.stack([mask.sum(axis=1) for mask in groups], axis=1)
        sums = np.stack([(mask[..., None]*features[:, :end]).sum(axis=1) for mask in groups], axis=1)
        triplet = decide(group_sizes, sums, end, log_triplet, allowance(size))
        verdicts = np.stack((guarded, triplet))
        fresh = (first == 0) & (verdicts != 0)
        np.copyto(first, verdicts, where=fresh)
        np.copyto(delivery, times[:, end-1], where=fresh)
        look_trace.append({"look": end, "clock": int(times[0, end-1]), "signed_count_sum": int(scores[0, :n_eval].sum()),
                           "triplet_counts": group_sizes[0].tolist(), "triplet_sums": sums[0].tolist(),
                           "verdicts": verdicts[:, 0].tolist()})
    calls = {rule: {tag: [int(np.sum((first[i] == sign) & (delivery[i] <= t))) for t in plan["deadlines"]]
                    for tag, sign in zip(SIGNS, (1, -1), strict=True)} for i, rule in enumerate(RULES)}
    trace = [{"draws": draws[0, j].tolist(), "source": int(source[0, j]), "witness": int(witness[0, j]),
              "count": int(observed[0, j]), "task": [int(wa[0, j]), int(yb[0, j])],
              "triple": [int(bit[0, j]) for bit in triple], "clock": int(times[0, j])} for j in range(12)]
    return {"calls": calls, "observable_counts": visible.tolist(), "count_laws": laws, "moments": moments,
            "qualification_count": int(qualified.sum()), "first_qualification": bool(qualified[0]),
            "first_training_sizes": group_counts[0].tolist(), "first_training_quantiles": quantiles[0].tolist(),
            "trace": trace, "look_trace": look_trace}


def assess(plan, rows, frozen):
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    reverse = dict(zip(SIGNS, reversed(SIGNS), strict=True))
    good, alias, invalid = [rows[k] for k in ("constrained_group", "full_count_alias", "persistent_dependence")]

    def rate(case, s, rule, call):
        return case[s]["calls"][rule][call][-1]/n

    observed = [r["moments"] for case in rows.values() for r in case.values()]
    domain = all(b[0]-a[0] >= plan["minimum_marker_gap"] for pair in observed for a, b in pair)
    variance = all(v <= 1/(4*plan["scenarios"][key]["size"])+1e-12
                   for key in ("constrained_group", "full_count_alias") for row in rows[key].values()
                   for pair in row["moments"] for _, v in pair)
    error = max(abs(a-b)/n for case, entries in rows.items() for s, row in entries.items()
                for rule, outcomes in row["calls"].items() for tag, counts in outcomes.items()
                for a, b in zip(counts, frozen["scenarios"][case][s]["calls"][rule][tag], strict=True))
    gates = {
        "physical_count_domain": domain and variance,
        "full_count_correct": min(rate(good, s, "count", s) for s in SIGNS) >= limits["minimum_count_correct"]
                              and max(rate(good, s, "count", reverse[s]) for s in SIGNS) <= limits["maximum_count_wrong"],
        "triplet_deadline": max(sum(rate(good, s, "triplet", tag) for tag in SIGNS) for s in SIGNS)
                            <= limits["maximum_triplet_any_valid"],
        "alias_equal": bool(np.allclose(alias["positive"]["observable_counts"], alias["negative"]["observable_counts"],
                                       rtol=0, atol=1e-14)),
        "alias_abstains": max(sum(rate(alias, s, "count", tag) for tag in SIGNS) for s in SIGNS)
                          <= limits["maximum_alias_any_count"],
        "persistent_wrong": min(rate(invalid, s, "count", reverse[s]) for s in SIGNS) >= limits["minimum_invalid_count_wrong"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, parameters, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    native_plan = {**inherited, f"{split}_offsets": plan[f"{split}_offsets"]}
    task_plan = {**plan, "pilot_gain": .6}
    task_spec = {"first_if_agreeing": plan["first_if_agreeing"], "adverse_pilot_product_leakage": 0.}
    result = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        values, bounds, sigma, cost = native_brackets(native_plan, *parameters, split, name)
        native = np.asarray(values)[[0, 2]]
        mix = np.asarray(plan["receipt_randomization"])[:, None, None]
        probabilities = mix/2+(1-mix)*expit(plan["monitor_gain"]*(native-np.mean(bounds))/sigma)
        probabilities += .5-probabilities.mean(axis=1, keepdims=True)
        if np.any((2*probabilities[:, 1]-1).min(axis=1) < plan["minimum_signed_means"]):
            raise ValueError(f"{name} leaves the registered native margin")
        rng = np.random.default_rng(plan[f"{split}_seed"]+i)
        models = {s: observation_model(task_plan, probabilities, task_spec, s) for s in SIGNS}
        rows = {case: {s: simulate(plan, spec, model, cost, rng) for s, model in models.items()}
                for case, spec in plan["scenarios"].items()}
        row = {"native": native.tolist(), "references": bounds, "native_sigma": sigma, "native_cost": cost,
               "physical_probabilities": probabilities.tolist(), "scenarios": rows}
        if frozen is not None:
            row.update(assess(plan, rows, frozen["plants"][name]))
        result[name] = row
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    inherited = pinned(INHERITED_PLAN, plan["inherited_protocol_sha256"])
    inputs = plan, inherited, physical_setup(inherited, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*inputs)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "whole-count freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "whole-count calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "whole-count holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
