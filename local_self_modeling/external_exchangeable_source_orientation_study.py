"""Validate size-based third-order bounds for a few reads of a frozen group."""

import argparse
from hashlib import sha256
from math import floor, prod
from pathlib import Path

import numpy as np
from scipy.special import expit

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_joint_source_orientation_study import observation_model
from .external_live_triplet_orientation_study import BITS, SIGNS, simulate
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-exchangeable-source-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def allowance(size):
    return (4*size/27+.25)/((size-1)*(size-2))


def extremal_count(size, probability, upper):
    """Sharp third-moment extremizer at fixed independent-pair moments."""
    p = probability if upper else 1-probability
    tilted_mean = (size-1)*p
    j = floor(tilted_mean)
    fraction = tilted_mean-j
    first = (size-size*p)*(1-fraction)/(size-j)
    second = (size-size*p)*fraction/(size-j-1)
    law = [(j, first), (j+1, second), (size, 1-first-second)]
    return law if upper else [(size-k, w) for k, w in law]


def ordered_triplet(size, law):
    denominator = size*(size-1)*(size-2)
    return [sum(weight*prod(k-i for i in range(h))*prod(size-k-i for i in range(3-h))/denominator
                for k, weight in law) for h in BITS.sum(axis=1).tolist()]


def group_model(plan, spec, matched):
    size = spec["actual_size"]
    gap = plan["live_marker_gap"]
    conditional, visible, laws = [], [], []
    for z, center in zip((-1, 1), plan["marker_center_by_score"], strict=True):
        u = (1+matched*z)/2
        rates = (center-u*gap, center+(1-u)*gap)
        ideal = u*(1-u)*(1-2*u)*gap**3
        support = [extremal_count(size, p, ideal < 0) for p in rates]
        extreme = [ordered_triplet(size, law) for law in support]
        base = [[p**k*(1-p)**(3-k) for k in BITS.sum(axis=1).tolist()] for p in rates]
        shift = (1-u)*(extreme[0][-1]-base[0][-1])+u*(extreme[1][-1]-base[1][-1])
        portion = -ideal/shift if spec["dependence"] == "cancel" else 1.
        if not 0 <= portion <= 1:
            raise ValueError("registered cancellation is outside the achievable count laws")
        kernels = [[x+portion*(y-x) for x, y in zip(a, b, strict=True)]
                   for a, b in zip(base, extreme, strict=True)]
        conditional.append(kernels)
        visible.append([(1-u)*x+u*y for x, y in zip(*kernels, strict=True)])
        laws.append({"match_weight": u, "case_probabilities": list(rates), "extremal_weight": portion,
                     "extremal_support": support})
    return (np.asarray(conditional), np.asarray(visible)), laws


def assess(plan, probabilities, scenarios, frozen):
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    inverse = dict(zip(SIGNS, reversed(SIGNS), strict=True))

    def rate(case, s, outcome):
        return scenarios[case][s]["calls"][outcome][-1]/n

    alias = scenarios["short_exact_alias"]
    error = max(abs(a-b)/n for case, rows in scenarios.items() for s, profile in rows.items()
                for tag, counts in profile["calls"].items()
                for a, b in zip(counts, frozen["scenarios"][case][s]["calls"][tag], strict=True))
    gates = {
        "native_margin": bool(np.all((2*probabilities[:, 1]-1).min(axis=1) >= plan["minimum_signed_means"])),
        "extended_correct": min(rate("extended_extremal", s, s) for s in SIGNS) >= limits["minimum_extended_correct"]
                            and max(rate("extended_extremal", s, inverse[s]) for s in SIGNS)
                            <= limits["maximum_extended_wrong"],
        "pair_equivalence": all(np.allclose(row["positive"]["first_two_kernel"], row["negative"]["first_two_kernel"],
                                           rtol=0, atol=1e-14) for row in scenarios.values()),
        "short_same_records": bool(np.allclose(alias["positive"]["visible_marker_kernel"], alias["negative"]["visible_marker_kernel"],
                                              rtol=0, atol=1e-14)),
        "short_abstains": max(sum(rate("short_exact_alias", s, k) for k in SIGNS) for s in SIGNS)
                          <= limits["maximum_alias_any"],
        "overclaimed_wrong": min(rate("overclaimed_size", s, inverse[s]) for s in SIGNS)
                             >= limits["minimum_overclaimed_wrong"],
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
        rng = np.random.default_rng(plan[f"{split}_seed"]+i)
        models = {s: observation_model(task_plan, probabilities, task_spec, s) for s in SIGNS}
        rows = {}
        for case, spec in plan["scenarios"].items():
            current = {**plan, "third_order_allowance": allowance(spec["declared_size"])}
            rows[case] = {}
            for s, model in models.items():
                marker_model, laws = group_model(plan, spec, float(model[3]))
                result_row = simulate(current, spec, model, cost, rng, marker_model=marker_model,
                                      operation_ticks=spec["actual_size"]+1)
                rows[case][s] = {**result_row, "count_laws": laws}
        row = {"native": native.tolist(), "references": bounds, "native_sigma": sigma, "native_cost": cost,
               "physical_probabilities": probabilities.tolist(), "scenarios": rows}
        if frozen is not None:
            row.update(assess(plan, probabilities, rows, frozen["plants"][name]))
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
    check_replay(frozen["protocol_sha256"], digest, "exchangeable groups freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "exchangeable group calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "exchangeable group holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
