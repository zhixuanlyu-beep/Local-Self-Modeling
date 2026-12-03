"""Calibrate a source marker conditional on a latched task score."""

import argparse
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np
from scipy.special import expit

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_joint_source_orientation_study import observation_model
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-conditional-tag-calibration"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
SIGNS = ("positive", "negative")
RULES = ("conditional", "pooled")


def interval(hits, trials, log_term):
    average = np.divide(hits, trials, out=np.full(hits.shape, .5), where=trials > 0)
    radius = np.sqrt(np.divide(log_term, 2*trials, out=np.full(hits.shape, np.inf), where=trials > 0))
    return np.maximum(0., average-radius), np.minimum(1., average+radius)


def score_region(low, high, epsilon):
    """Project marker intervals onto the compatible match fraction in each score bin."""
    lower = np.zeros_like(low[:, 0])
    upper = np.ones_like(lower)
    # The observed interval must overlap the attainable marker means for a candidate fraction.
    lo = np.maximum(0., low[:, 1:]-epsilon)
    hi = np.minimum(1., high[:, 1:]+epsilon)
    for intercept, slope, bound in (
        (lo[:, 0], lo[:, 1]-lo[:, 0], high[:, 0]),
        (-hi[:, 0], hi[:, 0]-hi[:, 1], -low[:, 0]),
    ):
        limit = np.divide(bound-intercept, slope, out=np.zeros_like(slope), where=slope != 0)
        lower = np.maximum(lower, np.where(slope < 0, limit, 0.))
        upper = np.minimum(upper, np.where(slope > 0, limit, 1.))
        lower = np.where((slope == 0) & (intercept > bound), np.inf, lower)
    return lower, upper


def decide(hits, trials, score_hits, n, log_term, epsilon):
    low, high = interval(hits, trials, log_term)
    score_l, score_h = interval(score_hits, np.full(len(hits), n), log_term)
    lower, upper = score_region(low, high, epsilon)
    x_low = np.maximum.reduce((score_l*lower[:, 1], .5-(1-score_l)*upper[:, 0], score_l-.5))
    x_high = np.minimum.reduce((score_h*upper[:, 1], .5-(1-score_h)*lower[:, 0], score_h, np.full(len(hits), .5)))
    impossible = np.any(lower > upper, axis=1) | (x_low > x_high)
    guarded = np.where(impossible, 0, (x_low > .25).astype(int)-(x_high < .25).astype(int))
    pooled_l, pooled_h = interval(hits[:, 1:].sum(axis=-1), trials[:, 1:].sum(axis=-1), log_term)
    pooled_gain = (pooled_l[:, 1] > pooled_h[:, 0]).astype(int)-(pooled_h[:, 1] < pooled_l[:, 0]).astype(int)
    raw = (low[:, 0, 1] > high[:, 0, 0]).astype(int)-(high[:, 0, 1] < low[:, 0, 0]).astype(int)
    return np.stack((guarded, raw*pooled_gain)), impossible


def marker_tables(plan, spec, matched):
    forced = np.asarray(spec["probabilities"])
    live = forced.copy()
    contrast = np.array([-1, 1])*np.diff(forced, axis=1)[:, 0]
    change = spec["live_change"]
    if change == "adverse_bounded":
        live -= np.sign(matched*contrast)[:, None]*plan["transport_allowance"]
    elif change == "cancel_signal":
        live -= (matched*contrast/2)[:, None]
    elif change == "swap_endpoints":
        live = live[:, ::-1]
    if np.any((live < 0) | (live > 1)):
        raise ValueError("live marker probabilities leave the unit interval")
    return forced, live


def simulate(plan, spec, task_model, cost, rng):
    a, y, first, matched, shift, _, _ = task_model
    forced, live = marker_tables(plan, spec, matched)
    n, offsets = plan["replicates_per_case"], a.shape[1]
    clock = np.zeros(n, dtype=int)
    scores = np.zeros(n, dtype=int)
    trials = np.zeros((n, 3, 2), dtype=int)
    hits = np.zeros_like(trials)
    first_call = np.zeros((2, n), dtype=int)
    delivery = np.full((2, n), np.inf)
    refuted = np.full(n, np.inf)
    log_term = log(18*len(plan["looks"])/plan["alpha"])
    bound = plan["transport_allowance"]
    trace, look_trace = [], []
    base = 2*cost+3
    completed = 0
    for look in plan["looks"]:
        if base*look > plan["deadlines"][-1]:
            break
        while completed < look:
            batch = min(look-completed, 128)
            draws = rng.random((n, batch, 9))
            states = (draws[..., :2] >= .5).astype(int)
            source = (draws[..., 2] >= np.where(states[..., 0] == states[..., 1], first, 1-first)).astype(int)
            picks = (draws[..., 3:5]*offsets).astype(int)
            witness = (draws[..., 5] >= .5).astype(int)
            same = source == witness
            st_w, st_y = [np.take_along_axis(states, sel[..., None], axis=2)[..., 0]
                          for sel in (witness, source)]
            ix_w, ix_y = [np.take_along_axis(picks, sel[..., None], axis=2)[..., 0]
                          for sel in (witness, source)]
            ma, my = a[st_w, ix_w], y[st_y, ix_y]
            corr = np.where(same, matched, ma*my+shift[witness])
            aw, yw, both = (1+ma)/2, (1+my)/2, (1+ma+my+corr)/4
            raw = draws[..., 6]
            w_bit = raw < aw
            y_bit = (raw < both) | ((raw >= aw) & (raw < aw+yw-both))
            score = w_bit == y_bit
            mode = (draws[..., 7]*3).astype(int)
            probability = np.where(mode == 0, live[score.astype(int), same.astype(int)],
                                   forced[score.astype(int), (mode == 2).astype(int)])
            marker = draws[..., 8] < probability
            scores += score.sum(axis=1)
            for j in range(3):
                for z in range(2):
                    subset = (mode == j) & (score == z)
                    trials[:, j, z] += subset.sum(axis=1)
                    hits[:, j, z] += (subset & marker).sum(axis=1)
            ticks = base+w_bit.astype(int)+y_bit+marker
            if completed == 0:
                for j in range(12):
                    trace.append({"draws": draws[0, j].tolist(), "source": int(source[0, j]),
                                  "witness": int(witness[0, j]), "mode": int(mode[0, j]),
                                  "bits": [int(x[0, j]) for x in (w_bit, y_bit, marker)],
                                  "clock": int(ticks[0, :j+1].sum())})
            clock += ticks.sum(axis=1)
            completed += batch
        verdict, infeasible = decide(hits, trials, scores, look, log_term, bound)
        fresh = (first_call == 0) & (verdict != 0)
        np.copyto(first_call, verdict, where=fresh)
        np.copyto(delivery, clock, where=fresh)
        np.copyto(refuted, clock, where=infeasible & np.isinf(refuted))
        look_trace.append({"look": look, "trials": trials[0].tolist(), "hits": hits[0].tolist(),
                           "clock": int(clock[0]), "verdicts": verdict[:, 0].tolist(), "infeasible": bool(infeasible[0])})
    calls = {rule: {s: [int(np.sum((first_call[j] == value) & (delivery[j] <= t))) for t in plan["deadlines"]]
                    for s, value in zip(SIGNS, (1, -1), strict=True)} for j, rule in enumerate(RULES)}
    calls["conditional"]["infeasible"] = [int(np.sum(refuted <= t)) for t in plan["deadlines"]]
    u = (1+matched*np.array([-1, 1]))/2
    marker_means = np.column_stack(((1-u)*live[:, 0]+u*live[:, 1], forced)).T
    return {"marker_means_given_score": marker_means.tolist(), "calls": calls, "trace": trace, "look_trace": look_trace}


def assess(plan, probabilities, scenarios, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    reverse = dict(zip(SIGNS, reversed(SIGNS), strict=True))
    good = ("positive_score_informative", "negative_score_informative")

    def rate(case, s, rule, outcome):
        return scenarios[case][s]["calls"][rule][outcome][-1]/n

    error = max(abs(a-b)/n for case, rows in scenarios.items() for sign, profile in rows.items()
                for rule, outcomes in profile["calls"].items() for tag, counts in outcomes.items()
                for a, b in zip(counts, frozen["scenarios"][case][sign]["calls"][rule][tag], strict=True))
    alias = scenarios["exact_alias"]
    gates = {
        "native_margin": bool(np.all((2*probabilities[:, 1]-1).min(axis=1) >= plan["minimum_signed_means"])),
        "conditional_correct": min(rate(case, s, "conditional", s) for case in good for s in SIGNS)
                               >= limits["minimum_correct"]
                               and max(rate(case, s, "conditional", reverse[s]) for case in good for s in SIGNS)
                               <= limits["maximum_wrong"],
        "pooled_adverse": min(rate(case, s, "pooled", reverse[s]) for case, s in zip(good, SIGNS, strict=True))
                          >= limits["minimum_pooled_wrong_adverse"],
        "alias_equal": bool(np.allclose(alias["positive"]["marker_means_given_score"],
                                       alias["negative"]["marker_means_given_score"], rtol=0, atol=1e-14)),
        "alias_abstains": max(sum(rate("exact_alias", s, "conditional", k) for k in SIGNS) for s in SIGNS)
                          <= limits["maximum_alias_any"],
        "transport_violation": min(rate("live_polarity_reversed", s, "conditional", reverse[s]) for s in SIGNS)
                               >= limits["minimum_transport_violation_wrong"],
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
        try:
            values, bounds, sigma, cost = native_brackets(native_plan, *parameters, split, name)
            native = np.asarray(values)[[0, 2]]
            mix = np.asarray(plan["receipt_randomization"])[:, None, None]
            probabilities = mix/2+(1-mix)*expit(plan["monitor_gain"]*(native-np.mean(bounds))/sigma)
            probabilities += .5-probabilities.mean(axis=1, keepdims=True)
            rng = np.random.default_rng(plan[f"{split}_seed"]+i)
            models = {s: observation_model(task_plan, probabilities, task_spec, s) for s in SIGNS}
            rows = {case: {s: simulate(plan, spec, model, cost, rng) for s, model in models.items()}
                    for case, spec in plan["scenarios"].items()}
        except ValueError as error:
            result[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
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
    check_replay(frozen["protocol_sha256"], digest, "conditional tag freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "conditional tag calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "conditional tag holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
