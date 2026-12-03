"""Orient task receipts using three live repeats of an unlabelled source marker."""

import argparse
from hashlib import sha256
from itertools import product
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

STEM = "external-live-triplet-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
SIGNS = ("positive", "negative")
BITS = np.array(list(product((0, 1), repeat=3)))
SPINS = 2*BITS-1
FEATURES = np.column_stack((SPINS.sum(axis=1), (SPINS*np.roll(SPINS, 1, axis=1)).sum(axis=1), SPINS.prod(axis=1)))


def marker_tables(plan, spec, matched):
    gap = plan["live_marker_gap"]
    u = (1+matched*np.array([-1, 1]))/2
    q = np.asarray(plan["marker_center_by_score"])[:, None]+gap*(np.array([0, 1])-u[:, None])
    signal = u*(1-u)*(1-2*u)*gap**3
    adverse = spec["adverse_parity"]
    parity = -signal if adverse == "cancel_third_moment" else -np.sign(signal)*adverse
    base = np.prod(np.where(BITS, q[..., None, None], 1-q[..., None, None]), axis=-1)
    kernel = base+parity[:, None, None]*SPINS.prod(axis=1)
    if np.any(kernel < 0):
        raise ValueError("registered parity leaves the conditional probability simplex")
    visible = (1-u[:, None])*kernel[:, 0]+u[:, None]*kernel[:, 1]
    return kernel, visible


def decide(totals, sums, n, log_term, allowance):
    r = totals[:, 1]/n
    width = np.sqrt(log_term/(2*n))
    score_l, score_h = np.maximum(0., r-width), np.minimum(1., r+width)
    denom = totals[:, :, None]*np.array([6, 12, 8])
    avg = np.divide(sums, denom, out=np.zeros_like(sums, dtype=float), where=denom > 0)
    radius = np.sqrt(np.divide(log_term, 2*totals, out=np.full(totals.shape, np.inf), where=totals > 0))
    radius = radius[:, :, None]*np.array([1., .5, .25])
    clip = np.array([.5, .25, .125])
    (m1, m2, m3), (h1, h2, h3) = np.moveaxis(np.maximum(avg-radius, -clip), -1, 0), np.moveaxis(
        np.minimum(avg+radius, clip), -1, 0)
    square_min = np.where((m1 <= 0) & (h1 >= 0), 0., np.minimum(m1**2, h1**2))
    v_lo = np.maximum(0., m2-np.maximum(m1**2, h1**2))
    v_hi = np.maximum(0., np.minimum(.25, h2-square_min))
    corners = np.stack((m1*m2, m1*h2, h1*m2, h1*h2))
    w_lo = m3-3*corners.max(axis=0)+2*m1**3-allowance
    w_hi = h3-3*corners.min(axis=0)+2*h1**3+allowance

    def fraction(w, v):
        norm = np.sqrt(w**2+4*v**3)
        value = np.divide(w, norm, out=np.zeros_like(w), where=norm > 0)
        return (1-value)/2

    lo = np.where(v_lo > 0, np.minimum(fraction(w_hi, v_lo), fraction(w_hi, v_hi)), 0.)
    hi = np.where(v_lo > 0, np.maximum(fraction(w_lo, v_lo), fraction(w_lo, v_hi)), 1.)
    left = np.maximum.reduce((score_l*lo[:, 1], .5-(1-score_l)*hi[:, 0], score_l-.5))
    right = np.minimum.reduce((score_h*hi[:, 1], .5-(1-score_h)*lo[:, 0], score_h, np.full(len(r), .5)))
    invalid = (left > right) | np.any(v_lo > v_hi, axis=1)
    return np.where(invalid, 0, (left > .25).astype(int)-(right < .25).astype(int))


def sample_native_task(model, draws):
    a, y, agreement, matched, shift, _, _ = model
    offset_count = a.shape[1]
    states = (draws[..., :2] >= .5).astype(int)
    j = (draws[..., 2] >= np.where(states[..., 0] == states[..., 1], agreement, 1-agreement)).astype(int)
    offsets = (draws[..., 3:5]*offset_count).astype(int)
    k = (draws[..., 5] >= .5).astype(int)
    same = (j == k).astype(int)
    u, v = [np.take_along_axis(states, sel[..., None], axis=2)[..., 0] for sel in (k, j)]
    off_u, off_v = [np.take_along_axis(offsets, sel[..., None], axis=2)[..., 0] for sel in (k, j)]
    w, g = a[u, off_u], y[v, off_v]
    corr = np.where(same, matched, w*g+shift[k])
    p_w, p_y, both = (1+w)/2, (1+g)/2, (1+w+g+corr)/4
    response = draws[..., 6]
    wa = response < p_w
    yb = (response < both) | ((response >= p_w) & (response < p_w+p_y-both))
    return wa, yb, j, k, same


def simulate(plan, spec, model, cost, rng, *, marker_model=None, operation_ticks=4):
    matched = model[3]
    kernel, visible = marker_tables(plan, spec, matched) if marker_model is None else marker_model
    cumulative = kernel.cumsum(axis=-1)[..., :-1]
    n = plan["replicates_per_case"]
    clock = np.zeros(n, dtype=int)
    totals = np.zeros((n, 2), dtype=int)
    sums = np.zeros((n, 2, 3), dtype=int)
    verdicts = np.zeros(n, dtype=int)
    delivery = np.full(n, np.inf)
    base = 2*cost+operation_ticks
    log_term = log(14*len(plan["looks"])/plan["alpha"])
    trace, look_trace = [], []
    completed = 0
    for look in plan["looks"]:
        if base*look > plan["deadlines"][-1]:
            break
        while completed < look:
            batch = min(look-completed, 128)
            draws = rng.random((n, batch, 8))
            wa, yb, j, k, same = sample_native_task(model, draws)
            score = (wa == yb).astype(int)
            code = (draws[..., 7, None] >= cumulative[score, same]).sum(axis=-1)
            features = FEATURES[code]
            for z in (0, 1):
                in_bin = score == z
                totals[:, z] += in_bin.sum(axis=1)
                sums[:, z] += (in_bin[..., None]*features).sum(axis=1)
            ticks = base+wa.astype(int)+yb+BITS[code].sum(axis=-1)
            if completed == 0:
                for idx in range(12):
                    trace.append({"draws": draws[0, idx].tolist(), "source": int(j[0, idx]),
                                  "witness": int(k[0, idx]), "task": [int(wa[0, idx]), int(yb[0, idx])],
                                  "marker": BITS[code[0, idx]].tolist(), "clock": int(ticks[0, :idx+1].sum())})
            clock += ticks.sum(axis=1)
            completed += batch
        verdict = decide(totals, sums, look, log_term, plan["third_order_allowance"])
        fresh = (verdicts == 0) & (verdict != 0)
        np.copyto(verdicts, verdict, where=fresh)
        np.copyto(delivery, clock, where=fresh)
        look_trace.append({"look": look, "counts": totals[0].tolist(), "sums": sums[0].tolist(),
                           "clock": int(clock[0]), "verdict": int(verdict[0])})
    calls = {s: [int(np.sum((verdicts == sign) & (delivery <= t))) for t in plan["deadlines"]]
             for s, sign in zip(SIGNS, (1, -1), strict=True)}
    pairs = visible.reshape(2, 4, 2).sum(axis=2)
    return {"conditional_marker_kernel": kernel.tolist(), "visible_marker_kernel": visible.tolist(),
            "first_two_kernel": pairs.tolist(), "calls": calls, "trace": trace, "look_trace": look_trace}


def assess(plan, probabilities, scenarios, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    reverse = dict(zip(SIGNS, reversed(SIGNS), strict=True))
    good = ("independent", "bounded")

    def rate(case, s, outcome):
        return scenarios[case][s]["calls"][outcome][-1]/n

    error = max(abs(a-b)/n for case, rows in scenarios.items() for s, profile in rows.items()
                for tag, counts in profile["calls"].items()
                for a, b in zip(counts, frozen["scenarios"][case][s]["calls"][tag], strict=True))
    alias = scenarios["boundary_alias"]
    gates = {
        "native_margin": bool(np.all((2*probabilities[:, 1]-1).min(axis=1) >= plan["minimum_signed_means"])),
        "triplet_correct": min(rate(case, s, s) for case in good for s in SIGNS) >= limits["minimum_correct"]
                           and max(rate(case, s, reverse[s]) for case in good for s in SIGNS)
                           <= limits["maximum_wrong"],
        "identical_pairs": all(np.allclose(row["positive"]["first_two_kernel"], row["negative"]["first_two_kernel"],
                                          rtol=0, atol=1e-14) for row in scenarios.values()),
        "alias_equal": bool(np.allclose(alias["positive"]["visible_marker_kernel"], alias["negative"]["visible_marker_kernel"],
                                       rtol=0, atol=1e-14)),
        "alias_abstains": max(sum(rate("boundary_alias", s, k) for k in SIGNS) for s in SIGNS) <= limits["maximum_alias_any"],
        "parity_reversal": min(rate("hidden_parity_reversal", s, reverse[s]) for s in SIGNS)
                           >= limits["minimum_parity_reversal_wrong"],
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
    check_replay(frozen["protocol_sha256"], digest, "live triplet freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "live triplet calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "live triplet holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
