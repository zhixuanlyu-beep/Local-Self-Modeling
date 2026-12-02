"""Use a same-run probe to weight a randomly positioned state witness."""

import argparse
from hashlib import sha256
from itertools import product
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-joint-source-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
ORIENTATIONS = ("positive", "negative")
RULES = ("joint", "task_only")


def observation_model(plan, probabilities, scenario, sign):
    a, y = 2*probabilities-1
    if sign == "negative":
        y = y[::-1]
    direction = 1 if sign == "positive" else -1
    physical_correlation = a[1].mean()*y[1].mean()
    matched = physical_correlation-direction*plan["matched_noise_allowance"]
    gain = plan["pilot_gain"]
    leakage = scenario["adverse_pilot_product_leakage"]
    if leakage == "cancel_matched_signal":
        leakage = gain*abs(matched)
    coupling = -direction*leakage/(1-matched**2)
    for match, score in product((-1, 1), repeat=2):
        if abs(gain*match+coupling*(score-match*matched)) > 1:
            raise ValueError("registered probe conditional probability is infeasible")
    agreement = scenario["first_if_agreeing"]
    latent_correlation = np.array([-1, 1])*(2*agreement-1)
    unmatched_shift = -matched-physical_correlation*latent_correlation
    w, v = a[:, None, :, None], y[None, :, None, :]
    unpaired = w*v+unmatched_shift[:, None, None, None, None]
    min_correlation, max_correlation = abs(w+v)-1, 1-abs(w-v)
    if np.any((unpaired < min_correlation) | (unpaired > max_correlation)):
        raise ValueError("registered unmatched two-bit distribution is infeasible")
    if np.any((matched < abs(a+y)-1) | (matched > 1-abs(a-y))):
        raise ValueError("registered matched two-bit distribution is infeasible")
    triple_mean = float(gain*matched+coupling*(1-matched**2))
    kernel = [(1+w_bit*y_bit*m_bit*triple_mean)/8 for w_bit, y_bit, m_bit in product((-1, 1), repeat=3)]
    return a, y, agreement, matched, unmatched_shift, coupling, kernel


def simulate(plan, model, cost, rng):
    a, y, agreement, matched, unmatched_shift, coupling, kernel = model
    n, offsets = plan["replicates_per_case"], a.shape[1]
    gain, leakage = plan["pilot_gain"], plan["pilot_product_leakage_bound"]
    clock = np.zeros(n, dtype=int)
    raw = np.zeros(n, dtype=int)
    modulated = np.zeros(n, dtype=int)
    selected = np.zeros((2, n), dtype=int)
    delivery = np.full((2, n), np.inf)
    log_term = log(4*len(plan["looks"])/plan["alpha"])
    trace, look_trace = [], []
    base = 2*cost+2
    completed = 0
    for look in plan["looks"]:
        if base*look > plan["deadlines"][-1]:
            break
        while completed < look:
            batch = min(look-completed, 128)
            draws = rng.random((n, batch, 9))
            states = (draws[..., :2] >= .5).astype(int)
            equal = states[..., 0] == states[..., 1]
            source = (draws[..., 2] >= np.where(equal, agreement, 1-agreement)).astype(int)
            indices = (draws[..., 3:5]*offsets).astype(int)
            witness = (draws[..., 5] >= .5).astype(int)
            marker = 2*(draws[..., 6] >= .5).astype(int)-1
            same = 2*(source == witness).astype(int)-1
            state_w, state_y = [np.take_along_axis(states, sel[..., None], axis=2)[..., 0]
                                for sel in (witness, source)]
            idx_w, idx_y = [np.take_along_axis(indices, sel[..., None], axis=2)[..., 0]
                            for sel in (witness, source)]
            wa, yb = a[state_w, idx_w], y[state_y, idx_y]
            corr = np.where(same > 0, matched, wa*yb+unmatched_shift[witness])
            prob_w, prob_y, prob_11 = (1+wa)/2, (1+yb)/2, (1+wa+yb+corr)/4
            read = draws[..., 7]
            bit_w = (read < prob_w).astype(int)
            bit_y = ((read < prob_11) | ((read >= prob_w) & (read < prob_w+prob_y-prob_11))).astype(int)
            body_product = (2*bit_w-1)*(2*bit_y-1)
            pilot_mean = gain*same+coupling*(body_product-same*matched)
            ack = 2*(draws[..., 8] < (1+marker*pilot_mean)/2).astype(int)-1
            raw += body_product.sum(axis=1)
            modulated += (marker*ack*body_product).sum(axis=1)
            ticks = base+bit_w+bit_y+(ack+1)//2
            if completed == 0:
                for j in range(12):
                    trace.append({"draws": draws[0, j].tolist(), "states": states[0, j].tolist(),
                                  "source": int(source[0, j]), "witness": int(witness[0, j]),
                                  "offsets": indices[0, j].tolist(), "marker": int(marker[0, j]),
                                  "bits": [int(bit_w[0, j]), int(bit_y[0, j]), int((1+ack[0, j])//2)],
                                  "clock": int(ticks[0, :j+1].sum())})
            clock += ticks.sum(axis=1)
            completed += batch
        width = sqrt(2*log_term/look)
        estimate = np.stack(((gain*raw+modulated)/look, raw/look))
        threshold = np.array([leakage+(1+gain)*width, width])[:, None]
        verdict = (estimate > threshold).astype(int)-(estimate < -threshold).astype(int)
        fresh = (selected == 0) & (verdict != 0)
        np.copyto(selected, verdict, where=fresh)
        np.copyto(delivery, clock, where=fresh)
        look_trace.append({"look": look, "task_sum": int(raw[0]), "joint_component": int(modulated[0]),
                           "clock": int(clock[0]), "verdicts": verdict[:, 0].tolist()})
    calls = {rule: {tag: [int(np.sum((selected[i] == sign) & (delivery[i] <= t))) for t in plan["deadlines"]]
                    for sign, tag in zip((1, -1), ORIENTATIONS, strict=True)} for i, rule in enumerate(RULES)}
    return {"kernel_given_witness": [kernel, kernel], "pilot_mean_given_match": [-gain, gain],
            "calls": calls, "trace": trace, "look_trace": look_trace}


def assess(plan, probabilities, scenarios, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    reverse = dict(zip(ORIENTATIONS, reversed(ORIENTATIONS), strict=True))
    good = ("clean", "bounded")

    def rate(case, sign, rule, call):
        return scenarios[case][sign]["calls"][rule][call][-1]/n

    def issued(case, sign, rule):
        return sum(rate(case, sign, rule, tag) for tag in ORIENTATIONS)

    alias = scenarios["boundary_alias"]
    error = max(abs(a-b)/n for case, rows in scenarios.items() for sign, profile in rows.items()
                for rule, outcomes in profile["calls"].items() for tag, values in outcomes.items()
                for a, b in zip(values, frozen["scenarios"][case][sign]["calls"][rule][tag], strict=True))
    gates = {
        "native_signed_means": bool(np.all((2*probabilities[:, 1]-1).min(axis=1) >= plan["minimum_signed_means"])),
        "joint_valid": min(rate(case, s, "joint", s) for case in good for s in ORIENTATIONS)
                       >= limits["minimum_valid_correct"]
                       and max(rate(case, s, "joint", reverse[s]) for case in good for s in ORIENTATIONS)
                       <= limits["maximum_valid_wrong"],
        "task_only_abstains": max(issued(case, s, "task_only") for case in good for s in ORIENTATIONS)
                              <= limits["maximum_task_only_any"],
        "alias_equal": bool(np.allclose(alias["positive"]["kernel_given_witness"],
                                       alias["negative"]["kernel_given_witness"], rtol=0, atol=1e-14)),
        "alias_abstains": max(issued("boundary_alias", s, rule) for s in ORIENTATIONS for rule in RULES)
                          <= limits["maximum_alias_any"],
        "invalid_apparent_gain": all(scenarios["invalid_product_leakage"][s]["pilot_mean_given_match"]
                                     == scenarios["clean"][s]["pilot_mean_given_match"] for s in ORIENTATIONS)
                                 and min(rate("invalid_product_leakage", s, "joint", reverse[s]) for s in ORIENTATIONS)
                                 >= limits["minimum_invalid_wrong"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, parameters, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    native_plan = {**inherited, f"{split}_offsets": plan[f"{split}_offsets"]}
    result = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            values, bounds, sigma, cost = native_brackets(native_plan, *parameters, split, name)
            native = np.asarray(values)[[0, 2]]
            mix = np.asarray(plan["receipt_randomization"])[:, None, None]
            probabilities = mix/2+(1-mix)*expit(plan["monitor_gain"]*(native-np.mean(bounds))/sigma)
            probabilities += .5-probabilities.mean(axis=1, keepdims=True)
            rng = np.random.default_rng(plan[f"{split}_seed"]+i)
            scenarios = {
                case: {sign: simulate(plan, observation_model(plan, probabilities, spec, sign), cost, rng)
                       for sign in ORIENTATIONS} for case, spec in plan["scenarios"].items()
            }
        except ValueError as error:
            result[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        row = {"native": native.tolist(), "references": bounds, "native_sigma": sigma, "native_cost": cost,
               "physical_probabilities": probabilities.tolist(), "scenarios": scenarios}
        if frozen is not None:
            row.update(assess(plan, probabilities, scenarios, frozen["plants"][name]))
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
    check_replay(frozen["protocol_sha256"], digest, "joint source freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "joint source calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "joint source holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
