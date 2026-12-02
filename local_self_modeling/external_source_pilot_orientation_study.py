"""Qualify a source switch with split probe and task observations."""

import argparse
from hashlib import sha256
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

STEM = "external-source-pilot-orientation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
ORIENTATIONS = ("positive", "negative")
RULES = ("guarded", "marginal", "command")


def observation_model(plan, probabilities, scenario, sign):
    w = probabilities[0]
    y = probabilities[1] if sign == "positive" else probabilities[1, ::-1]
    p = scenario["prevalence"]
    latent = np.array([1-p, p])
    select = np.where(np.eye(2, dtype=bool),
                      np.asarray(scenario["agreeing_selection"])[:, None, None],
                      np.asarray(scenario["disagreeing_selection"])[:, None, None])
    marginal_same = np.sum(select*latent[:, None]*latent, axis=(1, 2))
    body = p*(1-p)*np.diff(w.mean(axis=1))[0]*np.diff(y.mean(axis=1))[0]
    q = np.asarray(scenario["disagreeing_selection"])
    common = scenario["shared_residual"]
    if common == "cancel_half_signal":
        common = -body/2
    residual = common + np.array([0, scenario["leakage"]])
    offset_cov = np.mean(w[:, None, :]*y[None, :, :], axis=2)-w.mean(axis=1)[:, None]*y.mean(axis=1)
    shift = residual[:, None, None, None]-np.array([0, 1])[None, :, None, None]*offset_cov
    a, b = w[:, None, :, None], y[None, :, None, :]
    joint = a*b+shift[..., None, None]
    if np.any((joint < np.maximum(0., a+b-1)) | (joint > np.minimum(a, b))):
        raise ValueError("registered native pair distribution leaves the probability simplex")
    mu_w, mu_y = w.mean(axis=1)@latent, y.mean(axis=1)@latent
    # The study varies selection with agreement but keeps both discordant chances equal.
    both = mu_w*mu_y+residual+q*body
    task_kernel = np.column_stack((1-mu_w-mu_y+both, mu_y-both, mu_w-both, both))
    plus = (1+plan["pilot_gain"]*(2*marginal_same-1))/2
    probe_kernel = np.column_stack((1-plus, plus))
    return p, w, y, select, joint, task_kernel, probe_kernel


def simulate(plan, model, cost, rng):
    p, w, y, select, joint, task_kernel, probe_kernel = model
    n, k = plan["replicates_per_case"], w.shape[1]
    routes = np.arange(2)
    base = 4*(2*cost+1)+2
    n_done = 0
    clock = np.zeros(n, dtype=int)
    task_sum = np.zeros(n, dtype=int)
    probe_sum = np.zeros((n, 2), dtype=int)
    choice = np.zeros((len(RULES), n), dtype=int)
    delivery = np.full(choice.shape, np.inf)
    gain, leakage = plan["pilot_gain"], plan["covariance_leakage_bound"]
    log_term = log(6*len(plan["looks"])/plan["alpha"])
    trace, look_trace = [], []
    for look in plan["looks"]:
        if base*look > plan["deadlines"][-1]:
            break
        while n_done < look:
            batch = min(look-n_done, 128)
            draws = rng.random((n, batch, 2, 11))
            u, v = [(draws[..., j] < p).astype(int) for j in (0, 1)]
            a, b = [(draws[..., j]*k).astype(int) for j in (2, 3)]
            same = (draws[..., 4] < select[routes, u, v]).astype(int)
            v = np.where(same, u, v)
            b = np.where(same, a, b)
            m, z, j11 = w[u, a], y[v, b], joint[routes, same, u, v, a, b]
            receipt = draws[..., 5]
            w_bit = (receipt < m).astype(int)
            y_bit = ((receipt < j11) | ((receipt >= m) & (receipt < m+z-j11))).astype(int)
            task_sum += ((w_bit[..., 1]-w_bit[..., 0])*(y_bit.sum(axis=2)-1)).sum(axis=1)

            u_tag, v_tag = [(draws[..., j] < p).astype(int) for j in (6, 7)]
            same_tag = (draws[..., 8] < select[routes, u_tag, v_tag]).astype(int)
            marker = 2*(draws[..., 9] >= .5).astype(int)-1
            mark_bit = (draws[..., 10] < (1+gain*marker*(2*same_tag-1))/2).astype(int)
            probe_sum += (marker*(2*mark_bit-1)).sum(axis=1)
            ticks = base+(w_bit+y_bit+mark_bit).sum(axis=2)
            if n_done == 0:
                for j in range(12):
                    trace.append({"draws": draws[0, j].tolist(), "task_same": same[0, j].tolist(),
                                  "task_bits": np.stack((w_bit[0, j], y_bit[0, j]), axis=1).tolist(),
                                  "probe_same": same_tag[0, j].tolist(), "probe_markers": marker[0, j].tolist(),
                                  "probe_bits": mark_bit[0, j].tolist(), "clock": int(ticks[0, :j+1].sum())})
            clock += ticks.sum(axis=1)
            n_done += batch
        radius = sqrt(2*log_term/look)
        task = task_sum/look
        pilot = (probe_sum[:, 1]-probe_sum[:, 0])/(2*look*gain)
        cmd = (task > leakage+radius).astype(int)-(task < -leakage-radius).astype(int)
        weak = (pilot > radius/gain).astype(int)-(pilot < -radius/gain).astype(int)
        threshold = 1-plan["minimum_state_probability"]+radius/gain
        safe = (pilot > threshold).astype(int)-(pilot < -threshold).astype(int)
        verdict = np.stack((cmd*safe, cmd*weak, cmd))
        fresh = (choice == 0) & (verdict != 0)
        np.copyto(choice, verdict, where=fresh)
        np.copyto(delivery, clock, where=fresh)
        look_trace.append({"look": look, "task_sum": int(task_sum[0]), "probe_sum": probe_sum[0].tolist(),
                           "clock": int(clock[0]), "verdicts": verdict[:, 0].tolist()})
    calls = {rule: {tag: [int(np.sum((choice[i] == sign) & (delivery[i] <= t))) for t in plan["deadlines"]]
                    for sign, tag in zip((1, -1), ORIENTATIONS, strict=True)} for i, rule in enumerate(RULES)}
    return {"task_kernel": task_kernel.tolist(), "probe_kernel": probe_kernel.tolist(),
            "calls": calls, "trace": trace, "look_trace": look_trace}


def assess(plan, probabilities, scenarios, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    reverse = dict(zip(ORIENTATIONS, reversed(ORIENTATIONS), strict=True))
    good = ("regular", "reversed")

    def rate(case, sign, rule, call):
        return scenarios[case][sign]["calls"][rule][call][-1]/n

    def issued(case, sign, rule):
        return sum(rate(case, sign, rule, tag) for tag in ORIENTATIONS)

    gap = probabilities[:, 1].mean(axis=1)-probabilities[:, 0].mean(axis=1)
    alias = scenarios["selective_alias"]
    error = max(abs(a-b)/n for case, rows in scenarios.items() for sign, profile in rows.items()
                for rule, outcomes in profile["calls"].items() for tag, values in outcomes.items()
                for a, b in zip(values, frozen["scenarios"][case][sign]["calls"][rule][tag], strict=True))
    gates = {
        "physical_domain": bool(np.all(gap >= plan["minimum_physical_gaps"]))
                           and all(min(spec["prevalence"], 1-spec["prevalence"]) >= plan["minimum_state_probability"]
                                   for spec in plan["scenarios"].values()),
        "safe_correct": min(rate(case, s, "guarded", s) for case in good for s in ORIENTATIONS)
                        >= limits["minimum_safe_correct"]
                        and max(rate(case, s, "guarded", reverse[s]) for case in good for s in ORIENTATIONS)
                        <= limits["maximum_safe_wrong"],
        "command_reversed": min(rate("reversed", s, "command", reverse[s]) for s in ORIENTATIONS)
                            >= limits["minimum_command_wrong_after_reversal"],
        "selective_reversal": min(rate("selective_reversal", s, "marginal", reverse[s]) for s in ORIENTATIONS)
                              >= limits["minimum_naive_wrong_after_selectivity"]
                              and max(issued("selective_reversal", s, "guarded") for s in ORIENTATIONS)
                              <= limits["maximum_guarded_any_after_selectivity"],
        "alias_equal_kernel": all(np.allclose(alias["positive"][key], alias["negative"][key], rtol=0, atol=1e-14)
                                  for key in ("probe_kernel", "task_kernel")),
        "alias_abstains": max(issued("selective_alias", s, rule) for s in ORIENTATIONS for rule in RULES)
                          <= limits["maximum_alias_any"],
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
            probabilities += .5-probabilities.mean(axis=(1, 2), keepdims=True)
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
    check_replay(frozen["protocol_sha256"], digest, "source pilot freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "source pilot calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "source pilot holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
