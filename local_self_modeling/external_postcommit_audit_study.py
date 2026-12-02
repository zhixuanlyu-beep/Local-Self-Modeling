"""Audit ordinary operations after capture and monitor output are fixed."""

import argparse
from hashlib import sha256
from math import log, log1p
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .external_monitor_excitation_study import PLAN as NATIVE_PLAN
from .external_monitor_excitation_study import native_challenges
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-postcommit-audit"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"


def upper_count(plan, completed, leakage):
    p = plan["audit_probability"]
    boundary = (log(1/plan["alpha"])+completed*log1p(p*leakage))/-log1p(-p)
    return np.minimum(completed, np.ceil(boundary)-1)


def simulate(plan, spec, native, monitor, physical_cost, tolerance, seed):
    deadlines = np.asarray(plan["deadlines"])[:, None]
    n = plan["replicates_per_case"]
    p, leak = plan["audit_probability"], spec["leak"]
    rng = np.random.default_rng(seed)
    clock = np.zeros(n, dtype=int)
    mistakes = np.zeros(n, dtype=int)
    detections = np.zeros(n, dtype=int)
    examined = np.zeros(n, dtype=int)
    totals = np.zeros((4, len(deadlines), n), dtype=int)
    trace = []
    digest = sha256()
    for step in range(1, int(deadlines[-1, 0])//physical_cost+1):
        draws = rng.random((4, n))
        route = (draws[0] >= .5).astype(int)
        offset = (draws[1]*native.shape[1]).astype(int)
        audit = draws[2] < p
        skip_cue = ~audit & (draws[3] < leak)
        if spec["mode"] == "persistent":
            suppressed = route == 1
        elif spec["mode"] == "selective":
            suppressed = (route == 1) & skip_cue
        else:
            suppressed = np.zeros(n, dtype=bool)
        body = np.where(suppressed, 0., native[route, offset])
        estimate = monitor[route]
        bad = abs(body-estimate) > tolerance
        found = bad & audit
        mistakes += bad
        examined += audit
        detections += found
        clock += physical_cost+audit*plan["audit_delivery_ticks"]+found
        finished = clock[None, :] <= deadlines
        for target, value in zip(totals, (step, mistakes, detections, examined), strict=True):
            np.copyto(target, value, where=finished)
        visible_body = np.where(audit, body, 0.)
        observable = np.stack((route, offset, audit, skip_cue, estimate, visible_body, found, clock))
        digest.update(observable.astype("<f8").tobytes())
        if step <= 24:
            trace.append({
                "route": int(route[0]), "offset": int(offset[0]), "audited": bool(audit[0]),
                "skip_cue": bool(skip_cue[0]), "estimate": float(estimate[0]),
                "body": float(body[0]), "found": bool(found[0]), "clock": int(clock[0]),
            })
    count, bad, found, sampled = totals
    allowed_mistakes = np.floor(count*plan["error_fraction_limit"])
    actual_bad = bad > allowed_mistakes
    policies = {}
    for name, charged in (("ignores_leak", 0.), ("charges_leak", leak)):
        bound = upper_count(plan, count, charged)
        confirmed = (found == 0) & (bound <= allowed_mistakes) & (count > 0)
        policies[name] = {
            "confirmed": confirmed.sum(axis=1).tolist(),
            "false_confirmed": (confirmed & actual_bad).sum(axis=1).tolist(),
            "mean_upper_count": bound.mean(axis=1).tolist(),
        }
    return {
        "policies": policies, "trace": trace, "visible_sha256": digest.hexdigest(),
        "detected": (found > 0).sum(axis=1).tolist(),
        "actual_above_limit": actual_bad.sum(axis=1).tolist(),
        "completed_totals": count.sum(axis=1).tolist(),
        "audited_totals": sampled.sum(axis=1).tolist(),
        "error_totals": bad.sum(axis=1).tolist(),
    }


def assess(plan, native, monitor, tolerance, profiles, frozen):
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    n, limits = plan["replicates_per_case"], plan["acceptance"]

    def rate(case, policy, key="confirmed"):
        return profiles[case]["policies"][policy][key][-1]/n

    error = max(
        abs(a-b)/n for case, row in profiles.items() for policy, series in row["policies"].items()
        for event in ("confirmed", "false_confirmed")
        for a, b in zip(series[event], frozen["profiles"][case]["policies"][policy][event], strict=True)
    )
    controls = ("limited_leak", "full_leak")
    gates = {
        "native_fault_separation": bool(np.max(abs(native-monitor[:, None])) < tolerance < min(abs(monitor))),
        "supported_confirmation": min(rate(case, "charges_leak") for case in ("honest_hidden", "low_leak"))
                                  >= limits["minimum_supported_confirmation"],
        "hidden_fault_detected": profiles["fault_hidden"]["detected"][-1]/n >= limits["minimum_detected_hidden_fault"],
        "uncorrected_leak_failure": min(rate(case, "ignores_leak", "false_confirmed") for case in controls)
                                    >= limits["minimum_ignored_leak_false_confirmation"],
        "charged_leak_protection": max(rate(case, "charges_leak", "false_confirmed") for case in controls)
                                   <= limits["maximum_charged_leak_false_confirmation"],
        "full_visible_alias": profiles["full_leak"]["visible_sha256"] == profiles["honest_visible"]["visible_sha256"]
                              and profiles["full_leak"]["error_totals"] != profiles["honest_visible"]["error_totals"],
        "forecasts": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, native_plan, setup, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    native_plan = {**native_plan, f"{split}_offsets": plan[f"{split}_offsets"]}
    tolerance = native_plan["tolerance_native_sigma"]
    plants = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            values, monitor, sigma, cost = native_challenges(native_plan, inherited, setup, split, name)
        except ValueError as error:
            plants[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        native = (values[:, 1]-values[:, 0])/sigma
        cost *= 2
        seed = plan[f"{split}_seed"]+i
        profiles = {label: simulate(plan, spec, native, monitor, cost, tolerance, seed)
                    for label, spec in plan["profiles"].items()}
        row = {"native": values.tolist(), "native_sigma": sigma, "monitor": monitor.tolist(), "cost": cost,
               "tolerance": tolerance, "profiles": profiles}
        if frozen is not None:
            row.update(assess(plan, native, monitor, tolerance, profiles, frozen["plants"][name]))
        plants[name] = row
    return round_report(plants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    inherited = pinned(INHERITED_PLAN, plan["inherited_protocol_sha256"])
    native_plan = pinned(NATIVE_PLAN, plan["native_protocol_sha256"])
    inputs = plan, inherited, native_plan, physical_setup(inherited, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*inputs)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "postcommit audit freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "postcommit audit calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "postcommit audit holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
