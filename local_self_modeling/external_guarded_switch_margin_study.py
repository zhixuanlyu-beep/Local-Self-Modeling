"""Test same-path certification with a fresh, class-blind displacement witness."""

import argparse
from hashlib import sha256
from math import erf, erfc, log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import fits_support, normalized
from .external_feedback_study import load_plants, round_report
from .external_late_sham_switch_study import CALIBRATION as LATE_CALIBRATION, PLAN as LATE_PLAN, STATES
from .external_persistent_bias_certification_study import SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN, closure_laws
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-guarded-switch-margin"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
METHODS = ("guarded", "generic", "stale")


def gaussian_cap(distance, envelope, mix):
    distance = np.asarray(distance)
    start = np.where(distance < 0, -envelope, np.clip(-distance/2, -envelope, envelope))
    return (1-mix)*(ndtr(start+distance)-ndtr(start))


def probabilities(points, shifts, profile, history_bias, mix):
    signs = np.array([-1, 1])
    base = signs[:, None, None] * (
        profile["offset"] + history_bias*signs[None, :, None] + profile["selector_shift"]*signs[None, None, :]
    )
    base[:, :, 1] += signs[:, None]*np.asarray(shifts)[None, :]
    sham = ndtr(base[:, :, 0])
    live = ndtr(base[:, :, 1, None]+signs[:, None, None]*points).mean(axis=-1)
    return mix/2 + (1-mix)*np.stack((sham, live), axis=-1)


def scalar_trace(points, timing, shifts, profile, history_bias, capture_ticks, mix, uniforms):
    previous = 1
    clock = 0
    for sign, select, capture, receipt, _ in uniforms:
        direction = 1 if sign < .5 else -1
        live = int(select < .5)
        offset = direction*(profile["offset"] + history_bias*(2*previous-1)
                            + profile["selector_shift"]*(2*live-1))
        inputs = [offset+direction*(x+shifts[previous]) for x in points] if live else [offset]
        expectation = mix/2+(1-mix)*sum(erfc(-x/sqrt(2)) for x in inputs)/(2*len(inputs))
        previous = int(receipt < expectation)
        clock += capture_ticks[int(capture >= timing[int(direction == 1)])] + previous
        yield clock, direction*(2*live-1)*(2*previous-1)


def simulate(points, timing, case, profile, support, mix, plan, late, private, rng):
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    short, long = late["capture_ticks"]
    rounds = max(deadlines)//short
    e = plan["guard_error_sigmas"]
    a = support["inner"]
    diameter = profile["certified_diameter"]
    history_bias = late["history_bias_sigmas"]
    envelope = abs(profile["offset"])+history_bias+abs(profile["selector_shift"])
    shifts = case["shifts_by_previous_bit"]
    available = case["guard_available"]
    table = probabilities(points, shifts, profile, history_bias, mix)
    generic = (1-mix)*erf(diameter/(2*sqrt(2)))
    stale = float(gaussian_cap(diameter-a+e, envelope, mix))
    bets = np.asarray(private["bet_sizes"])
    threshold = log(1/private["false_budget"])
    uniforms = rng.random((rounds, n, 5))
    expected_trace = list(scalar_trace(points, timing, shifts, profile, history_bias, (short, long), mix,
                                       uniforms[:23, 0]))

    capital = np.zeros((len(METHODS), n, len(bets)))
    crossing = np.full((len(METHODS), n), np.inf)
    clock = np.zeros(n, dtype=int)
    previous = np.ones(n, dtype=int)
    times = np.asarray(timing)
    displacement = np.asarray(shifts)
    misses = 0
    total_charge = 0.
    for step, draw in enumerate(uniforms):
        direction_index = (draw[:, 0] < .5).astype(int)
        direction = 2*direction_index-1
        live = (draw[:, 1] < .5).astype(int)
        capture = np.where(draw[:, 2] < times[direction_index], short, long)
        readout = (draw[:, 3] < table[direction_index, previous, live]).astype(int)
        raw = direction*(2*live-1)*(2*readout-1)
        latent = displacement[previous]
        upper = latent + 2*e*draw[:, 4]
        corrected = gaussian_cap(diameter-a+upper, envelope, mix) if available else np.zeros(n)
        if available:
            misses += int(np.count_nonzero(upper < latent))
            total_charge += corrected.sum()

        scores = np.stack((raw-corrected if available else corrected, raw-generic, raw-stale))
        capital += np.log1p(scores[..., None]*bets)
        clock += capture + readout
        previous = readout
        log_mean = np.logaddexp.reduce(capital, axis=-1) - log(len(bets))
        np.copyto(crossing, clock[None, :], where=np.isposinf(crossing) & (log_mean >= threshold))
        if step < len(expected_trace):
            check_replay((int(clock[0]), int(raw[0])), expected_trace[step], "guarded switch scalar chronology")

    return {
        "trials": n,
        "rounds": rounds,
        "probabilities": table.tolist(),
        "offset_envelope": envelope,
        "selector_diameter": diameter,
        "response_margin": a,
        "guard_reads": int(available)*rounds*n,
        "guard_misses": misses,
        "guarded_charge_range_by_previous_bit": [
            gaussian_cap(diameter-a+shift+np.array([0, 2*e]), envelope, mix).tolist() for shift in shifts
        ] if available else None,
        "mean_guarded_charge": float(total_charge/(rounds*n)) if available else None,
        "generic_charge": generic,
        "stale_charge": stale,
        "crossing": {method: {str(t): int(np.count_nonzero(traces <= t)) for t in deadlines}
                     for method, traces in zip(METHODS, crossing, strict=True)},
    }


def assess(profiles, plan, support, forecast):
    n = plan["replicates_per_case"]
    early, middle, last = (str(t) for t in plan["deadlines"])
    limits = plan["acceptance"]
    error = max(abs(count-forecast[case][state]["crossing"][method][t])/n
                for case, rows in profiles.items() for state, row in rows.items()
                for method, scores in row["crossing"].items() for t, count in scores.items())

    def rate(case, t, state, method="guarded"):
        return profiles[case][state]["crossing"][method][t]/n

    gates = {
        "native_support": support,
        "coverage": all(row["guard_misses"] == 0 for rows in profiles.values() for row in rows.values()),
        "guarded_false": max(rate(case, last, "failed") for case in profiles) <= limits["maximum_guarded_false"],
        "mild_power": rate("mild", early, "restored") >= limits["minimum_mild_guarded_power_at_6144"],
        "bounded_power": rate("bounded", last, "restored") >= limits["minimum_bounded_guarded_power_at_24576"],
        "paired_power_gain": rate("bounded", middle, "restored")-rate("bounded", middle, "restored", "generic")
                             >= limits["minimum_bounded_power_gain_at_12288"],
        "stale_false": min(rate(case, early, "failed", "stale") for case in ("drifting", "unavailable"))
                       >= limits["minimum_stale_false_at_6144"],
        "unavailable": all(rate("unavailable", last, state) == 0 for state in STATES),
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"gates": gates, "accepted": all(gates.values()), "max_forecast_error": error}


def run(plan, late, prior, frozen_late, source, private, contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    results = {}
    for index, (name, plant) in enumerate(plants.items()):
        progress = (frozen_late["plants"][name]["progress"] if training
                    else physical_progress(name, plant, contract[name], physical, "validation"))
        clock = prior["external-matched-capture-clocks"]["plants"][name]["clock_sensor"]
        timings = closure_laws(progress["clock"], clock, source, private)
        sensor = prior["external-persistent-bias-certification"]["plants"][name]["sensor"]
        points = normalized(progress["payload"], sensor)
        support = prior["external-bias-amplitude-range"]["plants"][name]["normalized_support"]
        mix = source["receipt_randomization"]
        rng = np.random.default_rng(seed+index)
        profiles = {
            case: {state: simulate(np.asarray(row), timing, spec, late["profiles"][spec["switch_profile"]],
                                   support, mix, plan, late, private, rng)
                   for state, row, timing in zip(STATES, points, timings, strict=True)}
            for case, spec in plan["profiles"].items()
        }
        results[name] = {"progress": progress, "timing": timings, "profiles": profiles}
        if not training:
            results[name].update(assess(profiles, plan, fits_support(points, support), frozen["plants"][name]["profiles"]))
    return round_report(results)


def pinned(path, digest):
    data = path.read_bytes()
    check_replay(sha256(data).hexdigest(), digest, str(path))
    return read_json(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    frozen_late = pinned(LATE_CALIBRATION, plan["late_switch_calibration_sha256"])
    late = pinned(LATE_PLAN, frozen_late["protocol_sha256"])
    prior = {name: pinned(ROOT / f"results/{name}-calibration.json", pin) for name, pin in late["pins"].items()}
    source = pinned(SOURCE_PLAN, plan["source_sha256"])
    private = pinned(PRIVATE_PLAN, plan["private_order_sha256"])
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    setup = (plan, late, prior, frozen_late, source, private, contract, load_plants(contract, args.pc_gym_source))
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "guarded margin freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "guarded margin calibration")
    report = {"calibration_sha256": sha256(raw_frozen).hexdigest(), "plants": run(*setup, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "guarded margin holdout")
    else:
        write_frozen(REPORT, report)
    print({name: p["gates"] for name, p in report["plants"].items()})


if __name__ == "__main__":
    main()
