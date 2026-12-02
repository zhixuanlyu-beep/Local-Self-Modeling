"""Replay late same-path sham selection under history- and orientation-aware bias."""

import argparse
from hashlib import sha256
from math import erf, erfc, log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_bias_amplitude_range_study import fits_support, normalized
from .external_feedback_study import load_plants, round_report
from .external_persistent_bias_certification_study import SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN, closure_laws, probability
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-late-sham-switch"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
METHODS = ("late_switch", "orientation_only")
STATES = ("failed", "restored")


def comparison_contract(points, mix, profile, history_bias):
    signs = np.array([-1, 1])
    offsets = signs[:, None, None] * (
        profile["offset"] + history_bias*signs[None, :, None] + profile["selector_shift"]*signs[None, None, :]
    )
    table = np.stack([
        probability(points if live else np.zeros(1), offsets[..., live].ravel(), 0,
                    np.repeat(signs, 2), mix).reshape((2, 2))
        for live in range(2)
    ], axis=-1)
    charge = (1-mix)*erf(profile["certified_diameter"]/(2*sqrt(2)))
    return table, charge


def scalar_trace(points, timing, mix, profile, plan, uniforms):
    history = 1
    clock = 0
    for sign, select, capture, receipt in uniforms:
        orientation = 1 if sign < .5 else -1
        live = select < .5
        offset = orientation*(profile["offset"] + plan["history_bias_sigmas"]*history
                              + profile["selector_shift"]*(2*live-1))
        values = points if live else [0.]
        rate = mix/2 + (1-mix)*sum(erfc(-(offset+orientation*x)/sqrt(2)) for x in values)/(2*len(values))
        readout = int(receipt < rate)
        clock += plan["capture_ticks"][int(capture >= timing[int(orientation == 1)])] + readout
        history = 2*readout-1
        yield clock, orientation*(2*live-1)*history, orientation*live*history


def simulate(points, timing, mix, profile, plan, private, rng):
    trials = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    short, long = plan["capture_ticks"]
    rounds = max(deadlines)//short
    timings = np.asarray(timing)
    bets = np.asarray(private["bet_sizes"])
    threshold = log(1/private["false_budget"])
    uniforms = rng.random((rounds, trials, 4))
    table, charge = comparison_contract(points, mix, profile, plan["history_bias_sigmas"])
    check_trace = list(scalar_trace(points, timing, mix, profile, plan, uniforms[:23, 0]))

    clock = np.zeros(trials, dtype=int)
    previous = np.ones(trials, dtype=int)
    capital = np.zeros((len(METHODS), trials, len(bets)))
    crossing = np.full((len(METHODS), trials), np.inf)
    for step, draw in enumerate(uniforms):
        pos = (draw[:, 0] < .5).astype(int)
        direction = 2*pos-1
        live = (draw[:, 1] < .5).astype(int)
        capture = np.where(draw[:, 2] < timings[pos], short, long)
        readout = (draw[:, 3] < table[pos, previous, live]).astype(int)
        reading_sign = 2*readout-1
        raw = direction*(2*live-1)*reading_sign
        naive = direction*live*reading_sign
        clock += capture + readout
        previous = readout

        scores = np.stack((raw-charge, naive))
        capital += np.log1p(scores[..., None]*bets)
        log_mean = np.logaddexp.reduce(capital, axis=-1) - log(len(bets))
        np.copyto(crossing, clock[None, :], where=np.isposinf(crossing) & (log_mean >= threshold))
        if step < len(check_trace):
            check_replay(check_trace[step], (int(clock[0]), int(raw[0]), int(naive[0])), "late switch scalar chronology")

    conditional = np.array([-1, 1])[:, None]*(table[..., 1]-table[..., 0])
    return {
        "trials": trials,
        "simulated_rounds": rounds,
        "probabilities": table.tolist(),
        "raw_mean_by_sign_and_history": conditional.tolist(),
        "deduction": charge,
        "crossing": {method: {str(n): int(np.count_nonzero(v <= n)) for n in deadlines}
                     for method, v in zip(METHODS, crossing, strict=True)},
    }


def assess(profiles, plan, support, forecast):
    trials = plan["replicates_per_case"]
    early, middle, last = (str(n) for n in plan["deadlines"])
    limits = plan["acceptance"]
    error = max(abs(count-forecast[name][state]["crossing"][method][n])/trials
                for name, profile in profiles.items() for state, row in profile.items()
                for method, scores in row["crossing"].items() for n, count in scores.items())

    def rate(profile, n, state="failed", method="late_switch"):
        return profiles[profile][state]["crossing"][method][n]/trials

    gates = {
        "response_support": support,
        "valid_false_risk": max(rate(name, last) for name in profiles if name != "switch_leak")
                           <= limits["maximum_valid_false"],
        "mild_power": rate("mild", early, "restored") >= limits["minimum_mild_power_at_6144"],
        "bounded_power": rate("bounded_switch_effect", last, "restored") >= limits["minimum_bounded_power_at_24576"],
        "orientation_negative_control": rate("orientation_visible", middle, method="orientation_only")
                                        >= limits["minimum_orientation_naive_false_at_12288"],
        "switch_negative_control": rate("switch_leak", middle) >= limits["minimum_leaked_switch_false_at_12288"],
        "saturation_negative_control": rate("saturation", last, "restored") <= limits["maximum_saturated_power"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"gates": gates, "accepted": all(gates.values()), "max_forecast_error": error}


def run(plan, prior, source, private, contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        seed_progress = prior["external-local-bias-witness"]["plants"][name]["progress"]
        progress = seed_progress if training else physical_progress(name, plant, contract[name], physical, "validation")
        clock_sensor = prior["external-matched-capture-clocks"]["plants"][name]["clock_sensor"]
        timings = closure_laws(progress["clock"], clock_sensor, source, private)
        sensor = prior["external-persistent-bias-certification"]["plants"][name]["sensor"]
        points = normalized(progress["payload"], sensor)
        mix = source["receipt_randomization"]
        rng = np.random.default_rng(seed+index)
        profiles = {
            profile: {state: simulate(np.asarray(row), timing, mix, spec, plan, private, rng)
                      for state, row, timing in zip(STATES, points, timings, strict=True)}
            for profile, spec in plan["profiles"].items()
        }
        result[name] = {"progress": progress, "timing": timings, "profiles": profiles}
        if not training:
            support = prior["external-bias-amplitude-range"]["plants"][name]["normalized_support"]
            result[name].update(assess(profiles, plan, fits_support(points, support), frozen["plants"][name]["profiles"]))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    prior = {}
    for name, pin in plan["pins"].items():
        payload = (ROOT / f"results/{name}-calibration.json").read_bytes()
        check_replay(sha256(payload).hexdigest(), pin, name)
        prior[name] = read_json(payload)
    source = read_json(SOURCE_PLAN.read_bytes())
    private = read_json(PRIVATE_PLAN.read_bytes())
    raw_contract = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(raw_contract).hexdigest(), source["plant_contract_sha256"], "native dynamics")
    contract = read_json(raw_contract)
    setup = (plan, prior, source, private, contract, load_plants(contract, args.pc_gym_source))
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            for name, plant in rebuilt["plants"].items():
                print(name, {p: {s: r["crossing"]["late_switch"] for s, r in rows.items()}
                             for p, rows in plant["profiles"].items()})
            return
    raw_frozen = CALIBRATION.read_bytes()
    frozen = read_json(raw_frozen)
    check_replay(frozen["protocol_sha256"], digest, "late switch freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "late switch calibration")
    report = {"calibration_sha256": sha256(raw_frozen).hexdigest(), "plants": run(*setup, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "late switch holdout")
    else:
        write_frozen(REPORT, report)
    print({name: p["gates"] for name, p in report["plants"].items()})


if __name__ == "__main__":
    main()
