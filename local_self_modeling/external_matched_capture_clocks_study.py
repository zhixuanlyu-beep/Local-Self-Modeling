"""Replay certification with independent opposite-order capture-clock matching."""

import argparse
from hashlib import sha256
from math import erfc, log, pi, sin, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_bias_amplitude_range_study import (
    CALIBRATION as AMPLITUDE_CALIBRATION, PLAN as AMPLITUDE_PLAN, fits_support, normalized,
)
from .external_equal_rate_certification_study import fit_sensor
from .external_feedback_study import load_plants, round_report
from .external_persistent_bias_certification_study import CALIBRATION as POLARITY_CALIBRATION, SOURCE_PLAN
from .external_private_order_action_clock_study import closure_laws, probability
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-matched-capture-clocks"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
METHODS = ("matched", "unmatched")


def clock_law(p):
    minus, plus = p
    products = [(1 - minus) * (1 - plus), minus * plus]
    return {"early_tv": abs(plus - minus), "overlap_limit": 1 - abs(plus - minus),
            "matched_mass_per_duration": products, "matched_probability": sum(products)}


def scalar_timeline(points, timing, mix, profile, plan, uniforms):
    time = 0
    change = plan["nuisance"]
    slots = plan["capture_ticks_from_round_start"]
    path = []
    for private, actual, shadow, first_bit, second_bit in uniforms:
        order = 1 if private < .5 else -1
        early = actual < timing[order == 1]
        alternative = shadow < timing[order == -1]
        capture = slots["short_second"] if early else slots["long_second"]
        if profile == "slow":
            angle = 2 * pi / change["slow_period_ticks"]
            b1 = change["slow_amplitude"] * sin(angle * (time + slots["first"]))
            b2 = change["slow_amplitude"] * sin(angle * (time + capture))
        else:
            b1 = change["phase_amplitude"]
            b2 = -b1 if early else b1
        p1, p2 = [
            mix/2 + (1-mix) * sum(erfc(-(b+s*x)/sqrt(2)) for x in points)/(2*len(points))
            for b, s in ((b1, order), (b2, -order))
        ]
        z = order * (int(first_bit < p1) - int(second_bit < p2))
        time += capture
        path.append((time, z, z if early == alternative else 0))
    return path


def simulate(points, timing, mix, profile, plan, uniforms):
    pairs, trials, _ = uniforms.shape
    clock = np.zeros(trials, dtype=int)
    threshold = log(1 / plan["false_budget"])
    rates = np.array(plan["bet_sizes"])
    capital = np.zeros((2, trials, len(rates)))
    deadlines = plan["deadlines_in_native_ticks"]
    sentinel = max(deadlines) + 1
    crossing = np.full((2, trials), sentinel)
    all_clocks = np.zeros((2, 2), dtype=int)
    retained = np.zeros((2, 2), dtype=int)
    slots = plan["capture_ticks_from_round_start"]
    change = plan["nuisance"]
    proof_count = 31
    direct = scalar_timeline(points, timing, mix, profile, plan, uniforms[:proof_count, 0])
    for index, sample in enumerate(uniforms):
        order = np.where(sample[:, 0] < .5, 1, -1)
        early = sample[:, 1] < np.where(order == 1, timing[1], timing[0])
        alternative = sample[:, 2] < np.where(order == -1, timing[1], timing[0])
        capture = np.where(early, slots["short_second"], slots["long_second"])
        good = early == alternative
        for a, first in enumerate((order == -1, order == 1)):
            for j, selected in enumerate((~early, early)):
                all_clocks[a, j] += np.count_nonzero(first & selected)
                retained[a, j] += np.count_nonzero(first & selected & good)
        if profile == "slow":
            scale = 2*pi/change["slow_period_ticks"]
            b1 = change["slow_amplitude"] * np.sin(scale * (clock + slots["first"]))
            b2 = change["slow_amplitude"] * np.sin(scale * (clock + capture))
        else:
            b1 = np.full(trials, change["phase_amplitude"])
            b2 = np.where(early, -b1, b1)
        p = probability(points, b1, 0, order, mix)
        q = probability(points, b2, 0, -order, mix)
        u = (sample[:, 3] < p).astype(int)
        w = (sample[:, 4] < q).astype(int)
        value = order * (u - w)
        filtered = value * good
        clock += capture
        observations = np.stack((filtered, value))
        capital += np.log1p(observations[..., None] * rates)
        log_mean = np.logaddexp.reduce(capital, axis=-1) - log(len(rates))
        newly = (crossing == sentinel) & (log_mean >= threshold) & (clock < sentinel)
        np.copyto(crossing, clock[None, :], where=newly)
        if index < proof_count:
            check_replay((int(clock[0]), int(value[0]), int(filtered[0])), direct[index],
                         "independent scalar capture timeline")
    return {
        "trials": trials, "simulated_rounds": pairs,
        "capture_counts_by_order": all_clocks.tolist(), "retained_counts_by_order": retained.tolist(),
        "first_crossing": {label: {str(n): int(np.count_nonzero(values <= n)) for n in deadlines}
                           for label, values in zip(METHODS, crossing, strict=True)},
    }


def run(plan, source, amplitude, polarity, contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    mix = source["receipt_randomization"]
    clock_plan = {"timing_threshold_shift_relative_gap": plan["clock_threshold_gap_fraction"]}
    slots = plan["capture_ticks_from_round_start"]
    proposal_cost = 2 * plan["clock_proposal_run_ticks"]
    check_replay(slots["first"], proposal_cost + 6, "two charged proposals before first native reading")
    check_replay(slots["short_second"], slots["first"] + 6, "independent consecutive short capture")
    rounds = max(plan["deadlines_in_native_ticks"]) // slots["short_second"]
    trials = plan["replicates_per_case"]
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        support = amplitude["plants"][name]
        prior = polarity["plants"][name]
        if "failure" in support or "failure" in prior:
            result[name] = {"failure": support.get("failure", prior.get("failure"))}
            continue
        try:
            progress = physical_progress(name, plant, contract[name], physical, "calibration" if training else "validation")
            sensor = fit_sensor(progress["clock"], source) if training else frozen["plants"][name]["clock_sensor"]
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        probabilities = closure_laws(progress["clock"], sensor, source, clock_plan)
        points = normalized(progress["payload"], prior["sensor"])
        rng = np.random.default_rng(seed + index)
        profile = {
            nuisance: {state: simulate(np.asarray(row), probability, mix, nuisance, plan, rng.random((rounds, trials, 5)))
                       for state, row, probability in zip(("failed", "restored"), points, probabilities, strict=True)}
            for nuisance in ("slow", "phase")
        }
        laws = list(map(clock_law, probabilities))
        result[name] = {"clock_sensor": sensor, "clock_probabilities": probabilities, "clock_laws": laws,
                        "progress": progress, "profiles": profile}
        if training:
            continue
        expected = frozen["plants"][name]["profiles"]
        worst = max(abs(count - expected[nuisance][state]["first_crossing"][method][deadline]) / trials
                    for nuisance, worlds in profile.items() for state, outcomes in worlds.items()
                    for method, times in outcomes["first_crossing"].items() for deadline, count in times.items())
        limits = plan["acceptance"]
        gates = {
            "frozen_response_support": fits_support(points, support["normalized_support"]),
            "action_clock_separation": min(row["early_tv"] for row in laws) >= limits["minimum_separation_of_action_clock_laws"],
            "matching_probability": min(row["matched_probability"] for row in laws) >= limits["minimum_matching_probability"],
            "matched_slow_power": profile["slow"]["restored"]["first_crossing"]["matched"]["6144"] / trials >= limits["minimum_matched_power_at_6144"],
            "matched_phase_false": profile["phase"]["failed"]["first_crossing"]["matched"]["12288"] / trials <= limits["maximum_matched_false_at_12288"],
            "unmatched_phase_failure": profile["phase"]["failed"]["first_crossing"]["unmatched"]["6144"] / trials >= limits["minimum_unmatched_false_at_6144"],
            "forecast_accuracy": worst <= limits["maximum_forecast_error"],
        }
        result[name].update(gates=gates, accepted=all(gates.values()), max_forecast_error=worst)
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    parent_raw = AMPLITUDE_PLAN.read_bytes()
    amp_raw, polarity_raw = AMPLITUDE_CALIBRATION.read_bytes(), POLARITY_CALIBRATION.read_bytes()
    check_replay(sha256(amp_raw).hexdigest(), plan["amplitude_calibration_sha256"], "frozen amplitude support")
    check_replay(sha256(polarity_raw).hexdigest(), read_json(parent_raw)["source_calibration_sha256"], "frozen polarity sensor")
    amplitude, polarity = read_json(amp_raw), read_json(polarity_raw)
    check_replay(amplitude["protocol_sha256"], sha256(parent_raw).hexdigest(), "amplitude protocol")
    source = read_json(SOURCE_PLAN.read_bytes())
    plant_raw = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(plant_raw).hexdigest(), source["plant_contract_sha256"], "plant contract")
    contract = read_json(plant_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(plan, source, amplitude, polarity, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("clock_laws", row) for name, row in rebuilt["plants"].items()})
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "matched capture protocol freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "matched capture calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(plan, source, amplitude, polarity, contract, plants, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "matched capture holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
