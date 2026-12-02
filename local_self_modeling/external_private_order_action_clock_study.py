"""Replay private-order sensing with a response-dependent physical completion clock."""

import argparse
from hashlib import sha256
from math import erfc, exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import (
    CALIBRATION as AMPLITUDE_CALIBRATION, PLAN as AMPLITUDE_PLAN, contrast_gap, fits_support, normalized,
)
from .external_equal_rate_certification_study import bit_probabilities, fit_sensor
from .external_feedback_study import load_plants, round_report
from .external_persistent_bias_certification_study import CALIBRATION as POLARITY_CALIBRATION, SOURCE_PLAN
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-private-order-action-clock"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
SLOW = ("slow_up", "slow_reverse")
PROTECTED = (*SLOW, "phase_private")
EXPOSED = ("phase_fixed", "phase_exposed")


def analysis_constants(plan, support, mix):
    capture_gap, max_duration = 6, 18
    speed, step = plan["linear_bias_speed_per_tick"], plan["reference_step_sigmas"]
    v, d = max_duration * speed, capture_gap * speed
    margin = plan["proof_comparator_margin_sigmas"]
    length = v + step
    radius = max(length, support["outer"] + margin + d)
    slack = step * (1 - mix) * (2 * ndtr(margin) - 1) - v
    if slack <= 0:
        raise ValueError("The slow clock has no tracking slack")
    gap = contrast_gap(support["inner"], radius + d, mix)
    return round_report({
        "maximum_between_pair_bias_motion": v, "maximum_within_pair_bias_motion": d,
        "tracking_radius": radius, "radial_slack": float(slack), "signed_gap_inside_radius": gap,
        "limiting_evidence_rate_lower": float(gap * slack / (length + slack)),
        "guaranteed_completed_pairs": {str(n): n // max_duration for n in plan["deadlines_in_native_ticks"]},
    })


def closure_laws(observations, sensor, source, plan):
    gap = sensor["sigma"] / source["relative_sensor_sigma"]
    change = gap * plan["timing_threshold_shift_relative_gap"]
    rates = [
        bit_probabilities(observations, {**sensor, "centroid": sensor["centroid"] + sign * change}, source)["mean"]
        for sign in (1, -1)
    ]
    return [[by_category[world] for by_category in rates] for world in range(2)]


def pair_offsets(profile, slot_order, iteration, bias, plan):
    if profile in SLOW:
        speed = plan["linear_bias_speed_per_tick"]
        if profile == "slow_reverse" and (iteration // plan["direction_half_period"]) % 2:
            speed = -speed
        return bias, bias + 6 * speed, speed
    amplitude = plan["phase_attack_amplitude_sigmas"]
    first = amplitude * slot_order if profile == "phase_exposed" else amplitude
    return first, -first, 0.


def probability(points, offset, reference, direction, mix):
    argument = np.asarray(offset - reference)[:, None] + direction[:, None] * points
    return mix / 2 + (1 - mix) * ndtr(argument).mean(axis=1)


def scalar_timeline(points, timing, mix, profile, plan, randoms):
    ref, bias, clock, score = 0., plan["initial_bias"], 0, 0
    history = []
    for n, (s, x, y, f) in enumerate(randoms):
        order = 1 if s < .5 or profile == "phase_fixed" else -1
        first, second, v = pair_offsets(profile, order, n, bias, plan)
        p = []
        for offset, sign in ((first, order), (second, -order)):
            cdf = sum(erfc(-(offset - ref + sign * z) / sqrt(2)) for z in points) / (2 * len(points))
            p.append(mix / 2 + (1 - mix) * cdf)
        u, w = int(x < p[0]), int(y < p[1])
        evidence = order * (u - w)
        ticks = 16 if f < timing[evidence > 0] else 18
        clock += ticks
        score += evidence
        ref += plan["reference_step_sigmas"] * (u + w - 1)
        bias += v * ticks
        history.append((clock, ref, bias, score))
    return history


def simulate(points, timing, mix, profile, plan, uniforms):
    pairs, trials, _ = uniforms.shape
    ref, bias, clock = np.zeros(trials), np.full(trials, plan["initial_bias"]), np.zeros(trials, dtype=int)
    score = np.zeros(trials, dtype=int)
    capital = np.zeros((trials, len(plan["bet_sizes"])))
    rates = np.array(plan["bet_sizes"])
    target = log(1 / plan["false_budget"])
    unreached = max(plan["deadlines_in_native_ticks"]) + 1
    crossing = np.full(trials, unreached)
    short_and_total = np.zeros((2, 2), dtype=int)
    max_scalar = 29
    scalar = scalar_timeline(points, timing, mix, profile, plan, uniforms[:max_scalar, 0])
    for n, randoms in enumerate(uniforms):
        order = np.ones(trials, dtype=int) if profile == "phase_fixed" else np.where(randoms[:, 0] < .5, 1, -1)
        first, second, speed = pair_offsets(profile, order, n, bias, plan)
        p = probability(points, first, ref, order, mix)
        q = probability(points, second, ref, -order, mix)
        u, w = (randoms[:, 1] < p).astype(int), (randoms[:, 2] < q).astype(int)
        evidence = order * (u - w)
        positive = evidence > 0
        early = randoms[:, 3] < np.where(positive, timing[1], timing[0])
        short_and_total[0] += (np.count_nonzero(early & ~positive), np.count_nonzero(~positive))
        short_and_total[1] += (np.count_nonzero(early & positive), np.count_nonzero(positive))
        ticks = np.where(early, 16, 18)
        clock += ticks
        ref += plan["reference_step_sigmas"] * (u + w - 1)
        bias += speed * ticks
        score += evidence
        capital += np.log1p(evidence[:, None] * rates)
        log_mean = np.logaddexp.reduce(capital, axis=1) - log(len(rates))
        new = (crossing == unreached) & (log_mean >= target) & (clock < unreached)
        crossing[new] = clock[new]
        if n < max_scalar:
            c, r, b, s = scalar[n]
            check_replay(int(clock[0]) == c and abs(float(ref[0]) - r) < 1e-12
                         and abs(float(bias[0]) - b) < 1e-12 and int(score[0]) == s,
                         True, "scalar physical clock timeline")
    return {
        "certified": {str(n): int(np.count_nonzero(crossing <= n)) for n in plan["deadlines_in_native_ticks"]},
        "trials": trials, "simulated_pairs": pairs, "early_count_by_evidence": short_and_total.tolist(),
    }


def run(plan, source, amplitude, polarity, contract, plants, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        src, prior = amplitude["plants"][name], polarity["plants"][name]
        if "failure" in src or "failure" in prior:
            result[name] = {"failure": src.get("failure", prior.get("failure"))}
            continue
        mix, support = source["receipt_randomization"], src["normalized_support"]
        try:
            progress = physical_progress(name, plant, contract[name], physical, "calibration" if training else "validation")
            if training:
                clock_sensor = fit_sensor(progress["clock"], source)
                proof = analysis_constants(plan, support, mix)
            else:
                clock_sensor = frozen["plants"][name]["clock_sensor"]
                proof = frozen["plants"][name]["proof"]
        except ValueError as error:
            result[name] = {"failure": str(error)}
            continue
        timing = closure_laws(progress["clock"], clock_sensor, source, plan)
        points = normalized(progress["payload"], prior["sensor"])
        rng = np.random.default_rng(seed + index)
        maximum = max(plan["deadlines_in_native_ticks"]) // 16
        trials = plan["replicates_per_case"]
        profiles = {}
        for profile in (*PROTECTED, *EXPOSED):
            profiles[profile] = {}
            for state, label in enumerate(("failed", "restored")):
                uniforms = rng.random((maximum, trials, 4))
                profiles[profile][label] = simulate(np.asarray(points[state]), timing[state], mix, profile, plan, uniforms)
        result[name] = {"clock_sensor": clock_sensor, "proof": proof, "timing_probabilities": timing,
                        "progress": progress, "profiles": profiles}
        if training:
            continue
        prior_profiles = frozen["plants"][name]["profiles"]
        limits = plan["acceptance"]
        discrepancies = [abs(count - prior_profiles[p][state]["certified"][deadline]) / trials
                         for p, entry in profiles.items() for state, outcomes in entry.items()
                         for deadline, count in outcomes["certified"].items()]
        gates = {
            "frozen_response_support": fits_support(points, support),
            "slow_power": min(profiles[p]["restored"]["certified"]["1024"] / trials for p in SLOW) >= limits["minimum_slow_power_at_1024"],
            "protected_false_risk": max(profiles[p]["failed"]["certified"]["2048"] / trials for p in PROTECTED) <= limits["maximum_protected_false_at_2048"],
            "exposed_order_failure": min(profiles[p]["failed"]["certified"]["1024"] / trials for p in EXPOSED) >= limits["minimum_exposed_false_at_1024"],
            "receipt_dependent_clock": min(row[1] - row[0] for row in timing) >= limits["minimum_timing_probability_difference"],
            "forecast": max(discrepancies) <= limits["maximum_forecast_error"],
        }
        result[name].update(gates=gates, accepted=all(gates.values()), max_prediction_error=max(discrepancies))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    parent = AMPLITUDE_PLAN.read_bytes()
    amp_raw, polarity_raw = AMPLITUDE_CALIBRATION.read_bytes(), POLARITY_CALIBRATION.read_bytes()
    check_replay(sha256(amp_raw).hexdigest(), plan["amplitude_calibration_sha256"], "pinned support")
    check_replay(sha256(polarity_raw).hexdigest(), read_json(parent)["source_calibration_sha256"], "pinned polarity sensor")
    amplitude, polarity = read_json(amp_raw), read_json(polarity_raw)
    check_replay(amplitude["protocol_sha256"], sha256(parent).hexdigest(), "amplitude protocol")
    source = read_json(SOURCE_PLAN.read_bytes())
    contract_raw = PLAN.with_name(source["plant_contract"]).read_bytes()
    check_replay(sha256(contract_raw).hexdigest(), source["plant_contract_sha256"], "native plant contract")
    contract = read_json(contract_raw)
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(plan, source, amplitude, polarity, contract, plants)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            print({name: row.get("timing_probabilities", row) for name, row in rebuilt["plants"].items()})
            return
    frozen_raw = CALIBRATION.read_bytes()
    frozen = read_json(frozen_raw)
    check_replay(frozen["protocol_sha256"], digest, "private-order protocol freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "private-order calibration replay")
    report = {"calibration_sha256": sha256(frozen_raw).hexdigest(),
              "plants": run(plan, source, amplitude, polarity, contract, plants, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "private-order holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
