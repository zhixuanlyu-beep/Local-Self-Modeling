"""Compare reversible live-input actions on either side of an additive fault."""

import argparse
from hashlib import sha256
from math import erfc, exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import fits_support, normalized
from .external_feedback_study import load_plants, round_report
from .external_guarded_switch_margin_study import CALIBRATION as GUARDED_CALIBRATION, PLAN as GUARDED_PLAN, pinned
from .external_interleaved_pilots_study import CALIBRATION as PILOT_CALIBRATION, PLAN as PILOT_PLAN
from .external_late_sham_switch_study import CALIBRATION as LATE_CALIBRATION, PLAN as LATE_PLAN, STATES
from .external_persistent_bias_certification_study import SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN, closure_laws
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-positioned-polarity"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
OUTPUTS = ("early_task", "late_task", "middle_fault", "positive_sign_mismatch")


def inputs_through_gate(points, sign, middle, early, upstream):
    value = points+upstream
    return sign*value+middle if early else sign*(value+middle)


def probability_table(points, profile, plan, mix):
    detector = plan["detector"]
    links = {"normal": ndtr, "logistic": expit}
    table = np.empty((2, 2, 2, 2))
    for orientation_index, orientation in enumerate((-1, 1)):
        for history, middle in enumerate(profile["middle_by_previous_bit"]):
            for placement in (0, 1):
                for sign_index, sign in enumerate((-1, 1)):
                    value = inputs_through_gate(points, sign, middle, placement == 0, profile["upstream"])
                    offset = detector["offsets"][history]+orientation*plan["orientation_offset"]
                    transformed = detector["gains"][history]*(value+offset)
                    p = links[detector["families"][history]](transformed).mean()
                    table[orientation_index, history, placement, sign_index] = mix/2+(1-mix)*p
    return table


def scalar_trace(points, timing, capture_ticks, profile, plan, mix, uniforms):
    history, clock = 1, 0
    detector = plan["detector"]
    for orient, u, v, schedule, receipt in uniforms:
        orientation = 1 if orient < .5 else -1
        early = u < .5
        sign = 1 if v < .5 else -1
        offset = detector["offsets"][history]+orientation*plan["orientation_offset"]
        middle = profile["middle_by_previous_bit"][history]
        gain = detector["gains"][history]
        inputs = [gain*(sign*(x+profile["upstream"])+middle*(1 if early else sign)+offset) for x in points]
        probabilities = ([erfc(-x/sqrt(2))/2 for x in inputs] if detector["families"][history] == "normal"
                         else [1/(1+exp(-x)) for x in inputs])
        aligned = 1 if receipt < mix/2+(1-mix)*sum(probabilities)/len(probabilities) else -1
        history = (1+orientation*aligned)//2
        clock += capture_ticks[int(schedule >= timing[int(orientation == 1)])]+history
        yield clock, early, sign, aligned


def simulate(points, timing, capture_ticks, profile, mix, plan, private, rng):
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    short, long = capture_ticks
    rounds = max(deadlines)//short
    threshold = log(1/private["false_budget"])
    bets = np.array([plan["task_bet"], plan["task_bet"], plan["localizer_bet"],
                     plan["identity_bet"], plan["identity_bet"]])[:, None]
    table = probability_table(points, profile, plan, mix)
    uniforms = rng.random((rounds, n, 5))
    sample = list(scalar_trace(points, timing, capture_ticks, profile, plan, mix, uniforms[:23, 0]))
    timing = np.asarray(timing)

    clock = np.zeros(n, dtype=int)
    history = np.ones(n, dtype=int)
    capital = np.zeros((5, n))
    crossing = np.full((len(OUTPUTS), n), np.inf)
    for step, draw in enumerate(uniforms):
        orientation_index = (draw[:, 0] < .5).astype(int)
        orientation = 2*orientation_index-1
        early = draw[:, 1] < .5
        sign_index = (draw[:, 2] < .5).astype(int)
        sign = 2*sign_index-1
        capture = np.where(draw[:, 3] < timing[orientation_index], short, long)
        p = table[orientation_index, history, 1-early, sign_index]
        aligned = 2*(draw[:, 4] < p)-1
        history = (1+orientation*aligned)//2
        clock += capture+history
        if step < len(sample):
            check_replay((int(clock[0]), bool(early[0]), int(sign[0]), int(aligned[0])),
                         sample[step], "positioned polarity scalar chronology")

        oriented_placement = (2*early-1)*aligned
        identity = sign_index*oriented_placement
        scores = np.stack((early*sign*aligned, (~early)*sign*aligned, (1-sign_index)*oriented_placement,
                           identity, -identity))
        capital += np.log1p(bets*scores)
        mismatch = np.logaddexp(capital[3], capital[4])-log(2)
        reached = np.stack((capital[0], capital[1], capital[2], mismatch)) >= threshold
        np.copyto(crossing, clock[None, :], where=np.isposinf(crossing) & reached)

    return {
        "trials": n,
        "rounds": rounds,
        "aligned_probabilities": table.tolist(),
        "crossing": {event: {str(t): int(np.count_nonzero(times <= t)) for t in deadlines}
                     for event, times in zip(OUTPUTS, crossing, strict=True)},
    }


def assess(profiles, plan, support, frozen):
    n = plan["replicates_per_case"]
    early, middle, last = (str(t) for t in plan["deadlines"])
    limits = plan["acceptance"]
    error = max(abs(hits-frozen[case][state]["crossing"][event][t])/n
                for case, rows in profiles.items() for state, row in rows.items()
                for event, series in row["crossing"].items() for t, hits in series.items())

    def rate(case, state, event, t=last):
        return profiles[case][state]["crossing"][event][t]/n

    valid_false = [
        *(rate(case, "failed", "early_task") for case in ("healthy", "middle", "saturated_middle")),
        rate("healthy", "failed", "late_task"),
        *(rate(case, state, "middle_fault") for case in ("healthy", "upstream_alias") for state in STATES),
        *(rate(case, state, "positive_sign_mismatch") for case in profiles for state in STATES),
    ]
    gates = {
        "native_support": support,
        "valid_false": max(valid_false) <= limits["maximum_valid_false"],
        "healthy_early_power": rate("healthy", "restored", "early_task", early)
                               >= limits["minimum_healthy_early_power_at_6144"],
        "middle_early_power": rate("middle", "restored", "early_task") >= limits["minimum_middle_early_power_at_24576"],
        "middle_localization": min(rate("middle", state, "middle_fault", early) for state in STATES)
                               >= limits["minimum_middle_fault_detection_at_6144"],
        "late_middle_false": rate("middle", "failed", "late_task") >= limits["minimum_middle_late_false_at_24576"],
        "upstream_alias": min(rate("upstream_alias", "failed", task, middle) for task in ("early_task", "late_task"))
                          >= limits["minimum_upstream_early_and_late_false_at_12288"],
        "saturation": rate("saturated_middle", "restored", "early_task") <= limits["maximum_saturated_early_power_at_24576"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def run(plan, prior, old, source, private, contract, plants, capture_ticks, *, frozen=None):
    training = frozen is None
    seed = plan["calibration_seed"] if training else plan["validation_seed"]
    physical = {**source, "validation_offsets": plan["validation_offsets"]}
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        progress = (old["plants"][name]["progress"] if training
                    else physical_progress(name, plant, contract[name], physical, "validation"))
        clock = prior["external-matched-capture-clocks"]["plants"][name]["clock_sensor"]
        timings = closure_laws(progress["clock"], clock, source, private)
        sensor = prior["external-persistent-bias-certification"]["plants"][name]["sensor"]
        points = normalized(progress["payload"], sensor)
        support = prior["external-bias-amplitude-range"]["plants"][name]["normalized_support"]
        rng = np.random.default_rng(seed+index)
        profiles = {
            case: {state: simulate(np.asarray(values), timing, capture_ticks, profile, source["receipt_randomization"],
                                   plan, private, rng)
                   for state, values, timing in zip(STATES, points, timings, strict=True)}
            for case, profile in plan["profiles"].items()
        }
        result[name] = {"progress": progress, "timing": timings, "profiles": profiles}
        if not training:
            result[name].update(assess(profiles, plan, fits_support(points, support), frozen["plants"][name]["profiles"]))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    old = pinned(PILOT_CALIBRATION, plan["interleaved_calibration_sha256"])
    previous_plan = pinned(PILOT_PLAN, old["protocol_sha256"])
    guarded = pinned(GUARDED_CALIBRATION, previous_plan["guarded_calibration_sha256"])
    guarded_plan = pinned(GUARDED_PLAN, guarded["protocol_sha256"])
    late = pinned(LATE_CALIBRATION, guarded_plan["late_switch_calibration_sha256"])
    late_plan = pinned(LATE_PLAN, late["protocol_sha256"])
    prior = {name: pinned(ROOT / f"results/{name}-calibration.json", pin) for name, pin in late_plan["pins"].items()}
    source = pinned(SOURCE_PLAN, plan["source_sha256"])
    private = pinned(PRIVATE_PLAN, plan["private_order_sha256"])
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    setup = (plan, prior, old, source, private, contract, load_plants(contract, args.pc_gym_source), late_plan["capture_ticks"])
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    data = CALIBRATION.read_bytes()
    frozen = read_json(data)
    check_replay(frozen["protocol_sha256"], digest, "positioned polarity freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "positioned polarity calibration")
    report = {"calibration_sha256": sha256(data).hexdigest(), "plants": run(*setup, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "positioned polarity holdout")
    else:
        write_frozen(REPORT, report)
    print({name: p["gates"] for name, p in report["plants"].items()})


if __name__ == "__main__":
    main()
