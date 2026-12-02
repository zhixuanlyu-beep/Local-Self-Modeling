"""Calibrate detection using randomized high and low inputs on the live path."""

import argparse
from hashlib import sha256
from math import cosh, erfc, exp, log, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import fits_support, normalized
from .external_feedback_study import load_plants, round_report
from .external_guarded_switch_margin_study import CALIBRATION as GUARDED_CALIBRATION, PLAN as GUARDED_PLAN, pinned
from .external_late_sham_switch_study import CALIBRATION as LATE_CALIBRATION, PLAN as LATE_PLAN, STATES
from .external_persistent_bias_certification_study import SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN, closure_laws
from .external_random_clock_equal_rate_study import physical_progress
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-interleaved-pilots"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
EVENTS = ("task", "pilot", "off_path", "transfer_breach", "pilot_ready", "readiness_without_task")


def probability_table(points, a, swap, plan, mix):
    links = {"normal": ndtr, "logistic": expit}
    inputs = (points+swap["live_shift"], np.array([-a]), np.array([a]), np.array([-a+plan["off_path_shift"]]))
    return np.array([
        [
            [mix/2+(1-mix)*float(np.mean(links[family](gain*(values+offset+sign*plan["orientation_offset"]))))
             for values in inputs]
            for family, gain, offset in zip(swap["family_by_previous_bit"], swap["gain_by_previous_bit"],
                                            swap["offset_by_previous_bit"], strict=True)
        ]
        for sign in (-1, 1)
    ])


def scalar_trace(points, a, swap, plan, timing, capture_ticks, mix, uniforms):
    previous, clock = 1, 0
    for orientation, u, scheduler, receipt in uniforms:
        sign = 1 if orientation < .5 else -1
        selected = int(4*u)
        inputs = ([x+swap["live_shift"] for x in points], [-a], [a], [-a+plan["off_path_shift"]])[selected]
        offset = swap["offset_by_previous_bit"][previous]+sign*plan["orientation_offset"]
        gain = swap["gain_by_previous_bit"][previous]
        family = swap["family_by_previous_bit"][previous]
        values = [gain*(x+offset) for x in inputs]
        scores = ([erfc(-v/sqrt(2))/2 for v in values] if family == "normal"
                  else [1/(1+exp(-v)) for v in values])
        aligned = 1 if receipt < mix/2+(1-mix)*sum(scores)/len(scores) else -1
        previous = (1+sign*aligned)//2
        clock += capture_ticks[int(scheduler >= timing[int(sign == 1)])]+previous
        yield clock, selected, aligned


def simulate(points, timing, a, shape, plan, capture_ticks, mix, private, rng):
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    short, long = capture_ticks
    rounds = max(deadlines)//short
    bet, tilt = plan["bet"], plan["transfer_tilt"]
    log_mgf = log((1+cosh(-tilt*log1p(-bet)))/2)
    threshold = log(1/private["false_budget"])
    transfer_origin = log(1/plan["transfer_risk"])
    table = probability_table(points, a, shape, plan, mix)
    uniforms = rng.random((rounds, n, 4))
    trace = list(scalar_trace(points, a, shape, plan, timing, capture_ticks, mix, uniforms[:23, 0]))
    timing = np.asarray(timing)

    clock = np.zeros(n, dtype=int)
    previous = np.ones(n, dtype=int)
    task, pilot, outside = np.zeros((3, n))
    crossing = np.full((len(EVENTS), n), np.inf)
    pos_log, neg_log = log1p(bet), log1p(-bet)
    for step, draw in enumerate(uniforms, 1):
        pos = (draw[:, 0] < .5).astype(int)
        sign = 2*pos-1
        arm = (4*draw[:, 1]).astype(int)
        capture = np.where(draw[:, 2] < timing[pos], short, long)
        aligned = draw[:, 3] < table[pos, previous, arm]
        previous = (1+sign*(2*aligned-1))//2
        clock += capture+previous
        if step <= len(trace):
            check_replay((int(clock[0]), int(arm[0]), int(2*aligned[0]-1)),
                         trace[step-1], "interleaved pilots scalar chronology")

        high = np.where(aligned, pos_log, neg_log)
        low = np.where(aligned, neg_log, pos_log)
        shared_low = (arm == 1)*low
        live = (arm == 0)*high
        task += live+shared_low
        pilot += (arm == 2)*high+shared_low
        outside += live+(arm == 3)*low
        gap = (transfer_origin+step*log_mgf)/tilt
        ready = pilot >= threshold+gap
        reached = (
            task >= threshold,
            pilot >= threshold,
            outside >= threshold,
            pilot-task >= gap,
            ready,
            ready & (task < threshold) & np.isposinf(crossing[0]),
        )
        np.copyto(crossing, clock[None, :], where=np.isposinf(crossing) & reached)

    return {
        "trials": n,
        "rounds": rounds,
        "pilot_amplitude": a,
        "aligned_probabilities": table.tolist(),
        "transfer_log_mgf": log_mgf,
        "crossing": {event: {str(t): int(np.count_nonzero(times <= t)) for t in deadlines}
                     for event, times in zip(EVENTS, crossing, strict=True)},
    }


def assess(profiles, plan, support, forecast):
    n = plan["replicates_per_case"]
    early, middle, last = (str(t) for t in plan["deadlines"])
    limits = plan["acceptance"]
    error = max(abs(hits-forecast[profile][state]["crossing"][event][t])/n
                for profile, rows in profiles.items() for state, row in rows.items()
                for event, series in row["crossing"].items() for t, hits in series.items())

    def rate(profile, state, event, t):
        return profiles[profile][state]["crossing"][event][t]/n

    valid = ("shared", "changing_link", "saturated")
    informative = ("shared", "changing_link")
    gates = {
        "native_support": support,
        "task_false": max(rate(p, "failed", "task", last) for p in valid) <= limits["maximum_valid_task_false"],
        "task_power": min(rate(p, "restored", "task", early) for p in informative)
                      >= limits["minimum_valid_task_power_at_6144"],
        "pilot_readiness": rate("shared", "restored", "pilot_ready", last)
                           >= limits["minimum_shared_pilot_readiness_at_24576"],
        "transfer": max(rate(p, "restored", "transfer_breach", last) for p in valid)
                    <= limits["maximum_transfer_breach_at_24576"],
        "off_path_false": min(rate(p, "failed", "off_path", middle) for p in informative)
                          >= limits["minimum_off_path_false_at_12288"],
        "split_path_false": rate("live_path_split", "failed", "task", middle)
                            >= limits["minimum_split_path_false_at_12288"],
        "saturation": max(rate("saturated", "restored", event, last) for event in ("task", "pilot_ready"))
                      <= limits["maximum_saturation_task_and_pilot_readiness_at_24576"],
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
        timing = closure_laws(progress["clock"], clock, source, private)
        sensor = prior["external-persistent-bias-certification"]["plants"][name]["sensor"]
        points = normalized(progress["payload"], sensor)
        support = prior["external-bias-amplitude-range"]["plants"][name]["normalized_support"]
        rng = np.random.default_rng(seed+index)
        profiles = {
            name: {state: simulate(np.asarray(values), times, support["inner"], shape, plan,
                                   capture_ticks, source["receipt_randomization"], private, rng)
                   for state, values, times in zip(STATES, points, timing, strict=True)}
            for name, shape in plan["profiles"].items()
        }
        result[name] = {"progress": progress, "timing": timing, "profiles": profiles}
        if not training:
            result[name].update(assess(profiles, plan, fits_support(points, support), frozen["plants"][name]["profiles"]))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    data = PLAN.read_bytes()
    digest = sha256(data).hexdigest()
    plan = read_json(data)
    old = pinned(GUARDED_CALIBRATION, plan["guarded_calibration_sha256"])
    old_plan = pinned(GUARDED_PLAN, old["protocol_sha256"])
    late = pinned(LATE_CALIBRATION, old_plan["late_switch_calibration_sha256"])
    late_plan = pinned(LATE_PLAN, late["protocol_sha256"])
    prior = {name: pinned(ROOT / f"results/{name}-calibration.json", pin) for name, pin in late_plan["pins"].items()}
    source = pinned(SOURCE_PLAN, plan["source_sha256"])
    private = pinned(PRIVATE_PLAN, plan["private_order_sha256"])
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    inputs = (plan, prior, old, source, private, contract, load_plants(contract, args.pc_gym_source),
              late_plan["capture_ticks"])
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*inputs)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    calibration = CALIBRATION.read_bytes()
    frozen = read_json(calibration)
    check_replay(frozen["protocol_sha256"], digest, "interleaved pilot freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "interleaved pilot calibration")
    report = {"calibration_sha256": sha256(calibration).hexdigest(), "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "interleaved pilot holdout")
    else:
        write_frozen(REPORT, report)
    print({name: plant["gates"] for name, plant in report["plants"].items()})


if __name__ == "__main__":
    main()
