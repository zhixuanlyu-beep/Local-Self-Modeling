"""Test native mirrored drive contrasts under a shared monotone detector."""

import argparse
from hashlib import sha256
from itertools import combinations_with_replacement, product
from math import erfc, exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from .evidence import check_replay
from .external_bias_amplitude_range_study import normalized
from .external_event_time_study import cart_initial, cart_trajectory, tank_initial, tank_trajectory
from .external_feedback_study import load_plants, round_report
from .external_guarded_switch_margin_study import pinned
from .external_late_sham_switch_study import STATES
from .external_persistent_bias_certification_study import CALIBRATION as CENTER, SOURCE_PLAN
from .external_private_order_action_clock_study import PLAN as PRIVATE_PLAN
from .hardware_bearing_study import write_frozen
from .robust_order import common_order
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
STEM = "external-mirrored-actuation"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
METHODS = ("dynamic_contrast", "preferred_only")


def order_fixtures():
    vectors = tuple(product(range(3), repeat=3))
    outcomes = bytearray()
    for rows in combinations_with_replacement(vectors, 2):
        for diameter in (0, 1, 2):
            witness = common_order(rows, diameter)
            outcomes.append(witness is not None)
            if witness is not None:
                ranks, corrected = witness
                representatives = [level[0] for level in ranks]
                for raw, values in zip(rows, corrected, strict=True):
                    check_replay(all(0 <= y-x <= diameter for x, y in zip(raw, values, strict=True)),
                                 True, "feasible differential shift")
                    levels = [values[i] for i in representatives]
                    check_replay(len(levels) == len(set(levels)) and levels == sorted(levels),
                                 True, "strict order across tie groups")
                    for level in ranks:
                        check_replay(len({values[i] for i in level}), 1, "shared tie group")
    ties, example = common_order(((0, 1), (1, 0)), 1)
    check_replay(common_order(((0, 1), (2, 0)), 1), None, "strict cycle at the differential boundary")
    check_replay(common_order(((0, 2, 1), (1, 0, 2), (2, 1, 0)), "1.1"), None, "three-vector precedence cycle")
    return {"cases": len(outcomes), "compatible": sum(outcomes), "sha256": sha256(outcomes).hexdigest(),
            "boundary_ties": [list(level) for level in ties],
            "boundary_shifted_values": [[str(value) for value in row] for row in example]}


def cart_receipt(plant, settings, clock, offset, route, restored):
    base = cart_initial(settings, 0, offset)
    initial = tuple((1-2*route)*x for x in base)
    nominal = (route == 0) == restored
    values, _ = cart_trajectory(plant, settings, clock, route, initial, nominal, offset=offset)
    return values[-1]


def tank_receipt(plant, settings, clock, offset, route, restored, split):
    base = tank_initial(settings, 0, offset)
    initial = base if route == 0 else base[[1, 0, 3, 2]]

    def configured_plant(**kwargs):
        tanks = plant(**kwargs)
        weak = "k2" if restored else "k1"
        setattr(tanks, weak, getattr(tanks, weak)*settings["pump_gain_multiplier_weak"])
        return tanks

    values, _ = tank_trajectory(configured_plant, settings, clock, route, initial, True, split)
    return values[-1]


def native_receipts(name, plant, settings, clock, offsets, split):
    outputs = []
    for restored in (False, True):
        rows = []
        for route in (0, 1):
            if name == "cartpole":
                row = [cart_receipt(plant, settings, clock, offset, route, restored) for offset in offsets]
            else:
                row = [tank_receipt(plant, settings, clock, offset, route, restored, split) for offset in offsets]
            rows.append(row)
        outputs.append(rows)
    return outputs


def probabilities(points, profile, detector, mix):
    links = {"normal": ndtr, "logistic": expit}
    inputs = points+np.array([[profile["preferred_extra"]], [0.]])
    return np.array([
        mix/2+(1-mix)*links[family](gain*(inputs+offset))
        for family, gain, offset in zip(detector["families"], detector["gains"],
                                        profile["common_by_previous_bit"], strict=True)
    ])


def scalar_trace(points, profile, detector, mix, cost, uniforms):
    previous, clock = 1, 0
    for u, v, receipt in uniforms:
        route = int(u >= .5)
        index = int(v*len(points[route]))
        bias = profile["common_by_previous_bit"][previous]+profile["preferred_extra"]*(route == 0)
        x = detector["gains"][previous]*(float(points[route, index])+bias)
        p = erfc(-x/sqrt(2))/2 if detector["families"][previous] == "normal" else 1/(1+exp(-x))
        previous = int(receipt < mix/2+(1-mix)*p)
        clock += cost+previous
        yield clock, route, previous


def simulate(points, profile, plan, private, mix, cost, rng):
    n = plan["replicates_per_case"]
    deadlines = plan["deadlines"]
    rounds = max(deadlines)//cost
    composition = len(points[0])
    bets = np.asarray(private["bet_sizes"])
    threshold = log(1/private["false_budget"])
    detector = plan["detector"]
    table = probabilities(points, profile, detector, mix)
    uniforms = rng.random((rounds, n, 3))
    trace = list(scalar_trace(points, profile, detector, mix, cost, uniforms[:24, 0]))

    clock = np.zeros(n, dtype=int)
    previous = np.ones(n, dtype=int)
    capital = np.zeros((len(METHODS), n, len(bets)))
    crossing = np.full((len(METHODS), n), np.inf)
    for step, draw in enumerate(uniforms):
        route = (draw[:, 0] >= .5).astype(int)
        index = (composition*draw[:, 1]).astype(int)
        readout = (draw[:, 2] < table[previous, route, index]).astype(int)
        signed = 2*readout-1
        clock += cost+readout
        previous = readout
        if step < len(trace):
            check_replay((int(clock[0]), int(route[0]), int(readout[0])), trace[step], "mirror drive scalar chronology")

        scores = np.stack(((1-2*route)*signed, (route == 0)*signed))
        capital += np.log1p(scores[..., None]*bets)
        log_mean = np.logaddexp.reduce(capital, axis=-1)-log(len(bets))
        np.copyto(crossing, clock[None, :], where=np.isposinf(crossing) & (log_mean >= threshold))

    return {
        "trials": n,
        "rounds": rounds,
        "binary_probabilities": table.tolist(),
        "crossing": {method: {str(t): int(np.count_nonzero(times <= t)) for t in deadlines}
                     for method, times in zip(METHODS, crossing, strict=True)},
    }


def assess(margins, profiles, plan, prediction):
    n = plan["replicates_per_case"]
    early, _, last = (str(t) for t in plan["deadlines"])
    limits = plan["acceptance"]

    def rate(case, state, t, method="dynamic_contrast"):
        return profiles[case][state]["crossing"][method][t]/n

    if "failure" in prediction:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    forecast = prediction["profiles"]
    error = max(abs(count-forecast[profile][state]["crossing"][method][t])/n
                for profile, rows in profiles.items() for state, row in rows.items()
                for method, series in row["crossing"].items() for t, count in series.items())
    gates = {
        "native_margin": min(margins) >= limits["minimum_native_margin"],
        "valid_false": max(rate(case, "failed", last) for case in profiles if case != "route_alias")
                       <= limits["maximum_valid_false"],
        "mild_and_bounded_power": min(rate(case, "restored", early) for case in ("mild", "bounded_differential"))
                                  >= limits["minimum_mild_and_bounded_power_at_768"],
        "large_common_power": rate("large_common", "restored", last) >= limits["minimum_large_common_power_at_3072"],
        "single_route_false": rate("large_common", "failed", last, "preferred_only")
                              >= limits["minimum_single_route_false_at_3072"],
        "route_alias": rate("route_alias", "failed", last) >= limits["minimum_aliased_route_false_at_3072"],
        "saturation": rate("saturation", "restored", last) <= limits["maximum_saturation_power_at_3072"],
        "forecast": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "max_forecast_error": error}


def run(plan, source, center, private, contract, plants, *, frozen=None):
    training = frozen is None
    split = "calibration" if training else "validation"
    seed = plan[f"{split}_seed"]
    result = {}
    for index, (name, plant) in enumerate(plants.items()):
        clock = source["plants"][name]
        try:
            progress = native_receipts(name, plant, contract[name], clock, plan[f"{split}_offsets"], split)
        except ValueError as error:
            result[name] = {"accepted": False, "failure": str(error), "gates": {"validation_domain": False}}
            continue
        sensor = center["plants"][name]["sensor"]
        points = [np.asarray(normalized(row, sensor)) for row in progress]
        margins = [float(np.min((2*i-1)*(row[0]-row[1]))) for i, row in enumerate(points)]
        rng = np.random.default_rng(seed+index)
        profiles = {
            case: {state: simulate(row, spec, plan, private, source["receipt_randomization"], clock["cap"], rng)
                   for state, row in zip(STATES, points, strict=True)}
            for case, spec in plan["profiles"].items()
        }
        result[name] = {"progress": progress, "margins": margins, "profiles": profiles}
        if not training:
            result[name].update(assess(margins, profiles, plan, frozen["plants"][name]))
    return round_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    source = pinned(SOURCE_PLAN, plan["source_sha256"])
    private = pinned(PRIVATE_PLAN, plan["private_order_sha256"])
    center = pinned(CENTER, plan["center_calibration_sha256"])
    contract = pinned(PLAN.with_name(source["plant_contract"]), source["plant_contract_sha256"])
    setup = (plan, source, center, private, contract, load_plants(contract, args.pc_gym_source))
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "ordinal": order_fixtures(), "plants": run(*setup)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    data = CALIBRATION.read_bytes()
    frozen = read_json(data)
    check_replay(frozen["protocol_sha256"], digest, "mirrored actuation freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "mirrored actuation calibration")
    report = {"calibration_sha256": sha256(data).hexdigest(), "plants": run(*setup, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "mirrored actuation holdout")
    else:
        write_frozen(REPORT, report)
    print({name: p["gates"] for name, p in report["plants"].items()})


if __name__ == "__main__":
    main()
