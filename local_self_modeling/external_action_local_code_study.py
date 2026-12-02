"""Connect a terminal state code to the effective mode of a single action."""

import argparse
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_common_context_guard_study import PLAN as INHERITED_PLAN
from .external_common_context_guard_study import ROOT, native_brackets, physical_setup
from .external_feedback_study import round_report
from .external_guarded_switch_margin_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

STEM = "external-action-local-code"
PLAN = ROOT / "experiments" / f"{STEM}.json"
CALIBRATION = ROOT / "results" / f"{STEM}-calibration.json"
REPORT = ROOT / "results" / f"{STEM}.json"
POLICIES = ("snapshot", "conservative", "early_bit", "local_bit", "local_three")


def required_symbols(contexts, masks):
    edges = {(a, b) for context in contexts for a, b in combinations(context, 2) if masks[a] != masks[b]}
    for colors in range(1, len(masks)+1):
        if any(all(code[a] != code[b] for a, b in edges) for code in product(range(colors), repeat=len(masks))):
            return colors
    raise ValueError("no finite labeling for finite atomic states")


def decode(contexts, masks, code):
    by_context = []
    for context in contexts:
        by_symbol = []
        for symbol in range(max(code)+1):
            candidates = [masks[state] for state in context if code[state] == symbol]
            by_symbol.append([bool(candidates) and all(mask[a] for mask in candidates) for a in range(len(masks[0]))])
        by_context.append(by_symbol)
    return np.asarray(by_context)


def cases(plan, n_offsets, rng):
    n = plan["replicates_per_case"]
    by_context = np.asarray(plan["contexts"])
    side_mask = rng.integers(0, 2, n)
    request = rng.integers(0, 2, n)
    offsets = rng.integers(0, n_offsets, n)
    adjacent = rng.integers(0, 4, n)
    expanded = np.full(n, 4)
    ones = np.ones(n, dtype=int)
    twos = 2*ones
    threes = 3*ones
    no = np.zeros(n, dtype=int)
    return {
        "adjacent": (adjacent, by_context[adjacent, side_mask], request, offsets),
        "expanded": (expanded, by_context[expanded, side_mask], request, offsets),
        "early_safe": (twos, twos, no, offsets),
        "late_switch": (twos, threes, no, offsets),
        "support_safe": (ones, ones, no, offsets),
        "support_breach": (ones, threes, no, offsets),
    }


def digest(rows):
    return sha256(np.stack(rows).astype("<i8").tobytes()).hexdigest()


def evaluate(plan, values, bounds, sigma, acquisition_cost, seed):
    lower = bounds[0]
    required = np.asarray(plan["action_bands_sigma"])*sigma+lower
    native = np.asarray(values)[..., None]
    safe = (native > required[:, 0]) & (native < required[:, 1])
    masks = plan["masks"]
    contexts = plan["contexts"]
    bit, three = map(np.asarray, (plan["one_bit"], plan["three_symbols"]))
    one_table, three_table = (decode(contexts, masks, x) for x in (bit, three))
    conservative = decode(contexts, masks, [0]*len(masks))[:, 0]
    configurations = cases(plan, native.shape[1], np.random.default_rng(seed))
    profiles = {}
    for name, (ctx, terminal, action, offset) in configurations.items():
        captured = np.asarray(contexts)[ctx, 0]
        actual = safe[terminal, offset, action]
        early = bit[captured]
        latest = bit[terminal]
        clock = acquisition_cost+latest
        verdicts = (
            np.asarray(masks)[captured, action],
            conservative[ctx, action],
            one_table[ctx, early, action],
            one_table[ctx, latest, action],
            three_table[ctx, three[terminal], action],
        )
        outcomes = {}
        for policy, selection in zip(POLICIES, verdicts, strict=True):
            permit = selection.astype(bool)
            outcomes[policy] = {
                "released": int(permit.sum()),
                "unsafe_release": int((permit & ~actual).sum()),
                "safe_refusal": int((~permit & actual).sum()),
            }
        profiles[name] = {
            "outcomes": outcomes, "safe": int(actual.sum()),
            "resume_sha256": digest((ctx, offset, action, early, acquisition_cost+early)),
            "one_bit_sha256": digest((ctx, offset, action, early, latest, clock)),
            "trace": np.stack((ctx, offset, action, captured, terminal, early, latest,
                               three[terminal], clock, actual))[:, :16].T.tolist(),
        }
    graph_sizes = [required_symbols(contexts[:4], masks), required_symbols(contexts, masks)]
    return {
        "geometry": bool(np.all(safe == np.asarray(masks)[:, None, :])),
        "native_bands": required.tolist(),
        "symbol_minima": graph_sizes,
        "profiles": profiles,
    }


def assess(plan, row, frozen):
    n, limits = plan["replicates_per_case"], plan["acceptance"]
    if "failure" in frozen:
        return {"accepted": False, "gates": {"calibration_domain": False}}
    profiles = row["profiles"]

    def count(case, policy, kind):
        return profiles[case]["outcomes"][policy][kind]

    error = max(
        abs(actual-frozen["profiles"][name]["outcomes"][policy][event])/n
        for name, case in profiles.items() for policy, outcomes in case["outcomes"].items()
        for event, actual in outcomes.items()
    )
    gates = {
        "native_regions": row["geometry"],
        "minimal_symbols": row["symbol_minima"] == [2, 3],
        "adjacent_one_bit_exact": all(count("adjacent", "local_bit", e) == 0 for e in ("unsafe_release", "safe_refusal")),
        "conservative_cost": count("adjacent", "conservative", "unsafe_release") == 0
                             and count("adjacent", "conservative", "safe_refusal")/n
                             >= limits["minimum_conservative_safe_rejection"],
        "snapshot_cost": count("adjacent", "snapshot", "unsafe_release")/n >= limits["minimum_stale_unsafe_release"],
        "expanded_requires_three": count("expanded", "local_bit", "safe_refusal") == profiles["expanded"]["safe"]
                                   and profiles["expanded"]["safe"] > 0
                                   and all(count("expanded", "local_three", e) == 0
                                           for e in ("unsafe_release", "safe_refusal")),
        "late_change_blocked": count("late_switch", "early_bit", "unsafe_release") == n
                              and count("late_switch", "local_bit", "unsafe_release") == 0
                              and profiles["late_switch"]["resume_sha256"] == profiles["early_safe"]["resume_sha256"],
        "outside_support_alias": count("support_breach", "local_bit", "unsafe_release") == n
                                 and profiles["support_breach"]["one_bit_sha256"]
                                 == profiles["support_safe"]["one_bit_sha256"],
        "forecasts": error <= limits["maximum_forecast_error"],
    }
    return {"accepted": all(gates.values()), "gates": gates, "forecast_error": error}


def run(plan, inherited, setup, *, frozen=None):
    split = "calibration" if frozen is None else "validation"
    keys = ("cart_force_multipliers", "tank_outlet_multipliers", f"{split}_offsets")
    native_plan = {**inherited, **{key: plan[key] for key in keys}}
    plants = {}
    for i, name in enumerate(("cartpole", "four_tank")):
        try:
            values, bounds, sigma, cost = native_brackets(native_plan, *setup, split, name)
        except ValueError as error:
            plants[name] = {"failure": str(error), "accepted": False, "gates": {"native_domain": False}}
            continue
        row = {"native": values, "references": bounds, "native_sigma": sigma, "acquisition_cost": cost,
               **evaluate(plan, values, bounds, sigma, cost, plan[f"{split}_seed"]+i)}
        if frozen is not None:
            row.update(assess(plan, row, frozen["plants"][name]))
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
    inputs = plan, inherited, physical_setup(inherited, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        rebuilt = {"protocol_sha256": digest, "plants": run(*inputs)}
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, rebuilt)
            return
    raw_calibration = CALIBRATION.read_bytes()
    frozen = read_json(raw_calibration)
    check_replay(frozen["protocol_sha256"], digest, "action-local code freeze")
    if args.stage == "verify":
        check_replay(rebuilt, frozen, "action-local code calibration replay")
    report = {"calibration_sha256": sha256(raw_calibration).hexdigest(),
              "plants": run(*inputs, frozen=frozen)}
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "action-local code holdout replay")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
