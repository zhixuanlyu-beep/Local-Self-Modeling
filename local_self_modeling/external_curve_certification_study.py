"""Exercise family-valued certification on previously frozen physical witnesses."""

import argparse
from hashlib import sha256
from math import ceil, log
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_radial_geometry_study import means, radial_mixture, response_model
from .external_revisable_certification_study import wilson
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-curve-certification.json"
CALIBRATION = ROOT / "results/external-curve-certification-calibration.json"
REPORT = ROOT / "results/external-curve-certification.json"
PROBE_CASES = ("restored_anchor", "restored_witness", "tangent", "transverse")


def response_laws(name, plant, context, split):
    plan, geometry, physical, contract, locked = context
    settings = {**geometry, f"{split}_offsets": plan[f"{split}_offsets"]}
    read = response_model(name, plant, contract[name], physical, settings, split)
    row = locked["plants"][name]["design"]
    witness_index = geometry["failure_fractions"].index(plan["failure_fraction"])
    witness = row["witness_gains"][witness_index]
    grid = plan["gain_grid"]
    gains = sorted({float(gain) for gain in np.linspace(grid["start"], grid["stop"], grid["intervals"] + 1)}
                   | {witness})
    return {
        "gain_grid": gains,
        "family": [means(read([gain] * 2)) for gain in gains],
        "witness_gain": witness,
        "witness": means(read([witness] * 2)),
        "tangent_failed": means(read(row["tangent_failed_gains"])),
        "transverse_failed": means(read(row["transverse_failed_gains"])),
    }


def radial_order(laws, plan):
    family = np.array(laws["family"])
    result = {}
    for kind in ("tangent", "transverse"):
        centered = family - np.array(laws[f"{kind}_failed"])
        if np.min(centered[:, 0]) <= 0:
            raise ValueError("registered slope coordinates require positive first differences")
        slopes = np.diff(centered[:, 1] / centered[:, 0])
        limit = plan["slope_order_tolerance"]
        result[kind] = {"ordered": bool(np.all(slopes > limit) or np.all(slopes < -limit)),
                        "minimum_adjacent_slope_gap": float(np.min(np.abs(slopes)))}
    return result


def family_distances(laws, plan):
    family = np.array(laws["family"])
    fraction = plan["failure_fraction"]
    rows = {}
    for kind in ("tangent", "transverse"):
        q = np.array(laws[f"{kind}_failed"])
        mixture = np.array(radial_mixture(laws["witness"], q, fraction))
        witness_distance = np.max(np.abs(family - mixture), axis=1)
        # At the registered lambda, check all possible pairs from the finite family.
        all_mixed = (1 - fraction) * family + fraction * q
        global_distance = np.max(np.abs(all_mixed[:, None, :] - family[None, :, :]), axis=2)
        mixed, nearest = np.unravel_index(int(global_distance.argmin()), global_distance.shape)
        rows[kind] = {"witness_to_family": float(witness_distance.min()),
                      "minimum_over_family": float(global_distance[mixed, nearest]),
                      "closest_pair_gains": [laws["gain_grid"][i] for i in (int(mixed), int(nearest))]}
    return rows


def accepts(family, lower, upper):
    # Every matching law must occupy the intersection of the two mode index ranges.
    starts = np.column_stack([np.searchsorted(family[:, a], lower[:, a], side="left") for a in range(2)])
    ends = np.column_stack([np.searchsorted(family[:, a], upper[:, a], side="right") for a in range(2)])
    return starts.max(axis=1) < ends.min(axis=1)


def observation_intervals(positive, occupied, beta, margin):
    safe = np.maximum(1, occupied)
    counts = positive / safe
    radius = np.sqrt(log(4 / beta) / (2 * safe)) + margin
    return np.where(occupied, counts - radius, 0), np.where(occupied, counts + radius, 1)


def check_interval_lookup(family):
    # Probe incompatible rectangles as well as ones containing several candidates.
    rng = np.random.default_rng(2027)
    lo, hi = family[0], family[-1]
    lower = rng.uniform(lo - 0.005, hi + 0.005, size=(32, 2))
    upper = lower + rng.uniform(0, 0.003, size=(32, 2))
    expected = np.any(np.all((family[None, :, :] >= lower[:, None, :])
                             & (family[None, :, :] <= upper[:, None, :]), axis=2), axis=1)
    check_replay(accepts(family, lower, upper).tolist(), expected.tolist(), "direct candidate scan")


def summarize(accept, failed, n, z):
    issued = int(np.sum(accept))
    false = int(np.sum(accept & failed))
    return {"published": issued, "false": false, "publication_interval": wilson(issued, n, z),
            "false_interval": wilson(false, n, z)}


def simulate(horizon, seed, n, restored, failed, fraction, family, plan):
    rng = np.random.default_rng(seed)
    time = rng.integers((horizon + 1) // 2, horizon + 1, size=n)
    previous_a0 = rng.binomial(time - 1, 0.5)
    counts = np.column_stack([previous_a0, time - 1 - previous_a0])
    # Earlier probes are marginal over their hidden states. The final probe
    # must retain its state to score publication at that time.
    positive = rng.binomial(counts, radial_mixture(restored, failed, fraction))
    last_failed = rng.random(n) < fraction
    last_a = rng.integers(0, 2, size=n)
    last_law = np.where(last_failed, np.array(failed)[last_a], np.array(restored)[last_a])
    rows = np.arange(n)
    counts[rows, last_a] += 1
    positive[rows, last_a] += rng.random(n) < last_law
    lower, upper = observation_intervals(positive, counts, plan["miss_budget"], plan["law_margin"])
    z = plan["interval_z"]
    return {"family": summarize(accepts(family, lower, upper), last_failed, n, z),
            "anchor_only": summarize(accepts(family[:1], lower, upper), last_failed, n, z),
            "examined_while_failed": int(last_failed.sum())}


def evaluate(laws, fixed_family, horizons, seed, plan):
    family = np.array(fixed_family)
    if not np.all(np.diff(family, axis=0) > 0):
        raise ValueError("registered response family is not strictly ordered in both coordinates")
    check_interval_lookup(family)
    witness = laws["witness"]
    tangent, transverse = laws["tangent_failed"], laws["transverse_failed"]
    n = plan["repetitions"]
    frac = plan["failure_fraction"]
    cases = [(laws["family"][0], tangent, 0), (witness, tangent, 0),
             (witness, tangent, frac), (witness, transverse, frac)]
    time_series = {}
    for tag, horizon in horizons.items():
        time_series[tag] = {
            label: simulate(horizon, seed + index, n, restored, failed, fraction, family, plan)
            for index, (label, (restored, failed, fraction)) in enumerate(zip(PROBE_CASES, cases, strict=True))
        }
    return time_series


def assess(row, training, plan):
    data = row["empirical"]
    primary = data[str(plan["primary_multiplier"])]
    lb = primary["tangent"]["family"]["false_interval"][0]
    ub = primary["transverse"]["family"]["false_interval"][1]
    n = plan["repetitions"]
    return {
        "all_matched_gain_laws_inside_margin": row["largest_gain_law_error"] <= plan["law_margin"],
        "finite_radial_separation": all(item["ordered"] for item in row["radial_order"].values()),
        "stable_power": all(results[label]["family"]["publication_interval"][0] >= plan["minimum_sustained_power"]
                            for results in data.values() for label in PROBE_CASES[:2]),
        "tangent_risk": lb >= plan["minimum_primary_tangent_risk"],
        "transverse_risk": ub <= plan["maximum_primary_transverse_risk"],
        "primary_risk_difference": lb - ub >= plan["minimum_risk_difference"],
        "anchor_only_rejects_elevated_restored": primary["restored_witness"]["anchor_only"]["publication_interval"][1]
        <= plan["maximum_anchor_only_power"],
        "risk_and_power_forecasts": all(abs(row["family"][metric] - training["empirical"][tag][label]["family"][metric])
                                        / n <= plan["maximum_absolute_forecast_error"]
                                        for tag, horizon_row in data.items() for label, row in horizon_row.items()
                                        for metric in ("published", "false")),
    }


def run_split(context, plants, split, calibration=None):
    plan = context[0]
    results = {}
    for index, (name, plant) in enumerate(plants.items()):
        locked = None if calibration is None else calibration["plants"][name]
        if locked is not None and "failure" in locked:
            results[name] = locked
            continue
        try:
            laws = response_laws(name, plant, context, split)
            distances = family_distances(laws, plan)
            if locked is None:
                gap = distances["transverse"]["witness_to_family"]
                if not gap > 0:
                    raise ValueError("transverse witness overlaps the frozen family")
                horizons = {str(k): ceil(k / gap**2) for k in plan["horizon_multipliers"]}
                if max(horizons.values()) > plan["maximum_horizon"]:
                    raise ValueError("registered physical design exceeds the maximum horizon")
                family = laws["family"]
            else:
                horizons, family = locked["horizons"], locked["laws"]["family"]
                check_replay(round_report(laws["gain_grid"]), locked["laws"]["gain_grid"], "identical restored gain grid")
            seed = plan[f"{split}_seed"] + index * len(PROBE_CASES)
            data = evaluate(laws, family, horizons, seed, plan)
            row = {"laws": laws, "finite_distances": distances, "radial_order": radial_order(laws, plan),
                   "horizons": horizons, "empirical": data}
            if locked is not None:
                row["largest_gain_law_error"] = float(np.max(np.abs(np.array(family) - np.array(laws["family"]))))
                checks = assess(row, locked, plan)
                row.update({"gates": checks, "accepted": all(checks.values())})
            results[name] = row
        except ValueError as error:
            results[name] = {"failure": str(error)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    geometry = pinned(plan["geometry_protocol"])
    physical = pinned(geometry["physical_sources"])
    contract = pinned(physical["plant_contract"])
    context = (plan, geometry, physical, contract, pinned(plan["frozen_geometry"]))
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage in ("calibrate", "verify"):
        fresh = round_report({"protocol_sha256": digest, "plants": run_split(context, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, fresh)
            return
    raw_calibration = CALIBRATION.read_bytes()
    calibration = read_json(raw_calibration)
    check_replay(calibration["protocol_sha256"], digest, "curve certification protocol")
    if args.stage == "verify":
        check_replay(fresh, calibration, "curve certification calibration")
    outcome = run_split(context, plants, "validation", calibration)
    report = round_report({"calibration_sha256": sha256(raw_calibration).hexdigest(), "plants": outcome})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "curve certification holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in outcome.items()})


if __name__ == "__main__":
    main()
