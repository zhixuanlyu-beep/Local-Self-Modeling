"""Audit safe diagnostic policies and the task-bit error they can achieve."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from math import comb
from pathlib import Path

from scipy.optimize import linprog

from .evidence import check_replay
from .external_feedback_study import round_report
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/safe-action-bit-discovery.json"
REPORT = ROOT / "results/safe-action-bit-discovery.json.gz"


def optimal_policy(targets, probes):
    @lru_cache(maxsize=None)
    def solve(worlds):
        values = {targets[world] for world in worlds}
        if len(values) == 1:
            return 0, {"output": values.pop(), "worlds_remaining": list(worlds)}
        best = None
        for name, probe in probes.items():
            if not set(worlds).issubset(probe["safe"]):
                continue
            supports = probe["supports"]
            outputs = sorted({symbol for world in worlds for symbol in supports[world]})
            children = {output: tuple(world for world in worlds if output in supports[world]) for output in outputs}
            if worlds in children.values():
                continue
            continuation = {str(symbol): solve(child) for symbol, child in children.items()}
            if None in continuation.values():
                continue
            depth = 1 + max(solution[0] for solution in continuation.values())
            if best is None or depth < best[0]:
                best = depth, {"probe": name, "branches": {symbol: solution[1]
                                                           for symbol, solution in continuation.items()}}
        return best
    return solve


def bottom_up_depths(targets, probes):
    """Use subset masks to independently check all possible starting sets."""
    total = 1 << len(targets)
    known = [None] * total
    masks = []
    for probe in probes.values():
        safe = sum(1 << world for world in probe["safe"])
        symbols = set().union(*map(set, probe["supports"]))
        results = [sum(1 << world for world, row in enumerate(probe["supports"]) if symbol in row)
                   for symbol in symbols]
        masks.append((safe, results))
    for version in range(1, total):
        if len({target for i, target in enumerate(targets) if version & (1 << i)}) == 1:
            known[version] = 0
            continue
        candidates = []
        for safe, results in masks:
            if version & ~safe:
                continue
            children = [version & compatible for compatible in results if version & compatible]
            if version not in children and all(known[child] is not None for child in children):
                candidates.append(1 + max(known[child] for child in children))
        if candidates:
            known[version] = min(candidates)
    return known


def validate_policy(node, world, targets, probes):
    if "output" in node:
        check_replay(node["output"], targets[world], "safely learned task bit")
        return [len(node["worlds_remaining"])]
    query = probes[node["probe"]]
    check_replay(world in query["safe"], True, "diagnostic is actually safe")
    return [width for output in query["supports"][world]
            for width in validate_policy(node["branches"][str(output)], world, targets, probes)]


def bootstrap_study(settings):
    targets = settings["targets"]
    worlds = tuple(range(len(targets)))
    result = {}
    for arm, names in settings["arms"].items():
        probes = {name: settings["probes"][name] for name in names}
        solve = optimal_policy(targets, probes)
        depths = bottom_up_depths(targets, probes)
        all_subsets = {}
        for n in range(1, len(worlds) + 1):
            for version in combinations(worlds, n):
                solution = solve(version)
                depth = None if solution is None else solution[0]
                check_replay(depth, depths[sum(1 << world for world in version)], "independent safe subset recursion")
                all_subsets[",".join(map(str, version))] = depth
        pairwise = {f"{i},{j}": solve((i, j))[0] if solve((i, j)) else None
                    for i, j in combinations(worlds, 2) if targets[i] != targets[j]}
        whole = solve(worlds)
        result[arm] = {
            "worst_depth": None if whole is None else whole[0],
            "policy": None if whole is None else whole[1],
            "opposite_label_pair_depths": pairwise,
            "subset_depths": all_subsets,
            "terminal_world_counts": [] if whole is None else [
                validate_policy(whole[1], world, targets, probes) for world in worlds],
        }
    check_replay(result["protected_gate"]["worst_depth"], 2, "protected gate enables two-step formation")
    for arm in ("pairwise_only", "full_support_gate"):
        check_replay(result[arm]["worst_depth"], None, "entire task cannot be safely discovered")
        check_replay(set(result[arm]["opposite_label_pair_depths"].values()), {1},
                     "every opposite-label pair can be separated safely given that pair")
    rates = [Fraction(*item) for item in settings["noisy_gate_rates"]]
    check_replay(all(0 < value < 1 for value in rates), True, "noisy gate has common support")
    check_replay(rates[0], rates[1], "unresolved opposite labels have identical safe diagnostic law")
    return result


def risky_diagnostic_study(plan):
    alpha, rho = plan["deployment_power"], plan["late_hazard_cap"]
    results = []
    # Variables: skip and guess 0, skip and guess 1, probe 0, probe 1, worst error.
    for cap_pair in plan["diagnostic_risk_caps"]:
        cap = Fraction(*cap_pair)
        error = Fraction(1, 2) - cap
        lp = linprog([0, 0, 0, 0, 1],
                     A_ub=[[0, 1, 0, 0, -1], [1, 0, 0, 0, -1], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]],
                     b_ub=[0, 0, float(cap), float(cap)], A_eq=[[1, 1, 1, 1, 0]], b_eq=[1], bounds=(0, None))
        check_replay(bool(lp.success and abs(lp.fun - float(error)) <= 1e-10),
                     True, "independent risk-frontier linear program")
        results.append({"diagnostic_cap": str(cap), "bit_error": str(error), "long_action_risk": alpha * rho * float(error)})
    return results


def protected_orientation_study(plan):
    deployment_scale = Fraction(str(plan["deployment_power"])) * Fraction(str(plan["late_hazard_cap"]))
    results = []
    for noise_pair, n in product(plan["protected_error_rates"], plan["protected_sample_sizes"]):
        noise = Fraction(*noise_pair)
        masses = [comb(n, k) * noise**k * (1 - noise)**(n - k) for k in range(n + 1)]
        check_replay(sum(masses), Fraction(1), "exact binomial mass")
        paired = sum(masses[k] if 2 * k > n else masses[k] / 2 if 2 * k == n else 0 for k in range(n + 1))
        overlap = sum(min(a, b) for a, b in zip(masses, reversed(masses), strict=True)) / 2
        check_replay(paired, overlap, "exact symmetric minimax error by distributional overlap")
        pooled = (noise + (1 - noise)) / 2
        check_replay(pooled, Fraction(1, 2), "pooled response is independent of orientation")
        results.append({"noise": str(noise), "samples": n, "exact_paired_error": str(paired),
                        "pooled_error": float(pooled),
                        "exact_paired_long_action_risk": str(deployment_scale * paired),
                        "pooled_long_action_risk": float(deployment_scale * pooled)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    report = round_report({"protocol_sha256": sha256(raw).hexdigest(),
                           "bootstrap": bootstrap_study(plan["bootstrap"]),
                           "risky_diagnostics": risky_diagnostic_study(plan),
                           "protected_orientation": protected_orientation_study(plan)})
    if args.stage == "verify":
        check_replay(read_validation(args.output), report, "safe action-bit discovery replay")
    else:
        write_validation(args.output, report)
    for name, arm in report["bootstrap"].items():
        print(name, arm["worst_depth"], arm["opposite_label_pair_depths"], arm["terminal_world_counts"])
    print(report["risky_diagnostics"])
    for row in report["protected_orientation"]:
        if row["samples"] in (16, 64):
            print(row["noise"], row["samples"], float(Fraction(row["exact_paired_error"])),
                  float(Fraction(row["exact_paired_long_action_risk"])))


if __name__ == "__main__":
    main()
