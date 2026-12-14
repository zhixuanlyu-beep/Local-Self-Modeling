"""Solve and hold out finite signed-probe games with no decisive cell."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import comb, log1p, prod
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .evidence import check_replay
from .external_feedback_study import load_plants, round_report
from .external_float import vote_power
from .external_hidden_revocation_study import pinned
from .external_observable_transport_certificate_study import mean_contrast, physical_cells
from .hardware_bearing_study import write_frozen
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-multicell-probe-allocation.json"
CALIBRATION = ROOT / "results/external-multicell-probe-allocation-calibration.json.gz"
REPORT = ROOT / "results/external-multicell-probe-allocation.json"
POSITIVE_WORLDS = ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))
WORLDS = POSITIVE_WORLDS + tuple(tuple(-x for x in world) for world in POSITIVE_WORLDS)
EMPTY = (0,) * 6
CONTROLS = ("adaptive", "fixed")


def step(counts, outcome):
    return counts[:outcome] + (counts[outcome] + 1,) + counts[outcome + 1:]


def count_key(counts):
    return ",".join(map(str, counts))


def outcome_probabilities(strengths):
    return tuple(tuple((1 + theta * d * sign) / 2 for theta, d in zip(world, strengths, strict=True)
                       for sign in (1, -1)) for world in WORLDS)


class Game:
    def __init__(self, horizon, strengths):
        self.horizon = horizon
        self.depths = [(EMPTY,)]
        for _ in range(horizon):
            self.depths.append(tuple(sorted({step(row, j) for row in self.depths[-1] for j in range(6)})))
        self.index = [{key: i for i, key in enumerate(depth)} for depth in self.depths]
        self.children = [np.array([[self.index[t + 1][step(row, j)] for j in range(6)] for row in depth])
                         for t, depth in enumerate(self.depths[:-1])]
        self.end = self.depths[-1]
        p = np.array(outcome_probabilities(strengths), dtype=float)
        # At most six distinct vote probabilities; form the small reference
        # table once instead of depending on CPU-specific vector powers.
        levels, index = np.unique(p, return_inverse=True)
        powers = np.array([[vote_power(x, n) for x in levels] for n in range(horizon + 1)])
        self.likelihood = np.prod(powers[np.array(self.end)[:, None, :], index.reshape(p.shape)], axis=2)
        tables = defaultdict(list)
        for i, row in enumerate(self.end):
            allocation = tuple(row[2 * k] + row[2 * k + 1] for k in range(3))
            multiplicity = prod(comb(n, row[2 * k]) for k, n in enumerate(allocation))
            tables[allocation].append((i, multiplicity))
        self.allocations = {alloc: tuple(np.array(values) for values in zip(*rows, strict=True))
                            for alloc, rows in sorted(tables.items())}

    def best_response(self, prior, control):
        posterior_mass = self.likelihood * np.tile(np.array(prior) / 2, 2)
        positive, negative = posterior_mass[:, :4].sum(axis=1), posterior_mass[:, 4:].sum(axis=1)
        signs = np.where(positive >= negative, 3, 4)
        values = np.minimum(positive, negative)
        if control == "adaptive":
            actions = [signs]
            for children in reversed(self.children):
                options = values[children].reshape(len(children), 3, 2).sum(axis=2)
                actions.append(options.argmin(axis=1))
                values = options.min(axis=1)
            actions.reverse()
        else:
            allocation = min(self.allocations, key=lambda a: values[self.allocations[a][0]] @ self.allocations[a][1])
        policy = {}
        live = {EMPTY}
        for t, index in enumerate(self.index):
            following = set()
            for row in sorted(live):
                if t == self.horizon:
                    choice = signs[index[row]]
                elif control == "adaptive":
                    choice = actions[t][index[row]]
                else:
                    choice = next(k for k, n in enumerate(allocation) if row[2*k] + row[2*k + 1] < n)
                policy[count_key(row)] = int(choice)
                if t < self.horizon:
                    following.update((step(row, 2 * choice), step(row, 2 * choice + 1)))
            live = following
        return policy


def policy_risk(policy, probabilities):
    """Forward path-mass propagation independently evaluates terminal decisions."""
    one = type(probabilities[0][0])(1)
    alive = {EMPTY: (one,) * len(WORLDS)}
    risk = [one - one] * len(WORLDS)
    while alive:
        following = {}
        for row, masses in alive.items():
            choice = policy[count_key(row)]
            if choice >= 3:
                for j, mass in enumerate(masses):
                    if (choice == 3) != (j < 4):
                        risk[j] += mass
                continue
            for outcome in (2 * choice, 2 * choice + 1):
                new = step(row, outcome)
                old = following.get(new, [one - one] * len(WORLDS))
                following[new] = [before + mass * law[outcome]
                                  for before, mass, law in zip(old, masses, probabilities, strict=True)]
        alive = following
    return tuple((a + b) / 2 for a, b in zip(risk[:4], risk[4:], strict=True))


def solve(horizon, strengths, control, tolerance):
    game = Game(horizon, strengths)
    probabilities = outcome_probabilities(strengths)
    prior = np.full(4, 0.25)
    policies, rows = [], []
    for _ in range(150):
        policy = game.best_response(prior, control)
        risk = np.array(policy_risk(policy, probabilities))
        if rows:
            upper = float((weights @ np.array(rows)).max())
            lower = float(prior @ risk)
            if upper - lower <= tolerance:
                mixture = [{"weight": float(weight), "policy": dec} for weight, dec in zip(weights, policies, strict=True)
                           if weight > 0]
                return {"lower": lower, "upper": upper, "worst_prior": prior.tolist(), "mixture": mixture}
        policies.append(policy)
        rows.append(risk)
        constraints = np.c_[-np.array(rows), np.ones(len(rows))]
        solution = linprog([0, 0, 0, 0, -1], A_ub=constraints, b_ub=np.zeros(len(rows)),
                           A_eq=[[1, 1, 1, 1, 0]], b_eq=[1], bounds=(0, None), method="highs",
                           options={"dual_feasibility_tolerance": 1e-10, "primal_feasibility_tolerance": 1e-10})
        if not solution.success:
            raise ValueError(solution.message)
        prior = np.maximum(0, solution.x[:4])
        prior /= prior.sum()
        weights = np.maximum(0, -solution.ineqlin.marginals)
        weights /= weights.sum()
    raise ValueError("finite probe minimax bracket did not close")


def rational_weights(values):
    ratios = [Fraction(x).limit_denominator(10**7) for x in values]
    return [ratio / sum(ratios) for ratio in ratios]


def rational_bracket(horizon, strengths, control, solution, tolerance):
    probabilities = outcome_probabilities(strengths)
    prior = rational_weights(solution["worst_prior"])
    policies = solution["mixture"]
    weights = rational_weights(row["weight"] for row in policies)
    risks = [policy_risk(row["policy"], probabilities) for row in policies]
    upper = max(sum(weight * row[i] for weight, row in zip(weights, risks, strict=True)) for i in range(4))
    full_prior = [p / 2 for p in prior] * 2

    @lru_cache(maxsize=None)
    def terminal(row):
        posterior = [w * prod(p**n for p, n in zip(probs, row, strict=True))
                     for w, probs in zip(full_prior, probabilities, strict=True)]
        return min(sum(posterior[:4]), sum(posterior[4:]))

    @lru_cache(maxsize=None)
    def adaptive(row):
        if sum(row) == horizon:
            return terminal(row)
        return min(adaptive(step(row, k)) + adaptive(step(row, k + 1)) for k in (0, 2, 4))

    def fixed():
        bounds = []
        for a in range(horizon + 1):
            for b in range(horizon - a + 1):
                allocation = a, b, horizon - a - b
                subtotal = Fraction(0)
                for winners in product(*(range(n + 1) for n in allocation)):
                    row = tuple(x for n, hits in zip(allocation, winners, strict=True) for x in (hits, n - hits))
                    subtotal += terminal(row) * prod(comb(n, hits) for n, hits in zip(allocation, winners, strict=True))
                bounds.append(subtotal)
        return min(bounds)

    lower = adaptive(EMPTY) if control == "adaptive" else fixed()
    check_replay(0 <= upper - lower <= tolerance, True, "exact rational minimax witnesses")
    return (str(lower), str(upper))


def short_studies(plan):
    cases = {}
    tol = plan["tolerance"]
    for case, strength_pairs in plan["rational_strengths"].items():
        strengths = tuple(Fraction(*row) for row in strength_pairs)
        cases[case] = {}
        for h in plan["horizons"]:
            results = {}
            for control in CONTROLS:
                solution = solve(h, tuple(map(float, strengths)), control, tol)
                results[control] = {"exact_bracket": rational_bracket(h, strengths, control, solution, tol),
                                    **solution}
            cases[case][str(h)] = results
    return cases


def measure(plan, source, contract, plants, split):
    result = {}
    for name, plant in plants.items():
        cells = physical_cells(name, plant, contract[name], source, plan[f"{split}_offsets"], split, plan)
        d = [abs(mean_contrast(cells[cell])) for cell in ("negative", "neutral", "positive")]
        check_replay(2 * max(d) < sum(d), True, "every cell is pivotal in the equal deployment roster")
        info = [-log1p(-x*x) / 2 for x in d]
        exponent = 1 / sum(1 / x for x in info)
        result[name] = {"cell_laws": cells, "strengths": d, "optimal_fixed_exponent": exponent,
                        "asymptotic_fixed_shares": [exponent / x for x in info]}
    return result


def forecast(plan, source, contract, plants):
    plants = measure(plan, source, contract, plants, "calibration")
    for plant in plants.values():
        plant["games"] = {str(h): {control: solve(h, plant["strengths"], control, plan["tolerance"])
                                  for control in CONTROLS} for h in plan["external_horizons"]}
    return plants


def holdout(plan, source, contract, plants, frozen):
    plants = measure(plan, source, contract, plants, "validation")
    for name, plant in plants.items():
        probabilities = outcome_probabilities(plant["strengths"])
        output = {}
        for h, game in frozen[name]["games"].items():
            output[h] = {}
            for control, solution in game.items():
                mix = solution["mixture"]
                weights = [row["weight"] for row in mix]
                risks = [policy_risk(row["policy"], probabilities) for row in mix]
                combined = [sum(weight * risk[i] for weight, risk in zip(weights, risks, strict=True)) / sum(weights)
                            for i in range(4)]
                output[h][control] = {"by_antipodal_pair": combined, "worst": max(combined),
                                      "forecast_deviation": abs(max(combined) - solution["upper"])}
        plant["games"] = output
        plant["gates"] = {
            "forecast": all(row["forecast_deviation"] <= plan["maximum_frozen_risk_deviation"]
                            for game in output.values() for row in game.values()),
            "adaptive_advantage": any(game["adaptive"]["worst"] + plan["tolerance"] < game["fixed"]["worst"]
                                      for game in output.values()),
        }
    return plants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan, digest = read_json(raw), sha256(raw).hexdigest()
    source = pinned(plan["physical_source"])
    contract = pinned(source["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)
    if args.stage != "validate":
        calibration = round_report({"protocol_sha256": digest, "short": short_studies(plan),
                                    "plants": forecast(plan, source, contract, plants)})
        if args.stage == "calibrate":
            write_validation(CALIBRATION, calibration)
            for name, games in calibration["short"].items():
                print(name, {h: {key: row["exact_bracket"] for key, row in game.items()} for h, game in games.items()})
            return
    frozen = read_validation(CALIBRATION)
    check_replay(frozen["protocol_sha256"], digest, "multicell probe protocol")
    if args.stage == "verify":
        check_replay(calibration, frozen, "multicell calibration and minimax witnesses")
    report = round_report({"protocol_sha256": digest, "calibration_sha256": sha256(CALIBRATION.read_bytes()).hexdigest(),
                           "plants": holdout(plan, source, contract, plants, frozen["plants"])})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "frozen physical probe holdouts")
    else:
        write_frozen(REPORT, report)
    print({name: (row["games"], row["gates"]) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()
