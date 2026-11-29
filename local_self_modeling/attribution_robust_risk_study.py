"""Exact calibration risk when the outcome law can change above a probability floor."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations_with_replacement, count, product
from math import prod
from pathlib import Path

from .attribution_blind_coverage_study import reference_records
from .attribution_calibration_study import SAFE, UNSAFE, classify
from .attribution_coverage_study import MOVES
from .attribution_live_coverage_study import reachable
from .attribution_random_coverage_study import fault_witness
from .attribution_uncertain_coverage_study import modes_of
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-robust-risk.json"
CHAIN = (((0,), (0, 1)), ((0,), (0, 2)), ((0,), (0,)))
REFERENCE_DEPTH = 4


def possible_graph(routing):
    return tuple(tuple(sorted(set().union(*row))) for row in routing)


def has_two_move_tour(graph, entry):
    return any(len({entry, after, last}) == len(graph) for after in graph[entry] for last in graph[after])


def relabel_entry(routing, entry):
    order = (entry, *(mode for mode in range(len(routing)) if mode != entry))
    return tuple(tuple(sorted(tuple(sorted(order.index(target) for target in row)) for row in routing[mode]))
                 for mode in order)


def product_game(routing, entry):
    size = len(routing)
    full = (1 << size) - 1
    root = (entry, 1 << entry)
    states, indices, rows = [root], {root: 0}, []
    for mode, seen in states:
        choices = []
        if seen != full:
            for targets in routing[mode]:
                outcomes = []
                for target in targets:
                    after = (target, seen | (1 << target))
                    if after not in indices:
                        indices[after] = len(states)
                        states.append(after)
                    outcomes.append(indices[after])
                choices.append(tuple(outcomes))
        rows.append(tuple(choices))
    return states, tuple(rows), tuple(int(seen != full) for _, seen in states)


def worst_command(outcomes, previous, denominator):
    values = tuple(previous[target] for target in outcomes)
    return sum(values) + (denominator - len(values)) * max(values)


def next_layer(rows, previous, denominator):
    return tuple(sum(worst_command(outcomes, previous, denominator) for outcomes in choices) for choices in rows)


def direct_layers(routing, entry, denominator, horizon, *, step=next_layer):
    states, rows, initial = product_game(routing, entry)
    layers = [initial]
    for _ in range(horizon):
        layers.append(step(rows, layers[-1], denominator))
    return states, rows, layers


def short_reference(routing, entry, denominators, maxima, step):
    _, choices, initial = product_game(routing, entry)
    for denominator in denominators:
        values = initial
        maxima[denominator][0] = max(maxima[denominator][0], initial[0])
        for horizon in range(1, REFERENCE_DEPTH + 1):
            values = step(choices, values, denominator)
            maxima[denominator][horizon] = max(maxima[denominator][horizon], values[0])


def domain_census(sizes, denominators, baseline, *, step=next_layer):
    grid, facts, hubs = EvidenceDigest(), [], {}
    maxima = {denominator: [0] * (REFERENCE_DEPTH + 1) for denominator in denominators}
    for size in sizes:
        counts = Counter()
        options = tuple(modes_of(mask) for mask in range(1, 1 << size))
        for routing in product(tuple(combinations_with_replacement(options, len(MOVES))), repeat=size):
            weight = prod(1 if first == second else 2 for first, second in routing)
            counts["labelled_tables"] += weight
            graph = possible_graph(routing)
            strong = all(len(reachable(graph, root)) == size for root in range(size))
            counts["strong_canonical_tables"] += strong
            labels = []
            if strong:
                counts["strong_labelled_tables"] += weight
                for entry in range(size):
                    short_reference(routing, entry, denominators, maxima, step)
                    if size < 3 or has_two_move_tour(graph, entry):
                        labels.append("short_tour")
                        counts["short_tour_entries"] += weight
                    else:
                        a, b = (mode for mode in range(size) if mode != entry)
                        star = a in graph[entry] and b in graph[entry] and entry in graph[a] and entry in graph[b]
                        check_replay(star and a not in graph[b] and b not in graph[a], True,
                                     "an entry without a two-move tour must be the hub of a star")
                        hubs[relabel_entry(routing, entry)] = None
                        counts["hub_entries"] += weight
                        labels.append("hub")
            grid.record([routing, weight, strong, labels])
        facts.append({"size": size, **counts})
    check_replay([row["labelled_tables"] for row in facts], [row["tables"] for row in baseline], "all labelled tables")
    check_replay([row["strong_labelled_tables"] for row in facts], [row["almost_sure_tables"] for row in baseline],
                 "same strongly connected scope as the uniform model")
    return {**grid.summary(), "by_size": facts, "distinct_hub_tables": len(hubs)}, tuple(hubs), maxima


def maximizing_choices(outcomes, values, denominator):
    preferred = max(outcomes, key=values.__getitem__)
    return tuple(1 + (denominator - len(outcomes)) * (after == preferred) for after in outcomes)


def all_commands(choices, previous, denominator):
    return choices


def validate_witness(row, denominator, *, step=next_layer, select=all_commands, command_count=len(MOVES)):
    routing, horizon = row["routing"], row["moves"]
    size = len(routing)
    states, choices, layers = direct_layers(routing, 0, denominator, horizon, step=step)
    unit = command_count * denominator
    checked = EvidenceDigest()
    evolution = [0] * len(states)
    evolution[0] = 1
    for remaining in range(horizon, 0, -1):
        after = [0] * len(states)
        for index, mass in enumerate(evolution):
            if not mass:
                continue
            if not choices[index]:
                after[index] += mass * unit
            for outcomes in select(choices[index], layers[remaining - 1], denominator):
                distribution = maximizing_choices(outcomes, layers[remaining - 1], denominator)
                check_replay(min(distribution) >= 1 and sum(distribution) == denominator, True,
                             "the time-dependent witness respects the floor on every allowed successor")
                if routing == CHAIN and len(outcomes) == 2:
                    check_replay(distribution, (denominator - 1, 1), "one fixed transition law realizes the two-success risk")
                for target, weight in zip(outcomes, distribution):
                    after[target] += mass * weight
                checked.record([remaining, states[index], outcomes, distribution])
        evolution = after
    full = (1 << size) - 1
    poisoned = fault_witness(size, 0)
    check_replay(classify(reference_records(poisoned, range(size))), UNSAFE, "the witness has an actual unsafe receipt rule")
    observed = sum(mass for (_, seen), mass in zip(states, evolution)
                   if classify(reference_records(poisoned, modes_of(seen))) == SAFE)
    missed = sum(mass for (_, seen), mass in zip(states, evolution) if seen != full)
    scale = unit ** horizon
    check_replay(sum(evolution), scale, "forward replay conserves exact probability mass")
    check_replay(observed, missed, "timed false acceptance attains incomplete coverage")
    check_replay(observed, layers[horizon][0], "forward replay matches the maximizing Bellman value")
    check_replay(Fraction(observed, scale), Fraction(*row["probability"]), "reported maximum has a physical witness")
    return {**row, "unsafe_receipts": poisoned, "forward_replay": checked.summary()}


def envelope(hubs, denominator, horizons, risk_levels, reference, *, step=next_layer,
             replay=validate_witness, command_count=len(MOVES)):
    unit = command_count * denominator
    star_games = [product_game(table, 0)[1:] for table in hubs]
    star_rows = [rows for rows, _ in star_games]
    star_values = [values for _, values in star_games]
    remaining = dict.fromkeys(tuple(level) for level in risk_levels)
    traces, thresholds = {}, []
    scale, chain_far, chain_near = 1, 1, 1
    previous = None
    for horizon in count():
        index = max(range(len(hubs)), key=lambda i: star_values[i][0])
        star = star_values[index][0]
        numerator = max(chain_far, star)
        if horizon <= REFERENCE_DEPTH:
            check_replay(numerator, reference[horizon], "reduced envelope matches the full short-horizon Bellman census")
        if chain_far >= star:
            routing, family = CHAIN, "two_successes"
        else:
            routing, family = hubs[index], "hub"
        risk = Fraction(numerator, scale)
        row = {"moves": horizon, "probability": (risk.numerator, risk.denominator), "routing": routing,
               "attaining_family": family}
        if horizon in horizons:
            traces[horizon] = row
        for level in tuple(remaining):
            if risk <= Fraction(*level):
                thresholds.append({"risk_limit": level, "first_budget": row, "previous_budget": previous})
                del remaining[level]
        if not remaining and all(horizon in traces for horizon in horizons):
            break
        previous = row
        chain_far, chain_near = (unit - 1) * chain_far + chain_near, (unit - 1) * chain_far
        star_values = [step(rows, values, denominator) for rows, values in zip(star_rows, star_values)]
        scale *= unit
    verified = {}
    for row in (*traces.values(), *(budget[key] for budget in thresholds for key in ("first_budget", "previous_budget"))):
        if row["moves"] not in verified:
            horizon = row["moves"]
            verified[horizon] = replay(row, denominator)
            block_unit = len(MOVES) * denominator
            bound = 2 * (1 - Fraction(1, block_unit ** 2)) ** (horizon // 2)
            check_replay(Fraction(*row["probability"]) <= bound, True, "the exact value refines the guaranteed block bound")
    return {"floor": (1, denominator), "horizons": [verified[horizon] for horizon in horizons], "thresholds": [
        {"risk_limit": budget["risk_limit"], "first_budget": verified[budget["first_budget"]["moves"]],
         "previous_budget": verified[budget["previous_budget"]["moves"]]} for budget in thresholds]}


def evidence(random_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(random_path, plan["attribution_random_coverage_sha256"])
    check_replay(source["study"], "attribution-random-coverage", "pinned uniform-outcome baseline")
    denominators = [denominator for numerator, denominator in plan["probability_floors"] if numerator == 1]
    check_replay(len(denominators), len(plan["probability_floors"]), "integer-scaled probability floors")
    grid, hubs, reference = domain_census(plan["selector_sizes"], denominators, source["census"]["by_size"])
    rows = [envelope(hubs, denominator, plan["horizons"], plan["risk_levels"], reference[denominator])
            for denominator in denominators]
    uniform = source["exact_risk"]["thresholds"]
    for result in rows:
        check_replay([threshold["risk_limit"] for threshold in result["thresholds"]], [tuple(row["risk_limit"]) for row in uniform],
                     "matches the uniform risk thresholds")
        check_replay([threshold["first_budget"]["moves"] >= old["first_budget"]["moves"]
                      for threshold, old in zip(result["thresholds"], uniform)], [True] * len(uniform),
                     "removing uniformity cannot improve the worst-case budget")
    return {"study": "attribution-robust-risk", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "census": grid, "robust_risk": rows, "uniform_budgets": [row["first_budget"]["moves"] for row in uniform]}


def verify_attribution_robust_risk(stored, random_path):
    expected = read_json(canonical_json(evidence(random_path)))
    check_replay(stored, expected, "exact calibration risk under persistent but unequal progress")
    return sum(row["labelled_tables"] for row in expected["census"]["by_size"])
