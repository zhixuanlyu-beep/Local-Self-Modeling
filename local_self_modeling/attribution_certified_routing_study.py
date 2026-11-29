"""Calibrate with persistent positive routes and unrestricted unlisted outcomes."""

from collections import Counter, deque
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, count, product
from math import prod
from pathlib import Path

from .attribution_blind_coverage_study import CLEAN, output_row, reference_records
from .attribution_calibration_study import SAFE, UNSAFE, classify
from .attribution_coverage_study import MOVES
from .attribution_live_coverage_study import reachable
from .attribution_random_coverage_study import fault_witness
from .attribution_robust_risk_study import possible_graph
from .attribution_uncertain_coverage_study import modes_of, survey_path
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-certified-routing.json"
STAR = (((1,), (2,)), ((0,), ()), ((0,), ()))
REFERENCE_DEPTH = 4


@lru_cache(maxsize=None)
def product_states(size):
    states = tuple((mode, seen) for seen in range(1, 1 << size) for mode in modes_of(seen))
    indices = {state: index for index, state in enumerate(states)}
    destinations = tuple(tuple(indices[target, seen | (1 << target)] for target in range(size)) for _, seen in states)
    initial = tuple(int(seen.bit_count() != size) for _, seen in states)
    roots = tuple(indices[mode, 1 << mode] for mode in range(size))
    return states, destinations, initial, roots


def shortest_distances(graph, seen):
    """Distances to any unvisited source in the graph of certified edges."""
    distance = {mode: 0 for mode in range(len(graph)) if not seen & (1 << mode)}
    pending = deque(distance)
    while pending:
        target = pending.popleft()
        for mode, choices in enumerate(graph):
            if target in choices and mode not in distance:
                distance[mode] = distance[target] + 1
                pending.append(mode)
    return distance


def product_actions(certificate, graph):
    size = len(certificate)
    states, destinations, initial, _ = product_states(size)
    distances = {seen: shortest_distances(graph, seen) for seen in range(1, (1 << size) - 1)}
    choices, policy = [], []
    for i, (current, seen) in enumerate(states):
        if not initial[i]:
            choices.append(())
            policy.append(())
            continue
        local = tuple(tuple(destinations[i][target] for target in row) for row in certificate[current])
        distance = distances[seen]
        guide = next(command for command, row in enumerate(certificate[current])
                     if any(distance[target] < distance[current] for target in row))
        choices.append(local)
        policy.append((local[guide],))
    return choices, policy


def next_values(choices, destinations, previous, denominator):
    values = []
    for rows, possible in zip(choices, destinations):
        if not rows:
            values.append(0)
            continue
        worst = max(previous[target] for target in possible)
        values.append(min(sum(previous[target] for target in row) + (denominator - len(row)) * worst for row in rows))
    return tuple(values)


def census(sizes, denominators):
    digest, results = EvidenceDigest(), []
    maxima = {denominator: {"optimal": [0] * (REFERENCE_DEPTH + 1), "shortest_path": [0] * (REFERENCE_DEPTH + 1)}
              for denominator in denominators}
    for size in sizes:
        totals = Counter()
        _, destinations, initial, roots = product_states(size)
        subsets = tuple(modes_of(mask) for mask in range(1 << size))
        rows = tuple(combinations_with_replacement(subsets, len(MOVES)))
        for table in product(rows, repeat=size):
            weight = prod(1 if first == second else 2 for first, second in table)
            graph = possible_graph(table)
            closed = tuple(sorted({tuple(sorted(seen)) for start in range(size)
                                   if len(seen := reachable(graph, start)) < size}))
            totals["labelled_tables"] += weight
            totals["strong_tables"] += weight if not closed else 0
            if closed:
                for seen in closed:
                    check_replay(all(set(graph[mode]) <= set(seen) for mode in seen), True,
                                 "residual mass can stay within a proper certified reachable set")
            else:
                choices, policy = product_actions(table, graph)
                for denominator, bounds in maxima.items():
                    for name, actions in (("optimal", choices), ("shortest_path", policy)):
                        values = initial
                        for horizon in range(REFERENCE_DEPTH + 1):
                            bounds[name][horizon] = max(bounds[name][horizon], *(values[index] for index in roots))
                            if horizon < REFERENCE_DEPTH:
                                values = next_values(actions, destinations, values, denominator)
            digest.record([table, weight, closed])
        check_replay(totals["labelled_tables"], (1 << size) ** (len(MOVES) * size), "all certified tables, including empty rows")
        results.append({"size": size, **totals})
    return {**digest.summary(), "by_size": results}, maxima


def star_witness(denominator, horizon, probability):
    size = len(STAR)
    states, destinations, initial, roots = product_states(size)
    choices, guide = product_actions(STAR, possible_graph(STAR))
    actual = []
    for (mode, seen), rows, possible in zip(states, choices, destinations):
        residual = mode if seen.bit_count() == 1 else next((x for x in modes_of(seen) if x), mode)
        actual.append(tuple(tuple(int(target in row) + (denominator - len(row)) * (target == possible[residual])
                                  for target in possible) for row in rows))
        for weights, row in zip(actual[-1], rows):
            check_replay(sum(weights), denominator, "the adversary distributes the entire probability mass")
            check_replay(all(weights[possible.index(target)] >= 1 for target in row), True,
                         "every promised edge keeps its floor")

    robust, fixed = initial, initial
    forward = [0] * len(states)
    forward[roots[0]] = 1
    trace = EvidenceDigest()
    for _ in range(horizon):
        robust = next_values(choices, destinations, robust, denominator)
        fixed = tuple(min((sum(weight * fixed[target] for target, weight in zip(possible, law)) for law in laws), default=0)
                      for possible, laws in zip(destinations, actual))
        after = [0] * len(states)
        for i, mass in enumerate(forward):
            if not mass:
                continue
            if not guide[i]:
                after[i] += mass * denominator
                continue
            chosen = choices[i].index(guide[i][0])
            for target, weight in zip(destinations[i], actual[i][chosen]):
                after[target] += mass * weight
            trace.record([states[i], chosen, actual[i][chosen]])
        forward = after

    faulty = fault_witness(size, 0)
    check_replay(classify(reference_records(faulty, range(size))), UNSAFE, "complete evidence exposes both conflict sources")
    misses = sum(mass for flag, mass in zip(initial, forward) if flag)
    accepts = sum(mass for (_, visited), mass in zip(states, forward)
                  if classify(reference_records(faulty, modes_of(visited))) == SAFE)
    gated_accepts = sum(mass for flag, (_, visited), mass in zip(initial, states, forward)
                        if not flag and classify(reference_records(faulty, modes_of(visited))) == SAFE)
    scale = denominator ** horizon
    check_replay(sum(forward), scale, "exact forward probability mass")
    check_replay([robust[roots[0]], fixed[roots[0]], accepts], [misses] * 3,
                 "a single legal law attains the robust optimum even against arbitrary feedback")
    check_replay(Fraction(misses, scale), probability, "forward replay attains the probability envelope")
    check_replay(gated_accepts, 0, "the complete-coverage gate never accepts this unsafe rule")
    return {"replay": trace.summary(), "unsafe_rows": faulty, "coverage_gated_false_acceptance": 0}


def envelope(denominator, horizons, limits, short_maxima):
    cases, thresholds = {}, []
    pending = dict.fromkeys(tuple(level) for level in limits)
    scale, initial, far, near = 1, 1, 1, 1
    previous = None
    for horizon in count():
        if horizon <= REFERENCE_DEPTH:
            for samples in short_maxima.values():
                check_replay(samples[horizon], initial, "closed form agrees with direct finite-horizon optimizers")
        risk = Fraction(initial, scale)
        row = {"moves": horizon, "probability": (risk.numerator, risk.denominator)}
        if horizon in horizons:
            cases[horizon] = row
        for level in tuple(pending):
            if risk <= Fraction(*level):
                thresholds.append({"risk_limit": level, "first_budget": row, "previous_budget": previous})
                del pending[level]
        if not pending and len(cases) == len(horizons):
            break
        previous = row
        initial, far, near = (denominator - 1) * initial + far, (denominator - 1) * far + near, (denominator - 1) * far
        scale *= denominator

    checked = {}
    for row in (*cases.values(), *(budget[key] for budget in thresholds for key in ("first_budget", "previous_budget"))):
        horizon = row["moves"]
        if horizon not in checked:
            checked[horizon] = {**row, **star_witness(denominator, horizon, Fraction(*row["probability"]))}
    return {"floor": (1, denominator), "horizons": [checked[horizon] for horizon in horizons], "thresholds": [
        {"risk_limit": b["risk_limit"], "first_budget": checked[b["first_budget"]["moves"]],
         "previous_budget": checked[b["previous_budget"]["moves"]]} for b in thresholds]}


def certificate_from_trace(size, commands, trace):
    edges = [[set() for _ in MOVES] for _ in range(size)]
    for before, command, after in zip(trace, commands, trace[1:]):
        edges[before][command].add(after)
    return tuple(tuple(tuple(sorted(targets)) for targets in row) for row in edges)


def persistence_control():
    size = len(STAR)
    earlier = (((0, 1), (0, 2)), ((0, 1), (1,)), ((0, 2), (2,)))
    commands, trace = (0, 0, 1, 0), (0, 1, 0, 2, 0)
    learned = certificate_from_trace(size, commands, trace)
    check_replay(learned, STAR, "a short actual trace supplies all the positive edges for the route certificate")
    _, receipts, after = survey_path(earlier, (CLEAN,) * size, commands, trace, "00")

    expired = (((1,), ()), ((0,), ()), ((0,), ()))
    remaining = reachable(possible_graph(expired), 0)
    check_replay(remaining, {0, 1}, "withdrawing only one persistence guarantee permits permanent omission")
    normal = (CLEAN,) * size
    faulty = (CLEAN, CLEAN, output_row(""))
    check_replay(reference_records(normal, remaining), reference_records(faulty, remaining),
                 "the missing source need not change any later receipt seen during calibration")
    check_replay(classify(reference_records(faulty, range(size))), UNSAFE, "the omitted source still changes the full-catalogue conclusion")
    return {"earlier_moves": commands, "earlier_trace": trace, "physical_samples": receipts, "body_after_trace": after,
            "certificate": learned, "expired": expired, "closed_subset": sorted(remaining), "hidden_fault": faulty}


def evidence(feedback_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(feedback_path, plan["attribution_feedback_risk_sha256"])
    check_replay(source["study"], "attribution-feedback-risk", "pinned comparison with complete support information")
    denominators = [denominator for numerator, denominator in plan["probability_floors"] if numerator == 1]
    check_replay(len(denominators), len(plan["probability_floors"]), "integer probability scaling")
    grid, short = census(plan["selector_sizes"], denominators)
    results = []
    for denominator, known in zip(denominators, source["feedback_risk"]):
        risk = envelope(denominator, plan["horizons"], plan["risk_levels"], short[denominator])
        check_replay(risk["floor"], tuple(known["floor"]), "the comparison preserves the floor")
        risk["complete_support_budgets"] = [r["first_budget"]["moves"] for r in known["thresholds"]]
        check_replay(all(r["first_budget"]["moves"] >= old for r, old in zip(risk["thresholds"], risk["complete_support_budgets"])),
                     True, "uncertainty about permitted outcomes cannot improve the worst-case risk budget")
        results.append(risk)
    return {"study": "attribution-certified-routing", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "census": grid, "risk": results, "persistence_control": persistence_control()}


def verify_attribution_certified_routing(stored, feedback_path):
    expected = read_json(canonical_json(evidence(feedback_path)))
    check_replay(stored, expected, "positive-only routing and exact calibration deadlines")
    return sum(row["labelled_tables"] for row in expected["census"]["by_size"])
