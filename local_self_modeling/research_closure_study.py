"""Independently verify finite synthesis and connect it to earlier physical studies."""

from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .research_closure import (FiniteBody, belief_game, bounded_blackout, causal_fixed_points, knowledge_policies)
from .task_revision import HOLD, RevisionContract, analyze_revision
from .task_revision_study import PLAN as REVISION_PLAN, is_ambiguous, profile_schedules, reference_product
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "research-closure.json"
OBJECTIVES = ("first", "recurring", "durable", "invariant", "reach_invariant")


def transitive(adjacency, domain):
    closure = {state: set(adjacency[state]) & domain for state in domain}
    for middle in closure:
        for state in closure:
            if middle in closure[state]:
                closure[state].update(closure[middle])
    return closure


def stationary_outcomes(adjacency, known, allowed):
    domain = adjacency.keys()
    reachable = transitive(adjacency, domain)
    unseen = transitive(adjacency, domain - known)
    bad_cycles = {state for state in unseen if state in reachable[state]}
    unseen_cycles = {state for state in unseen if state in unseen[state]}
    outcome = {name: set() for name in OBJECTIVES[:-1]}
    for state in domain:
        future = reachable[state] | {state}
        if not future <= allowed:
            continue
        if state in known or not ((unseen[state] | {state}) & unseen_cycles):
            outcome["first"].add(state)
        if not future & unseen_cycles:
            outcome["recurring"].add(state)
        if not future & bad_cycles:
            outcome["durable"].add(state)
        if future <= known:
            outcome["invariant"].add(state)
    return outcome


def all_policies(graph):
    states = tuple(graph)
    for choices in product(*(tuple(graph[state].values()) for state in states)):
        yield dict(zip(states, choices))


def stationary_reference(graph, known, allowed):
    expected = {name: set() for name in OBJECTIVES}
    policies = list(all_policies(graph))
    for adjacency in policies:
        outcome = stationary_outcomes(adjacency, known, allowed)
        for name, states in outcome.items():
            expected[name].update(states)
    invariant = expected["invariant"]
    for adjacency in policies:
        expected["reach_invariant"].update(stationary_outcomes(adjacency, invariant, allowed)["first"])
    return expected


def verify_strategies(graph, known, allowed, solved):
    for objective, strategy in solved.items():
        adjacency = {}
        for state, command in strategy.items():
            if command is None:
                target = known if objective == "first" else solved["invariant"].keys()
                check_replay(objective in ("first", "reach_invariant") and state in target, True, "a terminal answer exists")
                adjacency[state] = {state}
            else:
                adjacency[state] = graph[state][command]
            check_replay(adjacency[state] <= strategy.keys(), True, "selected command stays within the certified region")
        if objective == "reach_invariant":
            result = stationary_outcomes(adjacency, solved["invariant"].keys(), allowed)["first"]
        else:
            result = stationary_outcomes(adjacency, known, allowed)[objective]
        check_replay(result, set(strategy), "fixed witness strategy achieves its objective from every listed start")


def checked(graph, known, allowed=None):
    allowed = set(graph) if allowed is None else allowed
    policy = knowledge_policies(graph, known, allowed)
    expected = stationary_reference(graph, known, allowed)
    check_replay({name: set(region) for name, region in policy.items()}, expected, "complete stationary-policy census")
    verify_strategies(graph, known, allowed, policy)
    limit = len(graph.keys() - known)
    check_replay(bounded_blackout(graph, known, limit, allowed)[0], expected["recurring"],
                 "recurring knowledge is equivalent to some finite uniform blackout bound")
    return policy


def time_unrolled_bound(graph, known, limit):
    horizon = len(known) + (len(graph) - len(known)) * limit

    @cache
    def survives(state, count, remaining):
        if count > limit:
            return False
        if remaining == 0:
            return True
        return any(all(survives(after, 0 if after in known else count + 1, remaining - 1) for after in outcomes)
                   for outcomes in graph[state].values())

    return {state for state in graph if survives(state, int(state not in known), horizon)}


def graph_from_rows(rows):
    return {index: {command: frozenset(ends) for command, ends in enumerate(row)} for index, row in enumerate(rows)}


def switches():
    return FiniteBody(("idle", "measure"), frozenset({"left", "right"}), {"left": "0", "right": "1"}, {
        "left": (((0, "left"),), ((0, "left"),)),
        "right": (((0, "right"),), ((1, "right"),)),
    })


def fixture_cases(plan):
    cases = {}
    body = switches()
    graph, known, _ = belief_game(body)
    idle_graph = {state: {0: row[0]} for state, row in graph.items()}
    for name, rules, ready in (("opaque", idle_graph, ()), ("active_read", graph, ("first", "recurring", "durable", "reach_invariant"))):
        solved = checked(rules, known)
        won = tuple(name for name in OBJECTIVES if body.initial in solved[name])
        check_replay(won, ready, "same body can be known under one rule and remain opaque under another")
        cases[name] = {"guarantees_from_initial": won}

    cycle = graph_from_rows((((1,),), ((0,),)))
    cycle_known = {0}
    solved = checked(cycle, cycle_known)
    check_replay((set(solved["recurring"]), set(solved["durable"])), ({0, 1}, set()), "recovery need not persist")
    cases["bounded_without_durability"] = {"blackout": 1, "durable": False}

    once = graph_from_rows((((0, 1),), ((2,),), ((2,),)))
    solved = checked(once, {0, 2})
    check_replay((set(solved["durable"]), set(solved["reach_invariant"])), ({0, 1, 2}, {1, 2}),
                 "permanent-tail knowledge need not force an invariant region")
    cases["durability_without_reaching_an_invariant"] = {"durable": sorted(solved["durable"]),
                                                            "reach_invariant": sorted(solved["reach_invariant"])}

    destructive = FiniteBody(("idle", "reset"), body.initial, {**body.answers, "erased": "2"}, {
        "left": (((0, "left"),), ((0, "erased"),)),
        "right": (((0, "right"),), ((0, "erased"),)),
        "erased": (((0, "erased"),), ((0, "erased"),)),
    })
    graph, known, safe = belief_game(destructive, {"left", "right"})
    full, protected = checked(graph, known), checked(graph, known, safe)
    check_replay((destructive.initial in full["first"], destructive.initial in protected["first"]), (True, False),
                 "merging can manufacture knowledge of a new state by destroying the old target")
    cases["destructive_read"] = {"without_preservation": True, "with_preservation": False}

    finite = graph_from_rows((((1,),), ((2,),), ((0,),)))
    for limit, expected in enumerate((set(), set(), {0, 1, 2})):
        starts, _ = bounded_blackout(finite, {0}, limit)
        check_replay(starts, expected, "exact blackout bound on the three-position cycle")
        check_replay(starts, time_unrolled_bound(finite, {0}, limit), "counter invariant agrees with finite unfolding")
    cases["finite_recovery"] = {"minimum_blackout": 2}

    channel_rows = []
    for channel in product(range(2), repeat=2):
        channel_rows.append({"response_to_report": channel, "consistent_reports": causal_fixed_points(channel)})
    check_replay([row["consistent_reports"] for row in channel_rows], [(0,), (0, 1), (), (1,)],
                 "a fully observed deterministic response can negate every forecast")
    cases["causal_feedback"] = channel_rows
    check_replay(list(cases), plan["fixtures"], "preregistered closure cases")
    return cases


def game_cases():
    for size in (2, 3):
        states = tuple(range(size))
        successors = [*((state,) for state in states), states]
        for cells in product(successors, repeat=2 * size):
            graph = graph_from_rows(tuple(cells[i:i + 2] for i in range(0, 2 * size, 2)))
            for bits in product((False, True), repeat=size):
                known = {state for state, usable in enumerate(bits) if usable}
                yield size, cells, bits, graph, known


def game_census(plan):
    grid, totals = EvidenceDigest(), Counter()
    for size, cells, bits, graph, known in game_cases():
        solved = checked(graph, known)
        totals["recurring_without_durable"] += bool(solved["recurring"].keys() - solved["durable"].keys())
        totals["durable_without_reach_invariant"] += bool(solved["durable"].keys() - solved["reach_invariant"].keys())
        grid.record([size, cells, bits, {name: sorted(policy) for name, policy in solved.items()}])
    check_replay(grid.count, plan["game_cases"], "complete preregistered game enumeration")
    return {**grid.summary(), "separations": dict(totals)}


def passive_regression(plan):
    source = read_json(REVISION_PLAN.read_bytes())
    grid = EvidenceDigest()
    for profiles, schedule in profile_schedules(source):
        arms = [(0, "static"), *product(source["write_gaps"], source["observation_arms"])]
        for gap, visibility in arms:
            contract = RevisionContract(profiles, schedule, gap, visibility)
            expected = analyze_revision(contract)
            physical = reference_product(contract)
            known = {state for state in physical if not is_ambiguous(state)}
            for quiet, name in ((False, "any_run"), (True, "after_last_write")):
                game = {state: {0: frozenset(after for code, after in edges if not quiet or code == HOLD)}
                        for state, edges in physical.items()}
                solved = knowledge_policies(game, known)
                verdict = expected[name]
                check_replay(solved["durable"].keys() == game.keys(), verdict["eventual_always_known"], "passive durability")
                limit = verdict["max_blackout"]
                check_replay(solved["recurring"].keys() == game.keys(), limit is not None, "passive bounded recovery")
                if limit is not None:
                    check_replay(bounded_blackout(game, known, limit)[0], set(game), "same exact passive blackout upper bound")
                    if limit:
                        check_replay(bounded_blackout(game, known, limit - 1)[0] != game.keys(), True, "one fewer step is insufficient")
            grid.record([profiles, schedule, gap, visibility, expected])
    check_replay(grid.count, plan["passive_revision_cases"], "all former rewrite cases checked under the common criterion")
    return grid.summary()


def evidence(revision_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(revision_path, plan["task_revision_sha256"])
    check_replay(source["study"], "task-revision", "pinned physical source")
    passive = passive_regression(plan)
    check_replay(passive["sha256"], source["census"]["sha256"], "uses exactly the original physical results")
    return {"study": "research-closure", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_revision_sha256": plan["task_revision_sha256"], "fixtures": fixture_cases(plan),
            "games": game_census(plan), "passive_regression": passive}


def verify_research_closure(stored, revision_path):
    expected = read_json(canonical_json(evidence(revision_path)))
    check_replay(stored, expected, "unified knowledge games and closure evidence")
    return expected["games"]["cases"]
