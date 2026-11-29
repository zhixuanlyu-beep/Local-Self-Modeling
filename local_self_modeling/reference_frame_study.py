"""Audit relabeling invariance separately from changes to observable evidence."""

from collections import deque
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .research_closure import FiniteBody, belief_game, bounded_blackout, knowledge_policies, restrict_game, safety_region
from .research_closure_study import game_cases, time_unrolled_bound, verify_strategies
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "reference-frame.json"


def map_set(values, mapping):
    return {mapping[value] for value in values}


def compare_games(original, encoded, state_map, command_map):
    graph, known, allowed = original
    other, other_known, other_allowed = encoded
    check_replay(other_known, map_set(known, state_map), "known positions commute with encoding")
    check_replay(other_allowed, map_set(allowed, state_map), "physical protection commutes with encoding")
    check_replay(set(other), set(state_map.values()), "exact encoded game domain")
    for state, row in graph.items():
        expected = {command_map[command]: frozenset(map_set(ends, state_map)) for command, ends in row.items()}
        check_replay(other[state_map[state]], expected, "every command branch is preserved")

    normal = knowledge_policies(graph, known, allowed)
    renamed = knowledge_policies(other, other_known, other_allowed)
    transported = {target: {state_map[state]: None if command is None else command_map[command]
                            for state, command in policy.items()} for target, policy in normal.items()}
    check_replay({name: set(policy) for name, policy in renamed.items()},
                 {name: set(policy) for name, policy in transported.items()}, "all winning regions agree")
    verify_strategies(other, other_known, other_allowed, transported)
    return normal, renamed != transported


def census(plan, source):
    grid, previous = EvidenceDigest(), EvidenceDigest()
    different_witnesses = 0
    for size, cells, bits, graph, known in game_cases():
        state_map = {state: 100 + 7 * (size - 1 - state) for state in graph}
        command_map = {0: 1, 1: 0}
        other = {state_map[state]: {command_map[command]: frozenset(map_set(graph[state][command], state_map))
                                    for command in (1, 0)} for state in reversed(graph)}
        normal, different = compare_games((graph, known, set(graph)),
                                          (other, map_set(known, state_map), set(other)), state_map, command_map)
        row = [size, cells, bits, {name: sorted(policy) for name, policy in normal.items()}]
        previous.record(row)
        grid.record([*row, different])
        different_witnesses += different
    check_replay(grid.count, plan["game_cases"], "all preregistered games recoded")
    check_replay(previous.summary(), {key: source["games"][key] for key in ("cases", "sha256")},
                 "the source game census is unchanged")
    return {**grid.summary(), "different_valid_witnesses": different_witnesses}


def raw_branches(body, belief, command):
    moves = [edge for state in belief for edge in body.transitions[state][command]]
    return {receipt: frozenset(after for seen, after in moves if seen == receipt)
            for receipt in sorted({seen for seen, _ in moves})}


def recode_body(body):
    state_map = {state: f"s{31 + 7 * index}" for index, state in enumerate(sorted(body.answers, reverse=True))}
    alphabet = sorted({receipt for rows in body.transitions.values() for row in rows for receipt, _ in row})
    receipt_map = {value: -30 - 7 * index for index, value in enumerate(alphabet)}
    answer_map = {answer: f"q{89 - 3 * index}" for index, answer in enumerate(sorted(set(body.answers.values())))}
    command_map = {command: len(body.commands) - 1 - command for command in range(len(body.commands))}
    order = tuple(reversed(range(len(body.commands))))
    encoded = FiniteBody(tuple(f"command-{index + 21}" for index in order),
                         frozenset(map_set(body.initial, state_map)),
                         {state_map[state]: answer_map[answer] for state, answer in body.answers.items()},
                         {state_map[state]: tuple(tuple((receipt_map[receipt], state_map[after])
                                                        for receipt, after in rows[index]) for index in order)
                          for state, rows in body.transitions.items()})
    return encoded, state_map, receipt_map, answer_map, command_map


def first_deadlines(graph, known):
    deadlines = dict.fromkeys(known & graph.keys(), 0)
    for step in range(1, len(graph) + 1):
        additions = {state for state in graph.keys() - deadlines
                     if any(all(after in deadlines for after in outcomes) for outcomes in graph[state].values())}
        if not additions:
            break
        deadlines.update(dict.fromkeys(additions, step))
    return deadlines


def timing(game, initial):
    graph, known, allowed = game
    safe = safety_region(graph, allowed)
    closed = restrict_game(graph, safe)
    first = first_deadlines(closed, known)
    check_replay(set(first), set(knowledge_policies(graph, known, allowed)["first"]), "first deadline policy agrees")
    limits, minimum = [], None
    for limit in range(len(graph.keys() - known) + 1):
        starts, _ = bounded_blackout(graph, known, limit, allowed)
        check_replay(starts, time_unrolled_bound(closed, known & safe, limit), "exact blackout against independent unfolding")
        limits.append(starts)
        if minimum is None and initial in starts:
            minimum = limit
    return {"first_commands": first.get(initial), "minimum_blackout": minimum}, first, limits


def audit_body(body, preserve=None):
    original = belief_game(body, preserve)
    encoded, states, receipts, answers, commands = recode_body(body)
    encoded_preserve = None if preserve is None else map_set(preserve, states)
    recoded = belief_game(encoded, encoded_preserve)
    mapped = {belief: frozenset(map_set(belief, states)) for belief in original[0]}
    pending = deque((body.initial,))
    reached = set()
    while pending:
        belief = pending.popleft()
        if belief in reached:
            continue
        reached.add(belief)
        other = mapped[belief]
        answer = body.readout(belief)
        check_replay(encoded.readout(other), None if answer is None else answers[answer], "encoded answer")
        for command, renamed in commands.items():
            raw = raw_branches(body, belief, command)
            expected = {receipts[receipt]: frozenset(map_set(after, states)) for receipt, after in raw.items()}
            check_replay(body.observation(belief, command), raw, "original receipt branch matches physical replay")
            check_replay(encoded.observation(other, renamed), expected, "translated receipt branch matches physical replay")
            pending.extend(raw.values())
    check_replay(reached, set(mapped), "every reachable candidate set independently replayed")
    compare_games(original, recoded, mapped, commands)
    summary, first, limits = timing(original, body.initial)
    other_summary, other_first, other_limits = timing(recoded, encoded.initial)
    check_replay(other_summary, summary, "initial deadlines under relabeling")
    check_replay(other_first, {mapped[state]: rank for state, rank in first.items()}, "every first-formation deadline")
    check_replay(other_limits, [map_set(region, mapped) for region in limits], "every finite recovery budget region")
    probe = raw_branches(body, body.initial, body.commands.index("measure"))
    return {**summary, "beliefs": len(reached), "measure_replay": [
        {"receipt": receipt, "candidates": sorted(after), "answer": body.readout(after)} for receipt, after in probe.items()
    ]}


def project_receipts(body, projection):
    return replace(body, transitions={state: tuple(tuple((projection[receipt], after) for receipt, after in row)
                                                    for row in rows) for state, rows in body.transitions.items()})


def observation_and_query():
    coordinates = {f"b{b}e{e}": (b, e) for b, e in product((0, 1), repeat=2)}
    starts = frozenset(coordinates)
    physical = {state: (((0, state),), ((2 * b + e, state),)) for state, (b, e) in coordinates.items()}
    projections = {"full": (0, 1, 2, 3), "body": (0, 0, 1, 1), "xor": (0, 1, 1, 0), "constant": (0, 0, 0, 0)}
    queries = {"body": {state: str(b) for state, (b, _) in coordinates.items()},
               "total": {state: str(b ^ e) for state, (b, e) in coordinates.items()}}
    expected = {"full": (1, 1), "body": (1, None), "xor": (None, 1), "constant": (None, None)}
    results = {}
    for sensor, projection in projections.items():
        cases = {}
        for query, answers in queries.items():
            body = FiniteBody(("idle", "measure"), starts, answers, physical)
            projected = project_receipts(body, projection)
            check_replay({state: tuple(tuple(after for _, after in row) for row in rows)
                          for state, rows in projected.transitions.items()},
                         {state: tuple(tuple(after for _, after in row) for row in rows)
                          for state, rows in physical.items()}, "the same physical process under different sensors")
            for command in range(len(body.commands)):
                raw = raw_branches(body, starts, command)
                merged = {}
                for receipt, after in raw.items():
                    merged.setdefault(projection[receipt], set()).update(after)
                expected_projection = {receipt: frozenset(after) for receipt, after in merged.items()}
                check_replay(raw_branches(projected, starts, command), expected_projection,
                             "coarse observations merge exactly their raw receipt branches")
            cases[query] = audit_body(projected)
        check_replay(tuple(row["first_commands"] for row in cases.values()), expected[sensor], "first formation by observation and query")
        check_replay(tuple(row["minimum_blackout"] for row in cases.values()), expected[sensor], "exact recovery by observation and query")
        results[sensor] = cases
    return results


def physical_start():
    coordinates = {f"{phase}{bit}": (phase, bit) for phase, bit in product(("open", "locked"), (0, 1))}
    rows = {state: (((0, state),), ((bit if phase == "open" else 0, state),))
            for state, (phase, bit) in coordinates.items()}
    answers = {state: str(bit) for state, (_, bit) in coordinates.items()}
    outcomes = {}
    for phase, expected in (("open", 1), ("locked", None)):
        starts = frozenset(state for state, (where, _) in coordinates.items() if where == phase)
        case = audit_body(FiniteBody(("idle", "measure"), starts, answers, rows))
        check_replay((case["first_commands"], case["minimum_blackout"]), (expected, expected), "physical reference start")
        outcomes[phase] = case
    return outcomes


def preservation():
    initial = frozenset({"a", "b"})
    body = FiniteBody(("idle", "measure", "erase"), initial, {"a": "0", "b": "1", "lost": "lost"}, {
        "a": (((0, "a"),), ((0, "a"), (0, "lost")), ((0, "lost"),)),
        "b": (((0, "b"),), ((1, "b"),), ((0, "lost"),)),
        "lost": (((0, "lost"),), ((0, "lost"),), ((0, "lost"),)),
    })
    free, guarded = audit_body(body), audit_body(body, initial)
    check_replay((free["first_commands"], guarded["first_commands"]), (1, None), "physical protection changes allowed probes")
    return {"free": free, "guarded": guarded}


def evidence(closure_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(closure_path, plan["research_closure_sha256"])
    check_replay(source["study"], "research-closure", "pinned game baseline")
    fixtures = {"observation_and_query": observation_and_query(), "physical_start": physical_start(),
                "preservation": preservation()}
    check_replay(list(fixtures), plan["fixtures"], "preregistered reference-frame contrasts")
    return {"study": "reference-frame", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "research_closure_sha256": plan["research_closure_sha256"], "fixtures": fixtures, "games": census(plan, source)}


def verify_reference_frame(stored, closure_path):
    expected = read_json(canonical_json(evidence(closure_path)))
    check_replay(stored, expected, "reference-frame invariance and physical evidence")
    return expected["games"]["cases"]
