"""Check when streaming local receipts can maintain a task-relevant model bit."""

from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .attribution_memory_study import BITS, CORRECTIONS, WORLDS, probe, score, task_for
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-latch.json"
BATCH_SIZES = (0, 1, 2, 3)
RECEIPTS = ("", "a", "b")
VISIBLE = RECEIPTS[1:]
GOALS = task_for("paired_action").goals
ALLOWED = tuple(option for size in (1, 2, 3) for option in combinations(RECEIPTS, size))
TABLES = tuple(product(BITS, repeat=len(BITS) * len(VISIBLE)))


def receipt_phases(channel):
    even = set(channel[0]) | set(channel[2])
    odd = set(channel[1]) | set(channel[3])
    if "" in odd or even & odd:
        return None
    return tuple(int(symbol in odd) for symbol in VISIBLE)


@lru_cache(maxsize=None)
def physical_paths(start, count):
    paths = {start: (start,)}
    for _ in range(count):
        paths = {after: (*trace, after) for before, trace in paths.items() for after in WORLDS
                 if probe(before, 1) != probe(after, 1)}
    return paths


def transitions(channel):
    return {world: tuple((receipt, trace) for count, receipts in zip(BATCH_SIZES, channel)
                         for receipt in receipts for trace in physical_paths(world, count).values())
            for world in WORLDS}


def silent_closure(edges, states):
    reached = set(states)
    pending = list(reached)
    while pending:
        for receipt, trace in edges[pending.pop()]:
            if not receipt and trace[-1] not in reached:
                reached.add(trace[-1])
                pending.append(trace[-1])
    return frozenset(reached)


def endpoint_sets(edges, old):
    initial = silent_closure(edges, (old,))
    reached = {initial: ()}
    pending = deque((initial,))
    while pending:
        states = pending.popleft()
        for symbol in VISIBLE:
            targets = (trace[-1] for world in states for receipt, trace in edges[world] if receipt == symbol)
            after = silent_closure(edges, targets)
            if after and after not in reached:
                reached[after] = (*reached[states], symbol)
                pending.append(after)
    return reached


def collision_paths(edges, old, word, candidates):
    pending = deque([(old, 0, ())])
    reached, witnesses = set(), {}
    while pending:
        world, offset, history = pending.popleft()
        if (world, offset) in reached:
            continue
        reached.add((world, offset))
        if offset == len(word):
            witnesses[world] = history
        for receipt, trace in edges[world]:
            if not receipt or (offset < len(word) and receipt == word[offset]):
                pending.append((trace[-1], offset + bool(receipt), (*history, (receipt, trace))))
    check_replay(set(witnesses), set(candidates), "same receipt sequence reaches every candidate")
    return {world: witnesses[world] for world in sorted(witnesses)}


def winners(world, goal):
    return tuple(command for command in CORRECTIONS if score("paired_action", world, goal, command)[1])


def single_probe_collisions(candidates):
    collisions = {}
    for query in BITS:
        left, right = next((left, right) for left, right in combinations(sorted(candidates), 2)
                           if probe(left, query) == probe(right, query))
        for goal in GOALS:
            check_replay(bool(set(winners(left, goal)) & set(winners(right, goal))), False,
                         "equal fresh receipt forces incompatible paired actions")
        collisions[query] = (left, right)
    return collisions


def latch_paths(edges, table, old):
    start = (old, probe(old, 1))
    histories = {start: ()}
    pending = deque((start,))
    while pending:
        world, memory = state = pending.popleft()
        for receipt, trace in edges[world]:
            after = table[2 * memory + VISIBLE.index(receipt)] if receipt else memory
            target = (trace[-1], after)
            if target not in histories:
                histories[target] = (*histories[state], (receipt, trace))
                pending.append(target)
    return histories


def valid_tables(edges):
    return tuple(table for table in TABLES if all(probe(world, 1) == memory for old in WORLDS
                 for world, memory in latch_paths(edges, table, old)))


def replay(edges, table):
    rows = []
    for old in WORLDS:
        for (world, memory), history in latch_paths(edges, table, old).items():
            for goal in GOALS:
                target = int(goal[-1])
                environment = probe(world, 0)
                command = f"flip{environment ^ target}{memory ^ target}"
                intervention = f"flip{environment ^ target}{memory ^ target ^ 1}"
                check_replay(winners(world, goal), (command,), "latch and fresh environment determine the action")
                check_replay(score("paired_action", world, goal, intervention)[1], False,
                             "flipping the internal bit alone prevents the paired result")
                rows.append({"old": old, "history": history, "world": world, "memory": memory, "goal": goal,
                             "fresh_receipt": environment, "command": command, "intervention": intervention})
    return rows


def inspect(channel, *, keep_replay=False):
    phases = receipt_phases(channel)
    edges = transitions(channel)
    supports = {old: endpoint_sets(edges, old) for old in WORLDS}
    feasible = all(max(map(len, cells)) <= 2 for cells in supports.values())
    tables = valid_tables(edges)
    check_replay(feasible, phases is not None, "physical observer agrees with the local receipt rule")
    check_replay(bool(tables), feasible, "a one-bit latch exists exactly in the feasible channels")
    report = {"update_tables": len(tables), "endpoint_sets": [[(sorted(states), word) for states, word in cells.items()]
                                                            for cells in supports.values()]}
    if feasible:
        table = tuple(memory ^ phase for memory in BITS for phase in phases)
        check_replay(table in tables, True, "direct receipt-driven latch preserves current total")
        report["table"] = table
        if keep_replay:
            report["replay"] = replay(edges, table)
    else:
        old = WORLDS[0]
        candidates, word = next((states, word) for states, word in supports[old].items() if len(states) > 2)
        witnesses = collision_paths(edges, old, word, candidates)
        collisions = single_probe_collisions(candidates)
        report.update(word=word, counterexample=witnesses, fresh_collisions=collisions)
    return report


def evidence(clock_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(clock_path, plan["attribution_clock_sha256"])
    check_replay(source["study"], "attribution-clock", "pinned external clock evidence")
    check_replay([row["bound"] for row in source["fixtures"]["invert_total"]["parity"]], [[0, 1, 2], [1, 2, 1]],
                 "the local monitor targets the same one-fresh baseline")
    check_replay(list(BATCH_SIZES), plan["batch_sizes"], "preregistered batch sizes")
    check_replay(list(RECEIPTS), plan["receipts"], "preregistered receipt alphabet")
    check_replay(len(TABLES), plan["one_bit_tables_per_channel"], "all one-bit update functions")
    lower_bound = single_probe_collisions(WORLDS)
    grid, counts = EvidenceDigest(), Counter()
    for channel in product(ALLOWED, repeat=len(BATCH_SIZES)):
        result = inspect(channel)
        counts[result["update_tables"]] += 1
        grid.record([channel, result])
    check_replay(grid.count, plan["channel_cases"], "all preregistered receipt channels")
    fixtures = {}
    for name, channel in (
        ("silent_even", (("",), ("a",), ("",), ("a",))),
        ("both_visible", (("a",), ("b",), ("", "a"), ("b",))),
        ("silent_odd_loss", (("",), ("", "a"), ("",), ("a",))),
        ("spurious_flip_receipt", (("", "a"), ("a",), ("",), ("a",))),
    ):
        fixtures[name] = {"channel": channel, **inspect(channel, keep_replay=True)}
    check_replay([bool(row["update_tables"]) for row in fixtures.values()], [True, True, False, False],
                 "physical receipt and failure controls")
    return {"study": "attribution-latch", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "census": {**grid.summary(), "tables_per_channel_histogram": sorted(counts.items())},
            "empty_run_collisions": lower_bound, "fixtures": fixtures}


def verify_attribution_latch(stored, clock_path):
    expected = read_json(canonical_json(evidence(clock_path)))
    check_replay(stored, expected, "attribution from locally retained batch receipts")
    return expected["census"]["cases"]
