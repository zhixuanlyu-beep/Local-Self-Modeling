"""Account for an unknown number of revisions and an optional parity bit."""

from collections import Counter, deque
from functools import reduce
from hashlib import sha256
from itertools import product
from operator import or_
from pathlib import Path

from .attribution_invariants_study import BITS_BY_WORLD, MASKS, frontier, states_of
from .attribution_memory_study import WORLDS, path, probe, score, task_for
from .attribution_transfer_study import decode, encoders
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-clock.json"
MODES = ("exactly_one", "positive_unknown", "including_zero", "parity")
IDENTITY = tuple(BITS_BY_WORLD.values())
STATES = {mask: states_of(mask) for mask in MASKS}


def compose(first, second):
    return tuple(reduce(or_, (row for bit, row in zip(IDENTITY, second) if bit & mask), 0) for mask in first)


def add_rows(first, second):
    return tuple(before | after for before, after in zip(first, second))


def closure(rows):
    reached = IDENTITY
    while (extended := add_rows(reached, compose(reached, rows))) != reached:
        reached = extended
    return reached


def timing_relations(rows):
    even = closure(compose(rows, rows))
    odd = compose(even, rows)
    either = add_rows(even, odd)
    positive = compose(rows, either)
    return {"exactly_one": (rows,), "positive_unknown": (positive,), "including_zero": (either,), "parity": (even, odd)}


def literal_paths(relation, start, *, positive=False):
    entered = [(target, 1, (start, target)) for target in sorted(relation[start])] if positive else [(start, 0, (start,))]
    queue, reached = deque(entered), {}
    while queue:
        current, parity, trace = queue.popleft()
        key = current, parity
        if key in reached:
            continue
        reached[key] = trace
        queue.extend((after, 1 - parity, (*trace, after)) for after in sorted(relation[current]))
    return reached


def independent_relations(rows):
    relation = dict(zip(WORLDS, (STATES[mask] for mask in rows)))
    even, odd, positive = [], [], []
    for start in WORLDS:
        reached = literal_paths(relation, start)
        even.append(sum(BITS_BY_WORLD[new] for new, parity in reached if not parity))
        odd.append(sum(BITS_BY_WORLD[new] for new, parity in reached if parity))
        positive.append(sum(BITS_BY_WORLD[new] for new in {new for new, _ in literal_paths(relation, start, positive=True)}))
    even, odd = tuple(even), tuple(odd)
    return {"exactly_one": (rows,), "positive_unknown": (tuple(positive),),
            "including_zero": (add_rows(even, odd),), "parity": (even, odd)}


def budget(contexts, before, groups):
    maximum = max(reduce(or_, (rows[i] for i in group)).bit_count() for rows in contexts for group in groups)
    return before, len(groups), min(maximum - 1, 2)


def indexed(groups):
    return tuple(tuple(WORLDS.index(world) for world in part) for part in groups)


def census(plan, source):
    grid, baseline = EvidenceDigest(), EvidenceDigest()
    stats = {name: Counter() for name in MODES}
    encodings = [(before, indexed(groups)) for groups, before, _, _ in encoders()]
    restores = 0
    for rows in product(MASKS, repeat=len(WORLDS)):
        contexts = timing_relations(rows)
        check_replay(contexts, independent_relations(rows), "relation composition equals independent parity reachability")
        results = {name: frontier({budget(cells, before, groups) for before, groups in encodings})
                   for name, cells in contexts.items()}
        for better, worse in (("exactly_one", "positive_unknown"), ("positive_unknown", "including_zero"),
                              ("parity", "including_zero")):
            check_replay(all(any(all(x <= y for x, y in zip(a, b)) for a in results[better]) for b in results[worse]),
                         True, "reducing physical ambiguity preserves feasible budgets")
        baseline.record([rows, results["exactly_one"]])
        grid.record([rows, results])
        for name, bounds in results.items():
            stats[name]["zero_fresh"] += any(row[2] == 0 for row in bounds)
            stats[name]["at_most_one_fresh"] += any(row[2] <= 1 for row in bounds)
            stats[name]["at_most_two_codes_and_one_fresh"] += any(row[1] <= 2 and row[2] <= 1 for row in bounds)
        restores += (not any(row[2] <= 1 for row in results["including_zero"])
                     and any(row[2] <= 1 for row in results["parity"]))
    check_replay(grid.count, plan["revision_cases"], "all nonempty relations")
    check_replay(baseline.digest.hexdigest(), source["census"]["sha256"], "one-step evidence retains its exact digest")
    return {**grid.summary(), "timing": {name: dict(values) for name, values in stats.items()},
            "parity_restores_one_fresh": restores}


def endpoint_traces(relation, start, mode):
    if mode == "exactly_one":
        return [(0, (start, new)) for new in sorted(relation[start])]
    paths = literal_paths(relation, start, positive=mode == "positive_unknown")
    return [(parity if mode == "parity" else 0, trace) for (_, parity), trace in sorted(paths.items())]


def replay(relation, mode, contexts, bound, encoder):
    groups, _, tree, mapping = encoder
    task = task_for("paired_action")
    check_replay(max(len(path(old, tree)) for old in WORLDS), bound[0], "preparation attains the frontier cost")
    policies = []
    for code in indexed(groups):
        by_context = []
        for rows in contexts:
            possible = STATES[reduce(or_, (rows[i] for i in code))]
            by_context.append({goal: decode(task, possible, goal, bound[2]) for goal in task.goals})
        policies.append(by_context)
    paths, peak = [], 0
    for old in WORLDS:
        code = mapping[path(old, tree)]
        for context, trace in endpoint_traces(relation, old, mode):
            new = trace[-1]
            if mode == "parity":
                check_replay((len(trace) - 1) % 2, context, "tag matches a real revision path")
            for goal, policy in policies[code][context].items():
                seen = []
                while "probe" in policy:
                    command = policy["probe"]
                    receipt = probe(new, command)
                    seen.append((command, receipt))
                    policy = policy["branches"][receipt]
                _, success = score("paired_action", new, goal, policy["readout"])
                check_replay(success, True, "the clock-conditioned action attains both physical goals")
                peak = max(peak, len(seen))
                paths.append({"revision_path": trace, "context": context, "goal": goal,
                              "fresh_receipts": seen, "command": policy["readout"]})
    check_replay(peak, bound[2], "each frontier is tight on fresh probes")
    return {"bound": bound, "frozen_groups": groups, "prep_tree": tree, "replay": paths}


def fixtures():
    keep = {old: tuple(new for new in WORLDS if probe(new, 1) == probe(old, 1)) for old in WORLDS}
    invert = {old: tuple(new for new in WORLDS if probe(new, 1) != probe(old, 1)) for old in WORLDS}
    reset = dict.fromkeys(WORLDS, ("00",))
    cases = {}
    for name, relation in (("preserve_total", keep), ("invert_total", invert), ("irreversible_reset", reset)):
        rows = tuple(sum(BITS_BY_WORLD[new] for new in relation[old]) for old in WORLDS)
        result = {}
        for mode, contexts in timing_relations(rows).items():
            costs = {}
            for encoding in encoders():
                groups, before, _, _ = encoding
                costs.setdefault(budget(contexts, before, indexed(groups)), encoding)
            result[mode] = [replay(relation, mode, contexts, bound, costs[bound]) for bound in frontier(costs)]
        cases[name] = result
    original = [(0, 1, 2), (1, 2, 1)]
    for mode in MODES:
        check_replay([row["bound"] for row in cases["preserve_total"][mode]], original, "stable total is reusable at any age")
        expected = original if mode in ("exactly_one", "parity") else original[:1]
        check_replay([row["bound"] for row in cases["invert_total"][mode]], expected, "one bit restores predictable inversion")
    check_replay([row["bound"] for row in cases["irreversible_reset"]["positive_unknown"]], [(0, 1, 0)],
                 "at least one irreversible rewrite settles the state")
    return cases


def evidence(invariants_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(invariants_path, plan["attribution_invariants_sha256"])
    check_replay(source["study"], "attribution-invariants", "pinned single-step evidence")
    check_replay(list(MODES), plan["timing_modes"], "preregistered clocks")
    return {"study": "attribution-clock", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "fixtures": fixtures(), "census": census(plan, source)}


def verify_attribution_clock(stored, invariants_path):
    expected = read_json(canonical_json(evidence(invariants_path)))
    check_replay(stored, expected, "attribution evidence under incomplete clock information")
    return expected["census"]["cases"]
