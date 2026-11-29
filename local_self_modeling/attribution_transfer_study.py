"""Determine exactly what frozen attribution memory transfers across revisions."""

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from .attribution_memory_study import ARMS, BITS, WORLDS, partitions, path, score, signatures, task_for, trees
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-transfer.json"


def encoders():
    """Find the earliest tree able to produce each of the 15 physical partitions."""
    histories = [(tree, tuple(path(world, tree) for world in WORLDS)) for tree in trees(2)]
    for groups in partitions(WORLDS):
        index = {world: slot for slot, group in enumerate(groups) for world in group}
        feasible = [(max(map(len, rows)), tree, dict(zip(rows, (index[world] for world in WORLDS))))
                    for tree, rows in histories
                    if len(set(zip(rows, (index[world] for world in WORLDS)))) == len(set(rows))]
        cost, tree, mapping = min(feasible, key=lambda witness: witness[0])
        yield groups, cost, tree, mapping


def decode(task, states, goal, budget):
    common = task.common(states, goal)
    if common:
        return {"readout": common[0]}
    if budget == 0:
        return None
    for command in BITS:
        branches = task.plant.observe(states, command)
        continuation = {signal: decode(task, after, goal, budget - 1) for signal, after in branches.items()}
        if None not in continuation.values():
            return {"probe": command, "branches": continuation}
    return None


def reference_ready(arm, group, goal, tree):
    answers = {}
    for world in group:
        value = signatures(arm, world)
        if arm == "joint":
            value = value[1 if goal == "effect" else 0]
        answers.setdefault(path(world, tree), set()).add(value)
    return all(len(bucket) == 1 for bucket in answers.values())


def fresh_plan(task, arm, groups):
    plans = []
    worst = 0
    for group in groups:
        readouts = {}
        for goal in task.goals:
            for budget in range(3):
                policy = decode(task, group, goal, budget)
                reference = any(reference_ready(arm, group, goal, tree) for tree in trees(budget))
                check_replay(policy is not None, reference, "independent late probe tree enumeration")
                if policy is not None:
                    worst = max(worst, budget)
                    readouts[goal] = policy
                    break
            else:
                raise ValueError("two distinct fresh probes must identify the post-revision world")
        plans.append(readouts)
    return worst, plans


def retains(groups, coordinate):
    return all(len({world[coordinate] for world in group}) == 1 for group in groups)


def replay(task, arm, relation, witness):
    groups, bound, preparatory, encoding, late = witness
    transitions, most_fresh = 0, 0
    for old in WORLDS:
        history = path(old, preparatory)
        code = encoding[history]
        check_replay(old in groups[code], True, "actual old world enters its frozen code")
        for new in relation[old]:
            for goal in task.goals:
                policy = late[code][goal]
                used = 0
                while "probe" in policy:
                    body, environment = map(int, new)
                    signal = (environment + body * policy["probe"]) % 2
                    policy = policy["branches"][signal]
                    used += 1
                _, success = score(arm, new, goal, policy["readout"])
                check_replay(success, True, "frontier witness succeeds after each allowed physical revision")
                transitions += 1
                most_fresh = max(most_fresh, used)
    check_replay(max(len(path(world, preparatory)) for world in WORLDS), bound[0], "preparatory bound attained")
    check_replay(most_fresh, bound[2], "fresh-probe bound attained")
    return transitions


def analyze(arm, relation, *, full=False):
    task = task_for(arm)
    choices = {}
    for groups, before, tree, mapping in encoders():
        options = [frozenset(new for old in group for new in relation[old]) for group in groups]
        after, readouts = fresh_plan(task, arm, options)
        bound = before, len(groups), after
        choices.setdefault(bound, []).append((groups, bound, tree, mapping, readouts))
    frontier = [bound for bound in sorted(choices) if not any(
        other != bound and all(a <= b for a, b in zip(other, bound)) for other in choices
    )]
    report = []
    for bound in frontier:
        witnesses = choices[bound]
        entry = {"bound": list(bound), "old_body_required": all(retains(row[0], 0) for row in witnesses),
                 "old_environment_required": all(retains(row[0], 1) for row in witnesses),
                 "encodings": len(witnesses), "replayed_requests": replay(task, arm, relation, witnesses[0])}
        if full:
            entry["partitions"] = [row[0] for row in witnesses]
            groups, _, tree, mapping, policies = witnesses[0]
            entry["witness"] = {"groups": groups, "preparation": tree,
                                "encoding": [[history, code] for history, code in sorted(mapping.items())],
                                "late_policies": policies}
        report.append(entry)
    return report


def alternatives(coordinate):
    return {world: tuple(new for new in WORLDS if new[coordinate] == world[coordinate]) for world in WORLDS}


def revision_tables(coordinate):
    choices = [(values[:1], values[1:], values) for values in alternatives(coordinate).values()]
    return (dict(zip(WORLDS, rows)) for rows in product(*choices))


def fixed_cases(plan, source):
    regimes = {"identity": {world: (world,) for world in WORLDS}, "environment": alternatives(0),
               "body": alternatives(1), "both": dict.fromkeys(WORLDS, WORLDS)}
    cases = {name: {arm: analyze(arm, relation, full=True) for arm in ARMS} for name, relation in regimes.items()}
    for name, expected in plan["paired_frontiers"].items():
        check_replay([row["bound"] for row in cases[name]["paired_action"]], expected, "preregistered paired control frontier")
    for arm, rows in cases["identity"].items():
        zero_fresh = [row["bound"][:2] for row in rows if row["bound"][2] == 0]
        baseline = source["arms"][arm]
        check_replay(zero_fresh, [[baseline["minimum_probes"], baseline["frozen_codes"]]], "prior fixed-world result")
    carried = cases["environment"]["paired_action"][1]
    check_replay((carried["old_body_required"], carried["old_environment_required"]), (True, False),
                 "one fresh measurement makes the old effect indispensable and old environment dispensable")
    return cases


def census(plan):
    result = {}
    for family, coordinate in (("body_stable", 0), ("environment_stable", 1)):
        grid, one_fresh, two_codes, zero_fresh = EvidenceDigest(), 0, 0, 0
        earliest = Counter()
        for relation in revision_tables(coordinate):
            rows = analyze("paired_action", relation)
            grid.record([relation, rows])
            feasible = [row["bound"][0] for row in rows if row["bound"][2] <= 1]
            one_fresh += bool(feasible)
            if feasible:
                earliest[min(feasible)] += 1
            two_codes += any(row["bound"][1] <= 2 and row["bound"][2] <= 1 for row in rows)
            guaranteed_without_fresh = any(row["bound"][2] == 0 for row in rows)
            check_replay(guaranteed_without_fresh, all(len(options) == 1 for options in relation.values()),
                         "no fresh probes is equivalent to a unique successor for every old world")
            zero_fresh += guaranteed_without_fresh
        check_replay(grid.count, plan["revision_tables_per_family"], "complete successor table family")
        result[family] = {**grid.summary(), "at_most_one_fresh": one_fresh,
                          "at_most_two_codes_and_one_fresh": two_codes, "no_fresh": zero_fresh,
                          "preparatory_counts_with_one_fresh": dict(sorted(earliest.items()))}
    return result


def evidence(memory_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(memory_path, plan["attribution_memory_sha256"])
    check_replay(source["study"], "attribution-memory", "pinned no-revision evidence")
    return {"study": "attribution-transfer", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "cases": fixed_cases(plan, source), "census": census(plan)}


def verify_attribution_transfer(stored, memory_path):
    expected = read_json(canonical_json(evidence(memory_path)))
    check_replay(stored, expected, "attribution memory transfer evidence")
    return sum(family["cases"] for family in expected["census"].values())
