"""Audit which old distinctions remain useful under arbitrary joint rewrites."""

from collections import Counter
from functools import reduce
from hashlib import sha256
from itertools import combinations, product
from operator import or_
from pathlib import Path

from .attribution_memory_study import WORLDS, probe, task_for
from .attribution_transfer_study import alternatives, analyze, decode, encoders, fresh_plan, retains
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-invariants.json"
BITS_BY_WORLD = {world: 1 << index for index, world in enumerate(WORLDS)}
MASKS = tuple(range(1, 1 << len(WORLDS)))


def states_of(mask):
    return frozenset(world for world, bit in BITS_BY_WORLD.items() if mask & bit)


def subset_checks():
    task = task_for("paired_action")
    results = {}
    for mask in MASKS:
        states = states_of(mask)
        cost, _ = fresh_plan(task, "paired_action", [states])
        expected = min(len(states) - 1, 2)
        check_replay(cost, expected, "paired readout cost depends exactly on successor support size")
        results[states] = cost
    return results


def frontier(costs):
    return sorted(bound for bound in costs if not any(
        other != bound and all(x <= y for x, y in zip(other, bound)) for other in costs
    ))


def relation_census(plan, readout_costs):
    # Both searches use the independently verified earliest encoders. They compute
    # successor observations via separate bit and physical-set representations.
    groups = [(cost, parts, [tuple(WORLDS.index(world) for world in group) for group in parts])
              for parts, cost, _, _ in encoders()]
    worlds_by_mask = {mask: states_of(mask) for mask in MASKS}
    grid, zero, one, two_codes, neither_fixed = EvidenceDigest(), 0, 0, 0, 0
    first_preparation, table_frontiers = Counter(), set()
    for rows in product(MASKS, repeat=len(WORLDS)):
        compact = set()
        successors = {world: worlds_by_mask[mask] for world, mask in zip(WORLDS, rows)}
        for before, parts, indices in groups:
            max_support = max(reduce(or_, (rows[i] for i in block)).bit_count() for block in indices)
            exact = max(readout_costs[frozenset.union(*(successors[world] for world in block))] for block in parts)
            check_replay(min(max_support - 1, 2), exact, "compact and literal analysis agree for every encoder")
            compact.add((before, len(parts), exact))
        bounds = frontier(compact)
        no_fresh = any(row[2] == 0 for row in bounds)
        at_most_one = [row for row in bounds if row[2] <= 1]
        check_replay(no_fresh, all(mask.bit_count() == 1 for mask in rows), "zero-fresh row criterion")
        check_replay(bool(at_most_one), all(mask.bit_count() <= 2 for mask in rows), "one-fresh row criterion")
        zero += no_fresh
        one += bool(at_most_one)
        saves_a_probe = any(row[1] <= 2 for row in at_most_one)
        two_codes += saves_a_probe
        if saves_a_probe:
            neither_fixed += all(any(new[i] != old[i] for old, group in successors.items() for new in group)
                                 for i in (0, 1))
        if at_most_one:
            first_preparation[min(row[0] for row in at_most_one)] += 1
        table_frontiers.add(tuple(bounds))
        grid.record([rows, bounds])
    check_replay(grid.count, plan["joint_revision_cases"], "every nonempty joint revision table")
    unrestricted = {"zero_fresh": zero, "one_or_zero_fresh": one}
    check_replay(unrestricted, plan["expected_unconstrained_memory"], "preregistered exact joint-table counts")
    return {**grid.summary(), **unrestricted, "at_most_two_codes_and_one_fresh": two_codes,
            "two_codes_and_one_fresh_with_neither_coordinate_fixed": neither_fixed,
            "preparatory_counts_with_one_fresh": dict(sorted(first_preparation.items())),
            "distinct_frontiers": len(table_frontiers)}


def correlated_cases(plan):
    cases = {}
    for shift in (0, 1):
        # The total either persists or is transformed by one known inversion.
        relation = {old: tuple(new for new in WORLDS if probe(new, 1) == (probe(old, 1) ^ shift)) for old in WORLDS}
        rows = analyze("paired_action", relation, full=True)
        check_replay([row["bound"] for row in rows], plan["fixture_frontier"], "the total enables one pre and one fresh probe")
        partitions = rows[1]["partitions"]
        total_partition = (("00", "11"), ("01", "10"))
        check_replay([tuple(sorted(partition)) for partition in partitions], [total_partition],
                     "unique feasible partition at the one-plus-one bound")
        check_replay((retains(total_partition, 0), retains(total_partition, 1)), (False, False),
                     "the transferred code distinguishes neither coordinate by itself")
        cases["same_total" if shift == 0 else "inverted_total"] = {"relation": relation, "frontier": rows}
    task = task_for("paired_action")
    three = WORLDS[:3]
    pairs = []
    for pair in combinations(three, 2):
        policy = decode(task, frozenset(pair), "target0", 1)
        check_replay(policy is not None, True, "every pair has an individually adequate probe")
        pairs.append({"states": pair, "probe": policy["probe"]})
    check_replay(decode(task, frozenset(three), "target0", 1), None, "three-world union lacks a common adequate probe")
    return {**cases, "pairwise_is_insufficient": {"states": three, "pairs": pairs}}


def verify_old_frontiers(source):
    previous = {"identity": {world: (world,) for world in WORLDS}, "environment": alternatives(0),
                "body": alternatives(1), "both": dict.fromkeys(WORLDS, WORLDS)}
    for name, relation in previous.items():
        costs = set()
        for parts, before, _, _ in encoders():
            support = max(len({new for old in group for new in relation[old]}) for group in parts)
            costs.add((before, len(parts), min(support - 1, 2)))
        check_replay([list(row) for row in frontier(costs)], [row["bound"] for row in source["cases"][name]["paired_action"]],
                     "compact criterion reproduces the previous four control cases")


def evidence(transfer_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(transfer_path, plan["attribution_transfer_sha256"])
    check_replay(source["study"], "attribution-transfer", "pinned transfer evidence")
    verify_old_frontiers(source)
    costs = subset_checks()
    return {"study": "attribution-invariants", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "subset_costs": [[sorted(states), cost] for states, cost in costs.items()],
            "fixtures": correlated_cases(plan), "census": relation_census(plan, costs)}


def verify_attribution_invariants(stored, transfer_path):
    expected = read_json(canonical_json(evidence(transfer_path)))
    check_replay(stored, expected, "attribution invariants and joint revision evidence")
    return expected["census"]["cases"]
