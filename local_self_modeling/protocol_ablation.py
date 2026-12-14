"""Finite interface controls for the four late queries of goal_relation.

These are different learners, not new traces of the registered controller.
Run with python -m local_self_modeling.protocol_ablation --verify.
"""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path

from . import goal_relation

RESULT = Path(__file__).resolve().parents[1] / "results/protocol-ablation.json"
QUESTIONS = range(4)
TABLES = range(16)
ALL = (1 << len(TABLES)) - 1


def partitions(prefix=(0,)):
    """Partitions of the five possible counts, in first-occurrence order."""
    if len(prefix) == 5:
        yield prefix
        return
    for symbol in range(max(prefix) + 2):
        yield from partitions((*prefix, symbol))


def block_score(body, guess):
    """Exercise all four questions once; only the count leaves the block."""
    hits = 0
    for q in QUESTIONS:
        # Record 0 commands 0, record 9 commands 1 for either goal.
        intended = (guess >> q) & 1
        action, ok, _ = goal_relation.probe(body, q % 2, 9 * intended, q // 2)
        if action != intended:
            raise ValueError("probe convention changed")
        hits += ok
    return hits


def partitions_by_probe(labels):
    """For each probe, group possible bodies by the observed symbol."""
    return tuple(tuple(sum(1 << b for b in TABLES if labels[4 - (a ^ b).bit_count()] == y)
                       for y in range(max(labels) + 1)) for a in TABLES)


def equivalent_bodies(groups):
    """Intersection of all symbol partitions; a class survives any policy."""
    classes = [ALL]
    for outcomes in groups:
        classes = [s & row for s in classes for row in outcomes if s & row]
    return [[b for b in TABLES if (s >> b) & 1] for s in classes]


@cache
def without_probe(a):
    # Repeated runs of stride low ones then stride zeros select menus
    # lacking a. Each bit of the returned integer corresponds to one menu.
    return ((1 << (ALL + 1)) - 1) // (1 + (1 << (1 << a)))


def fixed_menus(groups):
    """All 2^16 menus. A failed menu fails on some *pair* of bodies.

    Bit i of bad represents menu i. Start with each pair's maximal
    indistinguishing menu and propagate failure down to all its submenus.
    """
    bad = 0
    nearest = (len(TABLES) + 1, -1, -1)
    for left, right in combinations(TABLES, 2):
        pair = (1 << left) | (1 << right)
        collision = sum(1 << a for a, rows in enumerate(groups)
                        if any(row & pair == pair for row in rows))
        nearest = min(nearest, (len(TABLES) - collision.bit_count(), left, right))
        bad |= 1 << collision
    universe = (1 << (ALL + 1)) - 1
    for a in TABLES:
        bad |= (bad >> (1 << a)) & without_probe(a)
    good = universe ^ bad
    if not good:
        return 0, None, nearest
    packed = good.to_bytes((ALL + 1) // 8, "little")
    for size in range(1, len(TABLES) + 1):
        for menu in combinations(TABLES, size):
            i = sum(1 << a for a in menu)
            if packed[i // 8] & (1 << (i % 8)):
                return good.bit_count(), list(menu), nearest
    raise ValueError("nonempty set of menus had no witness")


def optimal_tree(groups):
    """Minimize worst-case probe blocks over all adaptive policies.

    A leaf is the unique predicted table. Internal nodes contain a probe
    and a map keyed by *observed symbol*, never by the hidden body.
    """
    # Answering with the largest full-population group eliminates at
    # most this many candidates, even on a restricted candidate set.
    cap = max(len(TABLES) - max(r.bit_count() for r in rows) for rows in groups)

    @cache
    def solve(s):
        if s.bit_count() == 1:
            return 0, s.bit_length() - 1
        best = len(TABLES)
        policy = None
        # At the root, translating guesses and bodies by the same XOR
        # mask preserves all responses. Fix the first probe to zero.
        for a, rows in enumerate(groups[:1] if s == ALL else groups):
            if any(s & row == s for row in rows):
                continue  # a non-splitting step costs one and cannot help
            children = {}
            worst = 0
            for y, row in enumerate(rows):
                if not s & row:
                    continue
                depth, child = solve(s & row)
                children[str(y)] = child
                worst = max(worst, 1 + depth)
                if worst >= best:
                    break
            else:
                best, policy = worst, [a, children]
                if (len(rows) ** (best - 1) < s.bit_count()
                        or cap * (best - 1) < s.bit_count() - 1):
                    break  # alphabet or elimination bound rules out a shorter tree
        if policy is None:
            raise ValueError("non-identifying channel")
        return best, policy

    result = solve(ALL)
    solve.cache_clear()
    return result


def freeze(prediction):
    """Return commands for late goals using the existing relation readout."""
    records = []
    for lane in (0, 1):
        record = 0
        for goal in (0, 1):
            bit = (prediction >> (lane + 2 * goal)) & 1
            record = goal_relation.update(record, goal, bit, True)
        records.append(record)
    return sum(goal_relation.command(records[q % 2], q // 2) << q for q in QUESTIONS)


def replay(labels, menu, tree, scores):
    # Decode the fixed codebook and the adaptive policy independently.
    def code(b):
        return tuple(labels[scores[b][a]] for a in menu)

    lookup = {code(b): b for b in TABLES}
    longest = 0
    for b in TABLES:
        node, depth = tree, 0
        while isinstance(node, list):
            a, children = node
            node = children[str(labels[scores[b][a]])]
            depth += 1
        if freeze(node) != b or freeze(lookup[code(b)]) != b:
            raise ValueError("frozen commands do not cover the four late questions")
        longest = max(depth, longest)
    return longest


def block_audit():
    scores = [[block_score(b, a) for a in TABLES] for b in TABLES]
    channels = {}
    for labels in partitions():
        groups = partitions_by_probe(labels)
        count, menu, (distance, u, v) = fixed_menus(groups)
        result = {"identifying_menus": count, "shortest_fixed": menu,
                  "full_distance": distance, "nearest_pair": [u, v]}
        if menu is not None:
            depth, tree = optimal_tree(groups)
            if replay(labels, menu, tree, scores) != depth:
                raise ValueError("tree depth mismatch")
            result.update(worst_adaptive=depth, tree=tree)
        else:
            classes = equivalent_bodies(groups)
            # The two relations are the XORs of corresponding low/high bits.
            relations = [{(b & 3) ^ (b >> 2) for b in cls} for cls in classes]
            result.update(classes=classes,
                          both_relations=all(len(r) == 1 for r in relations),
                          relations_equal_observable=all(
                              len({v in (0, 3) for v in r}) == 1 for r in relations))
        channels["".join(map(str, labels))] = result
    return channels


def noisy_probes(flips, erasures):
    """Execute the threshold learner on all legal corruption histories.

    Every addressed action is zero. Decode the observed success bit as
    the implied command, and seal a question at flips+1 matching votes.
    """
    leaves = Counter()
    for body in TABLES:
        truth = [int(not goal_relation.probe(body, q % 2, 0, q // 2)[1])
                 for q in QUESTIONS]

        def visit(q, zeros, ones, f, e, steps, table):
            if max(zeros, ones) > flips:
                table |= int(ones > zeros) << q
                q += 1
                zeros = ones = 0
            if q == len(QUESTIONS):
                if table != body:
                    raise ValueError("false publication")
                leaves[steps] += 1
                return
            if e:
                visit(q, zeros, ones, f, e - 1, steps + 1, table)
            for error in range(min(f, 1) + 1):
                v = truth[q] ^ error
                visit(q, zeros + 1 - v, ones + v, f - error, e, steps + 1, table)

        visit(0, 0, 0, flips, erasures, 0, 0)
    return {"flips": flips, "erasures": erasures, "adaptive": max(leaves),
            "fixed": len(QUESTIONS) * (2 * flips + erasures + 1),
            "terminal_histories": sum(leaves.values())}


def multiple_commands(allow_empty):
    """Ternary actions; success iff the command belongs to a hidden set."""
    lengths = Counter()
    frozen = set()
    for body in product(range(int(not allow_empty), 8), repeat=4):
        selected, probes = [], 0
        for acceptable in body:
            # Without a nonempty-set guarantee the last option needs a test.
            for command in range(3 if allow_empty else 2):
                probes += 1
                if acceptable & (1 << command):
                    break
            else:
                command = None if allow_empty else 2
            selected.append(command)
        for acceptable, action in zip(body, selected):
            if (acceptable == 0) != (action is None) or (
                    action is not None and not acceptable & (1 << action)):
                raise ValueError("invalid action or abstention")
        lengths[probes] += 1
        frozen.add(tuple(selected))
    return {"allow_empty": allow_empty, "bodies": sum(lengths.values()),
            "frozen_outputs": len(frozen), "worst_probes": max(lengths),
            "probe_histogram": {str(n): lengths[n] for n in sorted(lengths)}}


def evidence():
    return {"block_channels": block_audit(),
            "addressed_errors": [noisy_probes(f, e) for f, e in product(range(3), repeat=2)],
            "ternary_commands": [multiple_commands(False), multiple_commands(True)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="compare with the committed report")
    args = parser.parse_args()
    payload = json.dumps(evidence(), sort_keys=True, separators=(",", ":")) + "\n"
    if args.verify:
        if RESULT.read_bytes() != payload.encode():
            raise SystemExit("protocol-ablation: report mismatch")
        print("Verified 52 block channels, 9 fault budgets and 2 ternary families.")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
