"""Reference checks using truth vectors, without IC gates or native fixtures."""

from collections import Counter
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

from .evidence import EvidenceError, check_replay
from .validation import read_json


def native_cases():
    def bits(word):
        return [int(b) for b in reversed(f"{word:03b}")]

    def affine(params, x):
        return (params[0] + sum(w * b for w, b in zip(params[1:], x))) % 2

    rules = list(product(range(2), repeat=4))
    cases = []
    for swapped in (False, True):
        table = list(range(8))
        if swapped:
            table[3], table[7] = table[7], table[3]
        old = [b for x in table for b in bits(x)]
        runs = []
        for index in range(17):
            if index == 16:
                truth = [0, 0, 0, 1, 0, 0, 0, 1]
            else:
                params = [index // 8, *bits(index % 8)]
                truth = [affine(params, bits(x)) for x in range(8)]
            basis = (0, 1, 2, 4)
            receipts = [int(truth[table[a]] == 0) for a in basis]
            learned, = [list(p) for p in rules
                        if all(affine(p, bits(table[a])) != ok for a, ok in zip(basis, receipts))]
            rows = []
            for a in (3, 5, 6, 7):
                x = bits(table[a])
                branches = {}
                for mode, features, coeff in (
                    ("reuse", x, learned), ("bypass", bits(a), learned),
                    ("flip_coordinate", [*x[:2], 1 - x[2]], learned),
                    ("flip_weight", x, [*learned[:3], 1 - learned[3]]),
                ):
                    pred = affine(coeff, features)
                    outputs = []
                    for goal in (0, 1):
                        command = int(pred != goal)
                        outputs.append([command, int(command != truth[table[a]])])
                    branches[mode] = [pred, outputs]
                rows.append([a, x, branches])
            runs.append({"rule": index, "training": [receipts, learned], "rows": rows})
        cases.append({"swapped": swapped, "old": [[1 - b for b in old], old], "runs": runs})
    return cases


def possible(n, r):
    """A nonzero hidden coefficient balances every fiber independently."""
    width = 2 ** n
    stride = 2 ** r
    result = set()
    for params in product((0, 1), repeat=r + 1):
        values = [(params[0] + sum(params[i + 1] for i in range(r) if a & (1 << i))) % 2
                  for a in range(width)]
        result.add(int("".join(map(str, reversed(values))), 2))
    if r < n:
        for bits in product((0, 1), repeat=width):
            if all(2 * sum(bits[k::stride]) == width // stride for k in range(stride)):
                result.add(int("".join(map(str, reversed(bits))), 2))
    return sorted(result)


def histograms(n):
    """Measure defects of the vector-valued affine identities, then annihilators."""
    width = 2 ** n
    hist = [Counter() for _ in range(n + 1)]
    for p in permutations(range(width)):
        defects = {p[a] ^ p[b] ^ p[a ^ b] ^ p[0]
                   for a in range(1, width) for b in range(a + 1, width)}
        valid = sum(all(bin(d & mask).count("1") % 2 == 0 for d in defects)
                    for mask in range(width))
        for r in range(n + 1):
            if any((i - x) % (2 ** r) for i, x in enumerate(p)):
                break
            hist[r][2 * valid] += 1
    return [[list(pair) for pair in sorted(counts.items())] for counts in hist]


def audit_case(case, n, r, histogram):
    if not isinstance(case, dict) or not isinstance(case.get("nodes"), list):
        raise EvidenceError("missing transfer policy")
    root = possible(n, r)
    # Derive the ranks bottom up. Every informative child has fewer tables.
    states = {}
    children = {}
    for row in case["nodes"]:
        if (type(row) is not list or len(row) != 4 or type(row[0]) is not list
                or not all(type(t) is int for t in row[0])):
            raise EvidenceError("invalid decision node")
        states[tuple(row[0])] = row
    ranks = {(table,): 0 for table in root}
    expected = {}
    for state in sorted(states, key=len):
        options = []
        adversary = []
        children[state] = set()
        for a in range(2 ** n):
            one = tuple(t for t in state if t & (1 << a))
            zero = tuple(t for t in state if t not in one)
            if not one or not zero:
                continue
            children[state].update((one, zero))
            if one not in ranks or zero not in ranks:
                raise EvidenceError("incomplete lower-bound proof")
            reply = int(ranks[one] > ranks[zero])
            adversary.append([a, reply])
            options.append((ranks[(zero, one)[reply]], a))
        if not options:
            raise EvidenceError("unexpected terminal node")
        worst, choice = min(options)
        ranks[state] = 1 + worst
        expected[state] = [list(state), 1 + worst, choice, adversary]
    todo = [tuple(root)]
    seen = set()
    while todo:
        state = todo.pop()
        if state in seen or len(state) == 1:
            continue
        if state not in children:
            raise EvidenceError("missing reachable query state")
        seen.add(state)
        todo.extend(children[state])
    check_replay(case, {"n": n, "r": r, "tables": root, "perfect_rules": histogram,
                        "cost": ranks[tuple(root)], "nodes": [expected[k] for k in sorted(seen)]},
                 f"adaptive transfer n={n} r={r}")


def verify(report):
    raw = (Path(__file__).resolve().parents[1] / "experiments/transfer-cost.json").read_bytes()
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise EvidenceError("missing transfer cases")
    cases = report["cases"]
    check_replay(report, {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(),
                          "cases": cases}, "transfer plan")
    check_replay(len(cases), 9, "transfer matrix size")
    index = 0
    for n in range(1, 4):
        for r, hist in enumerate(histograms(n)):
            audit_case(cases[index], n, r, hist)
            index += 1
    return index
