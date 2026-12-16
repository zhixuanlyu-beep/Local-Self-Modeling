"""Check three-task histories via parity moments and witnesses via truth inversion."""

from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .evidence import EvidenceError, check_replay
from .interaction_reference import conditional_cost, invert
from .validation import read_json


def weighted_depth(lengths, costs):
    """Absolute counts of observed zeros and ones, retaining original quotas."""
    @cache
    def depth(zeros, ones):
        possible = [q for q in costs if all(lo <= w <= m - z
                    for w, lo, m, z in zip(q, ones, lengths, zeros))]
        if not possible:
            return None
        if len(possible) == 1 and all(w in (lo, m - z)
                for w, lo, m, z in zip(possible[0], ones, lengths, zeros)):
            return costs[possible[0]]
        choices = []
        for i, m in enumerate(lengths):
            if zeros[i] + ones[i] == m:
                continue
            def increase(count):
                return count[:i] + (count[i] + 1,) + count[i + 1:]
            low = depth(increase(zeros), ones)
            high = depth(zeros, increase(ones))
            if low is not None and high is not None:
                choices.append(1 + max(low, high))
        return min(choices)

    value = depth((0,) * len(lengths), (0,) * len(lengths))
    depth.cache_clear()
    return value


def triple(n, flags, tables):
    """Obtain cell populations by Walsh inversion of seven XOR weights."""
    size = 1 << n
    joint = defaultdict(set)
    weight = [i.bit_count() for i in range(1 << size)]
    old, middle, new = [tables[i] for i in flags]
    for a in old:
        for b in middle:
            both = (weight[a] + weight[b] - weight[a ^ b]) // 2
            lengths = (size - weight[a] - weight[b] + both, weight[a] - both,
                       weight[b] - both, both)
            bucket = joint[lengths]
            for c in new:
                ac = (weight[a] + weight[c] - weight[a ^ c]) // 2
                bc = (weight[b] + weight[c] - weight[b ^ c]) // 2
                abc = (weight[a ^ b ^ c] - weight[a ^ b] - weight[c]
                       + 2 * (ac + bc)) // 4
                bucket.add((weight[c] - ac - bc + abc, ac - abc, bc - abc, abc))
    end = []
    continuations = defaultdict(dict)
    for lengths, counts in sorted(joint.items()):
        depth = conditional_cost(lengths, counts)
        end.append([list(lengths), len(counts), depth])
        w = lengths[1] + lengths[3]
        continuations[w][lengths[2:]] = depth
    after = {(w,): weighted_depth((size - w, w), c) for w, c in continuations.items()}
    return {"n": n, "families": list(flags), "joint_count": sum(map(len, joint.values())),
            "after_one": [[w, after[(w,)]] for w in sorted(continuations)], "after_two": end,
            "cost": weighted_depth((size,), after)}


def check_degree(values, maximum):
    table = sum(v << x for x, v in enumerate(values))
    degree = max((t.bit_count() for t in invert(table, len(values))), default=0)
    check_replay(degree <= maximum, True, "witness degree bound")


def check_distribution(rows, n, degrees, cyclic):
    k = len(degrees)
    if type(rows) is not list or any(type(v) is not int or not 0 <= v < 1 << k for v in rows):
        raise ValueError("invalid witness output")
    check_replay(len(rows), 1 << n, "full cube")
    for i, d in enumerate(degrees):
        check_degree([word >> i & 1 for word in rows], d)
    counts = Counter(rows)
    for value in range(1 << k):
        if cyclic:
            deviation = (-1) ** value.bit_count()
        elif value % (1 << (k - 2)) == (1 << (k - 2)) - 1:
            deviation = (-1) ** (value >> (k - 2)).bit_count()
        else:
            deviation = 0
        check_replay(counts[value], (1 << (n - k)) + deviation, "fiber population")


def separating(n):
    """Reconstruct the affine plane geometrically and verify every coordinate."""
    size = 1 << n
    digest = sha256()
    truth = [sum((y >> i & 3) == 3 for i in range(0, n, 2)) % 2 for y in range(size)]
    for a, b in combinations(range(size), 2):
        v = a ^ b
        unit = 1 << (next(i for i in range(n) if v & 1 << i) ^ 1)
        plane = {a ^ i ^ j for i in (0, unit) for j in (0, v)}
        encoding = [x ^ v if x in plane else x for x in range(size)]
        check_replay(sorted(encoding), list(range(size)), "single common bijection")
        target = [truth[y] ^ int(y in (a, b)) for y in encoding]
        for i in range(n):
            if v >> i & 1:
                check_degree([y >> i & 1 for y in encoding], n - 2)
        check_degree(target, n - 2)
        digest.update(bytes(encoding))
        digest.update(bytes(target))
    return [n, size * (size - 1) // 2, digest.hexdigest()]


def verify(report):
    raw = (Path(__file__).resolve().parents[1] / "experiments/interaction-horizon.json").read_bytes()
    if not isinstance(report, dict):
        raise EvidenceError("expected a horizon report")
    check_replay(sorted(report), sorted(["plan", "sha256", "triples", "cyclic", "defects",
                                        "full_history"]), "horizon fields")
    check_replay(report["plan"], read_json(raw), "horizon plan")
    check_replay(report["sha256"], sha256(raw).hexdigest(), "horizon plan hash")
    for field in ("cyclic", "defects"):
        if type(report[field]) is not list or any(type(row) is not list or len(row) != 3
                                                  for row in report[field]):
            raise EvidenceError("invalid interaction witness shape")
    triples = []
    for n in (3, 4):
        tables = [[], []]
        for value in range(1 << (1 << n)):
            higher = {s for s in invert(value, 1 << n) if s.bit_count() >= 2}
            if not higher:
                tables[0].append(value)
            if higher <= ({3, 5, 6} if n == 3 else {3}):
                tables[1].append(value)
        for flags in product((0, 1), repeat=3):
            triples.append(triple(n, flags, tables))
    check_replay(report["triples"], triples, "three-stage depths")
    cases = [[4, [1, 2, 1]], [5, [2, 2, 2]], [6, [2, 2, 2]], [7, [2, 2, 2, 2]]]
    check_replay([row[:2] for row in report["cyclic"]], cases, "minimal covers")
    for n, ds, rows in report["cyclic"]:
        check_distribution(rows, n, ds, True)
    check_replay([row[:2] for row in report["defects"]],
                 [[n, k] for n in range(2, 9) for k in range(2, n + 1)], "defect matrix")
    for n, k, rows in report["defects"]:
        check_distribution(rows, n, [(n + 1) // 2] * k, False)
    check_replay(report["full_history"], [separating(n) for n in (4, 6)], "two-point edits")
    return len(triples) + len(cases) + len(report["defects"]) + sum(r[1] for r in report["full_history"])
