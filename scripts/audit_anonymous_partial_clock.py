"""Independent period joins, backwards costs, and a second two-representative proof."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

if __package__:
    from .audit_anonymous_clock import ROWS, direct_table, period_counts
    from .audit_anonymous_general import indexed, require, witness
else:
    from audit_anonymous_clock import ROWS, direct_table, period_counts
    from audit_anonymous_general import indexed, require, witness

ROOT = Path(__file__).resolve().parents[1]


def transitions(n, k, row, r):
    """Each count pair is a vertex, numbered lexicographically."""
    stride = n-k+1
    for x, y in product(range(k+1), range(stride)):
        source = stride*x+y
        for g, edit in enumerate(row):
            move = 1 if (edit+g*r) % 2 else -1
            jump = move if edit >= 2 else 0
            if 0 <= x+move <= k:
                yield source, source+stride*jump
            if not g and 0 <= y+move < stride:
                yield source, source+jump


def census(n, k):
    size = (k+1)*(n-k+1)
    relations = [frozenset((i+r*size, j+r*size)
                           for r in (0, 1) for i, j in transitions(n, k, row, r))
                 for row in ROWS]
    return period_counts(relations, 2*size, 2*k)


def backwards(n, k, rule, r):
    """One Bellman backup per phase, iterating whole periods at a time."""
    size = (k+1)*(n-k+1)
    graph = [tuple(transitions(n, k, (a % 4, b % 4), r))
             for a, b in zip(rule[::4], rule[1::4])]
    values = [0]*size
    for _ in range(size+1):
        initial = values
        peaks = []
        for arcs in reversed(graph):
            costs = [0]*size
            for i, j in arcs:
                costs[i] = max(costs[i], values[j]+1)
            peaks.append(max(costs))
            values = costs
        if initial == values:
            return peaks[::-1]
    return None


def minimum(a):
    return min(0, *a)


@lru_cache(maxsize=None)
def shift(a, row, r):
    """Offsets at the two endpoints, with the cost at 1 as the origin."""
    before = (a[0], 0, a[1])
    paths = [(i, i, 1) for i in range(3)]
    paths.extend((i, j, 0) for i, j in transitions(2, 2, row, r))
    left, middle, right = [min(before[i]+c for i, j, c in paths if j == dest)
                           for dest in range(3)]
    offsets = min(1, left-middle), min(1, right-middle)
    require(min(offsets) >= -1 and abs(middle) <= 1, "middle normalization")
    return offsets, middle


def follow(state, row):
    # Cost gain at the middle, and best cost of the two windows relative
    # to the first window's middle. The two relations share a common row.
    child, increments, best = [], [], []
    for r, (first, short, diff) in enumerate(state):
        a, m = shift(first, row, r)
        b, n = shift(short, row, r)
        require(0 <= diff+m-n <= 1, "dropping the first letter")
        child.append((a, b, diff+m-n))
        increments.append(m)
        best.append(min(minimum(first), n-diff+minimum(b)))
    return tuple(child), tuple(increments), tuple(best)


def boundary():
    """Independently prove the two-window claim by a one-letter lookahead bound."""
    zero = (0, 0)
    roots = set()
    for row in ROWS:
        a, i = shift(zero, row, 0)
        b, j = shift(zero, row, 1)
        roots.add(((a, zero, i), (b, zero, j)))
    graph, bound, todo = {}, {}, list(roots)
    while todo:
        state = todo.pop()
        if state in graph:
            continue
        graph[state] = [follow(state, row) for row in ROWS]
        bound[state] = max(sum(best) for _, _, best in graph[state])
        todo.extend(child for child, _, _ in graph[state] if child not in graph)
    require(len(graph) == 463, "reachable profiles")
    for state, edges in graph.items():
        for child, inc, _ in edges:
            require(sum(inc)+bound[child] <= 1+bound[state], "lookahead increased too fast")

    # slack = length less the two costs at the middle. A counterexample needs
    # slack - bound <= 3. Each global minimum is clipped at two.
    layer = {(state, 1-sum(d for _, _, d in state), (0, 0)) for state in roots}
    sizes = [len(layer)]
    while True:
        new = set()
        for state, slack, costs in layer:
            for child, inc, best in graph[state]:
                if slack-sum(best) <= 3:
                    require(any(costs[r]+best[r] == minimum(state[r][0]) for r in (0, 1)),
                            "both relations need deletions")
                remaining = slack+1-sum(inc)
                if remaining-bound[child] <= 3:
                    scaled = tuple(min(2, costs[r]+inc[r]+minimum(child[r][0])
                                       -minimum(state[r][0])) for r in (0, 1))
                    new.add((child, remaining, scaled))
        sizes.append(len(new))
        if layer == new:
            return sizes
        require(len(sizes) < 20, "no closure")
        layer = new


def greedy(k, size):
    """Repair the first overloaded interval by deleting its last positive step."""
    counts = Counter()
    for length in range(1, size+1):
        for word in product(range(4), repeat=length):
            score, removals = 0, 0
            for letter in word:
                if letter == 0:
                    score += 1
                elif letter == 1:
                    score = max(0, score-1)
                elif letter == 3:
                    score = max(1, score)
                if score+(letter == 3) >= k:
                    score -= 1
                    removals += 1
            counts[removals] += 1
    return [counts[j] for j in range(max(counts)+1)]


def audit():
    spec = (ROOT/"experiments/anonymous-partial-clock-checks.json").read_bytes()
    with gzip.open(ROOT/"results/anonymous-partial-clock.json.gz") as f:
        report = json.load(f)["result"]
    require(report["checks"] == sha256(spec).hexdigest(), "plan checksum")
    config = json.loads(spec)["checks"]
    require(report["boundary"] == config["two_representative_pruning"]
            and boundary() == [4, 20, 74, 48, 44, 44], "boundary proof")
    for row, (n, k) in zip(report["periods"], config["period_census"], strict=True):
        counts = census(n, k)
        require(row == dict(n=n, k=k, counts=counts) and counts == [0]*(2*k-1)+[4*k],
                "shortest period")
    for row, k in zip(report["packing"], config["representative_counts"], strict=True):
        length = config["interval_packing_through_length"]
        require(row == dict(k=k, length=length, counts=greedy(k, length)), "interval excess")
    horizon = config["all_cases_through_n"]
    seams = 0
    for n in range(3, horizon+1):
        for k in range(3, n+1):
            for begin, end, drift in product((1, k-1), (1, k-1), (-1, 1)):
                require(any(abs(end-x) <= n-1 and (end-x-n+1) % 2 == 0
                            for x in (begin, begin+drift)), "seam connection")
                seams += 1
    require(report["seam_cases"] == seams, "seam count")
    for row, k in zip(report["broken"], range(2, horizon+1), strict=True):
        path = row["cycle"]
        require(row["k"] == k and row["tested"] == 8 and path["word"]
                and [path["initial"], path["local"]] == path["final"], "open cycle")
        witness(dict(witness=path, states=2*k-1, n=k+1, k=k,
                     rule=direct_table(k, True), maximum=len(path["word"])))
    cases = [(n, k, h) for n in range(2, horizon+1)
             for k in range(2, n+1) for h in range(k, n+2)]
    cases.extend(config["large_cases"])
    for item, (n, k, h) in zip(report["examples"], cases, strict=True):
        extra_periods = (n-k)//(h-k+1)
        peak = n+k+h-1+extra_periods*(h+k-1)
        require([item["n"], item["k"], item["block"], item["maximum"]]
                == [n, k, h, peak], "formula")
        rule = direct_table(h, False)
        for r in (0, 1):
            heights = backwards(n, k, rule, r)
            require(max(heights) == peak, "backward height")
            if h == n:
                best = {q for q, v in enumerate(heights) if v == peak}
                require(best == set(range(r*n, r*n+n-k+1)), "incorrect maximizing phases")
        if n <= config["indexed_through_n"]:
            require(indexed(rule, n, k) == peak, "indexed height")
            def check(path):
                witness(dict(witness=path, maximum=peak, states=2*h, n=n, k=k, rule=rule))
            for r, path in zip((0, 1), item["words"], strict=True):
                require(path["r"] == r, "wrong relation")
                check(path)
            if h == n:
                data = item["challenge"]
                require(data["scan_start"] == n-k+1 and data["skipped"] == k-1
                        and data["initial"] == n, "wrong challenge start")
                bodies = [i for i, _ in data["word"] if i >= k]
                require(len(set(bodies)) == len(bodies) == data["fresh"] <= n-k, "reused body")
                check(data)
    print(f"Verified {len(cases)} mixed clock instances and both censuses. "
          "The independent two-window recurrence closes with 44 states.")


if __name__ == "__main__":
    audit()
