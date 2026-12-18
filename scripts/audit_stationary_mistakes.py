"""Literal error paths and independent rank checks. No project imports."""
from argparse import ArgumentParser
from collections import deque
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INF = 10**6
RULES = range(65536)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def labels(n, anchors=2):
    return [(b, 0) for b in range(n)]+[(b, 1) for b in range(anchors)]


def integer(bits):
    return sum(b << k for k, b in enumerate(bits))


def bits(x, n):
    return [int(v) for v in format(x, f"0{n+4}b")[::-1]]


def digit_graph(z, r):
    """Prebuild literal writes. Never call the production transition function."""
    n = len(z)
    graph = []
    for s in range(1 << (n+4)):
        table = bits(s, n)
        row = []
        for b, g in labels(n):
            m = table[b]
            address = n+2*m+g
            a = table[address]
            if a == (z[b] ^ (r*g)):
                continue
            targets = []
            for flip_d, flip_e in product((0, 1), repeat=2):
                copy = table[:]
                copy[b] ^= flip_e
                copy[address] ^= flip_d
                targets.append(integer(copy))
            row.append((4*g+2*m+a, targets))
        graph.append(row)
    return graph


def depths(graph, rule, universal):
    # Mark a pending state infinite. Re-entering one certifies a mistake cycle.
    marks = [-1]*len(graph)
    digits = [(rule >> (2*d)) % 4 for d in range(8)]

    def visit(s):
        if marks[s] >= 0:
            return marks[s]
        marks[s] = INF
        cost = 0
        for d, targets in graph[s]:
            v = visit(targets[digits[d]])
            if v == INF:
                return INF
            cost = max(cost, 1+v)
        marks[s] = cost
        return cost

    first = visit(0)
    if first == INF or not universal:
        return first, INF
    worst = first
    for s in range(1, len(graph)):
        worst = max(worst, visit(s))
        if worst == INF:
            break
    return first, worst


def compare_ranks(ranks, record):
    size = len(record["masks"])
    optimum = min(ranks)
    check((None if optimum == INF else optimum) == record["minimum"], "wrong optimum")
    check([None if ranks[k] == INF else ranks[k] for k in (26985, 38505)] == record["oriented"],
          "known-relation bounds")
    check((ranks[43625] if ranks[43625] != INF else None) == record["old"], "old rule")
    check(max([0]+[k for k in ranks if k != INF]) < size, "truncated layer")
    finite = [k for k in RULES if ranks[k] != INF]
    best = [r for r in finite if ranks[r] == optimum]
    check(len(finite) == record["finite"] and len(best) == record["minimizers"], "count")
    check((best[0] if best else None) == record["example"], "minimizer")
    check(sum(k % 257 == 0 for k in finite) == record["anonymous"], "anonymous count")
    for limit, encoded in enumerate(record["masks"]):
        raw = bytearray(8192)
        count = 0
        for r in finite:
            if ranks[r] <= limit:
                raw[r//8] |= 1 << (r % 8)
                count += 1
        check(raw.hex() == encoded and count == record["cumulative"][limit], "rule layer")


def scan(records):
    # A counterexample on fewer bodies can be played without querying a new body.
    values = [[[0]*65536 for _ in range(2)] for _ in range(2)]
    for n, panel in zip((2, 3, 4), records, strict=True):
        check(panel["bodies"] == n, "body count")
        for r, (first, every) in enumerate(values):
            for z in product((0, 1), repeat=n):
                if z[0] == z[1]:
                    continue
                graph = digit_graph(z, r)
                for rule in RULES:
                    if first[rule] < INF:
                        x, y = depths(graph, rule, every[rule] < INF)
                        first[rule] = max(first[rule], x)
                        every[rule] = max(every[rule], y)
            compare_ranks(first, panel["profiles"][r][0])
            compare_ranks(every, panel["profiles"][r][1])
        for j in range(2):
            both = [max(a, b) for a, b in zip(values[0][j], values[1][j])]
            compare_ranks(both, panel["profiles"][2][j])


def lasso(panel, live):
    n = panel["bodies"]
    start = len(live)
    for rule, z, r, prefix, cycle, expected in panel["certificates"]:
        check(len(z) == n and z[0] != z[1] and r in (0, 1) and cycle and rule in live, "lasso")
        used = 0
        table = [0]*(n+4)
        for k, i in enumerate(prefix+cycle):
            if k == len(prefix):
                before = table[:]
            b, g = labels(n)[i]
            m = table[b]
            address = n+2*m+g
            a = table[address]
            check(a != z[b] ^ (r*g), "expected mistake")
            shift = 2*(4*g+2*m+a)
            used |= 3 << shift
            table[b] ^= (rule >> shift) & 1
            table[address] ^= (rule >> (shift+1)) & 1
        check(before == table, "cycle does not return")
        matching = {other for other in live if (rule & used) == (other & used)}
        check(len(matching) == expected, "lasso group size")
        live.difference_update(matching)
    check(start-len(live) == panel["excluded"], "coverage count")


def successors(n, z, r, cap, strikes, anchors, project):
    size = 1 << (n+4)
    edges = []
    for guess, count, s in product((0, 1), range(cap), range(size)):
        table = bits(s, n)
        row = {}
        for i, (b, g) in enumerate(labels(n, anchors)):
            m = table[b]
            pos = n+2*m+g
            desired = z[b] ^ (g*r)
            if table[pos] == desired:
                continue
            next_guess, c = guess, count
            new = table[:]
            target_e = desired ^ (guess*g)
            if m != target_e:
                if g == 1 and strikes and count+1 == cap:
                    next_guess, c = 1-guess, 0
                    new[pos] = desired
                else:
                    new[b] = target_e
                    if g == 1 and strikes:
                        c += 1
            else:
                new[pos] = desired
            if not strikes:
                next_guess, c = divmod((guess*cap+count+1) % (2*cap), cap)
            row[i] = (next_guess*cap+c)*size + integer(new)
        if project:
            for m in (0, 1):
                if table[n+2*m] != m:
                    new = table[:]
                    new[n+2*m] = m
                    row[n+2+m] = (guess*cap+count)*size + integer(new)
        edges.append(row)
    return edges


def reverse_ranks(edges):
    degree = [len(row) for row in edges]
    back = [[] for _ in edges]
    for s, row in enumerate(edges):
        for t in row.values():
            back[t].append(s)
    queue = deque(s for s, d in enumerate(degree) if not d)
    rank = [0]*len(edges)
    while queue:
        t = queue.popleft()
        for s in back[t]:
            degree[s] -= 1
            rank[s] = max(rank[s], 1+rank[t])
            if not degree[s]:
                queue.append(s)
    return None if any(degree) else rank


def check_control(row, n, cap, strikes, anchors, project=False):
    edges = successors(n, row["z"], row["relation"], cap, strikes, anchors, project)
    ranks = reverse_ranks(edges)
    bound = max(ranks) if ranks is not None else None
    check(bound == row["maximum"], "control bound")
    if project:
        check(ranks == row["heights"] and bound == 11, "projected ranks")
    s = row["initial"]
    word = row["cycle"] if bound is None else row["path"]
    for i in word:
        s = edges[s][i]
    if bound is None:
        check(s == row["initial"] and word, "cyclic example")
    else:
        check(len(word) == bound and s == row["final"] and not edges[s], "maximizing path")


def audit(result):
    live = set(RULES)
    for case in result["obstructions"]:
        lasso(case, live)
    check(not live, "some rule still uncovered")
    scan(result["records"])
    count = 0
    for group in result["memory"].values():
        for panel in group:
            n = panel["bodies"]
            expected = [(list(z), r) for z in product((0, 1), repeat=n)
                        if z[0] != z[1] for r in (0, 1)]
            check(expected == [(row["z"], row["relation"]) for row in panel["rows"]], "fixtures")
            for row in panel["rows"]:
                check_control(row, n, panel["threshold"], panel["strikes"], panel["anchors"])
                count += 1
    for row in result["projection"]:
        check_control(row, 2, 2, True, 2, True)
    return count


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT/"results/stationary-mistakes.json.gz")
    with gzip.open(parser.parse_args().archive) as stream:
        data = json.load(stream)
    protocols = dict(data["result"]["protocols"])
    protocols["stationary-mistakes.json"] = data["sha256"]
    for name, value in protocols.items():
        check(value == sha256((ROOT/"experiments"/name).read_bytes()).hexdigest(), "protocol")
    panels = audit(data["result"])
    print("Verified 65536 stationary rules, all lasso groups,", panels, "control graphs and 1024 ranks")
