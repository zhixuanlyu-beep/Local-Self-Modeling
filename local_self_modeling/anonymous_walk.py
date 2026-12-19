"""Smaller all-mistake populations from signed cycles in a two-goal graph.

An edge is the integer 2*source+goal. The graph lists its target.
Weights are -1, 0 or 1. A zero weight still has an input requirement.
"""
from collections import Counter, deque
from hashlib import sha256
from itertools import product
from math import gcd
from pathlib import Path

from .anonymous_capacity import ranks, replay, strikes
from .anonymous_memory import cases, machine, monochromatic, random_table, sink
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]


def path(graph, starts, end):
    """A shortest path from a set of sources. The chosen start matters."""
    queue = deque(starts)
    previous = dict.fromkeys(starts)
    while queue:
        s = queue.popleft()
        if s in end:
            word = []
            while (edge := previous[s]) is not None:
                word.append(edge)
                s = edge//2
            return s, word[::-1]
        for edge in (2*s, 2*s+1):
            target = graph[edge]
            if target not in previous:
                previous[target] = edge
                queue.append(target)
    raise ValueError("unreachable target")


def vertices(word):
    return {edge//2 for edge in word}


def rotate(word, s):
    i = next(i for i, edge in enumerate(word) if edge//2 == s)
    return word[i:]+word[:i]


def section(cycle, s, t):
    tail = rotate(cycle, s)
    return tail[:next(i for i, e in enumerate(tail) if e//2 == t)]


def subcycle(word):
    """Extract the first simple cycle of a closed walk."""
    seen = {}
    for i, edge in enumerate(word):
        s = edge//2
        if s in seen:
            return word[seen[s]:i]
        seen[s] = i
    return word


def drift(weights, word):
    return sum(weights[e] for e in word)


def reduce_pair(graph, weights, positive, negative):
    """Find a zero cycle or two opposite cycles with just one branching vertex."""
    # A path between cycles gives a chain of intersecting cycles. Each edge
    # of the path lies on a simple cycle since we work in a closed component.
    if vertices(positive).isdisjoint(vertices(negative)):
        _, bridge = path(graph, sorted(vertices(positive)), vertices(negative))
        for edge in bridge:
            _, back = path(graph, [graph[edge]], {edge//2})
            cycle = [edge]+back
            net = drift(weights, cycle)
            if not net:
                return cycle, []
            if net < 0:
                negative = cycle
                break
            positive = cycle

    while True:
        common = vertices(positive) & vertices(negative)
        union = set(positive+negative)
        branch = sorted(i for i in common if 2*i in union and 2*i+1 in union)
        if not branch:
            raise ValueError("opposite cycles need a branch")
        if len(branch) == 1:
            s = branch[0]
            return rotate(positive, s), rotate(negative, s)
        u, v = branch[:2]
        # The crossing walk omits a private edge from each cycle. Its simple
        # subcycle meets both and can replace the one of the same sign.
        cross = subcycle(section(positive, u, v)+section(negative, v, u))
        net = drift(weights, cross)
        if not net:
            return cross, []
        if net > 0:
            positive = cross
        else:
            negative = cross
        if not set(positive+negative) < union:
            raise ValueError("cycle reduction stalled")


def interleave(weights, up, down):
    """Add alpha modulo alpha+beta. Both cycles occur in one full period."""
    if not down:
        return up[:]
    alpha, beta = drift(weights, up), -drift(weights, down)
    if min(alpha, beta) <= 0:
        raise ValueError("wrong signs")
    x, result = 0, []
    for _ in range((alpha+beta)//gcd(alpha, beta)):
        if x < beta:
            result.extend(up)
            x += alpha
        else:
            result.extend(down)
            x -= beta
    if x:
        raise ValueError("period does not close")
    return result


def diagram(rule, strip):
    """Construct the two possible weight assignments on the same graph."""
    if not rule or len(rule) % 4 or not all(type(x) is int and 0 <= x < len(rule) for x in rule):
        raise ValueError("invalid rule")
    graph, weights = [], [[], []]
    for i, v in enumerate(rule):
        m, g = i//2 % 2, i % 2
        if strip and m:
            if v != rule[i-2] ^ 3:
                raise ValueError("rule is not orientation-only")
            continue
        graph.append(v//(4 if strip else 2))
        b = v//2 % 2
        for r in (0, 1):
            label = 1 ^ (v % 2) ^ (r*g)
            weights[r].append((1-2*label)*(b-m))
    return graph, weights


def bounded_walk(rule, initial, strip=False):
    graph, alternatives = diagram(rule, strip)
    if type(initial) is not int or not 0 <= initial < len(rule)//4:
        raise ValueError("invalid start")
    starts = [initial if strip else 2*initial]
    proxy = [2*t for t in graph]  # reuse two-goal reachability without command bits
    component = sink(proxy, starts[0])
    loops = [[2*s+g for s in monochromatic(proxy, component, g)] for g in (0, 1)]
    a, b = (drift(alternatives[0], w) for w in loops)
    r = int(a*b > 0)
    weights = alternatives[r]
    if not a or not b:
        up, down = loops[int(bool(a))], []
    else:
        up, down = reduce_pair(graph, weights, *(loops if a > 0 else loops[::-1]))

    support = set(up+down)
    period = interleave(weights, up, down)
    h = len(vertices(period))
    if set(period) != support or drift(weights, period):
        raise ValueError("support or drift mismatch")
    start, prefix = path(graph, starts, vertices(period))
    entry = graph[prefix[-1]] if prefix else start
    cycle = rotate(period, entry)
    tie = None
    if not strip and len(graph) >= 8 and len(prefix) == len(graph)//2-1:
        # The shortest path to this self-loop visits every node. A jump to
        # any later successor on the first move would shorten that path.
        other = prefix[0] ^ 1
        if graph[other] == start:
            prefix, cycle = [], [other]
            up, down, support = cycle, [], set(cycle)
            tie = "early-loop"
        elif graph[other] == graph[prefix[0]]:
            # Different first two goals let us equalize the two required
            # labels. This choice of r preserves the final zero self-loop.
            prefix[0] = 2*start + 1 - prefix[1] % 2
            r = (rule[prefix[0]] ^ rule[prefix[1]]) & 1
            weights = alternatives[r]
            tie = "reuse"
        else:
            raise ValueError("shortest path skipped a vertex")
    levels = [0]
    for e in cycle:
        levels.append(levels[-1]+weights[e])
    span = max(levels)-min(levels)
    holds = sum(weights[e] == 0 for e in support)
    if down:
        divisor = gcd(drift(weights, up), drift(weights, down))
        if span+holds > h+1-divisor or (not strip and divisor % 2):
            raise ValueError("opposite-cycle span")
    elif 2*span+holds > h:
        raise ValueError("single-cycle span")
    info = dict(up=up, down=down, support=h, span=span, holds=holds, tie=tie)
    return r, prefix, cycle, info


def inventory(requests, groups):
    """Least initial counts in each class and bit, for a given word."""
    displacement = [0]*groups
    need = [[0, 0] for _ in range(groups)]
    for z, m, b in requests:
        need[z][m] = max(need[z][m], 1+(1-2*m)*displacement[z])
        displacement[z] += b-m
    return need


def demands(rule, r, word, strip):
    requests = []
    for edge in word:
        m, g = (0 if strip else edge//2 % 2), edge % 2
        v = rule[4*(edge//2)+g] if strip else rule[edge]
        z = 1 ^ (v % 2) ^ (r*g)
        b = v//2 % 2
        requests.append((0, z, z ^ b) if strip else (z, m, b))
    return requests


def interior(rule, r, prefix, cycle, shape):
    """Make the starting mismatch count strictly interior for a blank start."""
    n = max(2, len(rule)//4)

    def fits():
        zeros, ones = inventory(demands(rule, r, prefix+cycle, True), 1)[0]
        return max(1, zeros)+max(1, ones) <= n

    if fits():
        return r, prefix, cycle
    entry = cycle[0]//2
    for i in range(1, len(cycle)):
        if cycle[i]//2 == entry:
            candidate = cycle[i:]+cycle[:i]
            zeros, ones = inventory(demands(rule, r, prefix+candidate, True), 1)[0]
            if max(1, zeros)+max(1, ones) <= n:
                shape["tie"] = "rotate"
                return r, prefix, candidate
    if len(cycle) != 1 or len(prefix) != n-1:
        raise ValueError("no interior rotation")
    first = prefix[0]
    other = first ^ 1
    v, alt = [rule[4*(e//2)+e % 2] for e in (first, other)]
    if alt//4 == first//2:
        if not (alt & 2):
            shape.update(up=[other], tie="early-loop")
            return r, [], [other]
        # The two signs now point in opposite directions at the first q.
        r = 1 ^ ((v ^ alt) & 1)
        if not fits():
            prefix = [other]+prefix
        shape["tie"] = "self-flip"
    elif alt//4 == v//4:
        second = (prefix+cycle)[1]
        prefix[0] = 2*(first//2)+1-second % 2
        a, b = [rule[4*(e//2)+e % 2] for e in (prefix[0], second)]
        r = ((a ^ b) & 1) ^ (a//2 % 2)
        shape["tie"] = "reuse"
    else:
        raise ValueError("nonminimal approach to singleton")
    if not fits():
        raise ValueError("singleton extremum")
    return r, prefix, cycle


def realize(rule, r, prefix, cycle, strip, blank):
    requests = demands(rule, r, prefix+cycle, strip)

    need = inventory(requests, 1 if strip else 2)
    if strip:
        # Here the sorted bits are mismatch indicators m XOR z. Select labels
        # to match that vector, adjusting one if a class would be missing.
        zeros, ones = need[0]
        if blank:
            zeros, ones = max(1, zeros), max(1, ones)
        else:
            zeros += max(0, 2-zeros-ones)
        z = [1]*ones+[0]*zeros
        if not ones or not zeros:
            z[0] ^= 1
        local = [v ^ (i < ones) for i, v in enumerate(z)]
        counts, offset = [ones], [0]
    else:
        for pair in need:
            if pair == [0, 0]:
                pair[0] = 1
        z = [j for j, pair in enumerate(need) for _ in range(sum(pair))]
        local = [bit for zeros, ones in need for bit in [1]*ones+[0]*zeros]
        counts, offset = [p[1] for p in need], [0, sum(need[0])]

    questions = []
    for edge, (j, m, b) in zip(prefix+cycle, requests, strict=True):
        i = offset[j]+counts[j]-m
        questions.append([i, edge % 2])
        counts[j] += b-m
    return z, local, questions[:len(prefix)], questions[len(prefix):]


def witness(rule, initial, strip=False, blank=False):
    if blank and not strip:
        raise ValueError("the all-zero variant requires the orientation restriction")
    n = len(rule)//4
    r, prefix, cycle, shape = bounded_walk(rule, initial, strip)
    if blank:
        r, prefix, cycle = interior(rule, r, prefix, cycle, shape)
    z, local, first, loop = realize(rule, r, prefix, cycle, strip, blank)
    if not strip and n == 1:
        # With one shared state, two bits cannot represent all four target
        # command pairs. Force one fixed unrepresentable body from bit zero.
        r, z, local, first, loop, shape = single_state(rule)
    bound = max(2, n if strip else 2*n-1)
    damage = int(not blank) if strip else n-1
    if len(z) > bound or sum(local) > damage or set(z) != {0, 1}:
        raise ValueError("too many bodies or initial ones")
    entry = replay(rule, r, z, initial, local, first)
    if not loop or replay(rule, r, z, *entry, loop) != entry:
        raise ValueError("physical cycle did not close")
    return dict(initial=initial, r=r, z=z, local=local, prefix=first, cycle=loop, shape=shape)


def single_state(rule):
    seen_pairs = {(rule[m*2] % 2, rule[m*2+1] % 2) for m in (0, 1)}
    z, y = next(pair for pair in product((0, 1), repeat=2) if pair not in seen_pairs)
    questions, at, m = [], {}, 0
    while m not in at:
        at[m] = len(questions)
        g = int(rule[2*m] % 2 == z)
        questions.append([0, g])
        m = rule[2*m+g]//2
    split = at[m]
    return z ^ y, [z, 1-z], [0, 0], questions[:split], questions[split:], None


def trusted_strip(k):
    """k orientations predicting copy with a counter, then permanent inversion."""
    if type(k) is not int or k < 2:
        raise ValueError("need at least two representatives")

    def update(q, m, g):
        switch = g and q == k-1
        return m ^ (g*int(q == k)), m ^ (1-int(switch)), min(k, q+g)

    return machine(k+1, update)


def trusted_cost(n, k):
    rule = trusted_strip(k)
    costs = []
    for a, c, r in product(range(1, k), range(n-k+1), range(2)):
        values = ranks(rule, (a, k-a, c, n-k-c), r)
        cost = values[0, 0, 0, 0, 0]
        if cost is None or cost > n+2*k-2:
            raise ValueError("trusted orientation limit")
        costs.append([a, c, r, cost])
    z = [0]+[1]*(n-1)
    word = [[0, 1], [0, 0]]*(k-1)+[[0, 1]]+[[i, 0] for i in range(1, n)]
    if replay(rule, 1, z, 0, [0]*n, word) != [k, z] or len(word) != max(x[-1] for x in costs):
        raise ValueError("sharpness of trusted rule")
    return dict(n=n, k=k, rule=rule, costs=costs, word=word)


def damage_scan():
    from subprocess import run
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        exe = Path(directory)/"damage"
        run(["g++", "-O3", "-std=c++17", ROOT/"scripts/scan_trusted_damage.cpp",
             "-o", exe], check=True)
        rows = run([exe], capture_output=True, text=True, check=True).stdout
    result = [list(map(int, line.split())) for line in rows.splitlines()]
    if len(result) != 13 or any(count != (80 if kind == b == 0 else 0)
                                for n, kind, b, count, code in result):
        raise ValueError("unexpected population count")
    return result


def panels(memory, prior):
    from .anonymous_exact import expand
    from .anonymous_faults import one_sided

    for code, rule in enumerate(product(range(4), repeat=4)):
        yield ["single", code], rule, False, [0]
    for i, row in enumerate(prior):
        yield ["three", i], row["rule"], False, range(3)
    for name, rule in cases(memory):
        yield ["prior", *name], rule, False, [0, len(rule)//4-1]
    for n in memory["sizes"]:
        yield ["budget", n], one_sided(n-2), False, [0]
        for mode in ("reuse", "early-loop"):
            rule = [2*min(s+1, 2*n-1)+s % 2 for s in range(2*n) for _ in range(2)]
            if mode == "early-loop":
                rule[1] = 0
            yield [mode, n], rule, False, [0]
        yield ["strikes", n], strikes(n), True, [0, n, 2*n-1]
        yield ["counter", n], trusted_strip(n), True, [0, n]
        for seed in memory["seeds"]:
            raw = random_table(n, seed)
            slots = [v for i, v in enumerate(raw) if i % 4 < 2]
            yield ["orientation", n, seed], expand(dict(slots=slots)), True, [0, n-1]
    for slots in ([7, 3, 3, 1], [6, 5, 6, 4], [2, 6, 4, 7], [6, 1, 4, 7]):
        yield ["interior", *slots], expand(dict(slots=slots)), True, [0]


def study(plan, **_):
    files = ["anonymous-memory", "anonymous-walk-checks", "anonymous-damage-law",
             "anonymous-blank-strip"]
    inputs = {name: (ROOT/f"experiments/{name}.json").read_bytes() for name in files}
    memory = read_json(inputs["anonymous-memory"])
    prior = read_validation(ROOT/"results/anonymous-exact.json.gz")["result"]["scan"]["survivors"]
    records, summary = [], Counter()
    for name, rule, strip, starts in panels(memory, prior):
        items = [witness(rule, i, strip=strip, blank=strip) for i in starts]
        for case in items:
            shape = case["shape"]
            summary["orientation" if strip else "general"] += 1
            if shape:
                summary["pair" if shape["down"] else "zero"] += 1
                if shape["tie"]:
                    summary[shape["tie"]] += 1
        records.append(dict(name=name, rule=rule, strip=strip, witnesses=items))
    return dict(inputs={key: sha256(raw).hexdigest() for key, raw in inputs.items()},
                damage_scan=damage_scan(), witnesses=records, counts=dict(summary),
                trusted=[trusted_cost(n, k) for k in range(2, 10) for n in range(k, k+3)])
