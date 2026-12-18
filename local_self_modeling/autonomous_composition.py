"""Exact local edit graphs. Structural edits use training scores only."""
from collections import deque
from itertools import product

WIDTHS = {"A": 0, "B": 4, "C": 8, "D": 13, "E": 8}
TRIALS = tuple(product(range(4), range(2)))
TRAIN = tuple((b, 0) for b in range(4)) + ((0, 1), (1, 1))


def output(arm, genome, body, goal):
    if arm == "A":
        return body.bit_count() % 2 ^ goal
    if arm == "E":
        return (genome >> (2*body+goal)) & 1
    if arm == "D":
        cell = (genome >> (4*(genome >> 12))) & 15
        decoder = genome >> 8
    else:
        cell, decoder = genome & 15, genome >> 4
    frozen = (cell >> body) & 1
    if arm == "B":
        return frozen ^ goal
    return (decoder >> (2*frozen+goal)) & 1


def success(arm, genome, body, goal):
    a = output(arm, genome, body, goal)
    x, y = divmod(body, 2)
    return x ^ y ^ a == goal


def ancestors(seeds, parents):
    visited = set(seeds)
    queue = deque(visited)
    while queue:
        for v in parents[queue.popleft()]:
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return visited


def graph(width, scores, targets, neutral):
    nodes = range(1 << width)
    parents = [[] for _ in nodes]
    degree = [0]*len(nodes)
    for v in nodes:
        if v in targets:
            continue
        for bit in range(width):
            u = v ^ (1 << bit)
            if scores[u] > scores[v] or (neutral and scores[u] == scores[v]):
                parents[u].append(v)
                degree[v] += 1
    possible = ancestors(targets, parents)
    almost = set(nodes) - ancestors(set(nodes)-possible, parents)
    # Least all-successor attractor. A nonterminal dead end is a loss.
    forced = set(targets)
    queue = deque(targets)
    while queue:
        for v in parents[queue.popleft()]:
            degree[v] -= 1
            if not degree[v]:
                forced.add(v)
                queue.append(v)
    if not forced <= almost <= possible:
        raise ValueError("inconsistent reachability")
    return {name: dict(count=len(s), blank=0 in s) for name, s in
            (("some", possible), ("probability_one", almost), ("all", forced))}


def experiment(arm, train):
    width = WIDTHS[arm]
    scores = [sum(success(arm, g, *trial) for trial in train) for g in range(1 << width)]
    perfect = {g for g, s in enumerate(scores) if s == len(train)}
    transfer = {g for g in perfect if all(success(arm, g, *trial) for trial in TRIALS)}
    return dict(total=len(scores), perfect=len(perfect), transfer=len(transfer),
                first_transfer=min(transfer, default=None),
                first_failure=min(perfect-transfer, default=None),
                strict=graph(width, scores, perfect, False),
                neutral=graph(width, scores, perfect, True))


def study(plan, **_):
    return {key: {arm: experiment(arm, train) for arm in WIDTHS}
            for key, train in (("full", TRAIN), ("ablation", TRAIN[:-1]))}
