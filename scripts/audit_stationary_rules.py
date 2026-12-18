"""Standalone SCC audit for stationary-formation. Python 3.11+, no project imports.

All 256 anonymous rules are cheap. Use --all for the full 65536-table replay.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from gzip import open as gzip_open
from itertools import product
import json
from pathlib import Path

QUESTIONS = ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1))
NAMES = ("reachable", "iid", "fair")
ARCHIVE = Path(__file__).resolve().parents[1] / "results/stationary-formation.json.gz"


def prepare(effect):
    """Form every possible successor by editing a literal list, before rule selection."""
    choices, success = [], []
    states = list(product((0, 1), repeat=8))
    ids = {tuple(reversed(row)): i for i, row in enumerate(states)}
    for raw in states:
        x = raw[::-1]
        rows = []
        for b, g in QUESTIONS:
            m = x[b]
            addr = 4 + 2*m + g
            if x[addr] == g ^ effect[b]:
                rows.append((8, (ids[x],)))
                continue
            next_ids = []
            for decoder, encoder in product(range(2), repeat=2):
                y = list(x)
                y[b] ^= encoder
                y[addr] ^= decoder
                next_ids.append(ids[tuple(y)])
            rows.append((g*4 + m*2 + x[addr], next_ids))
        choices.append(rows)
        success.append(all(x[4+2*x[b]+g] == g ^ effect[b]
                           for b, g in product(range(4), range(2))))
    return choices, success


def classify_scc(rows, success, rule):
    """Tarjan order visits successor components first. No simultaneous bit masks."""
    digits = tuple((rule // 4**i) % 4 for i in range(8)) + (0,)
    graph = [[opts[digits[i]] for i, opts in row] for row in rows]
    stack = []
    when, low, assigned = [-1]*256, [0]*256, [False]*256
    can, almost, fair = [False]*256, [True]*256, [True]*256
    clock = 0

    def visit(u):
        nonlocal clock
        when[u] = low[u] = clock
        clock += 1
        stack.append(u)
        for v in graph[u]:
            if when[v] < 0:
                visit(v)
                if low[v] < low[u]:
                    low[u] = low[v]
            elif not assigned[v] and when[v] < low[u]:
                low[u] = when[v]
        if low[u] != when[u]:
            return

        members = []
        while True:
            q = stack.pop()
            members.append(q)
            if q == u:
                break
        # At this point all edges to unassigned states stay inside this SCC.
        labels = 0
        reaches = success[u]
        stochastic, guaranteed, exit_seen = True, True, False
        for q in members:
            for i, v in enumerate(graph[q]):
                if not assigned[v]:
                    labels |= 1 << i
                else:
                    exit_seen = True
                    reaches |= can[v]
                    stochastic &= almost[v]
                    guaranteed &= fair[v]
        stochastic &= exit_seen or success[u]
        guaranteed &= labels != 63 or success[u]
        for q in members:
            assigned[q] = True
            can[q], almost[q], fair[q] = reaches, stochastic, guaranteed

    for s in range(256):
        if when[s] == -1:
            visit(s)
    return tuple((v[0], all(v)) for v in (can, almost, fair))


def audit(arg):
    effect, saved, full = arg
    rows, success = prepare(effect)
    masks = [[bytes.fromhex(s) for s in saved[name]] for name in NAMES]
    rules = range(65536) if full else range(0, 65536, 257)
    for rule in rules:
        got = classify_scc(rows, success, rule)
        for i, pair in enumerate(got):
            for j, bit in enumerate(pair):
                if (masks[i][j][rule//8] >> (rule % 8)) & 1 != bit:
                    raise ValueError(f"effect {effect}, rule {rule}, {NAMES[i]}, all starts {j}")
    return len(rules)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="audit all goal-aware tables as well")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    with gzip_open(args.archive) as stream:
        saved = json.load(stream)["result"]["rules"]["panels"]
    effects = [e for e in product(range(2), repeat=4) if e[0] != e[1]]
    if [list(e) for e in effects] != [r["effect"] for r in saved]:
        raise ValueError("wrong panel order or incomplete")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        total = sum(pool.map(audit, [(e, r["mask"], args.all) for e, r in zip(effects, saved)]))
    print("Verified", total, "effect/rule pairs,", 6*total, "SCC classifications")


if __name__ == "__main__":
    main()
