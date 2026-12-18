"""Check IC refinement records and exact per-state coverage ranks, without project imports.

This checks the archive against an independent finite specification. It does not
run the pinned reducer. See docs/STATIONARY_CLOSURE.md for the native rerun.
"""
from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
import gzip
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/stationary-closure.json.gz"
PROTOCOL = ROOT / "experiments/stationary-closure.json"
QUESTIONS = ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1))
STEPS = [89, 89, 70, 800, 12]
DIAMOND = "d284aeab66afeb45140f8b93a1e1f5b9689a18b42f3070f3bf12478f25b2f31a"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def unpack(n):
    return [int(c) for c in f"{n:08b}"[::-1]]


def expected(s, b, g, e):
    x, y = divmod(b, 2)
    old = unpack(s)
    m = old[b]
    a = old[4+2*m+g]
    target = g ^ e
    # Set the correct cell directly. When g=0, E is repaired iff m is wrong.
    write_e = int(a != target and g == 0 and m != e)
    write_d = int(a != target and not write_e)
    new = old[:]
    if write_e:
        new[b] = e
    if write_d:
        new[4+2*m+g] = target
    return old + [x, y, m, g, a] + new + [int(a != target), write_e, write_d]


def matches(bits, want):
    return len(bits) == 24 and all(type(x) is int and x == y for x, y in zip(bits, want))


def audit_rows(rows, *, mutate=True):
    domain = list(product(range(256), range(4), range(2), range(2)))
    require(len(rows) == len(domain), "incomplete domain")
    transitions, rejected = {}, 0
    for args, row in zip(domain, rows):
        key, observed, counts = row
        require(list(args) == key, f"row key {args}")
        require(counts == STEPS, f"unexpected reduction counts {args}")
        target = expected(*args)
        require(matches(observed, target), f"incorrect boundary {args}")
        if mutate:
            for k in range(24):
                damaged = observed[:]
                damaged[k] = 1 - observed[k]
                require(not matches(damaged, target), f"undetected edit {args} bit {k}")
                rejected += 1
        transitions[args] = int("".join(map(str, observed[13:21][::-1])), 2)
    return transitions, rejected


def bad_predecessors(incoming, bad):
    """Walk backward from the final, newly seen label of a complete block."""
    seeds = {(s, 63 ^ bit) for t in bad for s, bit in incoming[t]}
    stack = deque(seeds)
    while stack:
        t, mask = stack.pop()
        for s, bit in incoming[t]:
            if mask & bit:
                for previous in (mask, mask ^ bit):
                    if (s, previous) not in seeds:
                        seeds.add((s, previous))
                        stack.append((s, previous))
    return {s for s, mask in seeds if mask == 0}


def check_rank(panel, effect, transitions):
    require(panel["effect"] == list(effect), "wrong reference effect")
    edges, incoming = [], [[] for _ in range(256)]
    good = set()
    for s in range(256):
        bits = unpack(s)
        if all(bits[4+2*bits[b]+g] == (effect[b] ^ g)
               for b, g in product(range(4), range(2))):
            good.add(s)
        edges.append([transitions[s, b, g, effect[b]] for b, g in QUESTIONS])
        for label, t in enumerate(edges[s]):
            incoming[t].append((s, 1 << label))
    require(sorted(good) == panel["terminal"], "terminal tables")
    bad = set(range(256)) - good
    ranks = [0]*256
    for k in range(1, 6):
        earlier = bad_predecessors(incoming, bad)
        require(earlier < bad, "no uniform progress")
        for s in bad - earlier:
            ranks[s] = k
        bad = earlier
    require(not bad and ranks[0] == 2 and ranks == panel["ranks"], "coverage ranks")
    for arm, rank in (("blank", 2), ("arbitrary", 5)):
        path = panel[arm]
        s = path["start"]
        require(0 <= s < 256 and ranks[s] == rank, "witness start")
        require(arm != "blank" or s == 0, "blank start")
        require(len(path["blocks"]) == rank-1, "witness length")
        for block in path["blocks"]:
            require(set(block) == set(range(6)) and len(set(block[:-1])) == 5, "first completion")
            for i in block:
                s = edges[s][i]
        require(s == path["end"] and s not in good, "witness must still fail")


def audit(report, raw):
    require(report["study"] == "stationary-closure" and report["version"] == 1, "study")
    require(report["sha256"] == sha256(raw).hexdigest() and
            report["protocol"] == json.loads(raw), "protocol changed")
    data = report["result"]
    require(data["drops"] == {"gg": 4, "ge": 1, "ee": 2}, "primitive descent")
    require(data["diamonds"] == {"cases": 863, "sha256": DIAMOND}, "diamond certificate")
    require(data["resources"] == [[STEPS, 4096]], "reduction histogram")
    transitions, rejected = audit_rows(data["rows"])
    effects = [e for e in product(range(2), repeat=4) if e[0] != e[1]]
    require(len(data["recovery"]) == len(effects), "missing effects")
    for effect, panel in zip(effects, data["recovery"]):
        check_rank(panel, effect, transitions)
    return len(transitions), rejected


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=REPORT)
    args = parser.parse_args()
    with gzip.open(args.archive) as stream:
        n, rejected = audit(json.load(stream), PROTOCOL.read_bytes())
    print(f"Verified {n} transition rows, {8*256} ranks, rejected {rejected} one-bit edits")
