"""Replay using action vectors, sets of evidence and forward fixed points."""

from hashlib import sha256
from itertools import permutations, product
from random import Random

from .active_outcomes import PLAN
from .evidence import check_replay
from .outcome_memory_reference import VECTORS
from .validation import read_json

QUESTIONS = range(4)


def bits(number, width):
    return tuple(map(int, f"{number:0{width}b}"[::-1]))


def number(values):
    return sum(v * 2**i for i, v in enumerate(values))


def available(state, policy, menu):
    word, known, _ = state
    if policy == "active":
        return [i for i in QUESTIONS if i % len(word) not in known]
    return [i for i, allowed in enumerate(bits(menu, 4)) if allowed]


def step(state, body, q):
    word, known, public = state
    routes = word if len(word) == 4 else word + tuple(1 - v for v in word)
    j = q % len(word)
    ok = routes[q] == VECTORS[body][q]
    if not ok:
        word = word[:j] + (VECTORS[body][j],) + word[j + 1:]
        known, public = frozenset(), False
    else:
        known = known.union([j])
        if len(known) == len(word):
            known, public = frozenset(), True
    return routes[q], ok, (word, known, public)


def certificate(edges, targets, all_paths=False):
    # Scan the entire graph in synchronous layers, without parent lists.
    rank = [-1] * len(edges)
    for i in targets:
        rank[i] = 0
    while True:
        new = []
        for i, row in enumerate(edges):
            if rank[i] >= 0 or not row:
                continue
            finite = [rank[j] for j in row if rank[j] >= 0]
            if finite and (not all_paths or len(finite) == len(row)):
                new.append((i, 1 + (max if all_paths else min)(finite)))
        if not new:
            return rank
        for i, value in new:
            rank[i] = value


def graph(width, body, policy, menu):
    states = [(bits(w, width), frozenset(i for i, v in enumerate(bits(m, width)) if v), p)
              for w, m, p in product(range(2**width), range(2**width - 1), (False, True))]
    ids = {s: i for i, s in enumerate(states)}
    goals = {i for i, (w, _, p) in enumerate(states) if p and w == VECTORS[body][:width]}
    edges = [set() if i in goals else {ids[step(s, body, q)[2]] for q in available(s, policy, menu)}
             for i, s in enumerate(states)]
    short = certificate(edges, goals)
    return {"width": width, "body": body, "policy": policy, "menu": menu,
            "shortest": short, "worst": certificate(edges, goals, True),
            "to_trap": certificate(edges, [i for i, d in enumerate(short) if d < 0])}


def replay(plan, width, policy, seed):
    rng = Random(seed)
    state = (0,) * width, frozenset(), False
    segments = []
    for body, length in plan["segments"]:
        successes, steps = [], []
        for t in range(length):
            menu = plan["passive_menu"] if policy == "passive" else 15
            tasks = available(state, policy, menu)
            q = tasks[rng.randrange(len(tasks))]
            command, ok, state = step(state, body, q)
            word, known, public = state
            steps.append([q, command, ok, number(word), sum(2**j for j in known), public])
            if public and word == VECTORS[body][:width]:
                successes.append(t + 1)
        segments.append({"body": body, "first": min(successes, default=None), "steps": steps})
    return {"width": width, "policy": policy, "seed": seed, "segments": segments}


def verify(report):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    policies = ("active", "random", "passive")
    expected = {"plan": plan, "sha256": sha256(raw).hexdigest(),
                "graphs": [graph(w, b, p, m) for w, b, p in product((4, 2), QUESTIONS, policies)
                           for m in (range(1, 16) if p == "passive" else (15,))],
                "runs": [replay(plan, w, p, s)
                         for w, p, s in product((4, 2), policies, range(plan["seeds"]))],
                "covers": [[15], [3, 6, 9, 12]],
                "frozen": [[w, b, number(v[:w]), list(v[:2]), int(b in (1, 2)),
                            [4] + [4 - 4 // w] * w]
                           for w in (4, 2) for b, v in enumerate(VECTORS)],
                "cyclic": [[w, list(order), 8 if w == 4 else 4 + int(order[0] % 2 == order[1] % 2)]
                           for w in (4, 2) for order in permutations(QUESTIONS)],
                "controls": {"alias": [[True, False, False, True]] * 2,
                             "mixed": [[2, 0, True, 12, 1, False], [2, 2, True, 12, 5, False],
                                       [1, 1, True, 12, 7, False], [1, 3, True, 12, 0, True]],
                             "stopped": [12, 0, True], "monitored": [13, 0, False]}}
    check_replay(report, expected, "active outcomes")
    return len(expected["graphs"])
