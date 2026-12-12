"""Outcome-only local edits. Graph analysis never feeds the controller."""

from collections import deque
from hashlib import sha256
from pathlib import Path

from .framework import BITS, CAPACITY, CONTEXTS, SLOTS, BodyEpisode, acquire, assemble
from .framework_study import starts
from .validation import read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments/local-emergence.json"


def protocol():
    raw = PLAN.read_bytes()
    return {"plan": read_json(raw), "sha256": sha256(raw).hexdigest()}


def calibrate(candidate, episodes):
    wiring = assemble(candidate, SLOTS)
    votes = [[0, 0] for _ in range(4)]
    for episode in episodes:
        signal = acquire(wiring, episode, BITS)
        goal = episode.reveal(signal)
        for route in BITS:
            votes[2 * signal.bit + goal][route] += episode.act(route).successful
    return sum(map(max, votes)), [int(b > a) for a, b in votes]


def edits(i):
    for shift in (12, 10, 8):
        for delta in (1, 2, 3):
            yield i ^ (delta << shift)
    for shift in range(8):
        yield i ^ (1 << shift)


def enabled(i, score, rule):
    if rule not in ("strict", "neutral", "random"):
        raise ValueError("unknown edit rule")
    current = score(i)
    if current == 16:
        return
    for j in edits(i):
        if rule == "random" or score(j) > current or (rule == "neutral" and score(j) == current):
            yield j


def walk(profile, start, rule, random, limit):
    """Execute locally with a bounded observation window, without a graph or ring."""
    def score(i):
        return calibrate(i, (BodyEpisode(profile, c) for c in CONTEXTS))[0]

    path = [start]
    for _ in range(limit):
        options = list(enabled(path[-1], score, rule))
        if not options:
            break
        path.append(random.choice(options))
    return path


def ranks(edges, roots, universal=False):
    """Reverse BFS. Universal parents enter only after their last child."""
    parents = [[] for _ in edges]
    pending = list(map(len, edges))
    for i, children in enumerate(edges):
        for j in children:
            parents[j].append(i)
    queue = deque(roots)
    distance = [-1] * len(edges)
    for i in queue:
        distance[i] = 0
    while queue:
        j = queue.popleft()
        for i in parents[j]:
            pending[i] -= 1
            if distance[i] < 0 and (not universal or pending[i] == 0):
                distance[i] = distance[j] + 1
                queue.append(i)
    return distance


def analyze(scores, rule):
    edges = [list(enabled(i, scores.__getitem__, rule)) for i in range(len(scores))]
    winners = [i for i, value in enumerate(scores) if value == 16]
    possible = ranks(edges, winners)
    # With fixed positive probabilities, almost sure iff no unreachable state is reachable.
    bad = ranks(edges, (i for i, d in enumerate(possible) if d < 0))
    universal = ranks(edges, winners, True)
    cycle = next(([i, j, i] for i, row in enumerate(edges) for j in sorted(row)
                  if i in edges[j]), None)
    return {"shortest": possible, "worst": universal, "to_trap": bad,
            "cycle": cycle, "edge_count": sum(map(len, edges)),
            "dead": [i for i, row in enumerate(edges) if not row and scores[i] < 16],
            "counts": [len(scores) - possible.count(-1), len(scores) - universal.count(-1),
                       bad.count(-1)]}


def freeze(profile, i, router):
    wiring = assemble(i, SLOTS)
    cases = []
    for context in CONTEXTS:
        episode = BodyEpisode(profile, context)
        bit = acquire(wiring, episode, BITS)
        prediction = router[2 * bit.bit]
        goal = episode.reveal(bit)
        action = router[2 * bit.bit + goal]
        override = router[2 * (1 - bit.bit) + goal]
        cases.append({"context": list(context), "frozen_signal": bit.bit, "prediction": prediction,
                      "action": action, "outcome": episode.act(action).outcome,
                      "overridden_action": override, "overridden_outcome": episode.act(override).outcome})
    return {"candidate": i, "topology": wiring.topology(), "cases": cases}


def census(profile, rules):
    scores, ring, winners = [], [], []
    for i in range(CAPACITY):
        score, router = calibrate(i, (BodyEpisode(profile, c) for c in CONTEXTS))
        scores.append(score)
        ring.append({"router": router if score == 16 else None})
        if score == 16:
            entry = freeze(profile, i, router)
            winners.append({"router": router, "deployment": entry})
    return {"scores": scores, "winners": winners, "ring": starts(ring),
            "rules": {rule: analyze(scores, rule) for rule in rules}}


def evidence():
    report = protocol()
    plan = report["plan"]
    report["profiles"] = {p: census(p, plan["rules"]) for p in plan["profiles"]}
    # Every socket sees the same sequence in these two worlds.
    pair = [CONTEXTS[0], CONTEXTS[8]]
    report["alias"] = []
    for context in pair:
        samples = []
        for socket in range(4):
            body = BodyEpisode("blocked", context)
            samples.append([body.pulse(socket) for _ in BITS])
        report["alias"].append({"context": list(context), "samples": samples,
                                "required": context[0]})
    return report
