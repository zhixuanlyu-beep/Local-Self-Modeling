"""Learn per-lane goal relations from individual binary action receipts."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from .local_emergence import ranks
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/goal-relation.json"
BITS = (0, 1)
# 0 empty; 1..4 single observation; 5..12 published (anchor, relation, latest goal).
RECORDS = range(13)
PAIRS = tuple(product(RECORDS, repeat=2))


def goals(record):
    if not record:
        return BITS
    previous = (record - 1) // 2 if record < 5 else (record - 5) % 2
    return (1 - previous,)


def command(record, goal, invert=False):
    if record < 5:
        return 0
    anchor, rest = divmod(record - 5, 4)
    relation = (rest // 2) ^ int(invert)
    return anchor ^ (goal & relation)


def update(record, goal, action, success):
    observed = action if success else 1 - action
    if not record or (record >= 5 and not success):
        return 1 + 2 * goal + observed
    if record >= 5:
        return record - (record - 5) % 2 + goal
    old_goal, old = divmod(record - 1, 2)
    if old_goal == goal:
        return 1 + 2 * goal + observed
    anchor = observed if not goal else old
    return 5 + 4 * anchor + 2 * (observed ^ old) + goal


def probe(body, lane, record, goal):
    action = command(record, goal)
    required = (body >> (lane + 2 * goal)) & 1
    ok = action == required
    return action, ok, update(record, goal, action, ok)


def valid(body, lane, record):
    return record >= 5 and all(probe(body, lane, record, g)[1] for g in BITS)


def certificate(body):
    # Independent lane updates commute within a pair.
    local = [{r: [probe(body, lane, r, g)[2] for g in goals(r)] for r in RECORDS}
             for lane in BITS]
    edges, roots = [], []
    for i, (a, b) in enumerate(PAIRS):
        if valid(body, 0, a) and valid(body, 1, b):
            roots.append(i)
            edges.append([])
        else:
            edges.append([13 * x + y for x, y in product(local[0][a], local[1][b])])
    return ranks(edges, roots, universal=True)


def trajectory(plan, first):
    records = [0, 0]
    trace = []
    for body in plan["trajectory"]:
        for _ in range(plan["pairs_per_body"]):
            for lane in (first, 1 - first):
                old = records[lane]
                goal = goals(old)[-1 if first else 0]
                action, ok, records[lane] = probe(body, lane, old, goal)
                trace.append([body, lane, old, goal, action, ok, records[lane]])
            first = 1 - first
    return trace


def frozen(body):
    records = []
    for lane in BITS:
        record = 0
        for goal in BITS:
            record = probe(body, lane, record, goal)[2]
        records.append(record)
    scores = []
    for mask in range(4):
        hits = 0
        for lane, goal in product(BITS, repeat=2):
            action = command(records[lane], goal, bool(mask & (1 << lane)))
            hits += action == (body >> (lane + 2 * goal) & 1)
        scores.append(hits)
    relations = [(r - 5) // 2 % 2 for r in records]
    return {"records": records, "scores": scores, "relations": relations,
            "same_response_to_goal_change": relations[0] == relations[1]}


def mixed_history():
    record = 0
    trace = []
    for b, g in ((0, 0), (15, 1), (15, 0), (15, 1)):
        action, ok, record = probe(b, 0, record, g)
        trace.append([b, g, action, ok, record])
    return trace


def evidence():
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    return {"plan": plan, "sha256": sha256(raw).hexdigest(),
            "ranks": [certificate(body) for body in range(16)],
            "frozen": [frozen(body) for body in range(16)],
            "traces": [trajectory(plan, first) for first in BITS],
            "transitions": [[b, lane, r, g, *probe(b, lane, r, g)]
                            for b, lane, r in product(range(16), BITS, RECORDS) for g in goals(r)],
            "mixed_history": mixed_history(),
            "locked_complement": [[(body & 3) ^ (3 * goal) for goal in BITS] for body in range(16)]}
