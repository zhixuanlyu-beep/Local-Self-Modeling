"""Check published relations using explicit pairs of required commands."""

from hashlib import sha256
from itertools import product

from .evidence import check_replay
from .goal_relation import PLAN
from .validation import read_json

# Index by the pair of goal-zero and goal-one commands, then the last goal.
CODE = {(0, 0): (5, 6), (0, 1): (7, 8), (1, 1): (9, 10), (1, 0): (11, 12)}
MEMORY = [(None, None)] + [((a, None) if g == 0 else (None, a), g)
                          for g, a in product(range(2), repeat=2)]
MEMORY += [(pair, g) for pair in CODE for g in (0, 1)]


def required(body, lane):
    binary = f"{body:04b}"[::-1]
    return int(binary[lane]), int(binary[lane + 2])


def next_step(target, record, goal):
    pair, _ = MEMORY[record]
    complete = pair is not None and None not in pair
    action = pair[goal] if complete else 0
    ok = action == target[goal]
    if complete and ok:
        after = CODE[pair][goal]
    elif pair is None or complete:
        after = (1, 3)[goal] + target[goal]
    else:
        fresh = list(pair)
        fresh[goal] = target[goal]
        after = CODE[tuple(fresh)][goal]
    return action, ok, after


def visit_time(target, record):
    # Enumerate both possible initial goals, using explicit command pairs.
    last = MEMORY[record][1]
    times = []
    for g in ((0, 1) if last is None else (1 - last,)):
        current = record
        seen = set()
        while MEMORY[current][0] != target:
            if (current, g) in seen:
                raise ValueError("nonrecovering history")
            seen.add((current, g))
            current = next_step(target, current, g)[2]
            g = 1 - g
        times.append(len(seen))
    return max(times)


def verify(report):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    expected = {"plan": plan, "sha256": sha256(raw).hexdigest(), "ranks": [],
                "frozen": [], "traces": [], "transitions": [], "locked_complement": [],
                "mixed_history": [[0, 0, 0, True, 1], [15, 1, 0, False, 8],
                                  [15, 0, 0, False, 2], [15, 1, 0, False, 10]]}
    for body in range(16):
        lanes = [required(body, i) for i in (0, 1)]
        ranks = []
        for lane, target in enumerate(lanes):
            ranks.append([visit_time(target, r) for r in range(13)])
            for r, (_, last) in enumerate(MEMORY):
                for g in (0, 1):
                    if g != last:
                        expected["transitions"].append([body, lane, r, g, *next_step(target, r, g)])
        expected["ranks"].append([max(a, b) for a, b in product(*ranks)])
        predicted = [int(a != b) for a, b in lanes]
        expected["frozen"].append({"records": [CODE[p][1] for p in lanes],
                                   "scores": [4, 3, 3, 2], "relations": predicted,
                                   "same_response_to_goal_change": sum(predicted) != 1})
        expected["locked_complement"].append([body % 4, 3 - body % 4])
    for first in (0, 1):
        current, trace = [0, 0], []
        for t, b in enumerate(b for b in plan["trajectory"] for _ in range(plan["pairs_per_body"])):
            for position in (0, 1):
                lane = (first + t + position) % 2
                old = current[lane]
                last = MEMORY[old][1]
                g = first if last is None else 1 - last
                a, ok, current[lane] = next_step(required(b, lane), old, g)
                trace.append([b, lane, old, g, a, ok, current[lane]])
        expected["traces"].append(trace)
    check_replay(report, expected, "goal relation")
    return sum(map(len, expected["ranks"]))
