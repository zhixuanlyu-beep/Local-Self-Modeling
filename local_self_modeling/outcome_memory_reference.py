"""Independent replay by required action vectors and square-graph geometry."""

from hashlib import sha256
from itertools import permutations, product
from random import Random

from .evidence import check_replay
from .outcome_memory import PLAN
from .validation import read_json

# Commands ordered by goal, then actuator. The first two entries predict
# the unmodified effect, the last two must be complementary.
VECTORS = ((0, 0, 1, 1), (1, 0, 0, 1), (0, 1, 1, 0), (1, 1, 0, 0))


def code(vector):
    return sum(value * 2**k for k, value in enumerate(vector))


def replay(plan, arm, seed):
    words = [[0] * 4 for _ in range(4)]
    protected = {}
    active = 0
    random = Random(seed)
    stages = []
    for body in plan["bodies"]:
        blocks = []
        first = None
        for t in range(plan["blocks_per_body"]):
            old = active
            word = words[old]
            errors = [k for k, v in enumerate(VECTORS[body]) if v != word[k]]
            frozen = code(word)
            if not errors:
                if first is None:
                    first = t + 1
                if arm == "unique" and body in protected.values():
                    active = next(i for i, b in protected.items() if b == body)
                elif arm != "static":
                    protected[old] = body
            elif old in protected:
                # Independent transition table for the two possible address moves.
                active = ((1, 2), (0, 3), (3, 0), (2, 1))[old][random.randrange(2)]
            elif arm != "static":
                word[errors[0]] = VECTORS[body][errors[0]]
            blocks.append([old, frozen, 15 - sum(2**k for k in errors), active])
        stages.append({"body": body, "blocks": blocks, "first_perfect": first,
                       "words": list(map(code, words)), "locked": sorted(protected)})
    return {"arm": arm, "seed": seed, "stages": stages}


def square(unique):
    # On a square every wrong locked vertex either has two exits, or
    # admits an endless reversal along a wrong edge. Every exit is <=2 away.
    counts = [0] * 4
    rows = []
    for mapping in product(range(-1, 4), repeat=4):
        filled = [b for b in mapping if b != -1]
        if unique and len(filled) != len(set(filled)):
            continue
        weight = 2 ** (4 * (4 - len(filled)))
        for body in range(4):
            cost = [5 if b < 0 else int(b == body) for b in mapping]
            d, times = [], []
            for i, hit in enumerate(cost):
                adjacent = [cost[j] for j in range(4) if (i ^ j).bit_count() == 1]
                if hit:
                    d.append(0)
                    times.append(hit)
                else:
                    d.append(1 if any(adjacent) else 2 if any(cost) else -1)
                    times.append(1 + max(adjacent) if all(adjacent) else -1)
            rows.append([list(mapping), body, d, times, [-1 if any(cost) else 0] * 4])
            counts[0] += 4 * weight
            counts[1] += 4 * weight * int(any(cost))
            counts[2] += weight * sum(t > 0 for t in times)
            counts[3] += 4 * weight * int(any(cost))
    return {"counts": counts, "rows": rows}


def construction(mapping):
    # Derive the trace directly. Every blank word requires two corrections.
    words = [0] * 4
    trace = []
    last = None
    for i in (0, 1, 3, 2):
        b = mapping[i]
        if last is not None:
            trace.append([b, last, words[last]])
        for k, bit in enumerate(VECTORS[b]):
            if bit:
                trace.append([b, i, words[i]])
                words[i] += 2**k
        trace.append([b, i, words[i]])
        last = i
    predictions = [[b % 2, b // 2, int(b in (1, 2))] for b in mapping]
    successes = [sum(4 - 2 * (a ^ mapping[i ^ mask]).bit_count()
                     for i, a in enumerate(mapping)) for mask in range(4)]
    masks = []
    for column in zip(*predictions):
        a, b, c, d = column
        masks.append(1 if a == c and b == d else 2 if a == b and c == d else 3)
    return {"mapping": list(mapping), "trace": trace, "words": words, "masks": masks,
            "predictions": predictions, "successes": successes}


def verify(report):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    expected = {"plan": plan, "sha256": sha256(raw).hexdigest(),
                "runs": [replay(plan, a, s) for a in plan["arms"] for s in range(plan["seeds"])],
                "graphs": {"unique": square(True), "duplicates": square(False)},
                "frozen": [construction(m) for m in permutations(range(4))],
                "controls": {"alias": [[True, True], [True, True]], "mixed": [True] * 4,
                             "cycle": [1, 3, 1], "cycle_mapping": [0, 1, 2, 3], "cycle_body": 0}}
    check_replay(report, expected, "outcome memory")
    return len(expected["runs"])
