"""Continuous local repair from Boolean action receipts alone."""

from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random

from .local_emergence import ranks
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/outcome-memory.json"
TASKS = ((0, 0), (1, 0), (0, 1), (1, 1))
SLOTS = range(4)


class Memory:
    def __init__(self, arm):
        self.arm = arm
        self.words = [0] * 4
        self.locked = set()
        self.address = 0

    def freeze(self):
        return self.words[self.address]

    def update(self, receipts, rng):
        """No fixture, target rule or prediction score enters the update."""
        i = self.address
        if self.arm == "static":
            return
        if all(receipts):
            if self.arm == "unique":
                for j in self.locked:
                    if self.words[j] == self.words[i]:
                        self.address = j
                        return
            self.locked.add(i)
        elif i in self.locked:
            self.address ^= rng.choice((1, 2))
        else:
            self.words[i] ^= 1 << receipts.index(False)


def commands(word):
    return [(word >> k) & 1 for k in SLOTS]


def attempt(body, word):
    actions = commands(word)
    return [(((body >> q) & 1) ^ a) == g for (q, g), a in zip(TASKS, actions)]


def trial(plan, arm, seed):
    memory, rng = Memory(arm), Random(seed)
    stages = []
    for body in plan["bodies"]:
        blocks = []
        for _ in range(plan["blocks_per_body"]):
            address, word = memory.address, memory.freeze()
            receipts = attempt(body, word)
            memory.update(receipts, rng)
            blocks.append([address, word, sum(int(ok) << k for k, ok in enumerate(receipts)),
                           memory.address])
        stages.append({"body": body, "blocks": blocks, "words": memory.words.copy(),
                       "locked": sorted(memory.locked),
                       "first_perfect": next((i for i, b in enumerate(blocks, 1) if b[2] == 15), None)})
    return {"arm": arm, "seed": seed, "stages": stages}


def census(unique):
    # A writable address never moves before success. Its contents affect
    # the time to hit, but not whether it hits. Count all 16 choices per slot.
    rows, counts = [], [0] * 4
    for mapping in product(range(-1, 4), repeat=4):
        used = [x for x in mapping if x >= 0]
        if unique and len(set(used)) != len(used):
            continue
        weight = 16 ** mapping.count(-1)
        for body in SLOTS:
            exits = [i for i in SLOTS if mapping[i] in (-1, body)]
            edges = [[] if i in exits else [i ^ 1, i ^ 2] for i in SLOTS]
            shortest = ranks(edges, exits)
            worst = ranks(edges, exits, universal=True)
            trap = ranks(edges, (i for i in SLOTS if shortest[i] < 0))
            # Include the successful block. Maximize over unknown writable words.
            times = [-1] * 4
            for i in sorted(SLOTS, key=worst.__getitem__):
                if worst[i] < 0:
                    continue
                if edges[i]:
                    times[i] = 1 + max(times[j] for j in edges[i])
                else:
                    times[i] = 5 if mapping[i] == -1 else 1
            rows.append([list(mapping), body, shortest, times, trap])
            counts[0] += 4 * weight
            counts[1] += weight * sum(v >= 0 for v in shortest)
            counts[2] += weight * sum(v >= 0 for v in times)
            counts[3] += weight * trap.count(-1)
    return {"counts": counts, "rows": rows}


def frozen(mapping):
    # Construct each codebook from blank using actual updates on a possible
    # sequence of body changes. This witness is outside the learning rule.
    memory = Memory("unique")
    rng = Random(4)  # witness with address masks 1, 2, 1
    path = [0]
    for _ in range(3):
        path.append(path[-1] ^ (1 if len(path) % 2 else 2))
    trace = []
    for i in path:
        for _ in range(32):
            word = memory.freeze()
            receipts = attempt(mapping[i], word)
            trace.append([mapping[i], memory.address, word])
            memory.update(receipts, rng)
            if all(receipts):
                break
        if memory.address != i or i not in memory.locked:
            raise ValueError("construction missed its designated address")
    predictions, success = [], [0] * 4
    for i, body in enumerate(mapping):
        a, b = commands(memory.words[i])[:2]
        predictions.append([a, b, a ^ b])
        for flip in SLOTS:
            success[flip] += sum(attempt(body, memory.words[i ^ flip]))
    # Find the smallest part of the address that determines each prediction.
    masks = []
    for task in range(3):
        for mask in (1, 2, 3):
            pairs = {(i & mask, prediction[task]) for i, prediction in enumerate(predictions)}
            if len(pairs) == len({i & mask for i in SLOTS}):
                masks.append(mask)
                break
    return {"mapping": list(mapping), "trace": trace, "words": memory.words, "masks": masks,
            "predictions": predictions, "successes": success}


def controls():
    word = 12
    # Bodies 0 and 2 differ only on the unqueried second actuator.
    alias = [attempt(body, word)[::2] for body in (0, 2)]
    # Splice observations of X=0 from 00 with Y=1 from 11.
    mixed = [attempt(body, 6)[i] for i, body in enumerate((0, 3, 0, 3))]
    return {"alias": alias, "mixed": mixed, "cycle": [1, 3, 1],
            "cycle_mapping": [0, 1, 2, 3], "cycle_body": 0}


def evidence():
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    return {"plan": plan, "sha256": sha256(raw).hexdigest(),
            "runs": [trial(plan, arm, seed) for arm in plan["arms"] for seed in range(plan["seeds"])],
            "graphs": {name: census(name == "unique") for name in ("unique", "duplicates")},
            "frozen": [frozen(m) for m in permutations(SLOTS)], "controls": controls()}
