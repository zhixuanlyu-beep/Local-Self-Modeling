"""Two exchangeable local cells. Only task outcomes select edits."""

from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

from .evidence import check_replay
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/free-cells.json"
WORLDS = tuple(product(range(2), repeat=3))


def commit(genome, x, y, goal):
    sources = (0, x, y, goal)
    state = 0
    for i in (0, 6):
        left, right = genome[i:i + 2]
        state = 2 * state + genome[i + 2 + 2 * sources[left] + sources[right]]
    return state


def train(genome, early, tasks):
    votes = [[0, 0] for _ in range(16)]
    for x, y, g in WORLDS:
        state = commit(genome, x, y, g if early else 0)
        for q in range(tasks):
            address = 4 * state + 2 * q + (0 if early else g)
            for action in (0, 1):
                votes[address][action] += ((x, y)[q] ^ action) == g
    return sum(max(v) for v in votes), [int(b > a) for a, b in votes]


def reference(genome, early, tasks):
    # Independent truth-vector evaluation and minimization of command errors.
    def cell(row):
        a, b, *table = row
        return [table[2 * w[a] + w[b]] for x, y, g in WORLDS
                for w in [(0, x, y, int(early and g))]]

    states = [2 * a + b for a, b in zip(cell(genome[:6]), cell(genome[6:]))]
    needed = [[] for _ in range(16)]
    for world, state in zip(WORLDS, states):
        for q in range(tasks):
            address = state * 4 + q * 2 + (world[2] if not early else 0)
            needed[address].append(int(world[q] != world[2]))
    router = [int(sum(v) > len(v) / 2) for v in needed]
    return sum(v.count(r) for v, r in zip(needed, router)), router, states


def audit(early, tasks, router, states):
    # Partition worlds using only the post-commit state, no side information.
    minimal = []
    for q in (0, 1):
        sufficient = []
        for mask in (1, 2, 3):
            pairs = {(s & mask, w[q]) for s, w in zip(states, WORLDS)}
            if len(pairs) == len({s & mask for s in states}):
                sufficient.append(mask)
        minimal.append(sufficient[:-1] if len(sufficient) > 1 else sufficient)

    counts = []
    for flip in (0, 1, 2, 3, None):
        successes = 0
        for k, (x, y, g) in enumerate(WORLDS):
            state = states[k] ^ flip if flip is not None else states[k % 4]
            for q in range(tasks):
                action = router[state * 4 + q * 2 + (0 if early else g)]
                successes += ((x, y)[q] ^ action) == g
        counts.append(successes)
    parity = sum((router[4 * s] ^ router[4 * s + 2]) == (x ^ y)
                 for s, (x, y, g) in zip(states, WORLDS) if g == 0)
    return {"states": states, "router": router, "minimal_masks": minimal,
            "successes": counts, "parity": parity}


def lineage(seed, early, tasks, limit, replay):
    rng = Random(seed)
    genome = [0] * 12
    score = 4 * tasks
    edits = []
    for step in range(1, limit + 1):
        trial = genome.copy()
        index = rng.randrange(12)
        delta = rng.randrange(1, 4) if index % 6 < 2 else 1
        trial[index] ^= delta
        if replay:
            value, router, states = reference(trial, early, tasks)
        else:
            value, router = train(trial, early, tasks)
        if value >= score:
            genome, score = trial, value
            edits.append([step, index, genome[index], score])
        if score == 8 * tasks:
            if not replay:
                states = [commit(genome, x, y, g if early else 0) for x, y, g in WORLDS]
            return {"edits": edits, "genome": genome,
                    "audit": audit(early, tasks, router, states)}
    return {"edits": edits, "genome": genome, "audit": None}


def evidence(replay=False):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    return {"plan": plan, "sha256": sha256(raw).hexdigest(),
            "runs": [{"early": early, "tasks": tasks, "seed": seed,
                      **lineage(seed, early, tasks, plan["limit"], replay)}
                     for early, tasks, seed in product((False, True), (1, 2), range(plan["seeds"]))]}


def check_interventions(run):
    """Replay interventions from raw cells with fresh inputs and pairwise collisions."""
    early, tasks, data = run["early"], run["tasks"], run["audit"]
    if data is None:
        return
    states, router = data["states"], data["router"]
    masks = []
    for q in range(2):
        conflicts = [states[i] ^ states[j] for i, w in enumerate(WORLDS)
                     for j, v in enumerate(WORLDS) if w[q] != v[q]]
        singles = [m for m in (1, 2) if all(m & diff for diff in conflicts)]
        masks.append(singles or ([3] if 0 not in conflicts else []))
    check_replay(data["minimal_masks"], masks, "minimal predictors")
    errors = [0] * 5
    transfer = 0
    for state, (x, y, g) in zip(states, WORLDS):
        cut = reference(run["genome"], early, tasks)[2][2 * y + g]
        for k, code in enumerate((state, state ^ 1, state ^ 2, 3 - state, cut)):
            for q in range(tasks):
                route = router[code * 4 + 2 * q + int(g and not early)]
                errors[k] += route != ((x, y)[q] ^ g)
        if g == 0:
            transfer += (router[4 * state] != router[4 * state + 2]) == (x != y)
    check_replay(data["successes"], [8 * tasks - e for e in errors], "interventions")
    check_replay(data["parity"], transfer, "transfer")


def verify(report):
    check_replay(report, evidence(True), "free cells")
    for run in report["runs"]:
        check_interventions(run)
    return len(report["runs"])
