"""Unlabelled recurrent cells drive both probe ports, release and deployment."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from random import Random

from .joint_emergence import pack, protocol
from .undifferentiated_cells import ACTUATOR, FULL, GOAL, edit, outcome, samples, update

STUDY = "active-cells"
FIRST, SECOND = samples("standard")


def acquire(cells, outputs, blocked=False):
    socket, command, release, _ = outputs
    state = (0,) * len(cells)
    issued = []
    frozen = state
    ready = 0
    for _ in range(2):
        port, route = state[socket], state[command]
        effect = (FIRST & ~port) | (SECOND & port)
        receipt = FULL ^ route ^ effect
        issued.append((port, route, receipt))
        state = update(cells, state, 0 if blocked else receipt, 0, 0)
        frozen = tuple((old & ready) | (new & ~ready) for old, new in zip(frozen, state))
        ready |= state[release]
        if ready == FULL:
            break
    return ready, frozen, issued


def deploy(cells, output, state):
    for _ in range(2):
        state = update(cells, state, 0, ACTUATOR, 0)
    return outcome(update(cells, state, 0, 0, GOAL)[output])


def measure(cells, outputs, blocked=False):
    ready, state, _ = acquire(cells, outputs, blocked)
    if not ready:
        return 0
    return (ready & deploy(cells, outputs[3], state)).bit_count()


def annotate(cells, outputs):
    ready, state, issued = acquire(cells, outputs)
    trials = []
    for i in range(0, 16, 4):
        trials.append(dict(probes=[[word >> i & 1 for word in event] for event in issued],
                           frozen=[word >> i & 1 for word in state]))
    masks = []
    for mask in range(1 << len(cells)):
        flipped = tuple(word ^ FULL if mask >> i & 1 else word for i, word in enumerate(state))
        masks.append(ready & deploy(cells, outputs[3], flipped))
    return dict(bodies=trials, receipts=masks, blocked=measure(cells, outputs, True))


def variant(cells, outputs, move):
    n = len(cells)
    limit = n * (2 * (n + 3) + 4)
    if move < limit:
        return edit(cells, 0, move)[0], outputs
    port, choice = divmod(move - limit, n - 1)
    new = (*outputs[:port], choice + (choice >= outputs[port]), *outputs[port+1:])
    return cells, new


def search(n, seed):
    rng = Random(seed)
    cells = ((0, 0, 0),) * n
    outputs = (0,) * 4
    score = measure(cells, outputs)
    degree = n * (2 * (n + 3) + 4) + 4 * (n - 1)
    history = bytearray()
    for _ in range(4096):
        if score == 16:
            break
        move = rng.randrange(degree)
        candidate, ports = variant(cells, outputs, move)
        value = measure(candidate, ports)
        history.extend((move, value))
        if value >= score:
            cells, outputs, score = candidate, ports, value
    return dict(seed=seed, cells=list(map(list, cells)), outputs=list(outputs), score=score, history=pack(history),
                analysis=annotate(cells, outputs) if score == 16 else None)


def group(n):
    runs = [search(n, seed) for seed in range(256)]
    return dict(size=n, runs=runs, counts=dict(Counter(str(r["score"]) for r in runs)))


def evidence():
    report = protocol(STUDY)
    cells = ((0, 0, 15), (4, 0, 12), (1, 1, 3), (6, 0, 12),
             (7, 2, 4), (6, 2, 8), (8, 9, 14), (10, 3, 6))
    report["control"] = annotate(cells, (0, 1, 1, 7))
    with ProcessPoolExecutor(max_workers=3) as pool:
        report["groups"] = list(pool.map(group, (3, 4, 8)))
    return report
