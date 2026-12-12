"""Boolean word replay for all trials and scalar causal checks on winners."""

from base64 import b64decode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from random import Random

from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol
from .undifferentiated_cells_reference import ACT, BODY, PULSES, TARGET, WORD, tick


def points(nodes, wires):
    socket, command, release, out = wires
    # The first command and address are read from the reset state.
    a, b = PULSES["standard"]
    first = tick(nodes, [0] * len(nodes), WORD - a, 0, 0)
    accepted = first[release]
    if accepted != WORD:
        effect = a ^ ((a ^ b) & first[socket])
        second = tick(nodes, first, WORD - (first[command] ^ effect), 0, 0)
        state = [y ^ ((x ^ y) & accepted) for x, y in zip(first, second)]
        accepted |= second[release]
        if not accepted:
            return 0
    else:
        state = first
    hidden = tick(nodes, tick(nodes, state, 0, ACT, 0), 0, ACT, 0)
    action = tick(nodes, hidden, 0, 0, TARGET)[out]
    return (accepted & ~(action ^ BODY ^ TARGET)).bit_count()


def scalar(nodes, wires):
    def step(state, pulse=0, query=0, goal=0):
        ports = [0, pulse, query, goal, *state]
        return [table >> (2 * ports[a] + ports[b]) & 1 for a, b, table in nodes]

    def read(body, blocked):
        state = [0] * len(nodes)
        events = []
        for _ in range(2):
            address, action = (state[i] for i in wires[:2])
            signal = int(action == body[address])
            events.append([address, action, signal])
            state = step(state, 0 if blocked else signal)
            if state[wires[2]]:
                return events, state
        return events, None

    def deploy(state, j, target):
        return step(step(step(state, query=j), query=j), goal=target)[wires[3]]

    blocked = 0
    bodies = []
    receipts = [0] * 2**len(nodes)
    for index, body in enumerate(product((0, 1), repeat=2)):
        events, frozen = read(body, False)
        if frozen is None or [e[0] for e in events] != [0, 1]:
            raise EvidenceError("perfect acquisition must probe both sockets")
        bodies.append(dict(probes=events, frozen=frozen))
        _, blind = read(body, True)
        for j, g in product(range(2), repeat=2):
            expected = (body[j] + g) % 2
            blocked += blind is not None and deploy(blind, j, g) == expected
            for mask in range(len(receipts)):
                changed = [v ^ (mask >> bit & 1) for bit, v in enumerate(frozen)]
                if deploy(changed, j, g) == expected:
                    receipts[mask] |= 1 << (4 * index + 2 * j + g)
    check_replay(receipts[0], 65535, "scalar winner")
    check_replay(len({tuple(b["frozen"]) for b in bodies}), 4, "distinct pre-query states")
    return dict(bodies=bodies, receipts=receipts, blocked=blocked)


def change(nodes, wires, ordinal):
    n = len(nodes)
    span = n + 3
    idx, position = divmod(ordinal, 2 * span + 4)
    if idx >= n:
        index, offset = divmod(ordinal - n * (2 * span + 4), n - 1)
        updated = wires.copy()
        updated[index] = [x for x in range(n) if x != wires[index]][offset]
        return nodes, updated
    candidate = nodes.copy()
    item = nodes[idx].copy()
    if position < 2 * span:
        field, offset = divmod(position, span)
        item[field] = [x for x in range(n + 4) if x != item[field]][offset]
    else:
        item[2] ^= 2**(position - 2 * span)
    candidate[idx] = item
    return candidate, wires


def check_group(pair):
    n, group = pair
    check_replay(len(group["runs"]), 256, "seed count")
    counts = Counter()
    for seed, row in enumerate(group["runs"]):
        rng = Random(seed)
        nodes, wires, score = [[0, 0, 0] for _ in range(n)], [0] * 4, 0
        data = b64decode(row["history"], validate=True)
        if len(data) % 2 or len(data) > 8192:
            raise EvidenceError("invalid active-cell trace length")
        for move, value in zip(data[::2], data[1::2]):
            if score == 16 or move != rng.randrange(2 * n * n + 14 * n - 4):
                raise EvidenceError("invalid active-cell edit")
            candidate, ports = change(nodes, wires, move)
            if value != points(candidate, ports):
                raise EvidenceError("forged active-cell score")
            if value >= score:
                nodes, wires, score = candidate, ports, value
        if score < 16 and len(data) != 8192:
            raise EvidenceError("truncated active-cell failure")
        detail = scalar(nodes, wires) if score == 16 else None
        check_replay(row, dict(seed=seed, cells=nodes, outputs=wires, history=row["history"],
                               score=score, analysis=detail), "active-cell result")
        counts[str(score)] += 1
    check_replay(group, dict(size=n, runs=group["runs"], counts=dict(counts)), "active-cell group")
    return 256


def verify(report):
    nodes = [[0, 0, 15], [4, 0, 12], [1, 1, 3], [6, 0, 12],
             [7, 2, 4], [6, 2, 8], [8, 9, 14], [10, 3, 6]]
    check_replay(len(report["groups"]), 3, "active-cell sizes")
    check_replay(report, dict(protocol("active-cells"), groups=report["groups"],
                              control=scalar(nodes, [0, 1, 1, 7])), "active-cell controls")
    with ProcessPoolExecutor(max_workers=3) as pool:
        return sum(pool.map(check_group, zip((3, 4, 8), report["groups"])))
