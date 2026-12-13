"""Continuing homogeneous circuits, without a score or freeze input."""

from array import array
from random import Random

from .active_cell_width import encode
from .active_cells import acquire, deploy, variant
from .hold_recurrence import match
from .joint_emergence import pack, protocol
from .undifferentiated_cells import ACTUATOR, FULL, GOAL, update


def target(n, drift):
    # J also goes high on tick one. Using it for socket and delay
    # decouples the inverted deployment truth table from acquisition.
    cells = ((3,5,6 if drift else 9), (6,7,6), (2,7,7), (1,5,1),
             (6 if drift else 4,0,12)) + ((0,0,0),)*(n-5)
    return cells, (2 if drift else 0,3,4,0)


def prescribed(state, drift, code, degree):
    n = len(state[0])
    cells, outputs = target(n, drift)
    for i, row in enumerate((*cells, outputs)):
        for j, value in enumerate(row):
            choices = encode(state, (i,j,value))
            if choices:
                return choices[0]
    for k in (4,5,6,7,3,1):
        if not (code >> k & 1):
            return degree+k
    raise ValueError("unexpected edit after construction")


def terminal(state, drift, detailed):
    cells, outputs = state
    ready, frozen, probes = acquire(*state)
    success = ready & (deploy(cells, outputs[3], frozen) ^ (FULL if drift else 0))
    data = dict(ready=ready, success=success)
    if detailed:
        commands = []
        for i in range(-1, len(cells)):
            old = tuple(x ^ (FULL if j==i else 0) for j,x in enumerate(frozen))
            for _ in range(2):
                old = update(cells, old, 0, ACTUATOR, 0)
            commands.append(update(cells, old, 0, 0, GOAL)[outputs[3]])
        data["tasks"] = [dict(probes=[[x>>t&1 for x in row] for row in probes],
                              frozen=[x>>t&1 for x in frozen],
                              commands=[x>>t&1 for x in commands]) for t in range(16)]
    return data


def task(state, t, drift):
    cells, (socket, command, release, out) = state
    old = (0,)*len(cells)
    first = 1-(t>>3)
    for count in (1,2):
        bit = 1 ^ old[command] ^ (t>>(3-old[socket]) & 1)
        old = tuple(x&1 for x in update(cells, old, bit, 0, 0))
        if old[release]:
            break
    else:
        return first, 0, count, 1
    query = t>>1 & 1
    for _ in range(2):
        old = update(cells, old, 0, query, 0)
    action = update(cells, old, 0, 0, t&1)[out] & 1
    return first, 1 ^ action ^ (t>>(3-query)&1) ^ (t&1) ^ drift, count, 0


def run(n, seed):
    state = ((0,0,0),)*n, (0,)*4
    degree = n*(2*n+10)+4*(n-1)
    rng = Random(seed) if seed is not None else None
    code = latch = history = 0
    epochs = []
    for drift in (0,1):
        log = array("H")
        successes = probes = timeouts = 0
        for i in range(4096 if rng else 256):
            first, success, count, silent = task(state, i%16, drift)
            repeated = match(history, first, 2+(code>>4), False)
            history = (2*history+first) & 131071
            successes += success
            probes += count
            timeouts += silent
            for x in (success, repeated):
                latch = code >> (2*latch+x) & 1
                event = 65535
                if not latch:
                    event = rng.randrange(degree+8) if rng else prescribed(state, drift, code, degree)
                    if event < degree:
                        state = variant(*state, event)
                    else:
                        code ^= 1<<(event-degree)
                elif code >> (3-x) & 1:
                    code ^= 1<<(3-x)
                    event = degree+9-x
                log.append(event)
        epochs.append(dict(cells=list(map(list,state[0])), outputs=list(state[1]), code=code,
                           latch=latch, history=history, successes=successes, probes=probes,
                           timeouts=timeouts, events=pack(log), **terminal(state, drift, not rng)))
    return dict(size=n, seed=seed, epochs=epochs)


def evidence():
    return dict(protocol("active-cell-hold"),
                runs=[run(n, seed) for n in (5,8) for seed in (None, *range(32))])
