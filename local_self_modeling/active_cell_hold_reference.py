"""Scalar replay of every physical action and both competing pulses."""

from array import array
from base64 import b64decode
from random import Random
from sys import byteorder

from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import pack, protocol


def trial(nodes, wires, t, drift, inspect=False):
    a,b,j,g = map(int, f"{t:04b}")

    def tick(old, receipt=0, query=0, goal=0):
        values = [0,receipt,query,goal]+old
        return [(table//(2**(2*values[i]+values[k])))%2 for i,k,table in nodes]

    def command(frozen):
        return tick(tick(tick(frozen, query=j), query=j), goal=g)[wires[3]]

    events = []
    state = [0]*len(nodes)
    for _ in range(2):
        socket, action = (state[k] for k in wires[:2])
        receipt = int((a,b)[socket]==action)
        events.append([socket,action,receipt])
        state = tick(state, receipt)
        if state[wires[2]]:
            answer = command(state)
            success = int(answer ^ (a,b)[j] ^ drift == g)
            commands = [answer]
            if inspect:
                for i in range(len(state)):
                    copy = state.copy()
                    copy[i] ^= 1
                    commands.append(command(copy))
            return success, dict(probes=events, frozen=state, commands=commands)
    return 0, dict(probes=events, frozen=None, commands=[])


def replay(record, n, seed):
    nodes = [[0]*3 for _ in range(n)]
    wires = [0]*4
    gate = [0]*8
    held = 0
    memory = [0]*17
    rng = Random(seed) if seed is not None else None
    size = (2*n+10)*n + 4*(n-1)
    check_replay(len(record["epochs"]), 2, "both deployments")
    epochs = []
    for drift, row in enumerate(record["epochs"]):
        events = array("H")
        events.frombytes(b64decode(row["events"], validate=True))
        if byteorder!="little":
            events.byteswap()
        check_replay(len(events), 8192 if rng else 512, "pulse count")
        successes = timeouts = probes = 0
        for i in range(len(events)//2):
            correct, data = trial(nodes, wires, i%16, drift)
            first = data["probes"][0][2]
            width = 2+sum(x*2**j for j,x in enumerate(gate[4:]))
            match = int(first in memory[-width:])
            memory = memory[1:]+[first]
            probes += len(data["probes"])
            timeouts += data["frozen"] is None
            successes += correct
            for k, x in enumerate((correct, match)):
                event = events[2*i+k]
                held = gate[held*2+x]
                if held:
                    check_replay(event, size+6+(3-x) if gate[3-x] else 65535, "competition")
                    gate[3-x] = 0
                else:
                    if event>=size+8:
                        raise EvidenceError("invalid ordinary edit")
                    if rng:
                        check_replay(event, rng.choice(range(size+8)), "random proposal")
                    if event<size:
                        nodes, wires = change(nodes, wires, event)
                    else:
                        gate[event-size] ^= 1
                if not rng and drift and i==k==0:
                    check_replay((correct,held), (0,0), "first drift pulse")
        tasks = []
        ready = success = 0
        for t in range(16):
            good, task = trial(nodes, wires, t, drift, not rng)
            ready += int(task["frozen"] is not None)*2**t
            success += good*2**t
            tasks.append(task)
        end = dict(cells=nodes, outputs=wires, code=sum(x*2**j for j,x in enumerate(gate)),
                   latch=held, history=int("".join(map(str,memory)),2), successes=successes,
                   probes=probes, timeouts=timeouts, events=pack(events), ready=ready, success=success)
        if not rng:
            end["tasks"] = tasks
            check_replay([success, held, gate[2:4]], [65535,1,[0,1]], "stable circuit")
            check_replay(list(events[-32:]), [65535]*32, "last round")
            if width<9 or len({tuple(t["frozen"]) for t in tasks})!=4:
                raise EvidenceError("incompatible window or frozen distinction")
        epochs.append(end)
    return dict(size=n, seed=seed, epochs=epochs)


def verify(report):
    check_replay(len(report["runs"]), 66, "all controls")
    check_replay(report, dict(protocol("active-cell-hold"), runs=report["runs"]), "protocol")
    for i, row in enumerate(report["runs"]):
        n = 5 if i<33 else 8
        seed = i%33-1 if i%33 else None
        check_replay(row, replay(row, n, seed), f"size {n} seed {seed}")
    return 2*(64*4096+2*256)
