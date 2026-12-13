"""Independent steady cycles and replay using a chronological reply list."""

from hashlib import sha256
from random import Random

from .continuing_gate_reference import task_rows
from .evidence import check_replay
from .joint_emergence import protocol


def classify(rows, lag):
    counts = [[0,0],[0,0]]
    for p, task in enumerate(rows):
        if task.count(1) in (0,16):
            counts[p%2][int(task.count(1)==16)] += 1
    result = []
    for port, period in ((0,16), (1,8)):
        for w in range(1,17):
            if lag:
                values = [1] if w%period==0 else [0] if w%period==period//2 else [0,1]
            else:
                values = [1] if w>period//2 else [0,1]
            result.append(dict(port=port, width=w, symbols=values,
                               correct=4*counts[port][1] if values==[1] else 0,
                               incorrect=4*counts[port][0] if values==[0] else 0))
    return result


def run(seed, lag, rows):
    stream = Random(seed)
    program = width = latch = 0
    gate = [0]*4
    memory = [0]*16
    epochs = []
    for inversion in (0,15*16384):
        edits = clears = solved = silent = probes = matches = 0
        log = bytearray()
        # The last change of non-history state supplies a lower bound on
        # first confirmation. Check transient memory explicitly below.
        last_change = 0
        memory_then = memory.copy()
        for t in range(65536):
            body = (t//8%2, t//4%2)
            port = program%2
            choice = program//16%2
            reply = int(body[port]==choice)
            probes += 1 if program//(1024*2**(port*2+reply))%2 else 2
            repeated = memory[-1-width]==reply if lag else reply in memory[-1-width:]
            memory.pop(0)
            memory.append(reply)
            outcome = rows[program ^ inversion][t%16]
            solved += outcome==1
            silent += outcome==2
            matches += repeated
            changed = False
            for symbol in (int(outcome==1), int(repeated)):
                prior = latch
                latch = gate[2*latch+symbol]
                event = 255
                if latch==0:
                    event = stream.choice(range(26))
                    edits += 1
                    if event<18:
                        program ^= 2**event
                    elif event<22:
                        gate[event-18] = 1-gate[event-18]
                    else:
                        width ^= 2**(event-22)
                elif gate[3-symbol]:
                    gate[3-symbol] = 0
                    event = 27-symbol
                    clears += 1
                changed |= prior!=latch or event!=255
                log.append(event)
            if changed:
                last_change = t+1
                memory_then = memory.copy()
        entry = label = None
        desired = rows[program ^ inversion].count(1)
        if latch and desired in (0,16):
            bit = desired//16
            if gate[2+bit] and not gate[3-bit]:
                period = (16,8)[program%2]
                constant = (width+1)%period==((1-bit)*period//2) if lag else bit and width+1>period//2
                if constant:
                    ideal = [int(t//(period//2)%2==program//16%2) for t in range(16)]
                    for t in range(last_change, min(last_change+16,65536)+1):
                        if memory_then==ideal[t%16:]+ideal[:t%16]:
                            entry = t
                            label = "correct" if bit else "incorrect"
                            break
                        memory_then = memory_then[1:]+[ideal[t%16]]
        word = program+sum(b*2**(18+k) for k,b in enumerate(gate)) + width*2**22
        history = sum(b*2**i for i,b in enumerate(reversed(memory)))
        epochs.append(dict(word=word, hold=latch, history=history, successes=solved, timeouts=silent,
                           probes=probes, matches=matches, edits=edits, clears=clears, entry=entry,
                           stationary=label, sha256=sha256(log).hexdigest()))
    return dict(seed=seed, epochs=epochs)


def verify(report):
    arms = report["arms"]
    check_replay(report, dict(protocol("hold-recurrence"), arms=arms), "recurrence")
    check_replay(len(arms), 2, "memory controls")
    rows = task_rows()
    for i, name in enumerate(("window", "lag")):
        arm = arms[i]
        check_replay(arm, dict(name=name, census=classify(rows, bool(i)), runs=arm["runs"]), name)
        check_replay(len(arm["runs"]), 64, "all seeds")
        for seed, record in enumerate(arm["runs"]):
            check_replay(record, run(seed, bool(i), rows), f"{name} seed {seed}")
    return len(arms)*len(rows)*16*32
