"""Independent interpretation by outcome sets and last physical state change."""

from collections import Counter
from hashlib import sha256
from random import Random

from .continuing_gate_reference import task_rows
from .evidence import check_replay
from .joint_emergence import protocol


def gate_bits(code):
    return [int(x) for x in f"{code:04b}"[::-1]]


def fixed(gate, values, name):
    tokens = set(values)
    if name != "absent":
        tokens.add(int(name!="opposite"))
    for symbol in tokens:
        if not gate[2+symbol]:
            return False
        if name != "no-competition" and gate[3-symbol]:
            return False
    return True


def classify(histogram, name):
    records = []
    for code in range(16):
        bits = gate_bits(code)
        true = false = 0
        for outcomes, count in histogram.items():
            if fixed(bits, outcomes, name):
                if outcomes == {1}:
                    true += count
                else:
                    false += count
        records.append(dict(gate=code, active=0, correct=true, incorrect=false,
                            failure_hold=bits[2] if true else None))
    return records


def run(seed, name, rows):
    rng = Random(seed)
    bits = [0]*4
    program = latch = 0
    epochs = []
    for drift in (0, 15*16384):
        log = bytearray()
        correct = absent = last = extras = 0
        for cycle in range(4096):
            for phase in range(16 + int(name!="absent")):
                if phase < 16:
                    if phase == 15:
                        prior = program
                    outcome = rows[program ^ drift][phase]
                    absent += outcome == 2
                    correct += outcome == 1
                    token = int(outcome==1)
                else:
                    extras += 1
                    port = prior%2
                    command = prior//16%2
                    body = (1, 1)
                    first_effect = (command+body[port])%2
                    later_effect = (command+int(name=="opposite")+body[port])%2
                    token = int(later_effect==first_effect)
                old = latch
                latch = bits[2*old+token]
                event = 255
                if latch==0:
                    event = rng.choice(range(22))
                    if event<18:
                        program ^= 2**event
                    else:
                        bits[event-18] = 1-bits[event-18]
                elif name!="no-competition" and bits[3-token]:
                    bits[3-token] = 0
                    event = 23-token
                log.append(event)
                if latch!=old or event!=255:
                    last = len(log)
        counts = Counter(log)
        values = {int(v==1) for v in rows[program ^ drift]}
        stable = latch and fixed(bits, values, name)
        label = ("correct" if values=={1} else "incorrect") if stable else None
        epochs.append(dict(program=program, gate=sum(b*2**i for i,b in enumerate(bits)), hold=latch,
                           entry=last if stable else None, absorption=label, successes=correct, timeouts=absent,
                           extra_probes=extras, edits=sum(counts[i] for i in range(22)),
                           clears=counts[22]+counts[23], sha256=sha256(log).hexdigest()))
    return dict(seed=seed, epochs=epochs)


def verify(report):
    check_replay(report, dict(protocol("hold-competition"), arms=report["arms"]), "competition")
    check_replay(len(report["arms"]), 4, "reference controls")
    rows = task_rows()
    histogram = Counter(frozenset(int(o==1) for o in row) for row in rows)
    for i, name in enumerate(("repeat", "opposite", "absent", "no-competition")):
        arm = report["arms"][i]
        check_replay(arm, dict(name=name, census=classify(histogram, name), runs=arm["runs"]), name)
        check_replay(len(arm["runs"]), 64, "all seeds")
        for seed, actual in enumerate(arm["runs"]):
            check_replay(actual, run(seed, name, rows), f"{name} seed {seed}")
    return 4*32*len(rows)
