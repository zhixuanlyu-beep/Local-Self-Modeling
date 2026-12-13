"""Independent task table, drift transformation, hold-state and mutation replay."""

from collections import Counter
from hashlib import sha256
from random import Random

from .evidence import check_replay
from .joint_emergence import protocol
from .rule_formation_reference import evaluate, tables


def task_rows():
    rows = []
    for program in range(262144):
        decoded = tables(program)
        outcomes = []
        for body in range(4):
            trace = []
            evaluate(decoded, body, trace)
            outcomes.extend([item["success"] for item in trace] if trace else [2]*4)
        rows.append(bytes(outcomes))
    return rows


def tally(rows, guard):
    categories = Counter(frozenset(int(v==1) for v in row) for row in rows)
    records = []
    for code in range(16):
        policy = [int(x) for x in reversed(f"{code:04b}")]
        totals = dict(correct=0, incorrect=0, active=0)
        for old in (0, 1):
            for values, count in categories.items():
                if all(policy[2*old+s] == old == 1 and (s or not guard) for s in values):
                    totals["correct" if values == {1} else "incorrect"] += count
        records.append(dict(gate=code, **totals))
    return records


def replay(rows, guard, seed, perfect):
    rng = Random(seed)
    program = 0
    gate = [0]*4
    latch = 0
    epochs = []
    for change in (0, 15*16384):
        digest = bytearray()
        programs = gates = perturbations = success = timeout = 0
        entry = None
        for cycle in range(4096):
            for phase in range(16):
                receipt = rows[program ^ change][phase]
                timeout += receipt == 2
                success += receipt == 1
                previous = latch
                latch = gate[previous*2+int(receipt==1)]
                token = 255
                if latch:
                    if guard and previous == 1 and receipt != 1:
                        offset = rng.choice((0, 1, 2, 3))
                        gate[offset] = 1-gate[offset]
                        perturbations += 1
                        token = 22+offset
                else:
                    token = rng.choice(range(22))
                    if token >= 18:
                        gate[token-18] = 1-gate[token-18]
                        gates += 1
                    else:
                        program ^= 2**token
                        programs += 1
                digest.append(token)
                if entry is None and latch and gate[3] and (program ^ change) in perfect:
                    entry = len(digest)
        value = program + sum(x*2**(18+i) for i, x in enumerate(gate))
        epochs.append(dict(word=value, hold=latch, program_edits=programs, gate_edits=gates,
                           perturbations=perturbations, successes=success, timeouts=timeout, entry=entry,
                           hold_on_failure=gate[2] if entry else None, sha256=sha256(digest).hexdigest()))
    return dict(seed=seed, epochs=epochs)


def verify(report):
    rows = task_rows()
    perfect = {p for p, row in enumerate(rows) if row==bytes([1])*16}
    arms = []
    for guard in (False, True):
        runs = [replay(rows, guard, seed, perfect) for seed in range(64)]
        arms.append(dict(guarded=guard, census=tally(rows, guard), runs=runs))
    check_replay(report, dict(protocol("continuing-gate"), arms=arms), "continuing gate")
    return 2*16*262144
