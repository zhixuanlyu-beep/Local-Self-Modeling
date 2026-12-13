"""A symbol-symmetric hold update with an untagged repeated probe."""

from hashlib import sha256
from random import Random

from .continuing_gate import FULL, N, outcomes
from .joint_emergence import protocol

ARMS = ("repeat", "opposite", "absent", "no-competition")


def update(word, h, x, compete, rng):
    h = (word >> (18+2*h+x)) & 1
    if not h:
        move = rng.randrange(22)
        return word ^ (1<<move), 0, move
    other = 21-x
    if compete and word & (1<<other):
        return word ^ (1<<other), 1, other+2
    return word, 1, 255


def reference(word, body, opposite):
    # First probe reads the initial probe address and command. Retain its
    # parameters even when the deployment pulse changes the program.
    port = word & 1
    command = (word >> 4) & 1
    first = int(body[port] == command)
    repeated = int(body[port] == (command ^ opposite))
    return int(first == repeated)


def stationary(mask, arm):
    # Bit g marks a stationary table when already holding.
    symbols = set()
    if mask or arm in ("repeat", "no-competition"):
        symbols.add(1)
    if mask != FULL or arm == "opposite":
        symbols.add(0)
    valid = 0
    for gate in range(16):
        if all((gate >> (2+x)) & 1 and
               (arm=="no-competition" or not (gate >> (3-x)) & 1) for x in symbols):
            valid |= 1<<gate
    return valid


def census(good, arm):
    rows = []
    classes = [(0, good.count(0)), (FULL, good.count(FULL))]
    classes.append((1, N-classes[0][1]-classes[1][1]))
    for gate in range(16):
        correct = wrong = 0
        for mask, count in classes:
            if stationary(mask, arm) >> gate & 1:
                if mask==FULL:
                    correct += count
                else:
                    wrong += count
        rows.append(dict(gate=gate, correct=correct, incorrect=wrong, active=0,
                         failure_hold=(gate>>2)&1 if correct else None))
    return rows


def run(seed, arm, good, missing, stable):
    rng = Random(seed)
    word = h = 0
    epochs = []
    for drift in (False, True):
        log = bytearray()
        attempts = solved = silent = edits = clears = 0
        entry = classification = None
        program = word & (N-1)
        mask = good[program] if not drift else FULL ^ good[program] ^ missing[program]
        if h and stable[mask] >> (word>>18) & 1:
            entry = 0
            classification = "correct" if mask==FULL else "incorrect"
        for i in range(65536):
            p = word & (N-1)
            phase = i%16
            timeout = (missing[p] >> phase)&1
            hit = 0 if timeout else ((good[p] >> phase)&1)^drift
            solved += hit
            silent += timeout
            previous = word
            for k in range(2 if phase==15 and arm!="absent" else 1):
                if k:
                    hit = reference(previous, (1, 1), arm=="opposite")
                    attempts += 1
                word, h, event = update(word, h, hit, arm!="no-competition", rng)
                edits += event<22
                clears += 22<=event<=23
                log.append(event)
                if entry is None and h:
                    program = word & (N-1)
                    mask = good[program] if not drift else FULL ^ good[program] ^ missing[program]
                    if stable[mask] >> (word>>18) & 1:
                        entry = len(log)
                        classification = "correct" if mask==FULL else "incorrect"
        epochs.append(dict(program=word & (N-1), gate=word>>18, hold=h, entry=entry,
                           absorption=classification, successes=solved, timeouts=silent,
                           extra_probes=attempts, edits=edits, clears=clears, sha256=sha256(log).hexdigest()))
    return dict(seed=seed, epochs=epochs)


def evidence():
    good, missing = outcomes()
    masks = set(good) | {FULL ^ a ^ b for a, b in zip(good, missing)}
    arms = []
    for name in ARMS:
        stable = {m: stationary(m, name) for m in masks}
        arms.append(dict(name=name, census=census(good, name),
                         runs=[run(s, name, good, missing, stable) for s in range(64)]))
    return dict(protocol("hold-competition"), arms=arms)
