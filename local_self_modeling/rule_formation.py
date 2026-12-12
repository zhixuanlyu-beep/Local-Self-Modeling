"""Mutate the probe, write, release and deployment logic using only task receipts."""

from itertools import product
from random import Random

from .joint_emergence import pack, protocol

STUDY = "rule-formation"
BODIES = tuple(product(range(2), repeat=2))
FIELDS = {"probe": 15, "command": 3 << 4, "update": 15 << 6,
          "release": 15 << 10, "deploy": 15 << 14}


def acquire(word, probe):
    slots = [0, 0]
    socket = success = 0
    events = []
    for _ in range(2):
        action = word >> (4 + success) & 1
        socket = word >> (2 * socket + success) & 1
        success = probe(socket, action)
        slots[socket] = word >> (6 + 2 * action + success) & 1
        released = word >> (10 + 2 * socket + success) & 1
        events.append([socket, action, success, slots[socket], released])
        if released:
            return events, slots
    return events, None


def trial(word, body, actuator, goal, *, record=False):
    events, slots = acquire(word, lambda port, bit: int(body[port] == bit))
    if slots is None:
        return 0
    address = 14 + 2 * slots[actuator]
    route = word >> (address + goal) & 1
    success = int(route ^ body[actuator] == goal)
    if not record:
        return success
    inverted = word >> (14 + 2 * (1 - slots[actuator]) + goal) & 1
    return dict(events=events, slots=slots, prediction=word >> address & 1,
                route=route, success=success, inverted=int(inverted ^ body[actuator] == goal))


def score(word, bodies):
    return sum(trial(word, body, j, g) for body in bodies for j in range(2) for g in range(2))


def winner(word):
    return dict(word=word, holdout=score(word, BODIES[3:]),
                cases=[trial(word, body, j, g, record=True) for body in BODIES
                       for j in range(2) for g in range(2)],
                zeroed={key: score(word & ~mask, BODIES) for key, mask in FIELDS.items()})


def search(seed):
    rng = Random(seed)
    word = 0
    current = score(word, BODIES[:3])
    history = bytearray()
    for _ in range(4096):
        if current == 12:
            break
        bit = rng.randrange(18)
        candidate = word ^ (1 << bit)
        value = score(candidate, BODIES[:3])
        history.extend((bit, value))
        if value >= current:
            word, current = candidate, value
    return dict(seed=seed, history=pack(history), word=word, score=current)


def evidence():
    runs = [search(seed) for seed in range(256)]
    scores = bytes(score(word, BODIES[:3]) for word in range(1 << 18))
    return dict(protocol(STUDY), scores=pack(scores), runs=runs,
                winners=[winner(word) for word, value in enumerate(scores) if value == 12])
