"""A failure pulse toggles a random program bit. No numerical fitness register."""

from array import array
from itertools import product
from random import Random

from .joint_emergence import pack, protocol
from .rule_formation import acquire

STUDY = "receipt-retention"
TASKS = tuple(product(range(2), repeat=4))


def receipt(word, task):
    a, b, actuator, goal = task
    body = (a, b)
    _, state = acquire(word, lambda socket, cmd: int(body[socket] == cmd))
    if state is None:
        return None
    command = word >> (14 + state[actuator] * 2 + goal) & 1
    return (command ^ body[actuator]) == goal


def run(seed, deadline):
    word = 0
    moves = bytearray()
    random = Random(seed)
    for step in range(32768):
        result = receipt(word, TASKS[step % 16])
        if result:
            moves.append(18)
        elif result is None and not deadline:
            moves.append(19)
        else:
            bit = random.randrange(18)
            word ^= 1 << bit
            moves.append(bit)
    return word, moves


def evidence():
    report = protocol(STUDY)
    success, silence = array("i"), array("i")
    for word in range(1 << 18):
        outcomes = [receipt(word, task) for task in TASKS]
        success.append(sum((v is True) << i for i, v in enumerate(outcomes)))
        silence.append(sum((v is None) << i for i, v in enumerate(outcomes)))
    report.update(success=pack(success), silence=pack(silence))
    for key, deadline in (("deadline", True), ("explicit_only", False)):
        stable = {w for w, mask in enumerate(success)
                  if (mask | (0 if deadline else silence[w])) == 65535}
        records = []
        for seed in range(32):
            final, moves = run(seed, deadline)
            entry = None
            if final in stable:
                entry = max((i + 1 for i, m in enumerate(moves) if m < 18), default=0)
            records.append(dict(seed=seed, moves=pack(moves), final=final, entry=entry))
        report[key] = dict(stable=sorted(stable), runs=records)
    return report
