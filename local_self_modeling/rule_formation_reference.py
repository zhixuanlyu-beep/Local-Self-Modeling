"""Exhaustive table interpretation independent of the receipt-driven controller."""

from base64 import b64encode
from random import Random

from .evidence import check_replay
from .joint_emergence import protocol


def tables(word):
    bits = [int(bit) for bit in format(word, "018b")[::-1]]
    return [bits[:4], bits[4:6], bits[6:10], bits[10:14], bits[14:]]


def evaluate(program, body, cases=None):
    choose, issue, store, release, command = program
    memory = [0, 0]
    previous = 0
    events = []
    for _ in (1, 2):
        index = choose[previous]
        attempt = issue[previous % 2]
        effect = body // (2 if index == 0 else 1) % 2
        reply = (1 + attempt + effect) % 2
        memory[index] = store[attempt * 2 + reply]
        previous = 2 * index + reply
        events.append([index, attempt, reply, memory[index], release[previous]])
        if release[previous]:
            break
    else:
        return 0

    successes = 0
    for state, effect in zip(memory, divmod(body, 2)):
        routes = command[2 * state:2 * state + 2]
        for target, route in enumerate(routes):
            wanted = (target + effect) % 2
            successes += wanted == route
            if cases is not None:
                other = command[2 - 2 * state + target]
                cases.append(dict(events=events, slots=memory, prediction=routes[0], route=route,
                                  success=int(wanted == route), inverted=int(other == wanted)))
    return successes


def census():
    scores = bytearray()
    winners = []
    for word in range(262144):
        program = tables(word)
        value = sum(evaluate(program, body) for body in range(3))
        scores.append(value)
        if value != 12:
            continue
        trace = []
        for body in range(4):
            evaluate(program, body, trace)
        zeroed = {}
        for index, key in enumerate(("probe", "command", "update", "release", "deploy")):
            modified = program.copy()
            modified[index] = [0] * len(program[index])
            zeroed[key] = sum(evaluate(modified, b) for b in range(4))
        winners.append(dict(word=word, cases=trace, holdout=evaluate(program, 3), zeroed=zeroed))
    return scores, winners


def verify(report):
    scores, winners = census()
    runs = []
    for seed in range(256):
        rng = Random(seed)
        history = bytearray()
        word = 0
        while scores[word] < 12 and len(history) < 8192:
            bit = rng.randrange(18)
            child = word ^ 2**bit
            history.extend([bit, scores[child]])
            if scores[child] >= scores[word]:
                word = child
        runs.append(dict(seed=seed, score=scores[word], word=word, history=b64encode(history).decode()))
    expected = dict(protocol("rule-formation"), scores=b64encode(scores).decode(), winners=winners, runs=runs)
    check_replay(report, expected, "independent probe, publication and action tables")
    return len(scores)
