"""Four-cell expressivity control with a public phase and additional time."""

from itertools import product

from .evidence import check_replay
from .framework import CONTEXTS, PROFILES
from .joint_emergence import protocol
from .undifferentiated_cells import ACTUATOR, EFFECT, FULL, GOAL, outcome, rules, samples

PHASES = (0, 1, 0, 0, 0)
# External ports: zero, sample, actuator, next phase, goal; then all old cells.
CONTROLS = {
    "timed": ((2, 3, 9), (1, 5, 8), (6, 7, 14), (7, 4, 6)),
    "zero": ((0, 0, 0),) * 4,
}


def tick(cells, old, sample, actuator, phase, goal):
    inputs = (0, sample, actuator, phase, goal, *old)
    return tuple(rules()[lut](inputs[a], inputs[b]) for a, b, lut in cells)


def replay(profile, cells):
    first, second = samples(profile)
    state = (0,) * 4
    snapshots = []
    for pulse, phase in zip((0, first, second, 0, 0), PHASES):
        state = tick(cells, state, pulse, ACTUATOR, FULL * phase, 0)
        snapshots.append(list(state))
    delayed = tick(cells, state, 0, ACTUATOR, 0, 0)
    route = tick(cells, state, 0, ACTUATOR, 0, GOAL)[-1]
    interventions = []
    for masks in range(1, 16):
        intervened = tuple(bit ^ (FULL if masks >> cell & 1 else 0) for cell, bit in enumerate(state))
        command = tick(cells, intervened, 0, ACTUATOR, 0, GOAL)[-1]
        interventions.append(outcome(command).bit_count())
    return {"snapshots": snapshots, "extra_blank": list(delayed), "action_mask": route,
            "score": outcome(route).bit_count(), "flip_scores": interventions}


def reference(profile, cells):
    before = [[0] * 4 for _ in PHASES]
    extra = [0] * 4
    command = 0
    score = 0
    intervention = [0] * 15
    for index, (a, b, actuator, goal) in enumerate(CONTEXTS):
        state = [0] * 4

        def scalar(values, pulse, phase, target):
            ports = [0, pulse, actuator, phase, target] + values
            return [table // 2**(2 * ports[left] + ports[right]) % 2 for left, right, table in cells]

        pulses = (a, b) if profile == "standard" else (1 - a, 1 - b) if profile == "repaired" else (0, 0)
        for turn, (pulse, phase) in enumerate(zip((0, *pulses, 0, 0), PHASES)):
            state = scalar(state, pulse, phase, 0)
            for node, value in enumerate(state):
                before[turn][node] += value * 2**index
        for node, value in enumerate(scalar(state, 0, 0, 0)):
            extra[node] += value * 2**index
        actual = scalar(state, 0, 0, goal)[3]
        command += actual * 2**index
        required = (a, b)[actuator] ^ goal
        score += actual == required
        for mask in range(1, 16):
            modified = [bit ^ (mask // 2**cell % 2) for cell, bit in enumerate(state)]
            intervention[mask - 1] += scalar(modified, 0, 0, goal)[3] == required
    return {"snapshots": before, "extra_blank": extra, "action_mask": command,
            "score": score, "flip_scores": intervention}


def evidence():
    report = protocol("undifferentiated-cells-timing")
    report["cases"] = [{"control": name, "profile": profile, "cells": list(map(list, CONTROLS[name])),
                        **replay(profile, CONTROLS[name])}
                       for profile, name in product(PROFILES, CONTROLS)]
    return report


def verify(report):
    expected = protocol("undifferentiated-cells-timing")
    expected["cases"] = [{"control": name, "profile": profile, "cells": list(map(list, CONTROLS[name])),
                          **reference(profile, CONTROLS[name])}
                         for profile, name in product(PROFILES, CONTROLS)]
    check_replay(report, expected, "timing control")
    standard = report["cases"][0]
    check_replay([standard["snapshots"][-1][2], standard["extra_blank"][2],
                  standard["score"], standard["flip_scores"][3]], [EFFECT, EFFECT, 16, 0],
                 "persistent prediction and causal intervention")
    return len(expected["cases"])
