"""Local formation on the longer homogeneous-cell schedule."""

from collections import Counter
from itertools import combinations
from random import Random

from .evidence import check_replay
from .framework import CONTEXTS
from .joint_emergence import pack, protocol
from .undifferentiated_cells import ACTUATOR, FULL, GOAL, outcome, samples
from .undifferentiated_cells_timing import CONTROLS, PHASES, tick

STUDY = "undifferentiated-cells-formation"
WIDTH, CELLS, LIMIT, SEEDS = 9, 4, 4096, 256
PER_CELL = 2 * (WIDTH - 1) + 4
DEGREE = PER_CELL * CELLS + CELLS - 1
PORTS = tuple((a, b) for a, b, _ in CONTROLS["timed"])
PULSES = (0, *samples("standard"), 0, 0)
INITIAL = (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)


def apply_edit(cells, output, proposal):
    node, field = divmod(proposal, PER_CELL)
    if node == CELLS:
        return cells, field + (field >= output)
    left, right, table = cells[node]
    if field < WIDTH - 1:
        left = field + (field >= left)
    elif field < 2 * (WIDTH - 1):
        field -= WIDTH - 1
        right = field + (field >= right)
    else:
        table ^= 1 << (field - 2 * (WIDTH - 1))
    return (*cells[:node], (left, right, table), *cells[node + 1:]), output


def oracle_edit(cells, output, proposal):
    # Independently enumerate a node's ordered alternatives at the declared coordinate.
    if proposal >= CELLS * PER_CELL:
        choices = sorted(set(range(CELLS)) - {output})
        return cells, choices[proposal - CELLS * PER_CELL]
    node, index = divmod(proposal, PER_CELL)
    left, right, table = cells[node]
    choices = [(a, right, table) for a in range(WIDTH) if a != left]
    choices.extend((left, b, table) for b in range(WIDTH) if b != right)
    choices.extend((left, right, table ^ (2**bit)) for bit in range(4))
    result = list(cells)
    result[node] = choices[index]
    return tuple(result), output


def reference_tick(cells, old, pulse, actuator, phase, goal):
    values = (0, pulse, actuator, phase, goal, *old)
    result = []
    for left, right, table in cells:
        a, b = values[left], values[right]
        low = ((FULL - b) if table & 1 else 0) | (b if table & 2 else 0)
        high = ((FULL - b) if table & 4 else 0) | (b if table & 8 else 0)
        result.append(((FULL - a) & low) | (a & high))
    return tuple(result)


def prepare(cells, advance):
    old = (0,) * CELLS
    for pulse, phase in zip(PULSES, PHASES):
        old = advance(cells, old, pulse, ACTUATOR, FULL * phase, 0)
    return old


def score(cells, output, advance):
    action = advance(cells, prepare(cells, advance), 0, ACTUATOR, 0, GOAL)[output]
    return outcome(action).bit_count()


def sample(seed, advance, edit):
    generator = Random(seed)
    cells, output = INITIAL, 0
    best = score(cells, output, advance)
    trace = bytearray()
    for _ in range(LIMIT):
        if best == 16:
            break
        move = generator.randrange(DEGREE)
        variant, route = edit(cells, output, move)
        value = score(variant, route, advance)
        trace.extend((move, value))
        if value >= best:
            cells, output, best = variant, route, value
    return {"seed": seed, "trace": pack(trace), "cells": list(map(list, cells)), "output": output, "score": best}


def gray_space():
    for index in range(1 << 18):
        code = index ^ (index >> 1)
        yield tuple((left, right, code >> (4 * node + 2) & 15)
                    for node, (left, right) in enumerate(PORTS)), code & 3


def reflected_space(width):
    if width == 0:
        return [0]
    half = reflected_space(width - 1)
    return [*half, *(2**(width - 1) + code for code in reversed(half))]


def reference_space():
    for code in reflected_space(18):
        yield tuple((left, right, code // 2**(2 + 4 * node) % 16)
                    for node, (left, right) in enumerate(PORTS)), code % 4


def functions(cells, output, advance):
    frozen = prepare(cells, advance)
    blank = advance(cells, frozen, 0, ACTUATOR, 0, 0)
    actual = advance(cells, frozen, 0, ACTUATOR, 0, GOAL)[output]
    minimal = {"prediction": [], "memory": [], "control": []}
    blocked = []
    for count in range(1, CELLS + 1):
        for group in combinations(range(CELLS), count):
            mask = set(group)
            for key, state in (("prediction", frozen), ("memory", blank)):
                labels = {}
                for case, ctx in enumerate(CONTEXTS):
                    key_bits = tuple(state[node] >> case & 1 for node in group)
                    labels.setdefault(key_bits, set()).add(ctx[ctx[2]])
                if all(len(effects) == 1 for effects in labels.values()):
                    if not any(mask.issuperset(prior) for prior in minimal[key]):
                        minimal[key].append(list(group))
            inverted = [value ^ FULL if node in mask else value for node, value in enumerate(frozen)]
            altered = advance(cells, inverted, 0, ACTUATOR, 0, GOAL)[output]
            if altered != actual and not any(mask.issuperset(prior) for prior in minimal["control"]):
                minimal["control"].append(list(group))
            zeroed = [0 if node in mask else value for node, value in enumerate(frozen)]
            blocked.append([list(group), outcome(advance(cells, zeroed, 0, ACTUATOR, 0, GOAL)[output]).bit_count()])
    alternate = sum(ctx[1 - ctx[2]] << index for index, ctx in enumerate(CONTEXTS))
    parity = sum((ctx[0] ^ ctx[1]) << index for index, ctx in enumerate(CONTEXTS))
    swapped = advance(cells, frozen, 0, FULL ^ ACTUATOR, 0, GOAL)[output]
    cut_scores = []
    for node in range(CELLS):
        source = node + 5
        rewritten = tuple((0 if a == source else a, 0 if b == source else b, table) for a, b, table in cells)
        cut_scores.append(score(rewritten, output, advance))
    exchanged = tuple(sum((state >> (case ^ (8 if ctx[2] == 0 else 4)) & 1) << case
                          for case, ctx in enumerate(CONTEXTS)) for state in frozen)
    exchange_route = advance(cells, exchanged, 0, ACTUATOR, 0, GOAL)[output]
    prediction = advance(cells, frozen, 0, ACTUATOR, 0, 0)[output]
    effect = sum(ctx[ctx[2]] << index for index, ctx in enumerate(CONTEXTS))
    forced = [16 - ((prediction ^ command) ^ (effect ^ command)).bit_count() for command in (0, FULL)]
    return {"cells": list(map(list, cells)), "output": output, "pre_goal": list(frozen),
            "minimal_roles": minimal, "zeroed_pre_goal": blocked, "cut_scores": cut_scores,
            "history_exchange_score": outcome(exchange_route).bit_count(), "forced_command_prediction": forced,
            "late_actuator_swap": outcome(swapped, alternate).bit_count(),
            "late_parity": outcome(actual, parity).bit_count()}


def damage(cells, output, advance, edit):
    rows = []
    for proposal in range(DEGREE):
        modified, route = edit(cells, output, proposal)
        initial = score(modified, route, advance)
        restores = [candidate for candidate in range(DEGREE)
                    if initial != 16 and score(*edit(modified, route, candidate), advance) == 16]
        actions = 0 if initial == 16 else (1 + restores[0]) * 16
        rows.append({"proposal": proposal, "damaged_score": initial, "repair_choices": restores,
                     "actions_to_first_repair": actions})
    return rows


def report_for(advance, edit, space):
    report = protocol(STUDY)
    report["intervention_plan"] = protocol("undifferentiated-cells-interventions")
    runs = [sample(seed, advance, edit) for seed in range(SEEDS)]
    report["general"] = {"runs": runs, "final_scores": dict(Counter(str(row["score"]) for row in runs)),
                         "winners": []}
    winners = {(tuple(map(tuple, row["cells"])), row["output"]) for row in runs if row["score"] == 16}
    report["general"]["winners"] = [{**functions(cells, output, advance),
                                       "damage": damage(cells, output, advance, edit)}
                                      for cells, output in sorted(winners)]
    scores = bytearray()
    controls = []
    for index, (cells, output) in enumerate(space()):
        value = score(cells, output, advance)
        scores.append(value)
        if value == 16:
            controls.append({"position": index, **functions(cells, output, advance),
                             "damage": damage(cells, output, advance, edit)})
    report["topology_control"] = {"scores": pack(scores), "first": controls[0], "winners": controls,
                                  "histogram": dict(Counter(map(str, scores)))}
    return report


def evidence():
    return report_for(tick, apply_edit, gray_space)


def verify(report):
    check_replay(report, report_for(reference_tick, oracle_edit, reference_space), STUDY)
    return (1 << 18) + SEEDS
