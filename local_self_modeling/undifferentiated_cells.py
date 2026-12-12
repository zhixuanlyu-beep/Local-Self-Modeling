"""Action selection and functional interventions with identical Boolean cells."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
from random import Random

from .framework import CONTEXTS, PROFILES
from .joint_emergence import pack, protocol

FULL = (1 << len(CONTEXTS)) - 1
SAMPLES = 0, 1
ACTUATOR = sum(context[2] << i for i, context in enumerate(CONTEXTS))
GOAL = sum(context[3] << i for i, context in enumerate(CONTEXTS))
EFFECT = sum(context[context[2]] << i for i, context in enumerate(CONTEXTS))
PERFECT = len(CONTEXTS)
SEEDS = range(256)
LIMIT = 4096


def samples(profile):
    if profile == "blocked":
        return (0, 0)
    return tuple(sum((context[phase] ^ (profile == "repaired")) << row
                     for row, context in enumerate(CONTEXTS)) for phase in SAMPLES)


@lru_cache
def materials(count):
    width = count + 4
    return tuple((first, second, lut) for first in range(width) for second in range(width) for lut in range(16))


def decode(structure, count):
    material = materials(count)
    local, output = divmod(structure, count)
    cells = []
    for _ in range(count):
        local, digit = divmod(local, len(material))
        cells.append(material[digit])
    return tuple(cells), output


@lru_cache
def rules():
    def constant_zero(a, b): return 0
    def nor(a, b): return FULL ^ (a | b)
    def first_low_second_high(a, b): return (FULL ^ a) & b
    def first_low(a, b): return FULL ^ a
    def first_high_second_low(a, b): return a & (FULL ^ b)
    def second_low(a, b): return FULL ^ b
    def different(a, b): return a ^ b
    def nand(a, b): return FULL ^ (a & b)
    def both(a, b): return a & b
    def same(a, b): return FULL ^ (a ^ b)
    def second(a, b): return b
    def first_implies_second(a, b): return (FULL ^ a) | b
    def first(a, b): return a
    def second_implies_first(a, b): return a | (FULL ^ b)
    def either(a, b): return a | b
    def constant_one(a, b): return FULL
    return (constant_zero, nor, first_low_second_high, first_low, first_high_second_low,
            second_low, different, nand, both, same, second, first_implies_second,
            first, second_implies_first, either, constant_one)


def update(cells, old, sample, actuator, goal):
    ports = (0, sample, actuator, goal, *old)
    lut = rules()
    return tuple(lut[table](ports[a], ports[b]) for a, b, table in cells)


def prepare(cells, profile):
    first, second = samples(profile)
    old = update(cells, (0,) * len(cells), first, ACTUATOR, 0)
    return update(cells, old, second, ACTUATOR, 0)


def outcome(command, effect=EFFECT):
    """The physical command port applies the body XOR and returns receipts."""
    return FULL ^ (command ^ effect ^ GOAL)


def assess(cells, output, profile):
    old = prepare(cells, profile)
    return outcome(update(cells, old, 0, ACTUATOR, GOAL)[output]).bit_count()


def domain(count):
    return count * len(materials(count))**count


def encode(cells, output, count):
    width = count + 4
    base = len(materials(count))
    local = sum((16 * (a * width + b) + table) * base**index for index, (a, b, table) in enumerate(cells))
    return local * count + output


def edit(cells, output, proposal):
    count = len(cells)
    width = count + 4
    per_cell = 2 * (width - 1) + 4
    index, local = divmod(proposal, per_cell)
    if index == count:
        return cells, local + (local >= output)
    first, second, table = cells[index]
    if local < width - 1:
        first = local + (local >= first)
    elif local < 2 * (width - 1):
        choice = local - (width - 1)
        second = choice + (choice >= second)
    else:
        table ^= 1 << (local - 2 * (width - 1))
    return (*cells[:index], (first, second, table), *cells[index + 1:]), output


def sample_run(count, seed):
    random = Random(seed)
    cells, output = decode(0, count)
    ceiling = assess(cells, output, "standard")
    history = bytearray()
    degree = count * (2 * (count + 3) + 4) + count - 1
    for _ in range(LIMIT):
        if ceiling == PERFECT:
            break
        proposal = random.randrange(degree)
        variants, target = edit(cells, output, proposal)
        score = assess(variants, target, "standard")
        history.extend((proposal, score))
        if score >= ceiling:
            cells, output, ceiling = variants, target, score
    return {"seed": seed, "history": pack(history), "final": encode(cells, output, count), "score": ceiling}


def analyse(cells, output, profile, structure):
    pre = prepare(cells, profile)
    normal = update(cells, pre, 0, ACTUATOR, GOAL)[output]
    blank = update(cells, pre, 0, ACTUATOR, 0)
    full = range(len(cells))
    functions = {"prediction": [], "memory": [], "control": [], "redundant_removals": []}
    for size in range(1, len(cells) + 1):
        for subset in combinations(full, size):
            chosen = set(subset)
            for role, state in (("prediction", pre), ("memory", blank)):
                meanings = {}
                for case, context in enumerate(CONTEXTS):
                    key = tuple(state[node] >> case & 1 for node in subset)
                    meanings.setdefault(key, set()).add(context[context[2]])
                if all(len(effects) == 1 for effects in meanings.values()):
                    if not any(set(previous) <= chosen for previous in functions[role]):
                        functions[role].append(list(subset))
            flip = tuple(value ^ FULL if node in chosen else value for node, value in enumerate(pre))
            if update(cells, flip, 0, ACTUATOR, GOAL)[output] != normal:
                if not any(set(previous) <= chosen for previous in functions["control"]):
                    functions["control"].append(list(subset))
            blocked = tuple(0 if node in chosen else bit for node, bit in enumerate(pre))
            if update(cells, blocked, 0, ACTUATOR, GOAL)[output] == normal:
                functions["redundant_removals"].append(list(subset))
    blocked_channels = []
    for node in full:
        rewritten = tuple((0 if a == node + 4 else a, 0 if b == node + 4 else b, table)
                          for a, b, table in cells)
        blocked_channels.append(assess(rewritten, output, profile))
    exchanged = tuple(sum((value >> (i ^ (8 if ctx[2] == 0 else 4)) & 1) << i
                          for i, ctx in enumerate(CONTEXTS)) for value in pre)
    swapped = FULL ^ ACTUATOR
    alternate = sum(context[1 - context[2]] << i for i, context in enumerate(CONTEXTS))
    return {"structure": structure, "pre_goal": list(pre), "command": normal, "functions": functions,
            "block_channel_scores": blocked_channels,
            "exchange_score": outcome(update(cells, exchanged, 0, ACTUATOR, GOAL)[output]).bit_count(),
            "swapped_actuator_score": outcome(update(cells, pre, 0, swapped, GOAL)[output], alternate).bit_count()}


def census(profile):
    scores = bytes(assess(*decode(index, 2), profile) for index in range(domain(2)))
    winners = [analyse(*decode(index, 2), profile, index) for index, score in enumerate(scores) if score == PERFECT]
    return {"scores": pack(scores), "histogram": dict(Counter(map(str, scores))), "winners": winners}


def evidence():
    report = protocol("undifferentiated-cells")
    report["exact"] = {profile: census(profile) for profile in PROFILES}
    report["sampled"] = {}
    for count in (3, 4):
        runs = [sample_run(count, seed) for seed in SEEDS]
        passing = sorted({run["final"] for run in runs if run["score"] == PERFECT})
        report["sampled"][str(count)] = {"runs": runs, "winners": [
            analyse(*decode(index, count), "standard", index) for index in passing]}
    return report
