"""Independent truth-table interpretation and intervention checks."""

from collections import Counter
from itertools import combinations, product
from random import Random

from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol
from .joint_emergence_reference import unpack

CONTEXTS = tuple(product((0, 1), repeat=4))
WORD = (1 << 16) - 1


def bitplane(bits):
    return sum(value * 2**index for index, value in enumerate(bits))


ACT = bitplane(row[2] for row in CONTEXTS)
TARGET = bitplane(row[3] for row in CONTEXTS)
BODY = bitplane(row[row[2]] for row in CONTEXTS)
PULSES = {profile: tuple(bitplane((row[t] + inv) % 2 if inv is not None else 0 for row in CONTEXTS)
                         for t in (0, 1))
          for profile, inv in (("standard", 0), ("repaired", 1), ("blocked", None))}


def read_structure(structure, n):
    width = n + 4
    base = 16 * width * width
    output = structure % n
    digits = structure // n
    nodes = []
    for place in range(n):
        code = digits // (base**place) % base
        nodes.append((code // (16 * width), code // 16 % width, code % 16))
    return nodes, output


def tick(nodes, state, pulse, actuator, goal):
    external = [0, pulse, actuator, goal]
    ports = external + list(state)
    result = []
    for a, b, lut in nodes:
        x, y = ports[a], ports[b]
        low = (y if lut & 2 else 0) | (WORD - y if lut & 1 else 0)
        high = (y if lut & 8 else 0) | (WORD - y if lut & 4 else 0)
        result.append(((WORD - x) & low) | (x & high))
    return result


def word_trace(nodes, output, profile):
    now = [0] * len(nodes)
    for pulse in PULSES[profile]:
        now = tick(nodes, now, pulse, ACT, 0)
    return now, tick(nodes, now, 0, ACT, TARGET)[output]


def points(command, physical=BODY):
    return 16 - (command ^ TARGET ^ physical).bit_count()


def read_proposal(structure, n, proposal):
    width = n + 4
    per_cell = 2 * width + 2
    node, index = divmod(proposal, per_cell)
    local, output = divmod(structure, n)
    if node == n:
        return structure + sorted(set(range(n)) - {output})[index] - output
    stride = (16 * width**2)**node
    digit = local // stride % (16 * width**2)
    if index >= 2 * (width - 1):
        replacement = digit ^ 2**(index - 2 * (width - 1))
        return structure + n * stride * (replacement - digit)
    field, replacement_index = divmod(index, width - 1)
    unit = 16 * (width if field == 0 else 1)
    current = digit // unit % width
    alternative = replacement_index + (replacement_index >= current)
    return structure + n * stride * unit * (alternative - current)


def verify_runs(rows, n):
    check_replay([row["seed"] for row in rows], list(range(256)), "fixed seed interval")
    retained = set()
    for row in rows:
        seed = row["seed"]
        random = Random(seed)
        structure = 0
        nodes, output = read_structure(structure, n)
        best = points(word_trace(nodes, output, "standard")[1])
        encoded = row["history"]
        # Length follows the padded base64 representation, then the replay checks the stop.
        bytes_count = len(encoded) // 4 * 3 - (len(encoded) - len(encoded.rstrip("=")))
        history = unpack(encoded, bytes_count)
        if bytes_count % 2 or bytes_count > 2 * 4096:
            raise EvidenceError("invalid cell proposal budget")
        degree = n * (2 * (n + 3) + 4) + n - 1
        for proposal, claimed in zip(history[::2], history[1::2]):
            if best == 16 or proposal != random.randrange(degree):
                raise EvidenceError("invalid proposal selection or post-freeze proposal")
            child = read_proposal(structure, n, proposal)
            nodes, output = read_structure(child, n)
            score = points(word_trace(nodes, output, "standard")[1])
            if claimed != score:
                raise EvidenceError("forged cell receipt score")
            if score >= best:
                structure, best = child, score
        if best < 16 and bytes_count != 2 * 4096:
            raise EvidenceError("lost failure trajectory")
        check_replay(row["score"], best, "final sampled score")
        check_replay(row["final"], structure, "final sampled structure")
        if best == 16:
            retained.add(structure)
    return sorted(retained)


def function_row(structure, n, profile):
    nodes, output = read_structure(structure, n)
    pre, action = word_trace(nodes, output, profile)
    blank = tick(nodes, pre, 0, ACT, 0)
    functions = {"prediction": [], "memory": [], "control": [], "redundant_removals": []}
    def decodes(row, group):
        seen = {}
        for index, ctx in enumerate(CONTEXTS):
            key = tuple((row[node] // 2**index) % 2 for node in group)
            bit = ctx[ctx[2]]
            if seen.setdefault(key, bit) != bit:
                return False
        return True

    for length in range(1, n + 1):
        for group in combinations(range(n), length):
            chosen = set(group)
            flipped = [WORD - x if cell in chosen else x for cell, x in enumerate(pre)]
            removed = [0 if cell in chosen else x for cell, x in enumerate(pre)]
            conditions = {"prediction": decodes(pre, group), "memory": decodes(blank, group),
                          "control": tick(nodes, flipped, 0, ACT, TARGET)[output] != action}
            for role, agrees in conditions.items():
                if agrees and all(not chosen.issuperset(previous) for previous in functions[role]):
                    functions[role].append(list(group))
            if tick(nodes, removed, 0, ACT, TARGET)[output] == action:
                functions["redundant_removals"].append(list(group))
    substituted = []
    for cell in range(n):
        rewired = [(0 if a - 4 == cell else a, 0 if b - 4 == cell else b, lut) for a, b, lut in nodes]
        substituted.append(points(word_trace(rewired, output, profile)[1]))
    exchanged = []
    for word in pre:
        bits = []
        for case in CONTEXTS:
            a, b, actuator, goal = case
            donor = CONTEXTS.index((a ^ (actuator == 0), b ^ (actuator == 1), actuator, goal))
            bits.append(word // 2**donor % 2)
        exchanged.append(bitplane(bits))
    alternate = bitplane(row[(row[2] + 1) % 2] for row in CONTEXTS)
    return {"structure": structure, "pre_goal": pre, "command": action, "functions": functions,
            "block_channel_scores": substituted,
            "exchange_score": points(tick(nodes, exchanged, 0, ACT, TARGET)[output]),
            "swapped_actuator_score": points(tick(nodes, pre, 0, WORD - ACT, TARGET)[output], alternate)}


def verify(report):
    spec = protocol("undifferentiated-cells")
    check_replay(report, {**spec, "exact": report["exact"], "sampled": report["sampled"]}, "cell archive")
    check_replay(sorted(report["exact"]), ["blocked", "repaired", "standard"], "exact profile coverage")
    size = 2 * (16 * 36)**2
    for profile, entry in report["exact"].items():
        scores = unpack(entry["scores"], size)
        winners = []
        for index, claimed in enumerate(scores):
            nodes, output = read_structure(index, 2)
            actual = points(word_trace(nodes, output, profile)[1])
            if claimed != actual:
                raise EvidenceError(f"invalid cell score at structure {index}")
            if actual == 16:
                winners.append(index)
        check_replay(entry["histogram"], dict(Counter(map(str, scores))), "exact score histogram")
        check_replay(entry["winners"], [function_row(site, 2, profile) for site in winners],
                     "complete exact intervention census")
    check_replay(sorted(report["sampled"]), ["3", "4"], "sampled sizes")
    for n in (3, 4):
        entry = report["sampled"][str(n)]
        winners = verify_runs(entry["runs"], n)
        check_replay(entry["winners"], [function_row(site, n, "standard") for site in winners],
                     "interventions on sampled winners")
    return 3 * size + 2 * 256
