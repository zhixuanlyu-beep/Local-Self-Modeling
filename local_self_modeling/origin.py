"""Selection on physical outcomes in a finite space of mutable Boolean circuits."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

from .evidence import check_replay, read_report


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "origin.json"
WORLDS = tuple(product((0, 1), repeat=2))
CONTEXTS = tuple((world, action, target) for world in WORLDS
                 for action, target in product((0, 1), repeat=2))
WIDTH = (1 << len(CONTEXTS)) - 1
WIRES = tuple(tuple(combinations(range(4 + stage), 3)) for stage in range(3))
SEED = ((0, 0), tuple((choices[0], 0) for choices in WIRES))


def packed(bits):
    return sum(bit << index for index, bit in enumerate(bits))


ACTION = packed(action for _, action, _ in CONTEXTS)
TARGET = packed(target for _, _, target in CONTEXTS)
PHYSICAL = packed(world[action] for world, action, _ in CONTEXTS)


def memory(registers, pulses):
    first = second = 0
    for pulse in pulses:
        sources = (0, 1, first, 1 - first, second, 1 - second, pulse, 1 - pulse)
        first, second = (sources[source] for source in registers)
    return first, second


@lru_cache(maxsize=None)
def acquired(registers, observe):
    states = {world: memory(registers, world if observe else (0, 0)) for world in WORLDS}
    return tuple(packed(states[world][register] for world, _, _ in CONTEXTS) for register in (0, 1))


@lru_cache(maxsize=65536)
def lookup(mask, first, second, third):
    signal = 0
    while mask:
        flag = mask & -mask
        index = flag.bit_length() - 1
        signal |= ((first if index & 4 else ~first)
                   & (second if index & 2 else ~second)
                   & (third if index & 1 else ~third))
        mask ^= flag
    return signal & WIDTH


def execute(genome, observe=True, invert_gate=None):
    registers, gates = genome
    values = [*acquired(registers, observe), ACTION, TARGET]
    for index, (wires, mask) in enumerate(gates):
        value = lookup(mask, *(values[wire] for wire in wires))
        values.append(value ^ WIDTH if index == invert_gate else value)
    return values[4:]


@lru_cache(maxsize=65536)
def support(mask):
    return tuple(offset for offset, step in enumerate((4, 2, 1))
                 if any((mask >> index ^ mask >> (index ^ step)) & 1 for index in range(8)))


def live_gates(genome):
    _, gates = genome
    pending = [len(gates) - 1]
    live = set()
    while pending:
        stage = pending.pop()
        if stage in live:
            continue
        live.add(stage)
        wires, mask = gates[stage]
        pending.extend(wires[index] - 4 for index in support(mask) if wires[index] >= 4)
    return len(live)


def reward(genome, observe):
    decision = execute(genome, observe)[-1]
    return len(CONTEXTS) - (PHYSICAL ^ decision ^ TARGET).bit_count()


def assay(genome, observe=True):
    signals = execute(genome, observe)
    return [
        {"gate": gate, "inverted_encoding": value != PHYSICAL}
        for gate, value in enumerate(signals[:-1])
        if value in (PHYSICAL, PHYSICAL ^ WIDTH)
        and (execute(genome, observe, invert_gate=gate)[-1] ^ signals[-1]) == WIDTH
    ]


def mutate(genome, random):
    registers, gates = genome
    position = random.randrange(2 + 2 * len(gates))
    if position < 2:
        alternatives = [value for value in range(8) if value != registers[position]]
        updated = list(registers)
        updated[position] = random.choice(alternatives)
        return tuple(updated), gates
    index, locus = divmod(position - 2, 2)
    wires, mask = gates[index]
    if locus == 0:
        wires = random.choice([choice for choice in WIRES[index] if choice != wires])
    elif random.randrange(8) == 0:
        mask = random.choice([value for value in range(256) if value != mask])
    else:
        mask ^= 1 << random.randrange(8)
    updated = list(gates)
    updated[index] = wires, mask
    return registers, tuple(updated)


@dataclass
class Individual:
    genome: tuple
    reward: int
    rank: tuple[int, int]
    evaluation: int
    parent: "Individual | None"


def evolution(settings, arm, seed, *, observer=None):
    random = Random(seed)
    observe = arm != "ablated"
    compact = arm == "compact"
    neutral = arm == "neutral"

    def individual(genome, evaluation, parent):
        score = reward(genome, observe)
        rank = (0 if neutral else score, -live_gates(genome) if compact else 0)
        return Individual(genome, score, rank, evaluation, parent)

    blank = individual(SEED, 0, None)
    population = [blank] * settings["population"]
    perfect = {}
    best = blank
    milestones = [[0, best.reward]]
    slots = range(len(population))
    for index in range(1, settings["evaluations_per_seed"] + 1):
        parents = random.sample(slots, settings["tournament"])
        replacements = random.sample(slots, settings["tournament"])
        parent_slot = max(parents, key=lambda slot: population[slot].rank)
        parent = population[parent_slot]
        replacement = min(replacements, key=lambda slot: population[slot].rank)
        child = individual(mutate(parent.genome, random), index, parent)
        incumbent = population[replacement]
        accepted = child.rank >= incumbent.rank
        if accepted:
            population[replacement] = child
        if observer is not None:
            observer({
                "evaluation": index,
                "parent_tournament": parents,
                "replacement_tournament": replacements,
                "parent_slot": parent_slot,
                "parent_birth": parent.evaluation,
                "replacement_slot": replacement,
                "incumbent_birth": incumbent.evaluation,
                "genome": child.genome,
                "physical_reward": child.reward,
                "live_gates": live_gates(child.genome),
                "rank": child.rank,
                "accepted": accepted,
            })
        if child.reward > best.reward:
            milestones.append([index, child.reward])
            best = child
        if child.reward == len(CONTEXTS):
            perfect.setdefault(child.genome, child)

    predictors = 0
    witness = None
    for genome, first in perfect.items():
        if assay(genome, observe):
            predictors += 1
            if witness is None:
                witness = first

    def evidence(member):
        return {"genome": member.genome, "reward": member.reward, "evaluation": member.evaluation,
                "live_gates": live_gates(member.genome), "predictive_gates": assay(member.genome, observe)}

    lineage = []
    while witness is not None:
        lineage.append({"genome": witness.genome, "evaluation": witness.evaluation,
                        "reward": witness.reward})
        witness = witness.parent
    champion = max(population, key=lambda member: member.rank) if not neutral else max(
        population, key=lambda member: member.reward
    )
    return {"arm": arm, "seed": seed, "best": evidence(best), "final": evidence(champion),
            "milestones": milestones, "perfect_variants": len(perfect),
            "predictive_perfect_variants": predictors, "first_predictor_lineage": lineage[::-1]}


def lut(wires, function):
    return wires, packed(function(*bits) for bits in product((0, 1), repeat=3))


def witnesses():
    memory_wires = (4, 6)  # older pulse moves to m0; newer pulse is held in m1
    return {
        "factorized": (memory_wires, (
            lut((0, 1, 2), lambda old, new, action: new if action else old),
            ((0, 1, 2), 0),
            lut((0, 3, 4), lambda _, target, prediction: target ^ prediction),
        )),
        "direct": (memory_wires, (
            lut((0, 1, 3), lambda old, _, target: old ^ target),
            lut((0, 1, 3), lambda _, new, target: new ^ target),
            lut((2, 4, 5), lambda action, old, new: new if action else old),
        )),
        "compact_direct": (memory_wires, (
            lut((0, 2, 3), lambda old, action, target: target ^ (old if action == 0 else 0)),
            ((0, 1, 2), 0),
            lut((1, 2, 4), lambda new, action, signal: signal ^ (action & new)),
        )),
    }


def minimal_circuits():
    """Count perfect two-gate circuits by forcing entries of the final LUT."""
    result = Counter(perfect=0, predictive=0)
    registers = (4, 6)
    base = [*acquired(registers, True), ACTION, TARGET]
    required = PHYSICAL ^ TARGET
    for wires, mask in product(WIRES[0], range(256)):
        signal = lookup(mask, *(base[wire] for wire in wires))
        values = [*base, signal]
        for final_wires in WIRES[1]:
            needed = {}
            for index in range(len(CONTEXTS)):
                address = 0
                for wire in final_wires:
                    address = (address << 1) | (values[wire] >> index & 1)
                desired = required >> index & 1
                if address in needed and needed[address] != desired:
                    break
                needed[address] = desired
            else:
                unknown = tuple(address for address in range(8) if address not in needed)
                for fill in product((0, 1), repeat=len(unknown)):
                    final_mask = sum(bit << address for address, bit in needed.items())
                    final_mask |= sum(bit << address for address, bit in zip(unknown, fill))
                    genome = registers, ((wires, mask), (final_wires, final_mask))
                    result["perfect"] += 1
                    result["predictive"] += bool(assay(genome))
    result["without_predictive_gate"] = result["perfect"] - result["predictive"]
    return dict(result)


def bottleneck():
    """One pre-goal bit and a router whose only other input is the target."""
    counts = Counter(examined=0, perfect=0, predictive=0)
    base = [*acquired((4, 6), True), ACTION]
    for mask in range(256):
        signal = lookup(mask, *base)
        for router in range(16):
            command = lookup(router * 17, 0, signal, TARGET)
            counts["examined"] += 1
            if command == PHYSICAL ^ TARGET:
                counts["perfect"] += 1
                counts["predictive"] += signal in (PHYSICAL, PHYSICAL ^ WIDTH)
    return dict(counts)


def summary(runs):
    result = {}
    for arm in dict.fromkeys(row["arm"] for row in runs):
        rows = [row for row in runs if row["arm"] == arm]
        result[arm] = {
            "runs": len(rows),
            "perfect_reached": sum(row["perfect_variants"] > 0 for row in rows),
            "predictor_reached": sum(row["predictive_perfect_variants"] > 0 for row in rows),
            "final_predictor": sum(
                row["final"]["reward"] == len(CONTEXTS) and bool(row["final"]["predictive_gates"])
                for row in rows
            ),
            "perfect_without_predictor_reached": sum(
                row["perfect_variants"] > row["predictive_perfect_variants"] for row in rows
            ),
            "best_score_histogram": dict(sorted(Counter(str(row["best"]["reward"]) for row in rows).items())),
        }
    return result


def generate_origin_report():
    plan = read_report(PLAN)
    settings = plan["selection"]
    runs = [evolution(settings, arm, seed) for arm in settings["arms"]
            for seed in range(settings["seeds"])]
    return {
        "version": plan["version"], "study": "origin", "preregistration": sha256(PLAN.read_bytes()).hexdigest(),
        "memory": {"examined": 64, "injective": sum(
            len({memory(registers, world) for world in WORLDS}) == len(WORLDS)
            for registers in product(range(8), repeat=2)
        )},
        "witnesses": {name: {"genome": genome, "reward": reward(genome, True),
                             "live_gates": live_gates(genome), "predictive_gates": assay(genome)}
                      for name, genome in witnesses().items()},
        "two_gates": minimal_circuits(), "bottleneck": bottleneck(),
        "runs": runs, "summary": summary(runs),
    }


def verify_origin_report(report):
    from .origin_reference import audit

    audit(report, read_report(PLAN))
    expected = json.loads(json.dumps(generate_origin_report()))
    check_replay(report, expected, "origin report")
    return len(expected["runs"])
