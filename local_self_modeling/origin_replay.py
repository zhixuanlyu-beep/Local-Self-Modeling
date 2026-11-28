"""Independent replay of sampling, physical reward, replacement and ancestry."""

from functools import lru_cache
from itertools import combinations, product
from random import Random

from .origin_reference import BITS, WORLDS, register_state, rollout


CONTEXTS = tuple(product(WORLDS, BITS, BITS))
INPUT_TRIPLES = tuple(tuple(combinations(range(4 + stage), 3)) for stage in range(3))
BLANK = ((0, 0), tuple(((0, 1, 2), 0) for _ in range(3)))


@lru_cache(maxsize=128)
def input_columns(registers, observe):
    return tuple(zip(*(
        (*register_state(registers, world if observe else (0, 0)), actuator, goal)
        for world, actuator, goal in CONTEXTS
    )))


@lru_cache(maxsize=65536)
def truth_column(rule, first, second, third):
    return tuple(rule >> (4 * a + 2 * b + c) & 1 for a, b, c in zip(first, second, third))


@lru_cache(maxsize=65536)
def physical_reward(genome, observe):
    registers, circuit = genome
    columns = list(input_columns(registers, observe))
    for inputs, rule in circuit:
        columns.append(truth_column(rule, *(columns[port] for port in inputs)))
    return sum((world[actuator] ^ command) == target
               for (world, actuator, target), command in zip(CONTEXTS, columns[-1]))


@lru_cache(maxsize=256)
def essential_inputs(rule):
    truth = {bits: rule >> (4 * bits[0] + 2 * bits[1] + bits[2]) & 1
             for bits in product(BITS, repeat=3)}
    return tuple(
        port for port in range(3)
        if any(truth[bits] != truth[bits[:port] + (1 - bits[port],) + bits[port + 1:]]
               for bits in truth)
    )


@lru_cache(maxsize=65536)
def causal_cone_size(circuit):
    # Traversal in reverse topological order counts each referenced gate once.
    activated = {len(circuit) - 1}
    for index in reversed(range(len(circuit))):
        if index in activated:
            inputs, rule = circuit[index]
            activated.update(inputs[port] - 4 for port in essential_inputs(rule) if inputs[port] >= 4)
    return len(activated)


def draw_other(random, current, size):
    raw = random.randrange(size - 1)
    return raw + (raw >= current)


def rewrite(genome, random):
    registers, circuit = genome
    loci = [*registers, *(value for gate in circuit for value in gate)]
    location = random.randrange(len(loci))
    if location < 2:
        loci[location] = draw_other(random, loci[location], 8)
    elif location % 2 == 0:
        options = INPUT_TRIPLES[(location - 2) // 2]
        position = options.index(loci[location])
        loci[location] = options[draw_other(random, position, len(options))]
    elif random.randrange(8) == 0:
        loci[location] = draw_other(random, loci[location], 256)
    else:
        loci[location] ^= 1 << random.randrange(8)
    return tuple(loci[:2]), tuple(zip(loci[2::2], loci[3::2]))


def replay(settings, arm, seed, *, observer):
    rng = Random(seed)
    observe = arm != "ablated"

    def measure(genome):
        reward = physical_reward(genome, observe)
        live = causal_cone_size(genome[1])
        rank = (0 if arm == "neutral" else reward, -live if arm == "compact" else 0)
        return reward, live, rank

    size = settings["population"]
    tournament = settings["tournament"]
    values = [(BLANK, *measure(BLANK), None)]
    population = [0] * size
    milestones = [[0, values[0][1]]]
    best = 0
    perfect = {}
    for index in range(1, settings["evaluations_per_seed"] + 1):
        parents = rng.sample(range(size), tournament)
        replacements = rng.sample(range(size), tournament)
        parent_slot = sorted(parents, key=lambda slot: values[population[slot]][3], reverse=True)[0]
        replacement_slot = sorted(replacements, key=lambda slot: values[population[slot]][3])[0]
        parent_birth = population[parent_slot]
        incumbent_birth = population[replacement_slot]
        genome = rewrite(values[parent_birth][0], rng)
        reward, live, rank = measure(genome)
        values.append((genome, reward, live, rank, parent_birth))
        accepted = not rank < values[incumbent_birth][3]
        if accepted:
            population[replacement_slot] = index
        observer({
            "evaluation": index, "parent_tournament": parents, "replacement_tournament": replacements,
            "parent_slot": parent_slot, "parent_birth": parent_birth,
            "replacement_slot": replacement_slot, "incumbent_birth": incumbent_birth,
            "genome": genome, "physical_reward": reward, "live_gates": live,
            "rank": rank, "accepted": accepted,
        })
        if reward > values[best][1]:
            best = index
            milestones.append([index, reward])
        if reward == len(CONTEXTS) and genome not in perfect:
            perfect[genome] = index

    predictors = [index for genome, index in perfect.items() if rollout(genome, observe)[1]]
    lineage = []
    pointer = next(iter(predictors), None)
    while pointer is not None:
        genome, reward, _, _, parent = values[pointer]
        lineage.append({"genome": genome, "reward": reward, "evaluation": pointer})
        pointer = parent

    def describe(index):
        genome, reward, live, _, _ = values[index]
        return {"genome": genome, "reward": reward, "evaluation": index,
                "live_gates": live, "predictive_gates": rollout(genome, observe)[1]}

    key_index = 1 if arm == "neutral" else 3
    final = sorted(population, key=lambda index: values[index][key_index], reverse=True)[0]
    return {
        "arm": arm, "seed": seed, "best": describe(best), "final": describe(final),
        "milestones": milestones, "perfect_variants": len(perfect),
        "predictive_perfect_variants": len(predictors), "first_predictor_lineage": lineage[::-1],
    }
