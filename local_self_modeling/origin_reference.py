"""Scalar physical rollouts and independent circuit counts for the origin study."""

from itertools import combinations, product

from .evidence import EvidenceError, check_replay


BITS = (0, 1)
WORLDS = tuple(product(BITS, repeat=2))


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def register_state(wires, pulses):
    cells = [0, 0]
    for bit in pulses:
        sources = {0: 0, 1: 1, 2: cells[0], 3: 1 - cells[0],
                   4: cells[1], 5: 1 - cells[1], 6: bit, 7: 1 - bit}
        cells = [sources[wire] for wire in wires]
    return tuple(cells)


def run_circuit(genome, pulses, actuator, goal, override=None):
    registers, gates = genome
    values = [*register_state(registers, pulses), actuator, goal]
    for gate, (input_ports, rule) in enumerate(gates):
        a, b, c = (values[port] for port in input_ports)
        signal = rule // 2**(4 * a + 2 * b + c) % 2
        if gate == override:
            signal = 1 - signal
        values.append(signal)
    return values[4:]


def rollout(genome, observe):
    total = 0
    candidates = [{False, True} for _ in genome[1][:-1]]
    for actual, actuator, goal in product(WORLDS, BITS, BITS):
        pulses = actual if observe else (0, 0)
        signals = run_circuit(genome, pulses, actuator, goal)
        effect = actual[actuator]
        total += (effect != signals[-1]) == bool(goal)
        for gate, possibilities in enumerate(candidates):
            possibilities.intersection_update({signals[gate] != effect})
            if possibilities and run_circuit(genome, pulses, actuator, goal, override=gate)[-1] == signals[-1]:
                possibilities.clear()
    return total, [{"gate": gate, "inverted_encoding": next(iter(remaining))}
                   for gate, remaining in enumerate(candidates) if remaining]


def fit_truth_table(addresses):
    zeros, ones = set(), set()
    for address, expected in addresses:
        (ones if expected else zeros).add(tuple(address))
    if zeros & ones:
        return 0
    return 2**(8 - len(zeros | ones))


def count_two_gates():
    inputs = list(product(BITS, repeat=4))
    truth = [signals[signals[2]] for signals in inputs]
    desired = [effect ^ signals[3] for signals, effect in zip(inputs, truth)]
    perfect, predictive = 0, 0
    for wires in combinations(range(4), 3):
        for mask in product(BITS, repeat=8):
            internal = [mask[sum(row[index] << (2 - offset)
                                 for offset, index in enumerate(wires))] for row in inputs]
            has_prediction = len({effect != value for effect, value in zip(truth, internal)}) == 1
            for output in combinations(range(5), 3):
                normal = [(tuple((*row, value)[index] for index in output), expect)
                          for row, value, expect in zip(inputs, internal, desired)]
                perfect += fit_truth_table(normal)
                if has_prediction:
                    flipped = [(tuple((*row, 1 - value)[index] for index in output), 1 - expect)
                               for row, value, expect in zip(inputs, internal, desired)]
                    predictive += fit_truth_table([*normal, *flipped])
    return {"perfect": perfect, "predictive": predictive,
            "without_predictive_gate": perfect - predictive}


def count_bottleneck():
    # The two codewords must distinguish both effects. Assign one polarity,
    # then the effect and goal determine all four entries of the final router.
    return {"examined": 2**8 * 2**4, "perfect": 2, "predictive": 2}


def check_lineage(lineage, observe):
    if not lineage:
        return
    require(lineage[0]["evaluation"] == 0 and lineage[0]["genome"][0] == [0, 0]
            and all(rule == 0 for _, rule in lineage[0]["genome"][1]),
            "a reported lineage did not start from the blank controller")
    for entry in lineage:
        genotype = entry["genome"]
        score, _ = rollout(genotype, observe)
        check_replay(entry["reward"], score, "lineage physical outcome")
    for original, mutant in zip(lineage, lineage[1:]):
        registers, gates = original["genome"]
        next_registers, next_gates = mutant["genome"]
        flattened = [*registers, *(locus for gate in gates for locus in gate)]
        updated = [*next_registers, *(locus for gate in next_gates for locus in gate)]
        require(sum(a != b for a, b in zip(flattened, updated)) == 1,
                "a lineage step changed more than one declared locus")
        require(mutant["evaluation"] > original["evaluation"], "lineage order is invalid")
    final_score, assay = rollout(lineage[-1]["genome"], observe)
    require(final_score == 16 and assay, "the lineage did not end at a causal predictor")


def audit(report, plan):
    selections = plan["selection"]
    contexts = [(arm, seed) for arm in selections["arms"] for seed in range(selections["seeds"])]
    check_replay([(row["arm"], row["seed"]) for row in report["runs"]], contexts, "origin run matrix")
    injective = sum(len({register_state(wires, world) for world in WORLDS}) == 4
                    for wires in product(range(8), repeat=2))
    check_replay(report["memory"], {"examined": 64, "injective": injective}, "register census")
    check_replay(report["two_gates"], count_two_gates(), "two-gate census")
    check_replay(report["bottleneck"], count_bottleneck(), "one-bit bottleneck census")
    for name, witness in report["witnesses"].items():
        score, predictions = rollout(witness["genome"], True)
        require(score == 16 and bool(predictions) == (name == "factorized"),
                "explicit witness does not separate the two mechanisms")
        check_replay(witness["predictive_gates"], predictions, "witness assay")
    for row in report["runs"]:
        observe = row["arm"] != "ablated"
        for output in (row["best"], row["final"]):
            score, predictions = rollout(output["genome"], observe)
            check_replay(output["reward"], score, "independent physical outcomes")
            check_replay(output["predictive_gates"], predictions, "independent predictor assay")
        if not observe:
            require(row["best"]["reward"] == 8, "ablated sensor supplied body information")
        require(bool(row["first_predictor_lineage"]) == bool(row["predictive_perfect_variants"]),
                "a found predictor has no lineage")
        check_lineage(row["first_predictor_lineage"], observe)
