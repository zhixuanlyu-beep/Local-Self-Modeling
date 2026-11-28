"""Exact prediction from a frozen memory over a finite deterministic body."""

from collections import deque
from itertools import combinations

from .diagnosis import rank_graph, reachable_beliefs
from .evidence import check_replay
from .task_formation import reference_beliefs
from .task_sequence import certificate_rows, follow, verify_ranks


def predictive_partitions(task):
    """Return the receipt equivalences at depths zero through stabilization."""
    states = sorted(task.transitions)
    levels = [dict.fromkeys(states, 0)]
    while True:
        previous = levels[-1]
        refined = refine_receipt_classes(((state, task.transitions[state]) for state in states), previous)
        if refined == previous:
            return levels
        levels.append(refined)


def refine_receipt_classes(rows, previous):
    classes, refined = {}, {}
    for state, row in rows:
        signature = tuple((signal, previous[after]) for signal, after in row)
        refined[state] = classes.setdefault(signature, len(classes))
    return refined


def ready(classes, belief):
    return len({classes[state] for state in belief}) == 1


def synthesize_prediction(task):
    """Give bounded and unrestricted preparation certificates and a receipt machine."""
    levels = predictive_partitions(task)
    stable = levels[-1]
    machine = [None] * len(set(stable.values()))
    for state, memory in stable.items():
        machine[memory] = [(signal, stable[after]) for signal, after in task.transitions[state]]

    graph = reachable_beliefs(task.probes)
    preparation = []
    for classes in levels:
        ranks, selected = rank_graph(graph, lambda belief: ready(classes, belief))
        preparation.append({"initial_rank": ranks.get(task.probes.initial),
                            "states": certificate_rows(graph, task.probes.actions, ranks, selected)})
    return {"partitions": levels, "machine": machine, "preparation": preparation}


def separating_word(task, left, right):
    return shortest_receipt_difference(task.commands, task.transitions, left, task.transitions, right)


def shortest_receipt_difference(commands, left_transitions, left, right_transitions, right):
    """Find a shortest disagreement by traversing the ordered state-pair graph."""
    pending = deque([(left, right, ())])
    seen = {(left, right)}
    while pending:
        left, right, prefix = pending.popleft()
        for i, command in enumerate(commands):
            left_signal, left_after = left_transitions[left][i]
            right_signal, right_after = right_transitions[right][i]
            if left_signal != right_signal:
                return (*prefix, command)
            pair = left_after, right_after
            if pair not in seen:
                seen.add(pair)
                pending.append((*pair, (*prefix, command)))
    return None


def verify_prediction(task, certificate):
    """Check every partition by a different algorithm and verify preparation ranks."""
    states = sorted(task.transitions)
    witnesses = {(left, right): separating_word(task, left, right) for left, right in combinations(states, 2)}
    depth = max((len(word) for word in witnesses.values() if word is not None), default=0)
    levels = certificate["partitions"]
    check_replay(len(levels), depth + 1, "exact stabilization depth")
    for horizon, classes in enumerate(levels):
        check_replay(sorted(classes), states, "all and only declared states")
        check_replay(sorted(set(classes.values())), list(range(len(set(classes.values())))), "contiguous memory codes")
        for (left, right), word in witnesses.items():
            check_replay(classes[left] == classes[right], word is None or len(word) > horizon,
                         "agreement exactly through the queried horizon")

    stable, machine = levels[-1], certificate["machine"]
    check_replay(len(machine), len(set(stable.values())), "one machine row per stable class")
    for state in states:
        expected = [(signal, stable[after]) for signal, after in task.transitions[state]]
        check_replay([tuple(pair) for pair in machine[stable[state]]], expected, "receipt and successor commute")

    graph = reference_beliefs(task.probes, (task.probes.initial,))
    preparation = certificate["preparation"]
    check_replay(len(preparation), len(levels), "preparation checked at every depth")
    for classes, row in zip(levels, preparation):
        ranks = verify_ranks(graph, row["states"], lambda belief: ready(classes, belief))
        check_replay(row["initial_rank"], ranks[task.probes.initial], "exact adaptive preparation bound")
    return witnesses


def partition_index(certificate, horizon):
    if type(horizon) is not int or horizon < 0:
        raise ValueError("prediction horizon must be a nonnegative integer")
    return min(horizon, len(certificate["partitions"]) - 1)


def prepare_prediction(task, certificate, horizon, probe):
    """Form a code using probes only. Larger horizons use the stable class."""
    level = partition_index(certificate, horizon)
    rows = certificate["preparation"][level]["states"]
    belief, trace = follow(task.probes, rows, task.probes.initial, probe)
    classes = certificate["partitions"][level]
    return classes[min(belief)], belief, trace


def predict_receipts(commands, machine, memory, word):
    """Predict without reading or modifying the physical state."""
    result = []
    for command in word:
        signal, memory = machine[memory][commands.index(command)]
        result.append(signal)
    return result


def predict_frozen(commands, certificate, horizon, memory, word):
    """Decode a horizon-specific memory. The stable code supports arbitrary words."""
    level = partition_index(certificate, horizon)
    stable = certificate["partitions"][-1]
    if level == len(certificate["partitions"]) - 1:
        return predict_receipts(commands, certificate["machine"], memory, word)
    if len(word) > horizon:
        raise ValueError("command word exceeds the frozen memory's prediction horizon")
    classes = certificate["partitions"][level]
    representative = min(state for state, code in classes.items() if code == memory)
    return predict_receipts(commands, certificate["machine"], stable[representative], word)
