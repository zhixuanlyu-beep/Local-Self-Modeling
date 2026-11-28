"""Independent product-graph replay and exhaustive total-machine lower bounds."""

from collections import defaultdict, deque
from itertools import product

from .evidence import EvidenceError, check_replay


def verify_controller(task, controller, horizon=None):
    actions = []
    destinations = []
    for row in controller:
        move, model = row["probe"], row["model"]
        if move is None:
            if type(model) is not dict or set(model) != set(task.goals) or not all(
                    command in task.commands for command in model.values()):
                raise EvidenceError("a stopped controller must have one legal command per goal")
            check_replay(row["updates"], [], "terminal memory has no probe updates")
        else:
            check_replay(model, None, "probe row has no terminal readout")
        actions.append(None if move is None else task.plant.actions.index(move))
        mapping = dict(row["updates"])
        if len(mapping) != len(row["updates"]) or any(type(signal) is not int or type(target) is not int or
                                                        not 0 <= target < len(controller)
                                                        for signal, target in mapping.items()):
            raise EvidenceError("invalid observation-to-memory update")
        destinations.append(mapping)

    if not controller:
        raise EvidenceError("controller lacks its initial memory state")
    starting = [(state, 0) for state in sorted(task.plant.initial)]
    pending = list(starting)
    edges, parents, terminals = {}, defaultdict(list), {}
    while pending:
        pair = pending.pop()
        if pair in edges:
            continue
        state, memory = pair
        action = actions[memory]
        if action is None:
            for goal, command in controller[memory]["model"].items():
                index = task.commands.index(command)
                check_replay(task.outcomes[state][index], goal, "late goal succeeds at product terminal")
            edges[pair] = None
            terminals[pair] = 0
        else:
            seen, after = task.plant.transitions[state][action]
            if seen not in destinations[memory]:
                raise EvidenceError("reachable observation lacks a memory update")
            successor = after, destinations[memory][seen]
            edges[pair] = successor
            parents[successor].append(pair)
            pending.append(successor)

    depths = terminals.copy()
    frontier = deque(terminals)
    while frontier:
        child = frontier.popleft()
        for parent in parents[child]:
            depths[parent] = depths[child] + 1
            frontier.append(parent)
    if len(depths) != len(edges):
        raise EvidenceError("a reachable plant-memory pair cycles")
    worst = max(depths[initial] for initial in starting)
    if horizon is not None and worst > horizon:
        raise EvidenceError("controller misses the probe deadline")
    return {"worst_probes": worst, "product_states": len(edges),
            "used_memory": len({memory for _, memory in edges}),
            "initial_depths": {state: depths[state, 0] for state, _ in starting}}


def _physical_rows(task):
    states = {state: index for index, state in enumerate(sorted(task.plant.transitions))}
    alphabets = [sorted({row[probe][0] for row in task.plant.transitions.values()})
                 for probe in range(len(task.plant.actions))]
    transitions = [tuple((alphabet.index(signal), states[after])
                         for alphabet, (signal, after) in zip(alphabets, task.plant.transitions[state]))
                   for state in states]
    masks = [tuple(sum(1 << i for i, outcome in enumerate(task.outcomes[state]) if outcome == goal)
                   for goal in task.goals) for state in states]
    return [states[state] for state in sorted(task.plant.initial)], transitions, masks, [len(a) for a in alphabets]


def _known_product(starts, transitions, masks, size, probes, offsets, links, horizon):
    """Inspect all known edges at once. Unknown updates terminate the partial graph."""
    pending = [state * size for state in starts]
    edges, parents, depths, stops = {}, defaultdict(list), {}, {}
    next_slot = None
    while pending:
        cell = pending.pop()
        if cell in edges:
            continue
        hidden, memory = divmod(cell, size)
        if memory >= len(probes):
            old = stops.get(memory, masks[hidden])
            common = tuple(a & b for a, b in zip(old, masks[hidden]))
            if not all(common):
                return False
            stops[memory] = common
            edges[cell] = None
            depths[cell] = 0
            continue
        symbol, after = transitions[hidden][probes[memory]]
        slot = offsets[memory] + symbol
        if slot not in links:
            next_slot = slot if next_slot is None else min(next_slot, slot)
            edges[cell] = None
            depths[cell] = 1  # Using this undefined edge requires at least one probe.
            continue
        child = after * size + links[slot]
        edges[cell] = child
        parents[child].append(cell)
        pending.append(child)

    frontier = list(depths)
    while frontier:
        child = frontier.pop()
        for parent in parents[child]:
            depths[parent] = depths[child] + 1
            frontier.append(parent)
    if len(depths) != len(edges):
        return False  # A fully assigned, reachable cycle cannot be repaired by filling other slots.
    if horizon is not None and max(depths[state * size] for state in starts) > horizon:
        return False
    return True if next_slot is None else next_slot


def total_machine_exists(task, size, horizon=None):
    """Cover the total-table space with disjoint assignments to reachable slots."""
    starts, transitions, masks, alphabets = _physical_rows(task)
    checked = 1  # An initially stopped machine can ignore every other row.
    if _known_product(starts, transitions, masks, size, (), (), {}, horizon) is True:
        return True, checked
    for count in range(1, size):
        for probes in product(range(len(alphabets)), repeat=count):
            offsets = []
            length = 0
            for probe in probes:
                offsets.append(length)
                length += alphabets[probe]
            pending = [{}]
            while pending:
                links = pending.pop()
                status = _known_product(starts, transitions, masks, size, probes, offsets, links, horizon)
                if status is True:
                    return True, checked + 1
                if status is False:
                    # Every completion of this disjoint prefix fails for the same reason.
                    checked += size ** (length - len(links))
                else:
                    pending.extend({**links, status: memory} for memory in reversed(range(size)))
    row_choices = sum(size ** width for width in alphabets)
    expected = sum(row_choices ** count for count in range(size))
    check_replay(checked, expected, "complete partition of all action-labeled update tables")
    return False, checked
