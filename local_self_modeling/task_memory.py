"""Synthesize a finite memory controller using only probe observations."""

from .task_formation import synthesize


def first_unresolved(task, decisions, updates, horizon):
    """Follow each real start until a table entry is required or a contract fails."""
    endings = {}
    for initial in sorted(task.plant.initial):
        state, memory, steps = initial, 0, 0
        visited = set()
        while True:
            if (state, memory) in visited:
                return None
            visited.add((state, memory))
            if memory not in decisions:
                return "decision", memory
            probe = decisions[memory]
            if probe is None:
                reached = endings.setdefault(memory, set())
                reached.add(state)
                if not task.ready(frozenset(reached), task.goals):
                    return None
                break
            if horizon is not None and steps >= horizon:
                return None
            observation, after = task.plant.transitions[state][probe]
            entry = memory, observation
            if entry not in updates:
                return "update", entry
            state, memory = after, updates[entry]
            steps += 1
    return "complete", endings


def table(task, decisions, updates, endings):
    rows = []
    for memory in range(len(decisions)):
        probe = decisions[memory]
        if probe is None:
            model = {goal: task.common(frozenset(endings[memory]), goal)[0] for goal in task.goals}
            rows.append({"probe": None, "updates": [], "model": model})
        else:
            transfers = [[symbol, target] for (source, symbol), target in sorted(updates.items()) if source == memory]
            rows.append({"probe": task.plant.actions[probe], "updates": transfers, "model": None})
    return rows


def synthesize_bounded(task, capacity, horizon=None):
    """Return a witness and the number of reachable partial tables examined."""
    if type(capacity) is not int or capacity < 1:
        raise ValueError("memory capacity must be a positive integer")
    if horizon is not None and (type(horizon) is not int or horizon < 0):
        raise ValueError("probe deadline must be a nonnegative integer or null")
    pending = [({}, {}, 1)]
    examined = 0
    while pending:
        decisions, updates, introduced = pending.pop()
        request = first_unresolved(task, decisions, updates, horizon)
        examined += 1
        if request is None:
            continue
        kind, entry = request
        if kind == "complete":
            return table(task, decisions, updates, entry), examined
        if kind == "decision":
            moves = (None, *range(len(task.plant.actions)))
            pending.extend(({**decisions, entry: move}, updates, introduced) for move in reversed(moves))
        else:
            # The next new state gets the next name; unused names are interchangeable.
            targets = range(min(introduced + 1, capacity))
            pending.extend((decisions, {**updates, entry: target}, max(introduced, target + 1))
                           for target in reversed(targets))
    return None, examined


def minimum_memory(task, horizon=None, *, formation=None):
    """Minimize state count, optionally requiring formation by a probe deadline."""
    if horizon is not None and (type(horizon) is not int or horizon < 0):
        raise ValueError("probe deadline must be a nonnegative integer or null")
    formation = synthesize(task) if formation is None else formation
    rank = formation["initial_rank"]
    if rank is None or (horizon is not None and rank > horizon):
        return {"memory": None, "controller": None, "search": []}
    upper = sum(row["rank"] is not None for row in formation["states"])
    counts = []
    for capacity in range(1, upper + 1):
        controller, examined = synthesize_bounded(task, capacity, horizon)
        counts.append(examined)
        if controller is not None:
            return {"memory": len(controller), "controller": controller, "search": counts}
    raise ValueError("the winning belief policy must fit its own state-count bound")
