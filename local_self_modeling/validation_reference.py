"""Reference checks using explicit worlds and transcripts, apart from graph execution."""

from bisect import bisect_right
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from random import Random

from .evidence import EvidenceError, check_replay


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def reference_messages(case):
    kind, world, _, repeats, _, _, flipped, erased, _, control = case
    truth = tuple(world)
    if kind == "boundary":
        truth = (int(world[1] or (world[0] and world[2])),)
    messages = []
    for index, key in enumerate(key for key in range(len(truth)) for _ in range(repeats)):
        symbol = truth[key] ^ (index == flipped)
        if index == erased or control == "blocked_observation":
            symbol = None
        messages.append((key, symbol))
    return truth, messages


def replay_records(messages, trace, schedule, grow=True):
    positions = dict.fromkeys(range(len(messages)), -1)
    counts = defaultdict(Counter)
    random = Random(int(schedule.partition(":")[2])) if schedule.startswith("seed:") else None
    require(type(trace) is list and trace and type(trace[-1]) is int and trace[-1] == -1,
            "missing readiness event")
    for token in trace[:-1]:
        require(type(token) is int and token in positions, "inactive observation token")
        if schedule != "any":
            enabled = list(positions)
            expected = (random.choice(enabled) if random is not None
                        else enabled[0] if schedule == "fifo" else enabled[-1])
            require(token == expected, "wrong token for declared schedule")
        keys = sorted(counts)
        neighbor = bisect_right(keys, positions[token])
        key, symbol = messages[token]
        if neighbor < len(keys) and keys[neighbor] < key:
            positions[token] = keys[neighbor]
        else:
            if grow:
                counts[key][symbol] += 1
            del positions[token]
    require(not positions, "readiness before all messages are acknowledged")
    return [[key, counts[key][0], counts[key][1], counts[key][None]] for key in sorted(counts)]


def possible_worlds(messages, keys, flips, erasures, grow):
    if not grow:
        messages = []
    if sum(symbol is None for _, symbol in messages) > erasures:
        return []
    return [
        vector for vector in product((0, 1), repeat=keys)
        if sum(symbol is not None and symbol != vector[key] for key, symbol in messages) <= flips
    ]


def direct_word(table, state, word):
    for action in word:
        state = table[(state << 1) | action]
        if state is None:
            return None
    return state


def robust_control(candidates, initial):
    if not candidates:
        return False
    goal = 1 - initial
    for first in (0, 1):
        groups = defaultdict(list)
        for table in candidates:
            groups[table[initial * 2 + first]].append(table)
        if all(any(all(table[state * 2 + second] == goal for table in group)
                       for second in (0, 1)) for state, group in groups.items()):
            return True
    return False


def audit_trial(entry, identity):
    require(set(entry) == {"case", "trace", "records", "model", "predictions", "control"},
            "unexpected or missing trial fields")
    check_replay(entry["case"], identity, "trial identity")
    kind, world, initial, _, flips, erasures, _, _, schedule, control = identity
    truth, messages = reference_messages(identity)
    grow = control != "no_growth"
    counts = replay_records(messages, entry["trace"], schedule, grow)
    check_replay(entry["records"], counts, "record chain")
    candidates = possible_worlds(messages, len(truth), flips, erasures, grow)
    model = []
    for key in range(len(truth)):
        options = {candidate[key] for candidate in candidates}
        model.append(options.pop() if len(options) == 1 else None)
    check_replay(entry["model"], model, "decoded model")
    require(all(bit is None or bit == current for bit, current in zip(model, truth)),
            "a definite model entry disagrees with the true world")
    if kind != "transition":
        check_replay(entry["predictions"], None, "non-transition predictions")
        check_replay(entry["control"], None, "non-transition control")
        return candidates, None

    words = [word for length in (2, 3, 4) for word in product((0, 1), repeat=length)]
    values = [direct_word(model, state, word) for state in (0, 1) for word in words]
    expected = [direct_word(truth, state, word) for state in (0, 1) for word in words]
    require(all(value is None or value == target for value, target in zip(values, expected)),
            "a definite prediction disagrees with an unseen execution")
    check_replay(entry["predictions"], "".join("?" if bit is None else str(bit) for bit in values),
                 "held-out predictions")
    controller = [1 - bit for bit in truth] if control == "swapped_model" else model
    state = initial
    actions, states = [], [state]
    for length in (2, 1):
        winning = [word for word in product((0, 1), repeat=length)
                   if direct_word(controller, state, word) == 1 - initial]
        if control != "cut_feedback" and not winning:
            break
        action = 0 if control == "cut_feedback" else winning[0][0]
        actions.append(action)
        state = truth[2 * state + action]
        states.append(state)
    outcome = len(actions) == 2 and state == 1 - initial
    check_replay(entry["control"], [actions, states, outcome], "feedback execution")
    reachable = any(direct_word(truth, initial, word) != initial
                    for word in product((0, 1), repeat=2))
    guaranteed = robust_control(candidates, initial)
    if control == "intact" and all(bit is not None for bit in model):
        require(outcome == reachable, "identified controller failed a reachable goal")
    return candidates, (reachable, guaranteed, outcome)


def reference_transition(label, position, action, limit):
    if position >= 2 * limit:
        return position, 0
    bits = tuple(int(bit) for bit in f"{label:02b}")
    block = int(position >= limit)
    required_action = (0, bits[0] + 1)[block]
    if action != required_action:
        return 2 * limit, 0
    return position + 1, bits[block]


def preset_worlds(limit, flips, erasures):
    horizon = 2 * limit
    for label in range(4):
        for flip_at in range(-1, horizon) if flips else (-1,):
            for erase_at in range(-1, horizon) if erasures else (-1,):
                if flip_at < 0 or flip_at != erase_at:
                    yield label, 0, flip_at, erase_at


def expand(worlds, action, clock, limit):
    grouped = defaultdict(list)
    for label, position, flip_at, erase_at in worlds:
        next_pos, bit = reference_transition(label, position, action, limit)
        observed = 2 if erase_at == clock else bit ^ (flip_at == clock)
        grouped[observed].append((label, next_pos, flip_at, erase_at))
    return {symbol: tuple(rows) for symbol, rows in grouped.items()}


def audit_adaptive(entry):
    limit = entry["opportunities"]
    flips, erasures = entry["budget"]
    initial = tuple(preset_worlds(limit, flips, erasures))

    @cache
    def possible(worlds, clock, deadline):
        if len({world[0] for world in worlds}) == 1:
            return True
        if clock == deadline:
            return False
        return any(all(possible(branch, clock + 1, deadline)
                       for branch in expand(worlds, action, clock, limit).values())
                   for action in (0, 1, 2))

    deadline = next((k for k in range(2 * limit + 1) if possible(initial, 0, k)), None)
    check_replay(entry["depth"], deadline, "minimum adaptive depth")
    require((deadline is not None) == (limit > 2 * flips + erasures),
            "adaptive opportunity threshold differs")
    if deadline is None:
        require(entry["policy"] is None and len(entry["obstruction"]) == 3, "missing obstructions")
        for action, obstruction in enumerate(entry["obstruction"]):
            worlds = initial
            prefix = obstruction["prefix"]
            require(len(prefix) == 2 * limit and prefix[0][0] == action, "bad obstruction prefix")
            for clock, (probe, symbol) in enumerate(prefix):
                worlds = expand(worlds, probe, clock, limit).get(symbol, ())
                require(bool(worlds), "unreachable obstruction")
            labels = sorted({world[0] for world in worlds})
            require(len(labels) > 1, "obstruction does not leave two possible labels")
            check_replay(obstruction["labels"], labels, "obstruction labels")
    else:
        require(entry["obstruction"] is None, "a winning row has an obstruction")

        def visit(tree, worlds, clock):
            if len(tree) == 1:
                require({world[0] for world in worlds} == {tree[0]}, "policy reported an incorrect label")
                return
            require(clock < deadline and tree[0] in (0, 1, 2), "policy exceeded deadline")
            groups = expand(worlds, tree[0], clock, limit)
            children = dict(tree[1])
            require(len(children) == len(tree[1]) and set(groups) == set(children),
                    "adaptive policy branch omitted or duplicated")
            for symbol, following in groups.items():
                visit(children[symbol], following, clock + 1)

        visit(entry["policy"], initial, 0)


def fixed_failure(limit):
    """Every fixed action sequence has a noiseless collision by absorption."""
    collisions = 0
    first = None
    for actions in product((0, 1, 2), repeat=2 * limit):
        signatures = {}
        for label in range(4):
            position = 0
            observed = []
            for action in actions:
                position, bit = reference_transition(label, position, action, limit)
                observed.append(bit)
            output = tuple(observed)
            if output in signatures:
                collisions += 1
                if first is None:
                    first = {"actions": list(actions), "output": observed,
                             "labels": [signatures[output], label]}
                break
            signatures[output] = label
    return {"length": 2 * limit, "schedules": 3**(2 * limit),
            "collisions": collisions, "first": first}


def memory_budget():
    answers = ((0, 0), (0, 1), (1, 0))
    rows = []
    for budget in (1, 2, 3):
        admissible = []
        for encoding in product(range(budget), repeat=len(answers)):
            transitions = {}
            for memory, row in zip(encoding, answers):
                for bit, answer in enumerate(row):
                    transitions.setdefault((memory, bit), set()).add(answer)
            if all(len(options) == 1 for options in transitions.values()):
                admissible.append(encoding)
        rows.append({"states": budget, "encodings": budget**3,
                     "solutions": len(admissible), "first": admissible[0] if admissible else None})
    return rows


def check_graph_subset(entry):
    messages = [(key, bit) for key, bit in enumerate(entry["bits"])]
    initial = ((-1, -1), (0, 0), False)  # cursors, record-presence indicators, readiness
    pending = [initial]
    visited = {initial}
    transitions = terminals = 0
    while pending:
        cursors, records, ready = pending.pop()
        if ready:
            terminals += 1
            continue
        enabled = [i for i, cursor in enumerate(cursors) if cursor != -2]
        successors = []
        for token in enabled:
            updated_cursors, updated_records = list(cursors), list(records)
            earlier = [key for key in range(token) if records[key] and key > cursors[token]]
            if earlier:
                updated_cursors[token] = earlier[0]
            else:
                updated_records[token] = 1
                updated_cursors[token] = -2
            successors.append((tuple(updated_cursors), tuple(updated_records), False))
        if not enabled:
            successors.append((cursors, records, True))
        transitions += len(successors)
        for state in successors:
            if state not in visited:
                visited.add(state)
                pending.append(state)
    report = entry["exploration"]
    require(report["status"] == "complete", "local schedule subset is incomplete")
    check_replay(report["states"], len(visited), "local schedule states")
    check_replay(report["transitions"], transitions, "local schedule transitions")
    check_replay(len(report["terminals"]), terminals, "local schedule terminals")
    require(terminals == 1, "local schedule changed the terminal observation")
    terminal = report["terminals"][0]
    expected = [[key, int(bit == 0), int(bit == 1), 0] for key, bit in messages]
    check_replay(replay_records(messages, terminal["trace"], "any"), expected, "local terminal replay")
    check_replay(terminal["records"], expected, "local terminal records")
